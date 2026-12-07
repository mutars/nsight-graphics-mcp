"""Persistent private frame-debugger RPC sessions.

The stateless RPC tools are good for request previews and one-shot calls. This
module keeps an ngfx-rpc TCP connection open across MCP calls so an autonomous
agent can load a capture, issue multiple BinaryReplay requests, and close the
session explicitly.
"""

from __future__ import annotations

import secrets
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import image_export, proto_descriptors, rpc_client
from .cli import nsight_env


def _new_handle() -> str:
    return f"fdrpc_{secrets.token_hex(4)}"


# PbResult enum name lookup (resolved lazily from the registry).
_RESULT_NAMES: dict[int, str] | None = None


def _result_name(value: int | None) -> str | None:
    global _RESULT_NAMES
    if value is None:
        return None
    if _RESULT_NAMES is None:
        try:
            enum = proto_descriptors.get_registry().pool.FindEnumTypeByName(
                "NV.Pylon.Replay.PbResult")
            _RESULT_NAMES = {v.number: v.name for v in enum.values}
        except Exception:
            _RESULT_NAMES = {}
    return _RESULT_NAMES.get(int(value))


@dataclass
class FrameDebuggerRpcSession:
    handle: str
    host: str
    port: int
    transport_kind: str
    transport: rpc_client.RpcTransport
    client: rpc_client.RpcClient
    pipename: str | None = None
    capture_path: str | None = None
    opened_at: float = field(default_factory=time.monotonic)
    last_error: str | None = None
    launch_reply: dict[str, Any] | None = None
    # Populated when this session started its own ngfx-rpc server (start_and_open).
    proc: subprocess.Popen | None = None
    server_pid: int | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "handle": self.handle,
            "host": self.host,
            "port": self.port,
            "transport": self.transport_kind,
            "pipename": self.pipename,
            "capture_path": self.capture_path,
            "uptime_sec": round(time.monotonic() - self.opened_at, 2),
            "last_error": self.last_error,
            "has_launch_reply": self.launch_reply is not None,
            "server_pid": self.server_pid,
            "owns_server": self.proc is not None,
        }


_lock = threading.Lock()
_sessions: dict[str, FrameDebuggerRpcSession] = {}


def open_session(
    *,
    host: str,
    port: int,
    transport_kind: str = "tcp",
    pipename: str | None = None,
    capture_path: str | None = None,
    launch_capture: bool = False,
    online: bool = True,
    frame_debugger: bool = True,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    """Open and register a persistent RPC session.

    When ``launch_capture`` is set the capture is loaded with ``online`` /
    ``frame_debugger`` mode (both default ``True``), which is required for
    mid-frame resource *pixel readback* (see ``rpc_client.launch_capture``).
    Pass ``online=False, frame_debugger=False`` for a lightweight metadata-only
    load.
    """
    reg = proto_descriptors.get_registry()
    if transport_kind == "named_pipe":
        if not pipename:
            raise ValueError("pipename is required for named_pipe transport")
        transport = rpc_client.RpcTransport.connect_named_pipe(pipename, timeout=timeout_sec)
    else:
        transport = rpc_client.RpcTransport.connect(host, port, timeout=timeout_sec)
    client = rpc_client.RpcClient(transport, reg)
    handle = _new_handle()
    session = FrameDebuggerRpcSession(
        handle=handle,
        host=host,
        port=port,
        transport_kind=transport_kind,
        pipename=pipename,
        transport=transport,
        client=client,
        capture_path=capture_path,
    )
    try:
        if capture_path and launch_capture:
            reply = client.launch_capture(
                Path(capture_path),
                online=online,
                frame_debugger=frame_debugger,
                timeout=max(timeout_sec, 180.0),
            )
            session.launch_reply = rpc_client.protobuf_to_dict(reply)
            session.last_error = _failed_load(client, session.launch_reply, timeout_sec)
    except Exception as exc:
        session.last_error = f"{type(exc).__name__}: {exc}"
    with _lock:
        _sessions[handle] = session
    return {"ok": session.last_error is None, "session": session.summary(), "launch_reply": session.launch_reply}


def _failed_load(client: rpc_client.RpcClient, launch_reply: dict[str, Any], timeout_sec: float) -> str | None:
    """Why a launch that returned left no capture loaded, or None when the capture's first event is there.

    Nsight 2026.1's replayer can answer a launch with ``result: true`` and load no event: the first request after it
    lists nothing, and the next request faults the replayer with an access violation (a null object's mutex), so the
    caller only sees a reset connection. Asking for the first event names the failed load while the replayer still
    answers.
    """
    if launch_reply.get("result") is False:
        return "the replayer refused the launch (result: false)"
    if not list(client.event_details(0, timeout=max(timeout_sec, 60.0)).EventDetails):
        return ("the replayer answered the launch with result: true but lists no events: the load failed inside the "
                "replayer, and its next request would end it")
    return None


def start_and_open(
    *,
    rpc_exe: str,
    capture_path: str,
    launch: bool = True,
    online: bool = True,
    frame_debugger: bool = True,
    transport: str = "TCP",
    no_crash_reporting: bool = True,
    port_wait_sec: float = 20.0,
    timeout_sec: float = 180.0,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """One-shot: spawn ``ngfx-rpc.exe``, resolve its TCP port, open a session,
    and (optionally) load ``capture_path`` in readback-ready mode.

    The spawned server is owned by the returned session and is terminated by
    :func:`close_session`. When the open fails (``ok: false``, a refused or
    empty load among the reasons) the session is closed here and the server
    terminated, so a failed open never leaves a replayer running.
    """
    argv = [str(rpc_exe), "--transport", transport]
    if no_crash_reporting:
        argv.append("--no-crash-reporting")
    if extra_args:
        argv += list(extra_args)
    proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=nsight_env())
    try:
        port = rpc_client.find_listening_port(proc.pid, timeout=port_wait_sec)
    except Exception as exc:
        _kill_proc(proc)
        return {"ok": False, "error": f"server did not open a TCP port: {type(exc).__name__}: {exc}",
                "server_pid": proc.pid}
    result = open_session(
        host="127.0.0.1", port=port, transport_kind="tcp",
        capture_path=capture_path, launch_capture=launch,
        online=online, frame_debugger=frame_debugger, timeout_sec=timeout_sec,
    )
    handle = result.get("session", {}).get("handle")
    if handle:
        sess = _sessions.get(handle)
        if sess is not None:
            sess.proc = proc
            sess.server_pid = proc.pid
            result["session"] = sess.summary()
        if not result.get("ok"):
            result["error"] = result["session"].get("last_error")
            close_session(handle)
            result["server_terminated"] = True
    else:
        _kill_proc(proc)
    result["server_pid"] = proc.pid
    result["port"] = port
    return result


def _kill_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    except Exception:
        pass


def get_session(handle: str) -> FrameDebuggerRpcSession:
    with _lock:
        sess = _sessions.get(handle)
    if sess is None:
        raise KeyError(f"frame-debugger RPC session not found: {handle}")
    return sess


def list_sessions() -> list[dict[str, Any]]:
    with _lock:
        return [s.summary() for s in _sessions.values()]


def close_session(handle: str) -> dict[str, Any]:
    with _lock:
        sess = _sessions.pop(handle, None)
    if sess is None:
        return {"ok": False, "error": f"frame-debugger RPC session not found: {handle}"}
    summary = sess.summary()
    try:
        sess.transport.close()
    except Exception:
        pass
    if sess.proc is not None:
        _kill_proc(sess.proc)
        summary["server_terminated"] = True
    return {"ok": True, "closed": summary}


def call_binary_replay(
    handle: str,
    *,
    method: int,
    request_fqn: str,
    reply_fqn: str,
    request_body_hex: str = "",
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    """Call one BinaryReplay method on an open session."""
    sess = get_session(handle)
    try:
        reg = sess.client.registry
        cls = reg.message_class(request_fqn)
        body = bytes.fromhex(request_body_hex.replace(" ", ""))
        req = cls.FromString(body) if body else cls()
        reply = sess.client.call(
            category=rpc_client.CATEGORY_BINARY_REPLAY,
            method=method,
            request_proto=req,
            reply_fqn=reply_fqn,
            timeout=timeout_sec,
        )
        sess.last_error = None
        return {
            "ok": True,
            "session": sess.summary(),
            "method": method,
            "request_fqn": request_fqn,
            "reply_fqn": reply_fqn,
            "reply": rpc_client.protobuf_to_dict(reply),
        }
    except Exception as exc:
        sess.last_error = f"{type(exc).__name__}: {exc}"
        return {"ok": False, "session": sess.summary(), "error": sess.last_error}


# ---------------------------------------------------------------------------
# First-class extraction helpers (each wraps one confirmed BinaryReplay method).
# ---------------------------------------------------------------------------


def _argument_value(arg: Any) -> Any:
    """Flatten one ``NV.EventParameters.Messages.PbArgument`` to a plain value.

    Scalar arguments that carry a ``displayString`` (enums such as
    ``DXGI_FORMAT``) resolve to that name rather than the raw number — that is
    the whole reason ResourceProperties(12) beats ResourceInfo(59) for formats.
    """
    for name in ("int32Value", "uint32Value", "int64Value", "uint64Value", "boolValue",
                 "floatValue", "doubleValue", "stringValue"):
        if arg.HasField(name):
            value = getattr(arg, name)
            display = getattr(value, "displayString", "")
            if display:
                return display
            return getattr(value, "value", None)
    if arg.HasField("handleValue"):
        # An object or a GPU address: the replayer resolves an address to its resource and offset.
        hv = arg.handleValue
        out: dict[str, Any] = {"handle": hv.handle}
        if hv.HasField("objectLink"):
            out["object"] = [int(hv.objectLink.Accessor), int(hv.objectLink.Misc)]
        if hv.gpuAddress:
            out["gpu_address"] = int(hv.gpuAddress)
            out["offset"] = int(hv.offset)
        return out
    if arg.HasField("pointerValue"):
        pv = arg.pointerValue
        if pv.HasField("deferenced"):
            return _argument_value(pv.deferenced)
        return {"pointer": int(pv.address)}
    if arg.HasField("bytesValue"):
        return {"bytes": len(arg.bytesValue.value)}
    if arg.HasField("structureValue"):
        return {a.name: _argument_value(a) for a in arg.structureValue.arguments}
    if arg.HasField("arrayValue"):
        items = [_argument_value(a) for a in arg.arrayValue.arguments]
        if arg.arrayValue.numElidedElements:
            items.append({"elided": int(arg.arrayValue.numElidedElements)})
        return items
    return None


def resource_properties(handle: str, *, handles: list[tuple[int, int]] | list[list[int]],
                        timeout_sec: float = 120.0) -> dict[str, Any]:
    """Method 12 — recorded creation descriptor for each ``(accessor, misc)`` handle.

    Returns one entry per handle with the flattened property tree; API enums
    appear as their source names (``DXGI_FORMAT_D32_FLOAT_S8X24_UINT``).
    """
    sess = get_session(handle)
    pairs = [(int(a), int(m)) for a, m in handles]
    reply = sess.client.resource_properties(pairs, timeout=timeout_sec)
    out = []
    for group in reply.ObjectPropertyEnumeration.Groups:
        out.append({
            "accessor": int(group.Handle.Accessor),
            "misc": int(group.Handle.Misc),
            "properties": {p.name: _argument_value(p) for p in group.Properties},
        })
    return {"ok": bool(out), "session": sess.summary(), "resources": out}


def _resource_desc_summary(properties: dict[str, Any]) -> dict[str, Any]:
    """Pull the format/extent/sample fields out of a flattened resource desc."""
    desc = properties.get("ResourceDesc")
    if not isinstance(desc, dict):
        desc = {}
    sample = desc.get("SampleDesc")
    return {
        "format": desc.get("Format"),
        "width": desc.get("Width"),
        "height": desc.get("Height"),
        "mip_levels": desc.get("MipLevels"),
        "samples": sample.get("Count") if isinstance(sample, dict) else None,
        "flags": desc.get("Flags"),
    }


#: ``NV.PbOutputTarget.PB_OUTPUT_TARGET_DEPTH_STENCIL``.
OUTPUT_TARGET_DEPTH_STENCIL = 8

#: ``NV.PbShaderStageType.PB_SHADER_TYPE_FRAGMENT`` — a bound pixel shader.
SHADER_STAGE_FRAGMENT = 7

#: ``NV.PbCompareOp`` values a depth-prepass consumer tests with.
COMPARE_OP_EQUAL = 3
COMPARE_OP_LESS_OR_EQUAL = 4
COMPARE_OP_GREATER_OR_EQUAL = 7


def event_pipeline_state(handle: str, event_index: int, *, timeout_sec: float = 30.0) -> dict[str, Any]:
    """Method 33 — the render-target / depth / shader state bound at one event."""
    sess = get_session(handle)
    reply = sess.client.api_inspector_state(int(event_index), timeout=timeout_sec)
    row = _summarise_pipeline_state(reply.apiInspectorState, int(event_index))
    row["result"] = int(reply.result)
    row["result_name"] = _result_name(reply.result)
    return {"ok": int(reply.result) == 1, "session": sess.summary(), "state": row}


def _summarise_pipeline_state(state: Any, event_index: int) -> dict[str, Any]:
    """Reduce a ``PbApiInspectorState`` to the depth-prepass discriminators.

    Sub-messages are bound once each: a per-event scan touches this for every
    draw in the frame, and the dynamic protobuf backend faults once a few
    thousand nested wrappers accumulate (same hazard as :func:`_view_summary`).
    """
    output = state.outputState
    colors: list[dict[str, int]] = []
    dsv: dict[str, int] | None = None
    for attachment in output.attachments:
        view = attachment.imageView
        image = view.image
        item = {"target": int(attachment.target), "name": attachment.name,
                "accessor": int(image.Accessor), "misc": int(image.Misc),
                "view_format_id": int(view.format.data)}
        if item["target"] == OUTPUT_TARGET_DEPTH_STENCIL:
            dsv = item
        else:
            colors.append(item)
    depth = output.depthState
    stages = sorted({int(b.id.type) for b in state.shaderState.boundShaders})
    pipeline = state.pipelineState.pipelineHandle
    return {
        "event_index": event_index,
        "rt_count": len(colors),
        "render_targets": colors,
        "dsv": dsv,
        "depth_test_enable": bool(depth.depthTestEnable),
        "depth_write_enable": bool(depth.depthWriteEnable),
        "depth_compare_op": int(depth.compareOp),
        "ps_bound": SHADER_STAGE_FRAGMENT in stages,
        "shader_stages": stages,
        "pipeline": {"accessor": int(pipeline.Accessor), "misc": int(pipeline.Misc)},
    }


def _pass_signature(row: dict[str, Any]) -> tuple:
    dsv = row.get("dsv") or {}
    return (
        tuple((rt["accessor"], rt["misc"]) for rt in row.get("render_targets") or ()),
        (dsv.get("accessor"), dsv.get("misc")),
        row.get("depth_test_enable"), row.get("depth_write_enable"),
        row.get("depth_compare_op"), row.get("ps_bound"),
    )


def group_passes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse consecutive per-draw states that share a binding signature.

    A "pass" here is purely observational — a maximal run of draws with the same
    render targets, depth target, depth state and PS-bound flag. It is not the
    API's render-pass concept, which D3D12 does not record.
    """
    passes: list[dict[str, Any]] = []
    for row in rows:
        if row.get("error"):
            continue
        signature = _pass_signature(row)
        if passes and passes[-1]["_signature"] == signature:
            passes[-1]["last_event"] = row["event_index"]
            passes[-1]["draw_count"] += 1
            continue
        passes.append({
            "_signature": signature,
            "first_event": row["event_index"],
            "last_event": row["event_index"],
            "draw_count": 1,
            "rt_count": row["rt_count"],
            "render_targets": row["render_targets"],
            "dsv": row["dsv"],
            "depth_test_enable": row["depth_test_enable"],
            "depth_write_enable": row["depth_write_enable"],
            "depth_compare_op": row["depth_compare_op"],
            "ps_bound": row["ps_bound"],
        })
    for item in passes:
        item.pop("_signature", None)
    return passes


def classify_depth_prepass(passes: list[dict[str, Any]], *, min_draws: int = 16) -> dict[str, Any]:
    """Decide whether the frame contains a depth pre-pass.

    The signal is a pair, not a single pass: an early depth-writing pass with at
    most one colour target, followed by a later pass on the SAME depth texture
    that binds more colour targets, writes no depth, and tests with EQUAL (or a
    non-strict compare). A lone depth-writing pass is just an ordinary opaque
    pass and does not qualify.
    """
    def depth_key(item: dict[str, Any]) -> tuple | None:
        dsv = item.get("dsv")
        return (dsv["accessor"], dsv["misc"]) if dsv else None

    pairs: list[dict[str, Any]] = []
    for i, candidate in enumerate(passes):
        key = depth_key(candidate)
        if key is None or not candidate["depth_write_enable"]:
            continue
        if candidate["rt_count"] > 1 or candidate["draw_count"] < min_draws:
            continue
        for consumer in passes[i + 1:]:
            if depth_key(consumer) != key or consumer["depth_write_enable"]:
                continue
            if consumer["rt_count"] <= candidate["rt_count"] or consumer["draw_count"] < min_draws:
                continue
            if consumer["depth_compare_op"] == COMPARE_OP_EQUAL:
                confidence = "high"
            elif consumer["depth_test_enable"] and consumer["depth_compare_op"] in (
                    COMPARE_OP_LESS_OR_EQUAL, COMPARE_OP_GREATER_OR_EQUAL):
                confidence = "medium"
            else:
                continue
            pairs.append({"confidence": confidence, "prepass": candidate, "consumer": consumer})
            break

    if not pairs:
        return {"has_depth_prepass": False, "confidence": "none", "pairs": [],
                "reason": ("no depth-writing pass with <=1 colour target is later re-tested "
                           "against the same depth texture by a wider colour pass")}
    best = "high" if any(p["confidence"] == "high" for p in pairs) else "medium"
    lead = next(p for p in pairs if p["confidence"] == best)
    return {
        "has_depth_prepass": True,
        "confidence": best,
        "pairs": pairs,
        "reason": (
            f"events {lead['prepass']['first_event']}-{lead['prepass']['last_event']} write depth over "
            f"{lead['prepass']['draw_count']} draws with {lead['prepass']['rt_count']} colour target(s); "
            f"events {lead['consumer']['first_event']}-{lead['consumer']['last_event']} then bind "
            f"{lead['consumer']['rt_count']} colour targets on the same depth texture with depth writes "
            f"off and compareOp={lead['consumer']['depth_compare_op']}"
        ),
    }


def frame_pass_scan(handle: str, *, first_event: int = 0, last_event: int = 0,
                    max_draws: int = 0, resolve_formats: bool = True,
                    include_passes: bool = True, min_prepass_draws: int = 16,
                    timeout_sec: float = 600.0) -> dict[str, Any]:
    """Whole-frame render-pass table + depth-pre-pass verdict.

    Walks the draws reported by CurrentTargetDetails(20), reads each one's bound
    state via ApiInspectorState(33), resolves every referenced image through
    ResourceProperties(12) for API-named formats and extents, then groups the
    draws into passes and classifies the result.
    """
    sess = get_session(handle)
    details = sess.client.current_target_details(timeout=timeout_sec)
    # Gate on the cheap HasField BEFORE touching any repeated sub-message: the
    # reply carries an entry per event (tens of thousands) and the dynamic
    # protobuf backend faults once a few thousand wrappers accumulate.
    draw_events: list[int] = []
    for entry in details.CurrentTargetDetails:
        if not entry.HasField("RenderTargets"):
            continue
        targets = entry.RenderTargets
        if len(targets.colorAttachments) or targets.HasField("depthAttachment"):
            draw_events.append(int(entry.EventIndex))
    if last_event:
        draw_events = [e for e in draw_events if first_event <= e <= last_event]
    elif first_event:
        draw_events = [e for e in draw_events if e >= first_event]
    truncated = bool(max_draws) and len(draw_events) > max_draws
    if truncated:
        draw_events = draw_events[:max_draws]

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for event_index in draw_events:
        try:
            state = sess.client.api_inspector_state(event_index, timeout=timeout_sec)
        except Exception as exc:
            errors.append({"event_index": event_index, "error": f"{type(exc).__name__}: {exc}"})
            if len(errors) >= 8:
                break
            continue
        rows.append(_summarise_pipeline_state(state.apiInspectorState, event_index))

    descriptors: dict[str, dict[str, Any]] = {}
    if resolve_formats and rows:
        wanted = {(rt["accessor"], rt["misc"]) for row in rows for rt in row["render_targets"]}
        wanted |= {(row["dsv"]["accessor"], row["dsv"]["misc"]) for row in rows if row["dsv"]}
        if wanted:
            reply = sess.client.resource_properties(sorted(wanted), timeout=timeout_sec)
            for group in reply.ObjectPropertyEnumeration.Groups:
                key = f"{int(group.Handle.Accessor)}:{int(group.Handle.Misc)}"
                descriptors[key] = _resource_desc_summary(
                    {p.name: _argument_value(p) for p in group.Properties})

    def decorate(target: dict[str, Any] | None) -> dict[str, Any] | None:
        if target is None:
            return None
        item = dict(target)
        item["resource"] = descriptors.get(f"{target['accessor']}:{target['misc']}")
        return item

    passes = group_passes(rows)
    for item in passes:
        item["render_targets"] = [decorate(rt) for rt in item["render_targets"]]
        item["dsv"] = decorate(item["dsv"])
    verdict = classify_depth_prepass(passes, min_draws=min_prepass_draws)
    return {
        "ok": bool(rows),
        "session": sess.summary(),
        "draw_count": len(rows),
        "truncated": truncated,
        "pass_count": len(passes),
        "passes": passes if include_passes else None,
        "depth_prepass": verdict,
        "errors": errors,
    }


def _view_summary(view: Any) -> dict[str, Any]:
    """Summarise a single PbImageView for the listing.

    IMPORTANT — protobuf-backend safety: the dynamically-built descriptors fault
    the C backend once a *few thousand* nested sub-message wrappers are created
    across a reply. Each ``view.image`` / ``view.imageView`` / ``view.format``
    access materialises one such wrapper. We therefore touch exactly ONE
    sub-message per view (``image`` — the only handle needed to export it) and
    otherwise read cheap scalar fields. Do NOT add ``.imageView`` (always 0/0 for
    render targets), ``.format``, or MessageToDict here, and never ``list()`` a
    repeated field of views — verified to fault at scale.
    """
    img = view.image  # bind the sub-message ONCE (each view.image access allocates a wrapper)
    return {
        "image": {"accessor": int(img.Accessor), "misc": int(img.Misc)},
        "imageType": int(view.imageType),
        "baseMipLevel": int(view.baseMipLevel),
        "mipLevelCount": int(view.mipLevelCount),
        "baseArrayLayer": int(view.baseArrayLayer),
        "arrayLayerCount": int(view.arrayLayerCount),
    }


def metadata(handle: str, capture_path: str | None = None, *, timeout_sec: float = 30.0) -> dict[str, Any]:
    """Method 8 — capture metadata (process/GPU/API/frame)."""
    sess = get_session(handle)
    reply = sess.client.metadata(capture_path or sess.capture_path, timeout=timeout_sec)
    return {"ok": True, "session": sess.summary(), "reply": rpc_client.protobuf_to_dict(reply)}


def object_enumeration(handle: str, *, timeout_sec: float = 60.0,
                       include_groups: bool = True) -> dict[str, Any]:
    """Method 10 — enumerate every replayed API object, grouped by type."""
    sess = get_session(handle)
    reply = sess.client.object_enumeration(timeout=timeout_sec)
    groups = list(reply.ObjectEnumeration.Groups) if reply.HasField("ObjectEnumeration") else []
    summary = []
    total = 0
    for g in groups:
        # The objects list is the group's repeated-message field (name varies by
        # schema version); ObjectType is a singular message. Detect the repeated
        # field by value (its container has .add) rather than FieldDescriptor.label
        # — protobuf 7.x drops .label on dynamically-built descriptors.
        n = 0
        for fld in g.DESCRIPTOR.fields:
            val = getattr(g, fld.name)
            if hasattr(val, "add"):  # repeated composite (message) container
                n = len(val)
                break
        total += n
        summary.append({
            "type": int(g.ObjectType.Type) if g.HasField("ObjectType") else None,
            "api": int(g.ObjectType.Api) if g.HasField("ObjectType") else None,
            "count": n,
        })
    out: dict[str, Any] = {
        "ok": True, "session": sess.summary(),
        "group_count": len(groups), "object_count": total,
        "groups": summary if include_groups else None,
    }
    return out


def resource_info(handle: str, *, accessor: int, misc: int = 0, timeout_sec: float = 30.0) -> dict[str, Any]:
    """Method 59 — descriptive info (name/type/dimensions/format) for one handle."""
    sess = get_session(handle)
    reply = sess.client.resource_info(accessor=accessor, misc=misc, timeout=timeout_sec)
    d = rpc_client.protobuf_to_dict(reply)
    return {"ok": int(getattr(reply, "Result", 0)) == 1, "session": sess.summary(),
            "result": int(getattr(reply, "Result", 0)),
            "result_name": _result_name(getattr(reply, "Result", None)),
            "handle": {"accessor": accessor, "misc": misc}, "reply": d}


def enumerate_image_subresources(handle: str, *, accessor: int, misc: int = 0,
                                 timeout_sec: float = 30.0) -> dict[str, Any]:
    """Method 22 — the valid subresources (+ extents/regions) of an image.

    NOTE: this reads at the replay's *current* position (no event index), so a
    mid-frame RT will report ``Unavailable`` unless the replay is already there.
    For a mid-frame read prefer :func:`export_image_subresource` (method 39,
    which self-positions to its ``event_index``).
    """
    sess = get_session(handle)
    reply = sess.client.enumerate_image_subresources(accessor=accessor, misc=misc, timeout=timeout_sec)
    subs = []
    for si in reply.SubresourceInfos:
        subs.append({
            "subresource": rpc_client.protobuf_to_dict(si.subresource),
            "extent": {"width": si.extent.width, "height": si.extent.height},
            "region_count": len(si.dataRegions),
        })
    return {"ok": int(reply.Result) == 1, "session": sess.summary(),
            "result": int(reply.Result), "result_name": _result_name(reply.Result),
            "sample_count": int(getattr(reply, "SampleCount", 0)),
            "format_id": int(reply.Format.data) if reply.HasField("Format") else None,
            "subresources": subs}


def current_target_details(handle: str, *, timeout_sec: float = 30.0,
                           max_events: int = 0) -> dict[str, Any]:
    """Method 20 — per-draw bound render targets across the frame.

    The index of what can be exported: each entry gives an ``event_index`` and
    the bound color/depth/present resource handles (``{accessor, misc}``) usable
    by :func:`export_render_target`. Only events that actually bind targets are
    returned.
    """
    sess = get_session(handle)
    reply = sess.client.current_target_details(timeout=timeout_sec)
    # CurrentTargetDetails carries an entry per EVENT (tens of thousands), most
    # with no bound targets. Touching a repeated sub-message field (RenderTargets/
    # PresentTargets/ClearTargets) on every entry materialises tens of thousands
    # of protobuf wrappers and faults the C backend past a few-thousand threshold.
    # So we gate on the cheap scalar-ish HasField("RenderTargets") FIRST and only
    # access sub-messages for the few hundred entries that actually have targets.
    def _handles(seq: Any) -> list[dict[str, int]]:
        return [{"accessor": int(v.image.Accessor), "misc": int(v.image.Misc)} for v in seq]

    all_entries = []
    for c in reply.CurrentTargetDetails:
        if not c.HasField("RenderTargets"):
            continue
        rt = c.RenderTargets
        colors = rt.colorAttachments
        has_depth = rt.HasField("depthAttachment")
        if len(colors) == 0 and not has_depth:
            continue
        # Compact per-draw: only the info needed to export (event + target handles).
        item: dict[str, Any] = {"event_index": int(c.EventIndex)}
        if len(colors):
            item["colors"] = _handles(colors)
        if has_depth:
            d = rt.depthAttachment.image
            item["depth"] = {"accessor": int(d.Accessor), "misc": int(d.Misc)}
        present = c.PresentTargets
        if len(present):
            item["present"] = _handles(present)
        all_entries.append(item)

    total = len(all_entries)
    out: dict[str, Any] = {
        "ok": True, "session": sess.summary(), "draw_event_count": total,
        "note": ("each draw lists its bound target image handles {accessor,misc}; "
                 "pass an event_index + attachment (color0/depth/present0) to "
                 "ngfx_rpc_export_render_target. max_events caps `draws` (0=all); when "
                 "capped, `last_draws` still shows the final passes (e.g. the present)."),
    }
    if max_events and total > max_events:
        out["truncated"] = True
        out["draws"] = all_entries[:max_events]
        out["last_draws"] = all_entries[-3:]
    else:
        out["truncated"] = False
        out["draws"] = all_entries
    return out


def metadata_screenshot(handle: str, *, capture_path: str, out_path: str,
                        width: int = 0, height: int = 0, timeout_sec: float = 30.0) -> dict[str, Any]:
    """Method 43 — the capture's embedded final-frame screenshot (PNG)."""
    sess = get_session(handle)
    reply = sess.client.metadata_screenshot(capture_path, width=width, height=height, timeout=timeout_sec)
    ss = reply.screenshot if reply.HasField("screenshot") else None
    png = bytes(ss.pngData) if ss and ss.pngData else b""
    out = {"ok": bool(png), "session": sess.summary(), "byte_length": len(png)}
    if png:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(png)
        out["screenshot_path"] = str(p)
        out["extent"] = _png_extent(png)
    return out


def _png_extent(png: bytes) -> dict[str, int] | None:
    """Width/height from a PNG IHDR chunk.

    ``PbMetadataScreenshot`` carries only ``pngData`` in the 2026.1 schema — it
    has no ``extent`` field, so reading one off the message raises. The image
    header is the only source, and it needs no image library.
    """
    if len(png) < 24 or png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", png[16:24])
    return {"width": int(width), "height": int(height)}


def _resolve_attachment(entry: Any, attachment: str) -> tuple[Any | None, str]:
    """Pick a PbImageView from a PbCurrentTargetDetails by ``attachment`` spec."""
    rt = entry.RenderTargets if entry.HasField("RenderTargets") else None
    a = attachment.lower().strip()
    if a in ("depth", "depthattachment"):
        return (rt.depthAttachment if rt and rt.HasField("depthAttachment") else None, "depth")
    if a in ("stencil", "stencilattachment"):
        return (rt.stencilAttachment if rt and rt.HasField("stencilAttachment") else None, "stencil")
    for prefix, seq in (("color", (rt.colorAttachments if rt else ())),
                        ("present", entry.PresentTargets), ("clear", entry.ClearTargets)):
        if a.startswith(prefix):
            idx = int(a[len(prefix):] or "0")
            if 0 <= idx < len(seq):
                return seq[idx], f"{prefix}{idx}"  # index the repeated field directly
            return None, f"{prefix}{idx}"
    return None, attachment


def _finish_isr(reply: Any, *, event_index: int, accessor: int, misc: int,
                out_dir: str | None, basename: str, save_raw: bool,
                decode_png: bool) -> dict[str, Any]:
    result = int(reply.result)
    data = bytes(reply.data) if reply.data else b""
    fmt_id = int(reply.format.data) if reply.HasField("format") else None
    ext = reply.region.extent if reply.HasField("region") else None
    w = int(ext.width) if ext else 0
    h = int(ext.height) if ext else 0
    depth = int(ext.depth) if ext else 1
    finfo = image_export.format_info(fmt_id, len(data), w, h, depth) if fmt_id is not None else None
    out: dict[str, Any] = {
        "ok": result == 1 and bool(data),
        "result": result, "result_name": _result_name(result),
        "event_index": event_index, "handle": {"accessor": accessor, "misc": misc},
        "extent": {"width": w, "height": h, "depth": depth},
        "format": finfo, "byte_length": len(data),
    }
    if result != 1:
        out["hint"] = ("resource not available at this event; ensure the capture was "
                       "launched online with frame-debugger options (the default).")
    if data and out_dir and save_raw:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        binp = d / f"{basename}.bin"
        binp.write_bytes(data)
        out["raw_path"] = str(binp)
        if decode_png and fmt_id is not None and w and h:
            rgb = image_export.native_to_rgb8(data, w, h, fmt_id)
            if rgb is not None:
                pngp = d / f"{basename}.png"
                pngp.write_bytes(image_export.encode_png(w, h, rgb, 3))
                out["png_path"] = str(pngp)
            else:
                out["png_note"] = f"no dependency-free decoder for format {fmt_id}; raw .bin written"
    return out


def export_image_subresource(handle: str, *, event_index: int, accessor: int, misc: int = 0,
                             aspect: int = 1, mip_level: int = 0, array_layer: int = 0,
                             slice_index: int = 0, out_dir: str | None = None,
                             basename: str | None = None, save_raw: bool = True,
                             decode_png: bool = False, timeout_sec: float = 180.0) -> dict[str, Any]:
    """Method 39 — raw native-format pixel readback of one image subresource at
    ``event_index`` (self-positions the replay). Writes ``<basename>.bin`` +
    metadata; with ``decode_png`` also a PNG when the native format is known."""
    sess = get_session(handle)
    reply = sess.client.image_subresource_data(
        accessor=accessor, misc=misc, event_index=event_index, aspect=aspect,
        mip_level=mip_level, array_layer=array_layer, slice_index=slice_index, timeout=timeout_sec)
    base = basename or f"isr_ev{event_index}_{accessor:x}_{misc:x}_m{mip_level}_a{array_layer}"
    res = _finish_isr(reply, event_index=event_index, accessor=accessor, misc=misc,
                      out_dir=out_dir, basename=base, save_raw=save_raw, decode_png=decode_png)
    res["session"] = sess.summary()
    return res


def export_render_target(handle: str, *, event_index: int, out_dir: str,
                         attachment: str = "color0", preview: bool = True,
                         preview_max: int = 384, save_raw: bool = True,
                         aspect: int = 1, mip_level: int = 0, array_layer: int = 0,
                         slice_index: int = 0, timeout_sec: float = 180.0) -> dict[str, Any]:
    """High-level: export a bound render target at ``event_index``.

    Looks up the draw's bound targets via CurrentTargetDetails, selects
    ``attachment`` (``color0``/``color1``/``depth``/``present0``/``clear0`` …),
    raw-exports it via ImageSubresourceData(39), and (by default) writes a
    server-tone-mapped preview PNG via Thumbnail(24).
    """
    sess = get_session(handle)
    ctd = sess.client.current_target_details(timeout=timeout_sec)
    entry = next((c for c in ctd.CurrentTargetDetails if int(c.EventIndex) == int(event_index)), None)
    if entry is None:
        draws = sorted(
            (c for c in ctd.CurrentTargetDetails
             if c.HasField("RenderTargets") and c.RenderTargets.colorAttachments),
            key=lambda c: abs(int(c.EventIndex) - int(event_index)))
        nearest = [int(c.EventIndex) for c in draws[:8]]
        return {"ok": False, "session": sess.summary(),
                "error": f"event {event_index} has no bound render targets",
                "nearest_draw_events": nearest}
    view, resolved = _resolve_attachment(entry, attachment)
    if view is None:
        return {"ok": False, "session": sess.summary(),
                "error": f"attachment '{attachment}' not present at event {event_index}",
                "available": {"color": len(entry.RenderTargets.colorAttachments) if entry.HasField("RenderTargets") else 0,
                              "present": len(entry.PresentTargets), "clear": len(entry.ClearTargets),
                              "depth": bool(entry.HasField("RenderTargets") and entry.RenderTargets.HasField("depthAttachment"))}}
    img = view.image
    base = f"rt_ev{event_index}_{resolved}"
    reply = sess.client.image_subresource_data(
        accessor=int(img.Accessor), misc=int(img.Misc), event_index=event_index,
        aspect=aspect, mip_level=mip_level, array_layer=array_layer, slice_index=slice_index,
        timeout=timeout_sec)
    out = _finish_isr(reply, event_index=event_index, accessor=int(img.Accessor), misc=int(img.Misc),
                      out_dir=out_dir, basename=base, save_raw=save_raw, decode_png=False)
    out["attachment"] = resolved
    out["image_view"] = _view_summary(view)
    out["session"] = sess.summary()
    if preview:
        try:
            treply = sess.client.thumbnail(image_view=view, event_index=event_index,
                                           aspect=aspect, mip_level=mip_level, array_layer=array_layer,
                                           slice_index=slice_index, max_extent=preview_max, timeout=timeout_sec)
            if int(treply.Result) == 1 and treply.Data:
                tw, th = int(treply.Extent.width), int(treply.Extent.height)
                td = bytes(treply.Data)
                if int(treply.DataFormat) == 0 and len(td) >= tw * th * 4:
                    d = Path(out_dir)
                    d.mkdir(parents=True, exist_ok=True)
                    pngp = d / f"{base}.preview.png"
                    pngp.write_bytes(image_export.rgba8_to_png(tw, th, td))
                    out["preview_png_path"] = str(pngp)
                    out["preview_extent"] = {"width": tw, "height": th}
                else:
                    out["preview_note"] = f"thumbnail DataFormat={int(treply.DataFormat)} not R8G8B8A8; skipped"
            else:
                out["preview_note"] = f"thumbnail result={_result_name(treply.Result)}"
        except Exception as exc:
            out["preview_note"] = f"thumbnail failed: {type(exc).__name__}: {exc}"
    return out
