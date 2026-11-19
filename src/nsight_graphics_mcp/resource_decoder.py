"""Offline D3D12 resource-content decoding from a raw ``.ngfx-capture``.

A saved capture is self-contained — the replayer re-runs the frame from it — so
every resource's bytes are already in the container. ``pipeline_decoder`` walks
the object-locator table to recover pipeline *creation descriptors*; this module
follows the same table's **auxiliary** blob, which is where a resource's
contents are indexed, and returns the bytes. No replayer session, no
Generate-C++-Capture project.

Locator record
--------------

The 72-byte record is ``pipeline_decoder.LocatorRecord``. For a resource
(``class 3``) the descriptor half holds a packed ``D3D12_RESOURCE_DESC`` and the
*auxiliary* half holds the **contents table**.

Contents table
--------------

The aux blob opens with a fixed 0x2a-byte preamble and then an array reference
word in the same encoding the pipeline descriptors use (top byte ``0xFA``; low
byte ``0x02`` empty, ``0x04`` exactly one element, ``0x08`` a one-byte count
then the elements). Elements are **80 bytes**, packed little-endian and
unaligned::

    +4    u32  offset of this region inside the resource
    +16   u32  end offset (offset + size)
    +28   u32  region size in bytes
    +44   u32  chunk id whose decompressed payload *is* the region's bytes

(``+36`` repeats the offset and ``+72`` the size, but both are zero on a large
minority of records, so neither is used as a check.) A 12-byte trailer closes
the blob.

The table is **a tiling, not a timeline**: measured across all 7114 buffer
records in ``ACBlackFlag_2026_09_03_21_03_38.ngfx-capture``, zero have two
regions covering one byte, and every live region satisfies
``end == offset + size`` *and* ``chunk.uncompressed_size == size``. So the
container holds exactly one revision of each byte — the state the replayer
starts the captured frame from — and no ``as_of_event`` view can be served from
it. :func:`buffer_data` therefore refuses an ``as_of_event`` request rather than
returning the snapshot under a label it has not earned.

The offset field means something else on a **texture**: 173 multi-region
texture records leave it 0 on every entry, keying their regions per array slice
or per row band instead (the sizes still tile the resource exactly, so those are
one snapshot as well). Read with buffer semantics those regions would all land
on offset 0 and silently overwrite one another, which is why
:func:`buffer_data` serves ``D3D12_RESOURCE_DIMENSION_BUFFER`` only and refuses
everything else.

Framing is self-validating rather than assumed. The element walk is accepted
only when ``preamble + count * 80 + trailer`` lands exactly on the end of the
aux blob, which is what rejects a mis-framed count; the descriptor is located by
searching for a legal ``D3D12_RESOURCE_DESC`` rather than trusting a fixed
offset. A range that the regions do not fully cover is reported with ``ok:
False`` and its gaps, and **without** bytes — 1288 of those 7114 buffers have no
stored contents at all, and a zero-filled answer for one of them would be
indistinguishable from a buffer that really is zero.

Descriptor heaps
----------------

A descriptor heap's aux blob opens with the same preamble, then a ``0xFB`` byte
blob and an array reference whose low byte is ``0x10`` — the form carrying a
**u32** count, which equals the heap's ``NumDescriptors``. Its elements are
*variable-length*, which is why no fixed stride frames them: each is a view
descriptor whose length follows the ``d3d12.h`` union its ``ViewDimension``
selects::

    +0   u32  kind   0 null (the whole record, 4 bytes), 1 CBV, 2 SRV,
                     3 UAV, 4 sampler, 5 RTV, 6 DSV
    +4   u32  the viewed resource's object UID
    +8   u64  reserved (zero throughout)
    +16  ...  the packed D3D12_*_VIEW_DESC

A UAV names a counter resource as well, so its header is 24 bytes rather than
16. :func:`descriptor_table` accepts a walk only when it consumes exactly
``NumDescriptors`` elements *and* ends exactly on the aux blob's last byte — one
wrong union size desynchronises the walk immediately and fails that closure.

A **CBV names no resource**: ``CreateConstantBufferView`` takes a
``BufferLocation`` and a ``SizeInBytes`` and no resource pointer, so there is
nothing for the capture to record, and the UID field is zero on all 9966 CBVs in
the Black Flag heap. No GPU-virtual-address map was found in the container
either, so a CBV's bytes cannot be reached offline — consistent with the
replayer's ``--enable-dx12-recreate-at-gpuva`` flag, which recreates resources
*at* their captured address rather than translating.

Ground truth
------------

The decode is checked against two things the capture proves on its own. An
indirect-argument buffer decodes to ``D3D12_DRAW_INDEXED_ARGUMENTS`` records
that agree field-for-field with the draws Nsight reports the matching
``ExecuteIndirect`` expanding into; and a UI vertex buffer decodes to positions
whose bounding box is the bounding box of the pixels that draw measurably
covered. See ``tests/test_resource_decoder.py``.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

from . import capture_decoder as cd
from . import pipeline_decoder as pd

# ---------------------------------------------------------------------------
# Packed D3D12_RESOURCE_DESC
# ---------------------------------------------------------------------------

# d3d12.h field order, little-endian, no alignment padding -- the same packing
# the pipeline descriptors use.
RESOURCE_DESC = struct.Struct("<IQQIHHIIIII")
assert RESOURCE_DESC.size == 48

DIMENSION = {0: "UNKNOWN", 1: "BUFFER", 2: "TEXTURE1D", 3: "TEXTURE2D", 4: "TEXTURE3D"}
TEXTURE_LAYOUT = {0: "UNKNOWN", 1: "ROW_MAJOR", 2: "64KB_UNDEFINED_SWIZZLE", 3: "64KB_STANDARD_SWIZZLE"}

# D3D12 only ever creates a resource on one of these alignments, so an offset
# whose "Alignment" is anything else is not a descriptor.
ALIGNMENTS = {0, 4096, 65536, 4 * 1024 * 1024}
# Measured landmark: every class-3 resource descriptor in the Black Flag
# captures puts the packed struct here. Preferred when several offsets pass the
# legality test, never trusted on its own.
DESC_LANDMARK = 169

MAX_BUFFER_WIDTH = 1 << 34
MAX_TEXTURE_EXTENT = 65536
MAX_MIP_LEVELS = 16

# ---------------------------------------------------------------------------
# Contents table
# ---------------------------------------------------------------------------

REGION_REF_OFFSET = 0x2a
REGION_ENTRY_SIZE = 80
REGION_TRAILER_SIZE = 12
ARRAY_REF_KIND = pd.ARRAY_REF_KIND
REF_EMPTY = 0x02
REF_SINGLE = 0x04
REF_COUNTED = 0x08

_records_cache: dict[tuple[str, float], dict[int, pd.LocatorRecord]] = {}


def resource_records(path: Path) -> dict[int, pd.LocatorRecord]:
    """``object UID -> locator record`` for every created object in ``path``.

    The UID is the same one ``ngfx_capture_objects`` / ``ngfx_object_query``
    report, so a resource named by those tools can be looked up by identity.
    """
    key = pd._cache_key(path)
    records = _records_cache.get(key)
    if records is None:
        records = {r.object_id: r
                   for r in pd.read_locator_records(path)
                   if r.cls == pd.CLASS_CREATED_OBJECT}
        _records_cache[key] = records
    return records


def decode_resource_desc(blob: bytes) -> dict[str, Any] | None:
    """The packed ``D3D12_RESOURCE_DESC`` inside a resource descriptor blob.

    Located by legality rather than by position: a candidate must carry a real
    dimension, one of D3D12's four placement alignments, a known texture layout,
    and a sample count D3D accepts — and a buffer must additionally be the
    degenerate ``1x1x1``, ``UNKNOWN``-format, ``ROW_MAJOR`` shape D3D12 requires
    of one, which is what stops a run of small integers elsewhere in the blob
    from passing as a buffer descriptor.
    """
    best: dict[str, Any] | None = None
    for p in range(max(0, len(blob) - RESOURCE_DESC.size + 1)):
        fields = _resource_desc_at(blob, p)
        if fields is None:
            continue
        if p == DESC_LANDMARK:
            return fields
        if best is None:
            best = fields
    return best


def _resource_desc_at(blob: bytes, off: int) -> dict[str, Any] | None:
    (dim, align, width, height, depth, mips, fmt,
     samples, quality, layout, flags) = RESOURCE_DESC.unpack_from(blob, off)
    if dim not in DIMENSION or align not in ALIGNMENTS or layout not in TEXTURE_LAYOUT:
        return None
    if samples not in (1, 2, 4, 8) or flags > 0xFFFF:
        return None
    if dim == 1:
        if height != 1 or depth != 1 or mips != 1 or fmt != 0 or layout != 1:
            return None
        if not 0 < width <= MAX_BUFFER_WIDTH:
            return None
    elif dim in (2, 3, 4):
        if not 0 < width <= MAX_TEXTURE_EXTENT or not 0 < height <= MAX_TEXTURE_EXTENT:
            return None
        if depth == 0 or not 0 < mips <= MAX_MIP_LEVELS:
            return None
        if fmt not in pd.DXGI_FORMAT or fmt == 0:
            return None
    else:
        return None
    return {
        "_offset": off,
        "Dimension": DIMENSION[dim],
        "DimensionId": dim,
        "Alignment": align,
        "Width": width,
        "Height": height,
        "DepthOrArraySize": depth,
        "MipLevels": mips,
        "Format": pd.DXGI_FORMAT.get(fmt, fmt),
        "FormatId": fmt,
        "SampleCount": samples,
        "SampleQuality": quality,
        "Layout": TEXTURE_LAYOUT[layout],
        "Flags": flags,
    }


def content_regions(aux: bytes) -> list[dict[str, int]] | None:
    """The contents table in ``aux``, or ``None`` if it does not frame cleanly.

    The element count is not taken on trust: the walk is kept only when the
    preamble, the elements and the 12-byte trailer account for the aux blob
    exactly. A record whose aux is some other shape (an acceleration structure,
    a descriptor heap) fails that closure instead of yielding plausible-looking
    offsets.
    """
    if len(aux) < REGION_REF_OFFSET + 4:
        return None
    word = struct.unpack_from("<I", aux, REGION_REF_OFFSET)[0]
    if (word >> 24) & 0xFF != ARRAY_REF_KIND:
        return None
    low = word & 0xFF
    if low == REF_EMPTY:
        return []
    if low == REF_SINGLE:
        start, count = REGION_REF_OFFSET + 4, 1
    elif low == REF_COUNTED:
        start, count = REGION_REF_OFFSET + 5, aux[REGION_REF_OFFSET + 4]
    else:
        return None
    if start + count * REGION_ENTRY_SIZE + REGION_TRAILER_SIZE != len(aux):
        return None
    out = []
    for i in range(count):
        base = start + i * REGION_ENTRY_SIZE
        out.append({
            "offset": struct.unpack_from("<I", aux, base + 4)[0],
            "end": struct.unpack_from("<I", aux, base + 16)[0],
            "size": struct.unpack_from("<I", aux, base + 28)[0],
            "chunk": struct.unpack_from("<I", aux, base + 44)[0],
        })
    return out


# ---------------------------------------------------------------------------
# Descriptor heaps
# ---------------------------------------------------------------------------

DESCRIPTOR_REF_LOW = 0x10          # the array-reference form with a u32 count
NULL_DESCRIPTOR_SIZE = 4
VIEW_HEADER = 16
UAV_VIEW_HEADER = 24               # ...plus the counter resource's object slot

KIND_NULL, KIND_CBV, KIND_SRV, KIND_UAV = 0, 1, 2, 3
KIND_SAMPLER, KIND_RTV, KIND_DSV = 4, 5, 6
DESCRIPTOR_KIND = {KIND_NULL: "NULL", KIND_CBV: "CBV", KIND_SRV: "SRV", KIND_UAV: "UAV",
                   KIND_SAMPLER: "SAMPLER", KIND_RTV: "RTV", KIND_DSV: "DSV"}

CBV_DESC_SIZE = 12                 # u64 BufferLocation + u32 SizeInBytes
SAMPLER_DESC_SIZE = 52             # the whole D3D12_SAMPLER_DESC

# Bytes each D3D12_*_VIEW_DESC spends before its union, and the union's size per
# ViewDimension -- straight out of d3d12.h. An SRV's extra 4 is
# Shader4ComponentMapping; a DSV's is Flags.
SRV_UNION = {1: 20, 2: 12, 3: 20, 4: 16, 5: 24, 6: 4, 7: 8, 8: 12, 9: 12, 10: 20, 11: 8}
UAV_UNION = {1: 28, 2: 4, 3: 12, 4: 8, 5: 16, 8: 12}
RTV_UNION = {1: 12, 2: 4, 3: 12, 4: 8, 5: 16, 6: 4, 7: 8, 8: 12}
DSV_UNION = {1: 4, 2: 12, 3: 4, 4: 12, 5: 4, 6: 8}
VIEW_SHAPE = {
    KIND_SRV: (SRV_UNION, 12, VIEW_HEADER),
    KIND_UAV: (UAV_UNION, 8, UAV_VIEW_HEADER),
    KIND_RTV: (RTV_UNION, 8, VIEW_HEADER),
    KIND_DSV: (DSV_UNION, 12, VIEW_HEADER),
}
BUFFER_VIEW_DIMENSION = 1
TEXTURE2D_VIEW_DIMENSIONS = (4, 5)


def _descriptor_at(aux: bytes, off: int) -> tuple[int, dict[str, Any]] | None:
    """``(bytes consumed, record)`` for the descriptor at ``off``."""
    if off + 4 > len(aux):
        return None
    kind = struct.unpack_from("<I", aux, off)[0]
    if kind == KIND_NULL:
        return NULL_DESCRIPTOR_SIZE, {"kind": "NULL"}
    if kind not in DESCRIPTOR_KIND or off + VIEW_HEADER + 8 > len(aux):
        return None
    uid = struct.unpack_from("<I", aux, off + 4)[0]
    if kind == KIND_CBV:
        location, size = struct.unpack_from("<QI", aux, off + VIEW_HEADER)
        return VIEW_HEADER + CBV_DESC_SIZE, {
            "kind": "CBV", "resource_uid": uid,
            "BufferLocation": location, "SizeInBytes": size}
    if kind == KIND_SAMPLER:
        return VIEW_HEADER + SAMPLER_DESC_SIZE, {"kind": "SAMPLER", "resource_uid": uid}

    union, lead, head = VIEW_SHAPE[kind]
    if off + head + lead > len(aux):
        return None
    fmt, dimension = struct.unpack_from("<2I", aux, off + head)
    if dimension not in union:
        return None
    body = off + head + lead
    if body + union[dimension] > len(aux):
        return None
    out: dict[str, Any] = {
        "kind": DESCRIPTOR_KIND[kind], "resource_uid": uid,
        "Format": pd.DXGI_FORMAT.get(fmt, fmt), "FormatId": fmt,
        "ViewDimension": dimension,
        "view_hex": aux[body:body + union[dimension]].hex(" "),
    }
    if kind == KIND_UAV:
        out["counter_resource_uid"] = struct.unpack_from("<I", aux, off + VIEW_HEADER)[0]
    if kind == KIND_SRV:
        out["Shader4ComponentMapping"] = struct.unpack_from("<I", aux, off + head + 8)[0]
    if kind in (KIND_SRV, KIND_UAV) and dimension == BUFFER_VIEW_DIMENSION:
        first, elements, stride = struct.unpack_from("<QII", aux, body)
        out.update(FirstElement=first, NumElements=elements, StructureByteStride=stride)
    elif kind == KIND_SRV and dimension in TEXTURE2D_VIEW_DIMENSIONS:
        out.update(MostDetailedMip=struct.unpack_from("<I", aux, body)[0],
                   MipLevels=struct.unpack_from("<I", aux, body + 4)[0])
    return head + lead + union[dimension], out


def descriptor_table(aux: bytes) -> list[dict[str, Any]] | None:
    """Every descriptor in a heap's aux blob, or ``None`` if the walk misframes.

    Records are variable-length, so the index of a descriptor is only as
    trustworthy as the whole walk that reached it: the result is returned only
    when the walk consumes exactly the declared descriptor count *and* lands on
    the aux blob's final byte.
    """
    if len(aux) < 0x20:
        return None
    blob_length = struct.unpack_from("<Q", aux, 0x18)[0]
    ref_at = 0x20 + blob_length
    if ref_at + 8 > len(aux):
        return None
    word = struct.unpack_from("<I", aux, ref_at)[0]
    if (word >> 24) & 0xFF != ARRAY_REF_KIND or word & 0xFF != DESCRIPTOR_REF_LOW:
        return None
    count = struct.unpack_from("<I", aux, ref_at + 4)[0]
    out: list[dict[str, Any]] = []
    p = ref_at + 8
    for index in range(count):
        step = _descriptor_at(aux, p)
        if step is None:
            return None
        size, record = step
        record["index"] = index
        out.append(record)
        p += size
    return out if p == len(aux) else None


def descriptor_heap(path: Path, heap_uid: int, *, index: int | None = None,
                    include_null: bool = False, limit: int = 256) -> dict[str, Any]:
    """Decode a descriptor heap's contents, or one descriptor by ``index``."""
    chunks = pd.chunk_index(path)
    record = resource_records(path).get(heap_uid)
    if record is None:
        return {"ok": False, "heap_uid": heap_uid,
                "reason": "no created-object locator record with that UID"}
    aux = _blob(path, chunks, record.aux_chunk, record.aux_offset, record.aux_size)
    table = descriptor_table(aux) if aux is not None else None
    if table is None:
        return {"ok": False, "heap_uid": heap_uid,
                "reason": f"descriptor table did not frame cleanly "
                          f"({record.aux_size}-byte aux blob)"}
    out: dict[str, Any] = {"ok": True, "heap_uid": heap_uid, "num_descriptors": len(table)}
    if index is not None:
        if not 0 <= index < len(table):
            return {**out, "ok": False,
                    "reason": f"descriptor {index} outside the {len(table)}-descriptor heap"}
        out["descriptor"] = table[index]
        return out
    shown = table if include_null else [d for d in table if d["kind"] != "NULL"]
    out["live_descriptors"] = sum(d["kind"] != "NULL" for d in table)
    out["returned"] = min(len(shown), limit)
    out["descriptors"] = shown[:limit]
    return out


# ---------------------------------------------------------------------------
# Top-level API
# ---------------------------------------------------------------------------

DEFAULT_MAX_INLINE_BYTES = 4096


def buffer_data(
    path: Path,
    resource_uid: int,
    *,
    offset: int = 0,
    size: int = 0,
    as_of_event: int | None = None,
    max_inline_bytes: int = DEFAULT_MAX_INLINE_BYTES,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Bytes of buffer ``resource_uid`` over ``[offset, offset + size)``.

    ``size`` 0 means to the end of the buffer. The answer carries bytes only
    when the contents table covers the whole requested range; a range the
    capture does not hold comes back ``ok: False`` with its ``gaps``.
    """
    index = pd.chunk_index(path)
    record = resource_records(path).get(resource_uid)
    if record is None:
        return {"ok": False, "resource_uid": resource_uid,
                "reason": "no created-object locator record with that UID"}

    desc_blob = _blob(path, index, record.desc_chunk, record.desc_offset, record.desc_size)
    desc = decode_resource_desc(desc_blob) if desc_blob is not None else None
    out: dict[str, Any] = {"resource_uid": resource_uid, "desc": desc}
    if desc is None:
        return {**out, "ok": False,
                "reason": "no legal D3D12_RESOURCE_DESC in the descriptor blob"}
    if desc["DimensionId"] != 1:
        return {**out, "ok": False,
                "reason": f"resource is a {desc['Dimension']}, not a buffer"}

    width = desc["Width"]
    if size <= 0:
        size = max(0, width - offset)
    if offset < 0 or size <= 0 or offset + size > width:
        return {**out, "ok": False,
                "reason": f"range [{offset}, {offset + size}) outside the {width}-byte buffer"}
    out["requested"] = {"offset": offset, "size": size}

    aux = _blob(path, index, record.aux_chunk, record.aux_offset, record.aux_size)
    regions = content_regions(aux) if aux is not None else None
    if regions is None:
        return {**out, "ok": False,
                "reason": f"contents table did not frame cleanly ({record.aux_size}-byte aux blob)"}
    bad = _invalid_regions(regions, index)
    if bad:
        return {**out, "ok": False, "regions": regions,
                "reason": f"contents table failed its invariants at region(s) {bad}"}
    out["regions"] = regions
    out["stored_bytes"] = sum(r["size"] for r in regions)

    if as_of_event is not None:
        return {**out, "ok": False, "as_of_event": as_of_event,
                "reason": ("the container stores one revision per byte -- the state the "
                           "replayer starts the captured frame from -- so contents as of an "
                           "event cannot be served from it; re-ask without as_of_event for "
                           "that snapshot, or use ngfx_resource_revision_at_event against a "
                           "live replayer session")}

    data, gaps = _gather(path, index, regions, offset, size)
    out["covered_bytes"] = size - sum(b - a for a, b in gaps)
    if gaps:
        return {**out, "ok": False, "gaps": gaps,
                "reason": "the capture holds no contents for part of the requested range"}

    out["ok"] = True
    out["snapshot"] = "capture-resident: contents at the start of the captured frame"
    if out_path is not None:
        Path(out_path).write_bytes(data)
        out["out_path"] = str(out_path)
    out["data_hex"] = data[:max_inline_bytes].hex()
    out["data_hex_truncated"] = len(data) > max_inline_bytes
    return out


def _blob(path: Path, index: dict[int, cd.ChunkHeader], chunk_id: int,
          offset: int, length: int) -> bytes | None:
    if length == 0:
        return b""
    header = index.get(chunk_id)
    if header is None:
        return None
    return cd.decompress_chunk(path, header)[offset:offset + length]


def _invalid_regions(regions: list[dict[str, int]],
                     index: dict[int, cd.ChunkHeader]) -> list[int]:
    bad = []
    for i, r in enumerate(regions):
        if r["size"] == 0:
            continue
        header = index.get(r["chunk"])
        if (r["end"] != r["offset"] + r["size"]
                or header is None
                or header.uncompressed_size != r["size"]):
            bad.append(i)
    return bad


def _gather(path: Path, index: dict[int, cd.ChunkHeader], regions: list[dict[str, int]],
            offset: int, size: int) -> tuple[bytes, list[list[int]]]:
    out = bytearray(size)
    filled: list[tuple[int, int]] = []
    for r in regions:
        if r["size"] == 0:
            continue
        lo = max(offset, r["offset"])
        hi = min(offset + size, r["offset"] + r["size"])
        if lo >= hi:
            continue
        payload = cd.decompress_chunk(path, index[r["chunk"]])
        out[lo - offset:hi - offset] = payload[lo - r["offset"]:hi - r["offset"]]
        filled.append((lo, hi))
    gaps: list[list[int]] = []
    cursor = offset
    for lo, hi in sorted(filled):
        if lo > cursor:
            gaps.append([cursor, lo])
        cursor = max(cursor, hi)
    if cursor < offset + size:
        gaps.append([cursor, offset + size])
    return bytes(out), gaps
