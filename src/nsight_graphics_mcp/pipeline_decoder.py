"""Offline D3D12 pipeline-state decoding from a raw ``.ngfx-capture``.

Nsight stores the *creation descriptor* of every live D3D12 object in the
capture container. ``capture_decoder`` already recovers the container, the TOC
and the chunk payloads; this module adds the two steps that turn that into
typed ``D3D12_GRAPHICS_PIPELINE_STATE_DESC`` fields — no replayer session and
no Generate-C++-Capture project.

Object locator table
--------------------

``TOC.ResourceInfoChunkIds`` names a chunk holding a 16-byte header followed by
fixed **72-byte** records::

    u32 class      3 = a created D3D12 object
    u32 kind       6 = resource, 9 = pipeline state
    u64 desc_chunk chunk id holding the packed descriptor
    u64 desc_off   byte offset of the descriptor inside that chunk
    u64 desc_size  descriptor length in bytes
    u64 aux[3]     (chunk, offset, size) of an auxiliary blob
    u64 object_id  the object UID — joins to the replayer's ``pipeline.misc``
    u64 reserved

Packed descriptor
-----------------

Each descriptor opens with a wrapper: a length-prefixed UTF-16 PSO cache name,
a **constant schema GUID**, and — 8 bytes before that GUID — a type code that
separates the two pipeline flavours::

    0xC4  graphics   (three shader refs follow the GUID)
    0xC1  compute    (two shader refs follow the GUID)

For graphics the descriptor then carries a stream of ``u32 tag`` records, each
followed by a **fixed-size, packed** payload: ``d3d12.h`` field order,
little-endian, no alignment padding, ``BOOL``/``UINT8`` written as one byte.
That packing (``D3D12_BLEND_DESC`` = 250 B, ``D3D12_RASTERIZER_DESC`` = 32 B,
``D3D12_DEPTH_STENCIL_DESC`` = 44 B, one render-target blend entry = 31 B) is
why naive byte-pattern searches for these structures miss them.

Extraction is **anchored and self-validating** rather than a blind walk. We
locate ``SampleMask`` (tag 9) only where the two records that follow have the
right shape — a Rasterizer tag exactly 8 bytes later and a DepthStencil tag 32
bytes after that — then step the fixed-size payloads from it, and accept the
render-target block only when tag 15 is followed by eight plausible
``DXGI_FORMAT`` values and a target count of 0..8 whose unused slots are zero.
A descriptor failing those checks is reported with ``ok: False`` and its size,
never guessed at.

Pointer-valued fields
---------------------

Fields that are pointers in ``d3d12.h`` cannot be written verbatim, so the
packing replaces each with a 4-byte **reference word** whose top byte names the
reference kind — ``0xFB`` for a byte blob, ``0xFA`` for an array of structures.
A blob reference is followed by a ``u64`` byte length and then the bytes inline
(a null blob is the reference word and a zero length). An array reference is
followed by the elements inline, preceded by a count only when there is more
than one — the low byte of the reference word discriminates (measured on
Assassin's Creed Black Flag: ``0x02`` empty, ``0x04`` exactly one element,
``0x08`` a one-byte count then the elements).

``InputLayout`` (tag 12) is decoded through that shape: each
``D3D12_INPUT_ELEMENT_DESC`` is a blob reference holding the NUL-terminated
``SemanticName`` followed by six packed ``u32`` fields. Rather than trust the
discriminator, :func:`_input_layout_at` walks candidate count widths and keeps
the walk whose element count equals the ``NumElements`` that closes the record —
a mis-framed walk lands on a different integer and is rejected.

Ground truth
------------

Decoded fields are verified against the replayer
(``ngfx_rpc_event_pipeline_state``): for a draw that binds a PSO, the decoded
``NumRenderTargets`` / ``RTVFormats`` / ``DSVFormat`` and depth
enable/write/compare must equal the state observed at that draw. Note the
replayer occasionally reports a *stale* pipeline for an event; a disagreement
is therefore checked against the bound render targets, which are reliable.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import capture_decoder as cd

# ---------------------------------------------------------------------------
# Locator table
# ---------------------------------------------------------------------------

LOCATOR_HEADER_SIZE = 16
LOCATOR_RECORD = struct.Struct("<IIQQQQQQQQ")
assert LOCATOR_RECORD.size == 72

CLASS_CREATED_OBJECT = 3
KIND_RESOURCE = 6
KIND_PIPELINE = 9

# A multi-GB capture holds 100k+ chunks and both the TOC probe and every
# chunk-by-id lookup are full scans, so an uncached decode re-walks the file
# once per lookup (measured: 15 minutes and still going on a 5.7 GB capture).
# Both are pure functions of the file, so memoise them on (path, mtime).
_chunk_index_cache: dict[tuple[str, float], dict[int, cd.ChunkHeader]] = {}
_toc_cache: dict[tuple[str, float], dict[str, Any]] = {}


def _cache_key(path: Path) -> tuple[str, float]:
    return (str(path), path.stat().st_mtime)


def chunk_index(path: Path) -> dict[int, cd.ChunkHeader]:
    """``chunk kind -> header`` for the whole file, built with one scan."""
    key = _cache_key(path)
    index = _chunk_index_cache.get(key)
    if index is None:
        index = {h.kind: h for h in cd.iter_chunk_headers(path)}
        _chunk_index_cache[key] = index
    return index


def table_of_contents(path: Path) -> dict[str, Any]:
    key = _cache_key(path)
    toc = _toc_cache.get(key)
    if toc is None:
        toc = cd.parse_table_of_contents(path, prefer_tail=True)
        _toc_cache[key] = toc
    return toc


@dataclass
class LocatorRecord:
    index: int
    cls: int
    kind: int
    desc_chunk: int
    desc_offset: int
    desc_size: int
    aux_chunk: int
    aux_offset: int
    aux_size: int
    object_id: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "class": self.cls,
            "kind": self.kind,
            "object_id": self.object_id,
            "desc_chunk": self.desc_chunk,
            "desc_offset": self.desc_offset,
            "desc_size": self.desc_size,
        }


def read_locator_records(path: Path) -> list[LocatorRecord]:
    """Walk the object-locator table named by ``TOC.ResourceInfoChunkIds``."""
    toc = table_of_contents(path)
    if not toc.get("ok"):
        raise RuntimeError(f"table of contents not decodable: {toc.get('error')}")
    index = chunk_index(path)
    out: list[LocatorRecord] = []
    for chunk_id in toc["resource_info_chunk_ids"]:
        header = index.get(chunk_id)
        if header is None:
            continue
        body = cd.decompress_chunk(path, header)[LOCATOR_HEADER_SIZE:]
        for i in range(len(body) // LOCATOR_RECORD.size):
            (cls, kind, dchunk, doff, dsize,
             achunk, aoff, asize, oid, _rsv) = LOCATOR_RECORD.unpack_from(body, i * LOCATOR_RECORD.size)
            out.append(LocatorRecord(i, cls, kind, dchunk, doff, dsize, achunk, aoff, asize, oid))
    return out


def pipeline_records(path: Path) -> list[LocatorRecord]:
    return [r for r in read_locator_records(path)
            if r.cls == CLASS_CREATED_OBJECT and r.kind == KIND_PIPELINE]


# ---------------------------------------------------------------------------
# Enum names
# ---------------------------------------------------------------------------

DXGI_FORMAT = {
    0: "UNKNOWN", 1: "R32G32B32A32_TYPELESS", 2: "R32G32B32A32_FLOAT", 3: "R32G32B32A32_UINT",
    4: "R32G32B32A32_SINT", 5: "R32G32B32_TYPELESS", 6: "R32G32B32_FLOAT", 7: "R32G32B32_UINT",
    8: "R32G32B32_SINT", 9: "R16G16B16A16_TYPELESS", 10: "R16G16B16A16_FLOAT",
    11: "R16G16B16A16_UNORM", 12: "R16G16B16A16_UINT", 13: "R16G16B16A16_SNORM",
    14: "R16G16B16A16_SINT", 15: "R32G32_TYPELESS", 16: "R32G32_FLOAT", 17: "R32G32_UINT",
    18: "R32G32_SINT", 19: "R32G8X24_TYPELESS", 20: "D32_FLOAT_S8X24_UINT",
    21: "R32_FLOAT_X8X24_TYPELESS", 22: "X32_TYPELESS_G8X24_UINT", 23: "R10G10B10A2_TYPELESS",
    24: "R10G10B10A2_UNORM", 25: "R10G10B10A2_UINT", 26: "R11G11B10_FLOAT",
    27: "R8G8B8A8_TYPELESS", 28: "R8G8B8A8_UNORM", 29: "R8G8B8A8_UNORM_SRGB", 30: "R8G8B8A8_UINT",
    31: "R8G8B8A8_SNORM", 32: "R8G8B8A8_SINT", 33: "R16G16_TYPELESS", 34: "R16G16_FLOAT",
    35: "R16G16_UNORM", 36: "R16G16_UINT", 37: "R16G16_SNORM", 38: "R16G16_SINT",
    39: "R32_TYPELESS", 40: "D32_FLOAT", 41: "R32_FLOAT", 42: "R32_UINT", 43: "R32_SINT",
    44: "R24G8_TYPELESS", 45: "D24_UNORM_S8_UINT", 46: "R24_UNORM_X8_TYPELESS",
    47: "X24_TYPELESS_G8_UINT", 48: "R8G8_TYPELESS", 49: "R8G8_UNORM", 50: "R8G8_UINT",
    51: "R8G8_SNORM", 52: "R8G8_SINT", 53: "R16_TYPELESS", 54: "R16_FLOAT", 55: "D16_UNORM",
    56: "R16_UNORM", 57: "R16_UINT", 58: "R16_SNORM", 59: "R16_SINT", 60: "R8_TYPELESS",
    61: "R8_UNORM", 62: "R8_UINT", 63: "R8_SNORM", 64: "R8_SINT", 65: "A8_UNORM",
    66: "R1_UNORM", 67: "R9G9B9E5_SHAREDEXP", 68: "R8G8_B8G8_UNORM", 69: "G8R8_G8B8_UNORM",
    70: "BC1_TYPELESS", 71: "BC1_UNORM", 72: "BC1_UNORM_SRGB", 73: "BC2_TYPELESS",
    74: "BC2_UNORM", 75: "BC2_UNORM_SRGB", 76: "BC3_TYPELESS", 77: "BC3_UNORM",
    78: "BC3_UNORM_SRGB", 79: "BC4_TYPELESS", 80: "BC4_UNORM", 81: "BC4_SNORM",
    82: "BC5_TYPELESS", 83: "BC5_UNORM", 84: "BC5_SNORM", 85: "B5G6R5_UNORM",
    86: "B5G5R5A1_UNORM", 87: "B8G8R8A8_UNORM", 88: "B8G8R8X8_UNORM",
    89: "R10G10B10_XR_BIAS_A2_UNORM", 90: "B8G8R8A8_TYPELESS", 91: "B8G8R8A8_UNORM_SRGB",
    92: "B8G8R8X8_TYPELESS", 93: "B8G8R8X8_UNORM_SRGB", 94: "BC6H_TYPELESS", 95: "BC6H_UF16",
    96: "BC6H_SF16", 97: "BC7_TYPELESS", 98: "BC7_UNORM", 99: "BC7_UNORM_SRGB", 100: "AYUV",
    101: "Y410", 102: "Y416", 103: "NV12", 104: "P010", 105: "P016", 106: "420_OPAQUE",
    107: "YUY2", 108: "Y210", 109: "Y216", 110: "NV11", 111: "AI44", 112: "IA44", 113: "P8",
    114: "A8P8", 115: "B4G4R4A4_UNORM", 130: "P208", 131: "V208", 132: "V408",
    189: "SAMPLER_FEEDBACK_MIN_MIP_OPAQUE", 190: "SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE",
}

INPUT_CLASSIFICATION = {0: "PER_VERTEX_DATA", 1: "PER_INSTANCE_DATA"}

BLEND = {
    1: "ZERO", 2: "ONE", 3: "SRC_COLOR", 4: "INV_SRC_COLOR", 5: "SRC_ALPHA",
    6: "INV_SRC_ALPHA", 7: "DEST_ALPHA", 8: "INV_DEST_ALPHA", 9: "DEST_COLOR",
    10: "INV_DEST_COLOR", 11: "SRC_ALPHA_SAT", 14: "BLEND_FACTOR", 15: "INV_BLEND_FACTOR",
    16: "SRC1_COLOR", 17: "INV_SRC1_COLOR", 18: "SRC1_ALPHA", 19: "INV_SRC1_ALPHA",
}
BLEND_OP = {1: "ADD", 2: "SUBTRACT", 3: "REV_SUBTRACT", 4: "MIN", 5: "MAX"}
LOGIC_OP = {0: "CLEAR", 1: "SET", 2: "COPY", 3: "COPY_INVERTED", 4: "NOOP", 5: "INVERT",
            6: "AND", 7: "NAND", 8: "OR", 9: "NOR", 10: "XOR", 11: "EQUIV",
            12: "AND_REVERSE", 13: "AND_INVERTED", 14: "OR_REVERSE", 15: "OR_INVERTED"}
COMPARISON = {0: "NONE", 1: "NEVER", 2: "LESS", 3: "EQUAL", 4: "LESS_EQUAL", 5: "GREATER",
              6: "NOT_EQUAL", 7: "GREATER_EQUAL", 8: "ALWAYS"}
STENCIL_OP = {1: "KEEP", 2: "ZERO", 3: "REPLACE", 4: "INCR_SAT", 5: "DECR_SAT", 6: "INVERT",
              7: "INCR", 8: "DECR"}
FILL_MODE = {2: "WIREFRAME", 3: "SOLID"}
CULL_MODE = {1: "NONE", 2: "FRONT", 3: "BACK"}
TOPOLOGY_TYPE = {0: "UNDEFINED", 1: "POINT", 2: "LINE", 3: "TRIANGLE", 4: "PATCH"}
DEPTH_WRITE_MASK = {0: "ZERO", 1: "ALL"}

# ---------------------------------------------------------------------------
# Descriptor layout constants
# ---------------------------------------------------------------------------

SCHEMA_GUID = bytes.fromhex("f3305a7624f66f4ca828ace948622445")
TYPE_CODE_OFFSET_FROM_GUID = -8
TYPE_GRAPHICS = 0xC4
TYPE_COMPUTE = 0xC1

TAG_BLEND_STATE = 8
TAG_SAMPLE_MASK = 9
TAG_RASTERIZER = 10
TAG_DEPTH_STENCIL = 21     # Nsight schema id, not the D3D field index
TAG_INPUT_LAYOUT = 12
TAG_IB_STRIP_CUT = 13
TAG_TOPOLOGY_TYPE = 14
TAG_RTV_FORMATS = 15
TAG_DSV_FORMAT = 16
TAG_SAMPLE_DESC = 17

RTV_BLOCK_SIZE = 36
# DXGI_SAMPLE_DESC as its own tagged record: u32 Count + u32 Quality.
SAMPLE_DESC_RECORD = 4 + 8

RASTERIZER_SIZE = 32
DEPTH_STENCIL_SIZE = 44
RT_BLEND_SIZE = 31
BLEND_DESC_SIZE = 2 + 8 * RT_BLEND_SIZE   # 250

# Reference words standing in for the two pointer kinds (see module docstring).
BLOB_REF = 0xFB000000          # u32 word, then u64 byte length, then the bytes
ARRAY_REF_KIND = 0xFA          # top byte of the word introducing an inline array
BLOB_REF_HEADER = 4 + 8
# SemanticIndex, Format, InputSlot, AlignedByteOffset, InputSlotClass,
# InstanceDataStepRate -- the D3D12_INPUT_ELEMENT_DESC tail after SemanticName.
INPUT_ELEMENT_FIELDS = struct.Struct("<6I")
# D3D12 allows 32 input elements and 32 input slots; a longer or wider walk is a
# mis-frame, not a layout.
MAX_INPUT_ELEMENTS = 32
MAX_INPUT_SLOTS = 32
MAX_SEMANTIC_INDEX = 32
MAX_SEMANTIC_NAME = 64
APPEND_ALIGNED_ELEMENT = 0xFFFFFFFF

# The only formats D3D12 accepts as a DSVFormat, plus UNKNOWN. Used to validate
# the render-target trailer, so it must stay exactly this set.
DSV_FORMATS = {0, 20, 40, 45, 55}

# D3D12 rejects TYPELESS and depth formats as render-target formats, so a
# candidate render-target array containing one is not a render-target array --
# this is what keeps the untagged form's search from locking onto neighbouring
# fields that merely look like a small integer followed by plausible values.
RTV_FORMATS = {
    fid for fid, name in DXGI_FORMAT.items()
    if fid != 0 and "TYPELESS" not in name and not name.startswith("D16_")
    and not name.startswith("D24_") and not name.startswith("D32_")
}


def _u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def _f32(b: bytes, off: int) -> float:
    return struct.unpack_from("<f", b, off)[0]


# ---------------------------------------------------------------------------
# Wrapper: pipeline type + cache name
# ---------------------------------------------------------------------------


def pipeline_type(blob: bytes) -> tuple[str, int | None]:
    """``("Graphics"|"Compute"|"Unknown", raw_type_code)`` from the wrapper."""
    guid = blob.find(SCHEMA_GUID)
    if guid < 8:
        return "Unknown", None
    code = blob[guid + TYPE_CODE_OFFSET_FROM_GUID]
    if code == TYPE_GRAPHICS:
        return "Graphics", code
    if code == TYPE_COMPUTE:
        return "Compute", code
    return "Unknown", code


def cache_name(blob: bytes, search_limit: int = 256) -> str | None:
    """The UTF-16LE PSO cache name from the wrapper (a hex digest string)."""
    best = ""
    limit = min(len(blob) - 1, search_limit)
    i = 0
    while i < limit:
        j = i
        chars: list[str] = []
        while j + 1 < limit and blob[j + 1] == 0 and 0x20 <= blob[j] < 0x7F:
            chars.append(chr(blob[j]))
            j += 2
        if len(chars) > len(best):
            best = "".join(chars)
        # A run that consumed nothing must still advance the cursor, or a
        # candidate sitting at the very end of the window spins forever.
        i = j if j > i else i + 1
    return best or None


# ---------------------------------------------------------------------------
# Graphics field stream
# ---------------------------------------------------------------------------


def _rt_blend_kind(blob: bytes, o: int) -> str:
    """``"legal"``, ``"unused"`` or ``"invalid"`` for one render-target entry.

    With ``IndependentBlendEnable`` false D3D only consults entry 0, and engines
    leave the remaining seven zero-filled. Zero is not a legal ``D3D12_BLEND``,
    so demanding legality from all eight rejects the whole descriptor — which is
    why Northlight titles (Control, Alan Wake 2) decoded with no blend state at
    all. An all-zero entry is therefore accepted as unused.
    """
    if o + RT_BLEND_SIZE > len(blob):
        return "invalid"
    if blob[o] > 1 or blob[o + 1] > 1:
        return "invalid"
    enums = (_u32(blob, o + 2), _u32(blob, o + 6), _u32(blob, o + 10),
             _u32(blob, o + 14), _u32(blob, o + 18), _u32(blob, o + 22))
    if not any(enums):
        return "unused"
    if (enums[0] in BLEND and enums[1] in BLEND and enums[2] in BLEND_OP
            and enums[3] in BLEND and enums[4] in BLEND and enums[5] in BLEND_OP):
        return "legal"
    return "invalid"


def _blend_is_valid(blob: bytes, start: int) -> bool:
    """Cheap legality test for a 250-byte packed ``D3D12_BLEND_DESC``."""
    if start < 0 or start + BLEND_DESC_SIZE > len(blob):
        return False
    if blob[start] > 1 or blob[start + 1] > 1:
        return False
    legal = 0
    for i in range(8):
        kind = _rt_blend_kind(blob, start + 2 + i * RT_BLEND_SIZE)
        if kind == "invalid":
            return False
        legal += kind == "legal"
    return legal > 0


def _scan_tag(blob: bytes, tag: int, decode_payload) -> Any:
    """First ``u32 tag`` whose payload ``decode_payload`` accepts.

    Field **order is not stable across Nsight builds** — a 2026-09 descriptor
    runs BlendState, SampleMask, Rasterizer, DepthStencil, while a 2026-07 one
    runs BlendState, DepthStencil, ..., Rasterizer — so a fixed chain decodes
    one build and silently rejects the other. The tag *numbers* are stable, so
    each field is located independently by its tag and accepted only if its
    packed payload validates; unknown or reordered fields in between are
    skipped harmlessly.
    """
    p = 0
    limit = len(blob) - 4
    while p < limit:
        if _u32(blob, p) == tag:
            value = decode_payload(blob, p + 4)
            if value is not None:
                return value
        p += 1
    return None


def _raster_at(blob: bytes, off: int) -> dict[str, Any] | None:
    if off + RASTERIZER_SIZE > len(blob):
        return None
    if _u32(blob, off) not in FILL_MODE or _u32(blob, off + 4) not in CULL_MODE:
        return None
    if blob[off + 8] > 1 or blob[off + 21] > 1 or blob[off + 22] > 1 or blob[off + 23] > 1:
        return None
    return _decode_rasterizer(blob[off:off + RASTERIZER_SIZE])


def _depth_stencil_at(blob: bytes, off: int) -> dict[str, Any] | None:
    if off + DEPTH_STENCIL_SIZE > len(blob):
        return None
    if blob[off] > 1 or _u32(blob, off + 1) > 1 or _u32(blob, off + 5) not in COMPARISON:
        return None
    if blob[off + 9] > 1:
        return None
    for base in (off + 12, off + 28):
        if (_u32(blob, base) not in STENCIL_OP or _u32(blob, base + 4) not in STENCIL_OP
                or _u32(blob, base + 8) not in STENCIL_OP
                or _u32(blob, base + 12) not in COMPARISON):
            return None
    return _decode_depth_stencil(blob[off:off + DEPTH_STENCIL_SIZE])


def _rtv_block_at(blob: bytes, off: int) -> dict[str, Any] | None:
    if off + 36 > len(blob):
        return None
    fmts = [_u32(blob, off + 4 * i) for i in range(8)]
    count = _u32(blob, off + 32)
    if count > 8 or any(f != 0 for f in fmts[count:]):
        return None
    if not all(f in RTV_FORMATS for f in fmts[:count]):
        return None
    return {
        "_offset": off,
        "NumRenderTargets": count,
        "RTVFormats": [DXGI_FORMAT.get(f, f) for f in fmts[:count]],
        "RTVFormatIds": fmts[:count],
    }


def _record_ends(blob: bytes) -> set[int]:
    """Offsets at which a validated tagged record ends.

    Records in the tagged stream are contiguous, so "a known record ends exactly
    here" is strong evidence that a tag site is a real record rather than the
    same small integer occurring inside payload or string data. Only the
    self-validating records are used as anchors, which is what keeps this from
    being circular.
    """
    ends: set[int] = set()
    for q in range(max(0, len(blob) - 4)):
        tag = _u32(blob, q)
        payload = q + 4
        if tag == TAG_RTV_FORMATS:
            if _rtv_block_at(blob, payload) is not None:
                ends.add(payload + RTV_BLOCK_SIZE)
        elif tag == TAG_RASTERIZER:
            if _raster_at(blob, payload) is not None:
                ends.add(payload + RASTERIZER_SIZE)
        elif tag == TAG_DEPTH_STENCIL:
            if _depth_stencil_at(blob, payload) is not None:
                ends.add(payload + DEPTH_STENCIL_SIZE)
        elif tag == TAG_BLEND_STATE:
            if _decode_blend(blob, payload) is not None:
                ends.add(payload + BLEND_DESC_SIZE)
        elif tag == TAG_DSV_FORMAT:
            if _dsv_at(blob, payload) is not None:
                ends.add(payload + 4)
        elif tag == TAG_TOPOLOGY_TYPE:
            if _topology_at(blob, payload) is not None:
                ends.add(payload + 4)
    return ends


def _chained(offset: int, ends: set[int]) -> bool:
    """Does a validated record end at ``offset``, or one SampleDesc before it?"""
    return offset in ends or (offset - SAMPLE_DESC_RECORD) in ends


def _find_sample_mask(blob: bytes, ends: set[int]) -> int | None:
    """``SampleMask``, preferring the tag site that lies in the record chain.

    The tag is the integer 9 and the payload is an unconstrained ``u32``, so a
    first-match scan returns whatever four bytes follow the first stray 9 --
    and 9 occurs constantly inside the shader and semantic strings the
    descriptor also carries. Measured before this anchor: 38 of 127 Alan Wake 2
    pipelines decoded ``SampleMask`` 0, a value that would mask off every
    sample, while the real 0xFFFFFFFF sat at a later site.
    """
    sites = [q for q in range(max(0, len(blob) - 8)) if _u32(blob, q) == TAG_SAMPLE_MASK]
    if not sites:
        return None
    for q in sites:
        if _chained(q, ends):
            return _u32(blob, q + 4)
    return _u32(blob, sites[0] + 4)


def _find_dsv_format(blob: bytes, rtv_offset: int | None) -> int | None:
    """``DSVFormat``, preferring the one that follows ``RTVFormats``.

    ``UNKNOWN`` (0) is itself a legal ``DSVFormat``, so a plain first-match scan
    for the tag happily accepts a zero from unrelated payload bytes and reports
    a depth-writing pipeline as having no DSV. D3D orders ``DSVFormat``
    immediately after ``RTVFormats`` + ``NumRenderTargets``, so that position is
    tried first; otherwise the first non-zero match wins, and 0 only if it is
    genuinely the only candidate.
    """
    if rtv_offset is not None:
        anchored = rtv_offset + 36
        if anchored + 8 <= len(blob) and _u32(blob, anchored) == TAG_DSV_FORMAT:
            value = _dsv_at(blob, anchored + 4)
            if value is not None:
                return value
    zero_seen = False
    p = 0
    while p < len(blob) - 4:
        if _u32(blob, p) == TAG_DSV_FORMAT:
            value = _dsv_at(blob, p + 4)
            if value:
                return value
            if value == 0:
                zero_seen = True
        p += 1
    return 0 if zero_seen else None


def _dsv_at(blob: bytes, off: int) -> int | None:
    if off + 4 > len(blob):
        return None
    value = _u32(blob, off)
    return value if value in DSV_FORMATS else None


def _topology_at(blob: bytes, off: int) -> str | None:
    if off + 4 > len(blob):
        return None
    value = _u32(blob, off)
    return TOPOLOGY_TYPE.get(value)


def _find_blend_offset(blob: bytes) -> int:
    for start in range(0, max(0, len(blob) - BLEND_DESC_SIZE + 1)):
        if _blend_is_valid(blob, start):
            return start
    return -1


def _rtv_block_count_first(blob: bytes, start: int) -> dict[str, Any] | None:
    """``NumRenderTargets`` then ``RTVFormats[8]`` then ``DSVFormat``.

    The flat form keeps D3D's own field order, where the count *precedes* the
    array — the opposite of the tagged form, which emits the array then its
    length. Scanning for the array first therefore finds nothing here, which is
    what made these captures look undecodable.
    """
    p = start
    while p + 48 <= len(blob):
        count = _u32(blob, p)
        if count <= 8:
            fmts = [_u32(blob, p + 4 + 4 * i) for i in range(8)]
            dsv = _u32(blob, p + 36)
            # ``SampleDesc.Count`` follows DSVFormat and D3D allows only 1/2/4/8.
            # Without this the scan can lock on 4 bytes early -- the shifted read
            # still produces a legal-looking array (one format short, with a
            # neighbouring word as the count), so the render-target block has to
            # be validated through its trailer, not on its own.
            samples = _u32(blob, p + 40)
            if (dsv in DSV_FORMATS and samples in (1, 2, 4, 8)
                    and all(f in RTV_FORMATS for f in fmts[:count])
                    and all(f == 0 for f in fmts[count:])
                    and (count > 0 or dsv != 0)):
                return {
                    "NumRenderTargets": count,
                    "RTVFormats": [DXGI_FORMAT.get(f, f) for f in fmts[:count]],
                    "RTVFormatIds": fmts[:count],
                    "DSVFormatId": dsv,
                    "DSVFormat": DXGI_FORMAT.get(dsv, dsv),
                    "_offset": p,
                }
        p += 1
    return None


def _decode_flat(blob: bytes) -> dict[str, Any] | None:
    """Decode the untagged ``D3D12_GRAPHICS_PIPELINE_STATE_DESC`` form.

    Some builds serialise the descriptor with no field tags at all: the packed
    structures sit back to back from ``BlendState`` onward. Anchoring on the
    validated blend descriptor gives SampleMask, Rasterizer and DepthStencil at
    fixed offsets; the render-target block still has to be searched because the
    input-element array is inlined ahead of it and shifts the tail per PSO.
    """
    blend_off = _find_blend_offset(blob)
    if blend_off < 0:
        return None
    end = blend_off + BLEND_DESC_SIZE
    raster = _raster_at(blob, end + 4)
    if raster is None:
        return None
    depth_stencil = _depth_stencil_at(blob, end + 4 + RASTERIZER_SIZE)
    if depth_stencil is None:
        return None
    after_ds = end + 4 + RASTERIZER_SIZE + DEPTH_STENCIL_SIZE
    rts = _rtv_block_count_first(blob, after_ds)
    if rts is None:
        return None
    out: dict[str, Any] = {
        "SampleMask": _u32(blob, end),
        "RasterizerState": raster,
        "DepthStencilState": depth_stencil,
        "BlendState": _decode_blend(blob, blend_off),
        "descriptor_form": "flat",
    }
    count_offset = rts.pop("_offset")
    out.update(rts)
    # D3D puts PrimitiveTopologyType immediately before NumRenderTargets, so it
    # is read back from the located block rather than from a fixed offset the
    # inlined input-element array would have shifted.
    topo = _u32(blob, count_offset - 4) if count_offset >= 4 else None
    if topo in TOPOLOGY_TYPE:
        out["PrimitiveTopologyType"] = TOPOLOGY_TYPE[topo]
    # InputLayout is the field the located render-target block was shifted by, so
    # it is accepted only when its walk closes exactly on IBStripCutValue and
    # PrimitiveTopologyType -- the two u32s D3D orders between the two.
    layout = _input_layout_at(blob, after_ds)
    if layout is not None and layout.pop("_end") + 8 == count_offset:
        out["InputLayout"] = layout
    return out


def _decode_rasterizer(p: bytes) -> dict[str, Any]:
    return {
        "FillMode": FILL_MODE.get(_u32(p, 0), _u32(p, 0)),
        "CullMode": CULL_MODE.get(_u32(p, 4), _u32(p, 4)),
        "FrontCounterClockwise": bool(p[8]),
        "DepthBias": struct.unpack_from("<i", p, 9)[0],
        "DepthBiasClamp": _f32(p, 13),
        "SlopeScaledDepthBias": _f32(p, 17),
        "DepthClipEnable": bool(p[21]),
        "MultisampleEnable": bool(p[22]),
        "AntialiasedLineEnable": bool(p[23]),
        "ForcedSampleCount": _u32(p, 24),
        "ConservativeRaster": _u32(p, 28),
    }


def _decode_stencil_op(p: bytes, off: int) -> dict[str, Any]:
    return {
        "StencilFailOp": STENCIL_OP.get(_u32(p, off), _u32(p, off)),
        "StencilDepthFailOp": STENCIL_OP.get(_u32(p, off + 4), _u32(p, off + 4)),
        "StencilPassOp": STENCIL_OP.get(_u32(p, off + 8), _u32(p, off + 8)),
        "StencilFunc": COMPARISON.get(_u32(p, off + 12), _u32(p, off + 12)),
    }


def _decode_depth_stencil(p: bytes) -> dict[str, Any]:
    return {
        "DepthEnable": bool(p[0]),
        "DepthWriteMask": DEPTH_WRITE_MASK.get(_u32(p, 1), _u32(p, 1)),
        "DepthFunc": COMPARISON.get(_u32(p, 5), _u32(p, 5)),
        "StencilEnable": bool(p[9]),
        "StencilReadMask": p[10],
        "StencilWriteMask": p[11],
        "FrontFace": _decode_stencil_op(p, 12),
        "BackFace": _decode_stencil_op(p, 28),
    }


def _decode_blend(blob: bytes, start: int, entries: int = 8) -> dict[str, Any] | None:
    """Decode a packed ``D3D12_BLEND_DESC`` beginning at ``start``.

    Entries are accepted when legal *or* entirely zero — D3D consults only
    entry 0 unless ``IndependentBlendEnable`` is set, and engines zero-fill the
    rest (see :func:`_rt_blend_kind`). ``entries`` is normally the full 8, but
    some builds serialise only ``NumRenderTargets`` of them, so the caller
    retries with that count (anchored on the field tag, since a 1-entry array is
    too weak a pattern to search for blind).
    """
    if start < 0 or entries < 1 or start + 2 + entries * RT_BLEND_SIZE > len(blob):
        return None
    if blob[start] > 1 or blob[start + 1] > 1:
        return None
    targets = []
    legal = 0
    for i in range(entries):
        o = start + 2 + i * RT_BLEND_SIZE
        kind = _rt_blend_kind(blob, o)
        if kind == "invalid":
            return None
        vals = {
            "BlendEnable": bool(blob[o]),
            "LogicOpEnable": bool(blob[o + 1]),
            "SrcBlend": _u32(blob, o + 2),
            "DestBlend": _u32(blob, o + 6),
            "BlendOp": _u32(blob, o + 10),
            "SrcBlendAlpha": _u32(blob, o + 14),
            "DestBlendAlpha": _u32(blob, o + 18),
            "BlendOpAlpha": _u32(blob, o + 22),
            "LogicOp": _u32(blob, o + 26),
            "RenderTargetWriteMask": blob[o + 30],
            "Used": kind == "legal",
        }
        if kind == "legal":
            legal += 1
            for key, table in (("SrcBlend", BLEND), ("DestBlend", BLEND), ("BlendOp", BLEND_OP),
                               ("SrcBlendAlpha", BLEND), ("DestBlendAlpha", BLEND),
                               ("BlendOpAlpha", BLEND_OP)):
                vals[key] = table[vals[key]]
            vals["LogicOp"] = LOGIC_OP.get(vals["LogicOp"], vals["LogicOp"])
        targets.append(vals)
    if legal == 0:
        return None
    return {
        "AlphaToCoverageEnable": bool(blob[start]),
        "IndependentBlendEnable": bool(blob[start + 1]),
        "RenderTarget": targets,
    }


def _blob_ref_at(blob: bytes, off: int) -> tuple[bytes, int] | None:
    """``(bytes, end)`` for a serialised pointer-to-bytes at ``off``."""
    if off + BLOB_REF_HEADER > len(blob) or _u32(blob, off) != BLOB_REF:
        return None
    length = struct.unpack_from("<Q", blob, off + 4)[0]
    end = off + BLOB_REF_HEADER + length
    if length > len(blob) or end > len(blob):
        return None
    return blob[off + BLOB_REF_HEADER:end], end


def _input_element_at(blob: bytes, off: int) -> tuple[dict[str, Any], int] | None:
    """One packed ``D3D12_INPUT_ELEMENT_DESC``, or ``None`` if ``off`` is not one."""
    name_ref = _blob_ref_at(blob, off)
    if name_ref is None:
        return None
    raw, end = name_ref
    if not 2 <= len(raw) <= MAX_SEMANTIC_NAME or raw[-1] != 0:
        return None
    name = raw[:-1]
    if not all(0x30 <= c <= 0x39 or 0x41 <= c <= 0x5A or 0x61 <= c <= 0x7A or c == 0x5F
               for c in name):
        return None
    if end + INPUT_ELEMENT_FIELDS.size > len(blob):
        return None
    index, fmt, slot, byte_offset, cls, step = INPUT_ELEMENT_FIELDS.unpack_from(blob, end)
    if fmt not in DXGI_FORMAT or fmt == 0:
        return None
    if index > MAX_SEMANTIC_INDEX or slot >= MAX_INPUT_SLOTS or cls > 1:
        return None
    # D3D12 rejects a non-zero step rate on a per-vertex element outright, so it
    # is a free frame check rather than a taste call.
    if cls == 0 and step != 0:
        return None
    if byte_offset != APPEND_ALIGNED_ELEMENT and byte_offset > 0xFFFF:
        return None
    return {
        "SemanticName": name.decode("ascii"),
        "SemanticIndex": index,
        "Format": DXGI_FORMAT[fmt],
        "FormatId": fmt,
        "InputSlot": slot,
        "AlignedByteOffset": byte_offset,
        "InputSlotClass": INPUT_CLASSIFICATION[cls],
        "InstanceDataStepRate": step,
    }, end + INPUT_ELEMENT_FIELDS.size


def _input_layout_at(blob: bytes, off: int) -> dict[str, Any] | None:
    """The packed ``D3D12_INPUT_LAYOUT_DESC`` whose payload begins at ``off``.

    ``pInputElementDescs`` becomes an array reference word, then a count of
    unknown width, then the elements inline; ``NumElements`` closes the record.
    The count width is *not* taken on trust -- each candidate width is walked and
    kept only when the elements consumed agree with both the count that preceded
    them and the ``NumElements`` that follows, so a mis-framed walk lands on a
    disagreeing integer and is rejected instead of reported.
    """
    if off + 8 > len(blob) or blob[off + 3] != ARRAY_REF_KIND:
        return None
    for width in (0, 1, 2, 4):
        start = off + 4 + width
        elements: list[dict[str, Any]] = []
        p = start
        while len(elements) < MAX_INPUT_ELEMENTS:
            step = _input_element_at(blob, p)
            if step is None:
                break
            element, p = step
            elements.append(element)
        if p + 4 > len(blob) or _u32(blob, p) != len(elements):
            continue
        if width and (not elements
                      or int.from_bytes(blob[off + 4:start], "little") != len(elements)):
            continue
        return {
            "NumElements": len(elements),
            "Elements": elements,
            "_end": p + 4,
        }
    return None


def _find_input_layout(blob: bytes) -> dict[str, Any] | None:
    """The tagged ``InputLayout`` record, preferring the anchored tag site.

    ``AlignedByteOffset`` 12 is itself the integer 12, so an input layout with a
    12-byte-in element manufactures a second tag-12 site *inside* its own element
    array (measured on Black Flag: every POSITION/COLOR/TEXCOORD layout has one).
    D3D orders IBStripCutValue right after InputLayout, so the site whose record
    runs into tag 13 is taken first; the reference-word and count checks in
    :func:`_input_layout_at` reject the impostor either way.
    """
    def anchored(b: bytes, o: int) -> dict[str, Any] | None:
        candidate = _input_layout_at(b, o)
        if candidate is None or candidate["_end"] + 4 > len(b):
            return None
        return candidate if _u32(b, candidate["_end"]) == TAG_IB_STRIP_CUT else None

    layout = _scan_tag(blob, TAG_INPUT_LAYOUT, anchored)
    if layout is None:
        layout = _scan_tag(blob, TAG_INPUT_LAYOUT, _input_layout_at)
    if layout is not None:
        layout.pop("_end", None)
    return layout


def _publish_input_layout(out: dict[str, Any], blob: bytes) -> None:
    """Attach ``InputLayoutSemantics`` for whatever ``InputLayout`` was recovered.

    The legacy field is the ordered semantic names, derived from the decode when
    there is one. It reported *deduplicated* names before this decoder existed,
    so a layout with ``TEXCOORD0`` and ``TEXCOORD1`` now lists ``TEXCOORD``
    twice.
    """
    layout = out.get("InputLayout")
    if layout is not None:
        out["InputLayoutSemantics"] = [e["SemanticName"] for e in layout["Elements"]]
        return
    out["InputLayoutSemantics"] = _input_semantics(blob, 0, len(blob))
    out["input_layout_note"] = (
        "no INPUT_LAYOUT record decoded -- absent on a mesh pipeline, otherwise not "
        "located; InputLayoutSemantics is an ASCII scan of the whole descriptor, "
        "carries no per-element fields and deduplicates repeated names")


def _input_semantics(blob: bytes, start: int, end: int) -> list[str]:
    """ASCII semantic names inlined in the input-layout region, in order.

    Fallback for a descriptor whose input layout does not decode structurally --
    it cannot see ``SemanticIndex``, so ``TEXCOORD0``/``TEXCOORD1`` collapse to
    one ``TEXCOORD``. Callers flag it as such rather than passing it off as a
    decode.
    """
    names: list[str] = []
    cur = bytearray()
    for b in blob[start:end]:
        if 0x41 <= b <= 0x5A or 0x30 <= b <= 0x39 or b == 0x5F:
            cur.append(b)
        else:
            if len(cur) >= 3:
                name = cur.decode("ascii")
                if not names or names[-1] != name:
                    names.append(name)
            cur = bytearray()
    if len(cur) >= 3:
        names.append(cur.decode("ascii"))
    return names


def decode_pipeline_desc(blob: bytes) -> dict[str, Any]:
    """Decode one packed pipeline-state descriptor.

    Graphics descriptors yield the full field set. Compute descriptors carry no
    graphics field stream, so they return their wrapper facts only. Anything
    whose landmarks do not agree returns ``ok: False`` rather than a guess.
    """
    # Structure decides, not the schema GUID. The GUID is specific to the Nsight
    # build that wrote the capture (captures from older builds carry a different
    # one), so a GUID-first classifier silently reports every pipeline in an
    # older capture as Unknown. The three-landmark field-stream test is
    # self-validating and build-independent, so it runs first; the type code is
    # only consulted to tell Compute from genuinely unrecognized.
    code_kind, code = pipeline_type(blob)

    raster = _scan_tag(blob, TAG_RASTERIZER, _raster_at)
    depth_stencil = _scan_tag(blob, TAG_DEPTH_STENCIL, _depth_stencil_at)
    ends = _record_ends(blob)
    # Several positions can satisfy the render-target pattern (measured: 109 of
    # 127 Alan Wake 2 descriptors have two, because the 250-byte blend payload
    # contains a passing one). Prefer the block the DSVFormat tag follows, then
    # the one a validated record runs into; only then the first that merely
    # looks right.
    rts = _scan_tag(blob, TAG_RTV_FORMATS,
                    lambda b, o: _rtv_block_at(b, o)
                    if (o + 40 <= len(b) and _u32(b, o + 36) == TAG_DSV_FORMAT) else None)
    if rts is None:
        rts = _scan_tag(blob, TAG_RTV_FORMATS,
                        lambda b, o: _rtv_block_at(b, o) if _chained(o - 4, ends) else None)
    if rts is None:
        rts = _scan_tag(blob, TAG_RTV_FORMATS, _rtv_block_at)
    is_graphics = raster is not None and depth_stencil is not None and rts is not None
    kind = "Graphics" if is_graphics else code_kind

    out: dict[str, Any] = {
        "ok": True,
        "PipelineType": kind,
        "size": len(blob),
        "CacheName": cache_name(blob),
    }
    if code is not None:
        out["type_code"] = code

    if not is_graphics:
        flat = _decode_flat(blob)
        if flat is not None:
            out["PipelineType"] = "Graphics"
            out.update(flat)
            _publish_input_layout(out, blob)
            return out
        if kind == "Compute":
            out["classified_by"] = "type_code"
            return out
        # Every D3D12 graphics pipeline carries a BlendState, so a descriptor
        # with no valid one is a compute pipeline even when this build's type
        # code is unfamiliar. Recorded as inferred so the weaker evidence is
        # visible to the caller.
        if _find_blend_offset(blob) < 0:
            out["PipelineType"] = "Compute"
            out["classified_by"] = "absence_of_graphics_state"
            return out
        missing = [n for n, v in (("RasterizerState", raster),
                                  ("DepthStencilState", depth_stencil),
                                  ("RTVFormats", rts)) if v is None]
        return {**out, "ok": False, "reason": f"graphics fields not found: {', '.join(missing)}"}

    out["descriptor_form"] = "tagged"
    out["RasterizerState"] = raster
    out["DepthStencilState"] = depth_stencil
    rtv_offset = rts.pop("_offset", None)
    out.update(rts)

    dsv = _find_dsv_format(blob, rtv_offset)
    out["DSVFormatId"] = dsv
    out["DSVFormat"] = DXGI_FORMAT.get(dsv, dsv) if dsv is not None else None

    topo = _scan_tag(blob, TAG_TOPOLOGY_TYPE, _topology_at)
    if topo is None and rtv_offset is not None:
        # Not every build tags PrimitiveTopologyType. D3D orders it just before
        # the render-target block, so fall back to that position (the tag, when
        # present, occupies the 4 bytes ahead of the value).
        for delta in (-4, -8):
            candidate = _topology_at(blob, rtv_offset + delta) if rtv_offset + delta >= 0 else None
            if candidate is not None:
                topo = candidate
                break
    if topo is not None:
        out["PrimitiveTopologyType"] = topo

    sample_mask = _find_sample_mask(blob, ends)
    if sample_mask is not None:
        out["SampleMask"] = sample_mask

    # Blend is looked for three ways: the tagged full 8-entry array, the tagged
    # array truncated to NumRenderTargets (some builds emit only the targets in
    # use), then the untagged structure located by validation.
    used = max(1, int(out.get("NumRenderTargets") or 1))
    blend = _scan_tag(blob, TAG_BLEND_STATE, _decode_blend)
    if blend is None:
        blend = _scan_tag(blob, TAG_BLEND_STATE,
                          lambda b, o: _decode_blend(b, o, used))
    if blend is None:
        blend_off = _find_blend_offset(blob)
        blend = _decode_blend(blob, blend_off) if blend_off >= 0 else None
    out["BlendState"] = blend
    if blend is None:
        out["blend_note"] = "packed blend desc not found or failed validation"

    layout = _find_input_layout(blob)
    if layout is not None:
        out["InputLayout"] = layout
    _publish_input_layout(out, blob)
    return out


# ---------------------------------------------------------------------------
# Top-level API
# ---------------------------------------------------------------------------


def pipeline_states(
    path: Path,
    *,
    object_ids: list[int] | None = None,
    limit: int = 0,
    include_failed: bool = True,
) -> dict[str, Any]:
    """Decode every (or selected) D3D12 pipeline-state descriptor in a capture.

    ``object_ids`` filters by object UID — the same id the replayer reports as
    ``pipeline.misc`` in ``ngfx_rpc_event_pipeline_state``, so a draw's or
    dispatch's pipeline can be looked up by identity.
    """
    all_records = pipeline_records(path)
    recs = all_records
    if object_ids:
        wanted = set(object_ids)
        recs = [r for r in recs if r.object_id in wanted]
    if limit:
        recs = recs[:limit]

    index = chunk_index(path)
    blobs: dict[int, bytes] = {}
    results: list[dict[str, Any]] = []
    by_type: dict[str, int] = {}
    failed = 0
    for r in recs:
        if r.desc_chunk not in blobs:
            header = index.get(r.desc_chunk)
            if header is None:
                continue
            blobs[r.desc_chunk] = cd.decompress_chunk(path, header)
        chunk = blobs[r.desc_chunk]
        desc = decode_pipeline_desc(chunk[r.desc_offset:r.desc_offset + r.desc_size])
        by_type[desc.get("PipelineType", "Unknown")] = by_type.get(desc.get("PipelineType", "Unknown"), 0) + 1
        if not desc.get("ok"):
            failed += 1
            if not include_failed:
                continue
        results.append({"object_id": r.object_id, "desc": desc})

    return {
        "path": str(path),
        "pipeline_record_count": len(all_records),
        "returned": len(results),
        "by_pipeline_type": by_type,
        "failed": failed,
        "pipelines": results,
    }
