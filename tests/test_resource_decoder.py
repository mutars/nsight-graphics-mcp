"""Buffer-content decoding, pinned against what the capture proves on its own.

Every descriptor and contents table below is a verbatim blob lifted from
``ACBlackFlag_2026_09_03_21_03_38.ngfx-capture`` (zlib + base64 so the bytes
travel with the test). The payload fixtures are what
:func:`resource_decoder.buffer_data` returned for those resources, and the
assertions on them are the two oracles that need no external ground truth: an
indirect-argument buffer must decode to the draws its ``ExecuteIndirect``
expands into, and a UI vertex buffer must decode to positions that bound the
pixels the draw covered.
"""

from __future__ import annotations

import base64
import os
import struct
import zlib
from itertools import pairwise
from pathlib import Path

import pytest

from nsight_graphics_mcp import capture_decoder as cd
from nsight_graphics_mcp import pipeline_decoder as pd
from nsight_graphics_mcp import resource_decoder as rd

from .test_capture_decoder import _build_capture

# A 272-byte UI vertex buffer (uid 55833).
BUFFER_DESC_272 = (
    "eNrTYMAEGgxEgd8wBhMDwy90SUYgZoOye8FkRbIMXAZBMzKiaYLxnyjDRCWQlYNJAUZk9YwYxnIwUAYYsXgMxN7nlJKp"
    "tzzSYU9ldMwMFv61jGj6/gMBAOTlEY0="
)
# A 3840x2036 R16_FLOAT render target (uid 55832) -- same record class, not a buffer.
TEXTURE_DESC = (
    "eNrTYMAEGgxEgd8wBhMDwy90SUYgZoOye1FkPiCpQFBwNoyfJwcTvcAEIpmRVfNDqC/sIBFGBjMs5lACWBD0LzM86kAe"
    "3+eUkqm3PNJhT2V0zAwW/rXodv8HAgBLJxMm"
)
# The 245760-byte indirect argument buffer (uid 16987).
ARGBUF_DESC = (
    "eNrTYMAEGgxEgd8wBhMDwy90SUYgZoOyeyGmhsiCaRYkFUASxGWGchnhwgwMOx1hRnEgK4cIHWCG8xhRZeA0JeAwF6bH"
    "QOx9TimZessjHfZURsfMYOFfi27XfyAAABurEpI="
)

# One region covering the whole 272-byte buffer -- the reference word's short
# form, which carries no count.
AUX_SINGLE_REGION = "eNpjYkAFLAwMvxhxctAUMwgAZUEKGKFsZCArw8SAC8DUMiGZCQBdLwRr"
# A 64 MB upload ring tiled into 32 x 2 MB regions -- the counted form.
AUX_32_REGIONS = (
    "eNqNkklOAzEURN2dLBCn6DNwAh/FCw7io3gHYZ6nMBgCHAP1jjtkRdMVoUKpSGUpyrff77d6bcBpVr9pCMvF9urx32Vr"
    "uHRh7XR/n/7OfPa+m7D5dBvmKHz437d9keYkfOAz25dozsIHfmD7Ms1F+MAPbV+huQof+JHtqzT3wgd+bPt6Bs26D/zE"
    "9gVa7IQP11O/P1qMwgd+5vdHi0n4wM/9/mgxCx/4hd8fLRbhA7/0+6PFKnzgV35/tNgLH/i13x8vtqK/8Xrj99fSu/CB"
    "3/r9kS8KH/id3x/5kvCB3/v9kS8LH/iD3x/5ivCBz/3+yFeFD/zR7498vfCBP/n9kS9MRH8jf/b7m9C78IG/+P2RLwof"
    "ePX7I18SPvBXvz/yZeEDf/P7I18RPvCF3x/5qvCBv/v9ka8XPvAPvz/yhanob+Sfhm8IdRnC1+7OMPwAN/pt0w=="
)
# A 245760-byte buffer the capture kept no contents for (uid 17264): one region,
# zero-sized, naming no chunk.
AUX_NO_CONTENTS = "eNpjYkAFLAwMvzhwchgoAIxYxJiQzAQATU8ECg=="

# ``ExecuteIndirect`` at ArgumentBufferOffset 95232 (slot 93), MaxCommandCount 1.
ARG_SLOT_93 = "eNpjY2BgYGRABQAAnAAI"
# ...and at 96256 (slot 94), MaxCommandCount 19.
ARG_SLOT_94 = (
    "eNpVjT8OwWAYhz8t2vpbJmMHcQKDyWQQMThAhx6gg4gjGKST0eAAHUQMBicwOYbJKTySV/LT5Pk9zZsn+XLnXMX9f3W7"
    "5ZDY/8C8gSF40hUwBl+6A0ygKl0Jc6hJd4GlNb/uASkE0j0hg1C6F6whku4NW2hI5zE73JQuZPa4JV3CHHFbuhFzwh3p"
    "pswZd+U2Y644ltuCueGevfO9rZg77sMHm+wSKQ=="
)
# The first 96 bytes of uid 55833: four vertices, stride 24, POSITION0
# R32G32B32_FLOAT @0 / COLOR0 R8G8B8A8_UNORM @12 / TEXCOORD0 R32G32_FLOAT @16.
QUAD_VERTICES = "eNrTzr/m8iFAy4UBCP4DAQMUlPM8QBNvsAextYHqO7pt0dQ32IPUo4qD1DfYAwAaniAn"
# uid 55838, the 12-byte index buffer slot 93's six indices come from.
QUAD_INDICES = "eNpjYGBiYARCJgZmBgAAPAAK"

DRAW_INDEXED_ARGUMENTS = struct.Struct("<5I")
VERTEX_STRIDE = 24


def _raw(fixture: str) -> bytes:
    return zlib.decompress(base64.b64decode(fixture))


# ---------------------------------------------------------------------------
# D3D12_RESOURCE_DESC
# ---------------------------------------------------------------------------


def test_buffer_descriptor_decodes_to_the_d3d12_buffer_shape():
    desc = rd.decode_resource_desc(_raw(BUFFER_DESC_272))
    assert desc["Dimension"] == "BUFFER"
    assert desc["Width"] == 272
    assert desc["Alignment"] == 65536
    assert (desc["Height"], desc["DepthOrArraySize"], desc["MipLevels"]) == (1, 1, 1)
    assert desc["Format"] == "UNKNOWN"
    assert desc["Layout"] == "ROW_MAJOR"
    assert desc["SampleCount"] == 1


def test_texture_descriptor_decodes_with_its_extent_and_format():
    desc = rd.decode_resource_desc(_raw(TEXTURE_DESC))
    assert desc["Dimension"] == "TEXTURE2D"
    assert (desc["Width"], desc["Height"]) == (3840, 2036)
    assert desc["Format"] == "R16_FLOAT"


def test_argument_buffer_descriptor_reports_its_full_width():
    assert rd.decode_resource_desc(_raw(ARGBUF_DESC))["Width"] == 245760


def test_descriptors_are_located_at_the_measured_landmark():
    """Every class-3 resource descriptor puts the packed struct at 169. The
    decoder searches rather than assuming it, so the landmark is an assertion."""
    for fixture in (BUFFER_DESC_272, TEXTURE_DESC, ARGBUF_DESC):
        assert rd.decode_resource_desc(_raw(fixture))["_offset"] == rd.DESC_LANDMARK


def test_a_blob_with_no_legal_descriptor_decodes_to_nothing():
    assert rd.decode_resource_desc(b"\x00" * 512) is None


def test_an_illegal_alignment_rejects_the_descriptor():
    blob = bytearray(_raw(BUFFER_DESC_272))
    blob[rd.DESC_LANDMARK + 4:rd.DESC_LANDMARK + 12] = (777).to_bytes(8, "little")
    assert rd.decode_resource_desc(bytes(blob)) is None


# ---------------------------------------------------------------------------
# Contents table
# ---------------------------------------------------------------------------


def test_single_region_table_covers_the_whole_buffer():
    assert rd.content_regions(_raw(AUX_SINGLE_REGION)) == [
        {"offset": 0, "end": 272, "size": 272, "chunk": 138269},
    ]


def test_counted_table_tiles_the_upload_ring_without_overlap():
    regions = rd.content_regions(_raw(AUX_32_REGIONS))
    assert len(regions) == 32
    assert all(r["size"] == 2 * 1024 * 1024 for r in regions)
    assert all(r["end"] == r["offset"] + r["size"] for r in regions)
    # Contiguous from 0 and exactly the 64 MB the descriptor claims.
    assert [r["offset"] for r in regions] == [i * 2 * 1024 * 1024 for i in range(32)]
    assert sum(r["size"] for r in regions) == 64 * 1024 * 1024
    assert [r["chunk"] for r in regions] == list(range(124839, 124871))


def test_a_resource_with_no_stored_contents_reports_a_zero_sized_region():
    regions = rd.content_regions(_raw(AUX_NO_CONTENTS))
    assert regions == [{"offset": 0, "end": 0, "size": 0, "chunk": 0}]


def test_a_count_that_does_not_close_the_blob_yields_no_table():
    """The element count is the one field a mis-framed walk gets wrong, so the
    walk is kept only when preamble + elements + trailer land on the blob end."""
    aux = bytearray(_raw(AUX_32_REGIONS))
    aux[rd.REGION_REF_OFFSET + 4] = 31
    assert rd.content_regions(bytes(aux)) is None


def test_a_blob_that_is_not_a_contents_table_yields_nothing_rather_than_offsets():
    assert rd.content_regions(b"\x00" * 138) is None
    assert rd.content_regions(b"") is None


# ---------------------------------------------------------------------------
# End-to-end assembly over a synthetic container
# ---------------------------------------------------------------------------

LOCATOR_CHUNK = 100
BLOB_CHUNK = 101
CONTENT_CHUNK = 102


def _locator_table(records: list[tuple[int, int, int, int, int, int, int, int, int]]) -> bytes:
    body = b"\x00" * pd.LOCATOR_HEADER_SIZE
    for rec in records:
        body += pd.LOCATOR_RECORD.pack(*rec, 0)
    return body


def _capture_with(tmp_path: Path, monkeypatch, *, desc: bytes, aux: bytes,
                  contents: bytes, uid: int = 55833, kind: int = pd.KIND_RESOURCE) -> Path:
    """A minimal real container holding one resource record and its bytes.

    Only the protobuf table of contents is stubbed; the chunk scan, the LZ4
    decompression, the locator walk and every decode below run for real.
    """
    blob = desc + aux
    payload = _build_capture([
        (0, LOCATOR_CHUNK, _locator_table([
            (pd.CLASS_CREATED_OBJECT, kind, BLOB_CHUNK, 0, len(desc),
             BLOB_CHUNK, len(desc), len(aux), uid),
        ])),
        (0, BLOB_CHUNK, blob),
        (1, CONTENT_CHUNK, contents),
    ])
    path = tmp_path / "synthetic.ngfx-capture"
    path.write_bytes(payload)
    monkeypatch.setattr(pd, "table_of_contents",
                        lambda p: {"ok": True, "resource_info_chunk_ids": [LOCATOR_CHUNK]})
    return path


def _aux_pointing_at(chunk_id: int) -> bytes:
    """The real single-region table, re-aimed at the synthetic content chunk."""
    aux = bytearray(_raw(AUX_SINGLE_REGION))
    aux[rd.REGION_REF_OFFSET + 4 + 44:rd.REGION_REF_OFFSET + 4 + 48] = \
        chunk_id.to_bytes(4, "little")
    return bytes(aux)


def test_buffer_data_returns_the_bytes_the_contents_table_names(tmp_path, monkeypatch):
    contents = bytes(range(256)) + bytes(16)
    path = _capture_with(tmp_path, monkeypatch, desc=_raw(BUFFER_DESC_272),
                         aux=_aux_pointing_at(CONTENT_CHUNK), contents=contents)
    out = rd.buffer_data(path, 55833)
    assert out["ok"] is True
    assert out["desc"]["Width"] == 272
    assert out["stored_bytes"] == 272
    assert out["covered_bytes"] == 272
    assert bytes.fromhex(out["data_hex"]) == contents


def test_buffer_data_honours_offset_and_size(tmp_path, monkeypatch):
    contents = bytes(range(256)) + bytes(16)
    path = _capture_with(tmp_path, monkeypatch, desc=_raw(BUFFER_DESC_272),
                         aux=_aux_pointing_at(CONTENT_CHUNK), contents=contents)
    out = rd.buffer_data(path, 55833, offset=64, size=32)
    assert bytes.fromhex(out["data_hex"]) == contents[64:96]


def test_buffer_data_writes_the_whole_range_to_out_path(tmp_path, monkeypatch):
    contents = bytes(range(256)) + bytes(16)
    path = _capture_with(tmp_path, monkeypatch, desc=_raw(BUFFER_DESC_272),
                         aux=_aux_pointing_at(CONTENT_CHUNK), contents=contents)
    target = tmp_path / "buffer.bin"
    out = rd.buffer_data(path, 55833, max_inline_bytes=16, out_path=target)
    assert out["data_hex_truncated"] is True
    assert target.read_bytes() == contents


def test_an_unknown_uid_is_refused(tmp_path, monkeypatch):
    path = _capture_with(tmp_path, monkeypatch, desc=_raw(BUFFER_DESC_272),
                         aux=_aux_pointing_at(CONTENT_CHUNK), contents=bytes(272))
    out = rd.buffer_data(path, 4242)
    assert out["ok"] is False
    assert "no created-object locator record" in out["reason"]


def test_a_texture_is_refused_rather_than_read_as_a_buffer(tmp_path, monkeypatch):
    path = _capture_with(tmp_path, monkeypatch, desc=_raw(TEXTURE_DESC),
                         aux=_aux_pointing_at(CONTENT_CHUNK), contents=bytes(272),
                         uid=55832)
    out = rd.buffer_data(path, 55832)
    assert out["ok"] is False
    assert out["desc"]["Dimension"] == "TEXTURE2D"
    assert "not a buffer" in out["reason"]


def test_a_range_outside_the_buffer_is_refused(tmp_path, monkeypatch):
    path = _capture_with(tmp_path, monkeypatch, desc=_raw(BUFFER_DESC_272),
                         aux=_aux_pointing_at(CONTENT_CHUNK), contents=bytes(272))
    out = rd.buffer_data(path, 55833, offset=256, size=64)
    assert out["ok"] is False
    assert "outside the 272-byte buffer" in out["reason"]


def test_a_resource_with_no_stored_contents_yields_gaps_and_no_bytes(tmp_path, monkeypatch):
    path = _capture_with(tmp_path, monkeypatch, desc=_raw(BUFFER_DESC_272),
                         aux=_raw(AUX_NO_CONTENTS), contents=bytes(272))
    out = rd.buffer_data(path, 55833)
    assert out["ok"] is False
    assert out["covered_bytes"] == 0
    assert out["gaps"] == [[0, 272]]
    assert "data_hex" not in out


def test_a_region_whose_chunk_is_the_wrong_length_is_not_trusted(tmp_path, monkeypatch):
    """The chunk's decompressed length must equal the region size; a capture
    where it does not is a decode this module got wrong, not bytes to return."""
    path = _capture_with(tmp_path, monkeypatch, desc=_raw(BUFFER_DESC_272),
                         aux=_aux_pointing_at(CONTENT_CHUNK), contents=bytes(271))
    out = rd.buffer_data(path, 55833)
    assert out["ok"] is False
    assert "failed its invariants" in out["reason"]
    assert "data_hex" not in out


def test_as_of_event_is_refused_because_the_container_holds_one_revision(tmp_path, monkeypatch):
    path = _capture_with(tmp_path, monkeypatch, desc=_raw(BUFFER_DESC_272),
                         aux=_aux_pointing_at(CONTENT_CHUNK), contents=bytes(272))
    out = rd.buffer_data(path, 55833, as_of_event=39971)
    assert out["ok"] is False
    assert out["as_of_event"] == 39971
    assert "one revision per byte" in out["reason"]


# ---------------------------------------------------------------------------
# Oracle 1 -- the argument buffer is self-checking
# ---------------------------------------------------------------------------

# Every command signature in this title is NumArgumentDescs=1, ByteStride=20 --
# a bare D3D12_DRAW_INDEXED_ARGUMENTS.
EXPECTED_SLOT_94 = [
    (108, 1, 0, 0, 0),
    (6, 1, 108, 32, 1), (24, 1, 114, 36, 2), (6, 1, 138, 52, 3), (24, 1, 144, 56, 4),
    (6, 1, 168, 72, 5), (24, 1, 174, 76, 6), (6, 1, 198, 92, 7), (24, 1, 204, 96, 8),
    (6, 1, 228, 112, 9), (24, 1, 234, 116, 10), (6, 1, 258, 132, 11), (24, 1, 264, 136, 12),
    (6, 1, 288, 152, 13), (24, 1, 294, 156, 14), (6, 1, 318, 172, 15), (6, 1, 324, 176, 16),
    (6, 1, 330, 180, 17), (12, 1, 336, 184, 18),
]


def _draw_args(payload: bytes) -> list[tuple[int, ...]]:
    return [DRAW_INDEXED_ARGUMENTS.unpack_from(payload, i * DRAW_INDEXED_ARGUMENTS.size)
            for i in range(len(payload) // DRAW_INDEXED_ARGUMENTS.size)]


def test_argument_slot_93_is_the_single_quad_draw():
    assert _draw_args(_raw(ARG_SLOT_93)) == [(6, 1, 0, 0, 0)]


def test_argument_slot_94_matches_the_nineteen_expansion_draws():
    assert _draw_args(_raw(ARG_SLOT_94)) == EXPECTED_SLOT_94


def test_expansion_draws_number_their_instances_consecutively():
    """``StartInstanceLocation`` is the batcher's per-command index, so 0..18
    across the 19 commands is a property of the data, not of the framing."""
    assert [d[4] for d in _draw_args(_raw(ARG_SLOT_94))] == list(range(19))


def test_expansion_draws_walk_the_index_buffer_without_a_hole():
    """Each command's StartIndexLocation is the previous one plus its index
    count -- a mis-framed decode would break the chain at the first record."""
    for previous, following in pairwise(_draw_args(_raw(ARG_SLOT_94))):
        assert previous[2] + previous[0] == following[2]


# ---------------------------------------------------------------------------
# Oracle 2 -- the vertex positions are geometrically checkable
# ---------------------------------------------------------------------------

# Nsight measured this quad's drawn pixels at [1716, 681] .. [1791, 757] in the
# 3840x2036 target.
MEASURED_QUAD_PIXELS = (1716, 681, 1791, 757)


def _positions(payload: bytes) -> list[tuple[float, float, float]]:
    return [struct.unpack_from("<3f", payload, i * VERTEX_STRIDE)
            for i in range(len(payload) // VERTEX_STRIDE)]


def test_quad_decodes_to_four_screen_space_corners():
    positions = _positions(_raw(QUAD_VERTICES))
    assert len(positions) == 4
    xs = sorted({round(p[0], 3) for p in positions})
    ys = sorted({round(p[1], 3) for p in positions})
    # Two distinct x and two distinct y -- an axis-aligned rectangle, and the
    # coordinates are pixels in the 3840x2036 target, not NDC.
    assert xs == [1715.474, 1792.390]
    assert ys == [681.265, 758.180]
    assert all(p[2] == 0.0 for p in positions)


def test_quad_bounds_the_pixels_the_draw_covered():
    """Rasterisation covers a pixel whose centre falls inside the rectangle, so
    the decoded corners must bracket the measured drawn-pixel box."""
    positions = _positions(_raw(QUAD_VERTICES))
    left, right = min(p[0] for p in positions), max(p[0] for p in positions)
    top, bottom = min(p[1] for p in positions), max(p[1] for p in positions)
    x0, y0, x1, y1 = MEASURED_QUAD_PIXELS
    assert left < x0 + 0.5 and x1 + 0.5 < right
    assert top < y0 + 0.5 and y1 + 0.5 < bottom
    # ...and no more than one pixel wider on any edge.
    assert x0 - left < 1.5 and right - x1 < 1.5
    assert y0 - top < 1.5 and bottom - y1 < 1.5


def test_quad_carries_a_full_texture_uv_span_and_white_vertex_colour():
    payload = _raw(QUAD_VERTICES)
    uvs = [struct.unpack_from("<2f", payload, i * VERTEX_STRIDE + 16) for i in range(4)]
    assert sorted(uvs) == [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
    assert all(payload[i * VERTEX_STRIDE + 12:i * VERTEX_STRIDE + 16] == b"\xff\xff\xff\xff"
               for i in range(4))


def test_the_single_quad_draw_indexes_exactly_that_quad():
    """Slot 93 draws 6 indices from BaseVertexLocation 0; the index buffer it
    pairs with must name the four decoded vertices and nothing beyond them."""
    indices = struct.unpack("<6H", _raw(QUAD_INDICES))
    count, _instances, start, base, _first = _draw_args(_raw(ARG_SLOT_93))[0]
    used = {base + indices[start + k] for k in range(count)}
    assert used == {0, 1, 2, 3}
    assert len(_positions(_raw(QUAD_VERTICES))) == len(used)


# ---------------------------------------------------------------------------
# Descriptor heaps
# ---------------------------------------------------------------------------

# One verbatim record of every kind and view dimension the Black Flag heaps
# contain, lifted from heaps 258 / 104 / 103.
DESCRIPTOR_RECORDS = {
    "CBV": "01000000000000000000000000000000000040170000000000010000",
    "SRV_BUFFER": "0200000039cd000000000000000000000000000001000000881600000000000000000000932700001c00000000000000",
    "SRV_TEXTURE2D": "020000008d01000000000000000000001c000000040000008816000000000000010000000000000000000000",
    "SRV_TEXTURE2DARRAY": "0200000010d6000000000000000000003d0000000500000088160000000000000100000000000000020000000000000000000000",
    "SRV_TEXTURE2DMS": "020000008f01000000000000000000001c000000060000008816000004000000",
    "SRV_TEXTURE3D": "02000000189000000000000000000000570000000800000088160000000000000100000000000000",
    "SRV_TEXTURECUBEARRAY": "020000009501000000000000000000001c0000000a000000881600000000000001000000000000000100000000000000",
    "SRV_RAYTRACING_AS": "02000000000000000000000000000000000000000b000000881600000000001e1e000000",
    "UAV_BUFFER": "030000000a030000000000000000000000000000000000002a00000001000000000000000000000000a0000000000000000000000000000000000000",
    "UAV_TEXTURE2D": "03000000bd010000000000000000000000000000000000002a000000040000000000000000000000",
    "UAV_TEXTURE2DARRAY": "030000009e010000000000000000000000000000000000001c0000000500000000000000000000000200000000000000",
    "UAV_TEXTURE3D": "03000000be010000000000000000000000000000000000002a00000008000000000000000000000002000000",
    "RTV_TEXTURE2D": "050000008a010000000000000000000000000000040000000000000000000000",
    "RTV_TEXTURE2DARRAY": "050000009e4000000000000000000000000000000500000000000000020000000100000000000000",
    "RTV_TEXTURE2DMS": "05000000a83a00000000000000000000000000000600000000000000",
}
# Heap 258's two SetGraphicsRootDescriptorTable(3, ...) targets.
TARGET_182238 = "01000000000000000000000000000000009f4e170000000000010000"
TARGET_181597 = "0100000000000000000000000000000000a24e170000000000010000"


def _heap_aux(records: list[bytes], *, count: int | None = None,
              blob_length: int = 2) -> bytes:
    """A descriptor-heap aux blob wrapping ``records`` in the real preamble."""
    head = bytearray(0x20 + blob_length)
    struct.pack_into("<Q", head, 0x18, blob_length)
    body = b"".join(records)
    ref = struct.pack("<II",
                      (rd.ARRAY_REF_KIND << 24) | rd.DESCRIPTOR_REF_LOW,
                      len(records) if count is None else count)
    return bytes(head) + ref + body


def test_every_descriptor_kind_and_dimension_walks_to_closure():
    records = [bytes.fromhex(h) for h in DESCRIPTOR_RECORDS.values()]
    table = rd.descriptor_table(_heap_aux(records))
    assert table is not None
    assert [d["kind"] for d in table] == [k.split("_")[0] for k in DESCRIPTOR_RECORDS]
    assert [d["index"] for d in table] == list(range(len(records)))


def test_null_descriptors_are_four_bytes_and_keep_the_index_exact():
    null = b"\x00\x00\x00\x00"
    records = [null, bytes.fromhex(DESCRIPTOR_RECORDS["CBV"]), null, null,
               bytes.fromhex(DESCRIPTOR_RECORDS["SRV_TEXTURE2D"])]
    table = rd.descriptor_table(_heap_aux(records))
    assert [d["kind"] for d in table] == ["NULL", "CBV", "NULL", "NULL", "SRV"]
    assert table[4]["index"] == 4


def test_constant_buffer_view_decodes_its_address_and_size():
    table = rd.descriptor_table(_heap_aux([bytes.fromhex(DESCRIPTOR_RECORDS["CBV"])]))
    assert table[0] == {"kind": "CBV", "resource_uid": 0, "index": 0,
                        "BufferLocation": 390070272, "SizeInBytes": 256}


def test_structured_buffer_srv_decodes_stride_and_element_count():
    table = rd.descriptor_table(_heap_aux([bytes.fromhex(DESCRIPTOR_RECORDS["SRV_BUFFER"])]))
    view = table[0]
    assert view["resource_uid"] == 52537
    assert view["NumElements"] == 10131
    assert view["StructureByteStride"] == 28
    assert view["FirstElement"] == 0
    # 0x1688 -- D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, the landmark that
    # fixes where the view desc starts.
    assert view["Shader4ComponentMapping"] == 0x1688


def test_texture_srv_decodes_format_and_mip_range():
    table = rd.descriptor_table(
        _heap_aux([bytes.fromhex(DESCRIPTOR_RECORDS["SRV_TEXTURE2D"])]))
    assert table[0]["Format"] == "R8G8B8A8_UNORM"
    assert table[0]["MipLevels"] == 1
    assert table[0]["resource_uid"] == 397


def test_unordered_access_view_carries_a_counter_resource_slot():
    """A UAV's header is 8 bytes longer than every other view's; reading it as
    16 shifts Format/ViewDimension and desynchronises the whole walk."""
    table = rd.descriptor_table(_heap_aux([bytes.fromhex(DESCRIPTOR_RECORDS["UAV_BUFFER"])]))
    assert table[0]["counter_resource_uid"] == 0
    assert table[0]["Format"] == "R32_UINT"
    assert table[0]["NumElements"] == 40960


def test_a_wrong_view_dimension_fails_the_walk_rather_than_shifting_it():
    record = bytearray(bytes.fromhex(DESCRIPTOR_RECORDS["SRV_TEXTURE2D"]))
    record[20:24] = (9999).to_bytes(4, "little")
    assert rd.descriptor_table(_heap_aux([bytes(record)])) is None


def test_a_count_that_disagrees_with_the_records_fails_closure():
    records = [bytes.fromhex(DESCRIPTOR_RECORDS["CBV"]),
               bytes.fromhex(DESCRIPTOR_RECORDS["SRV_TEXTURE2D"])]
    assert rd.descriptor_table(_heap_aux(records, count=1)) is None
    assert rd.descriptor_table(_heap_aux(records, count=3)) is None


def test_a_contents_table_is_not_mistaken_for_a_descriptor_table():
    assert rd.descriptor_table(_raw(AUX_SINGLE_REGION)) is None
    assert rd.content_regions(_heap_aux([bytes.fromhex(DESCRIPTOR_RECORDS["CBV"])])) is None


def test_the_two_root_table_targets_are_indistinguishable_but_for_the_address():
    """Both SetGraphicsRootDescriptorTable(3, ...) targets in the UI pass. The
    records differ in exactly one byte -- inside the GPU virtual address."""
    left, right = bytes.fromhex(TARGET_182238), bytes.fromhex(TARGET_181597)
    assert [i for i in range(len(left)) if left[i] != right[i]] == [17]
    table = rd.descriptor_table(_heap_aux([left, right]))
    assert [d["kind"] for d in table] == ["CBV", "CBV"]
    assert [d["SizeInBytes"] for d in table] == [256, 256]
    assert table[1]["BufferLocation"] - table[0]["BufferLocation"] == 768
    # A CBV names no resource -- CreateConstantBufferView takes an address, not
    # a resource -- so there is nothing to read the bytes from.
    assert [d["resource_uid"] for d in table] == [0, 0]


# ---------------------------------------------------------------------------
# The same two oracles, run against the capture itself when it is present
# ---------------------------------------------------------------------------


def _black_flag_capture() -> Path | None:
    env = os.environ.get("NSIGHT_GRAPHICS_MCP_TEST_CAPTURE_ACBF")
    if env and Path(env).is_file():
        return Path(env)
    root = Path.home() / "Documents" / "NVIDIA Nsight Graphics" / "GraphicsCaptures"
    candidate = root / "ACBlackFlag_2026_09_03_21_03_38.ngfx-capture"
    return candidate if candidate.is_file() else None


ACBF = _black_flag_capture()
needs_acbf = pytest.mark.skipif(
    ACBF is None, reason="ACBlackFlag_2026_09_03_21_03_38.ngfx-capture not present")


@needs_acbf
def test_capture_yields_the_pinned_argument_records():
    slot93 = rd.buffer_data(ACBF, 16987, offset=93 * 1024, size=20)
    slot94 = rd.buffer_data(ACBF, 16987, offset=94 * 1024, size=19 * 20)
    assert slot93["ok"] and slot94["ok"]
    assert slot93["desc"]["Width"] == 245760
    assert _draw_args(bytes.fromhex(slot93["data_hex"])) == [(6, 1, 0, 0, 0)]
    assert _draw_args(bytes.fromhex(slot94["data_hex"])) == EXPECTED_SLOT_94


@needs_acbf
def test_capture_yields_the_pinned_quad_vertices():
    out = rd.buffer_data(ACBF, 55833, size=96)
    assert out["ok"] and out["desc"]["Width"] == 272
    assert bytes.fromhex(out["data_hex"]) == _raw(QUAD_VERTICES)


def _acbf_resources():
    """``(desc, regions)`` for every resource record in the capture, once."""
    index = pd.chunk_index(ACBF)
    chunks: dict[int, bytes] = {}

    def payload(chunk_id: int) -> bytes:
        if chunk_id not in chunks:
            chunks[chunk_id] = cd.decompress_chunk(ACBF, index[chunk_id])
        return chunks[chunk_id]

    for record in rd.resource_records(ACBF).values():
        if record.kind != pd.KIND_RESOURCE:
            continue
        desc = rd.decode_resource_desc(
            payload(record.desc_chunk)[record.desc_offset:
                                       record.desc_offset + record.desc_size])
        regions = rd.content_regions(
            payload(record.aux_chunk)[record.aux_offset:
                                      record.aux_offset + record.aux_size])
        if desc is not None and regions:
            yield desc, regions


@needs_acbf
def test_capture_descriptor_heaps_all_walk_to_closure():
    """Every heap in the capture, including a 1,000,000-descriptor bindless one.
    Closure is the whole assertion: variable-length records mean a single wrong
    union size desynchronises the walk and the count no longer lands."""
    heaps = {}
    for heap_uid in (42, 103, 104, 258):
        out = rd.descriptor_heap(ACBF, heap_uid, limit=0)
        assert out["ok"] is True, (heap_uid, out.get("reason"))
        heaps[heap_uid] = (out["num_descriptors"], out["live_descriptors"])
    assert heaps[258][0] == 1_000_000
    assert heaps[42] == (2048, 0)
    assert heaps[104][1] == 615


@needs_acbf
def test_capture_resolves_the_two_root_table_targets():
    left = rd.descriptor_heap(ACBF, 258, index=182238)["descriptor"]
    right = rd.descriptor_heap(ACBF, 258, index=181597)["descriptor"]
    assert left["kind"] == right["kind"] == "CBV"
    assert left["SizeInBytes"] == right["SizeInBytes"] == 256
    assert (left["BufferLocation"], right["BufferLocation"]) == (391028480, 391029248)


@needs_acbf
def test_no_constant_buffer_view_in_the_capture_names_a_resource():
    """The claim that a CBV's bytes are unreachable offline: not one of the
    heap's CBVs carries a resource UID, because the D3D12 call that creates one
    never sees a resource."""
    out = rd.descriptor_heap(ACBF, 258, limit=0)
    table = rd.descriptor_table(
        cd.decompress_chunk(ACBF, pd.chunk_index(ACBF)[
            rd.resource_records(ACBF)[258].aux_chunk])[
                rd.resource_records(ACBF)[258].aux_offset:
                rd.resource_records(ACBF)[258].aux_offset
                + rd.resource_records(ACBF)[258].aux_size])
    cbvs = [d for d in table if d["kind"] == "CBV"]
    assert len(cbvs) == 9966
    assert {d["resource_uid"] for d in cbvs} == {0}
    assert out["live_descriptors"] == 219502


@needs_acbf
def test_capture_buffer_tables_never_hold_two_revisions_of_a_byte():
    """The claim ``as_of_event`` is refused on: across every buffer in the
    capture, no two regions cover the same byte."""
    checked = overlapping = 0
    for desc, regions in _acbf_resources():
        if desc["Dimension"] != "BUFFER":
            continue
        checked += 1
        spans = sorted((r["offset"], r["offset"] + r["size"]) for r in regions if r["size"])
        overlapping += any(b > c for (_, b), (c, _) in pairwise(spans))
    assert checked > 5000
    assert overlapping == 0


@needs_acbf
def test_texture_tables_are_not_byte_offsets_which_is_why_buffers_are_the_gate():
    """A multi-region texture leaves the offset field at 0 on every entry,
    keying its regions per array slice or row band instead. Read with buffer
    semantics they would all land on offset 0 and overwrite one another, which
    is the concrete reason the gate is buffers-only. The sizes still tile the
    resource exactly, so a texture is one snapshot as well."""
    multi = [(d, r) for d, r in _acbf_resources()
             if d["Dimension"].startswith("TEXTURE") and len(r) > 1]
    assert len(multi) > 100
    assert all({r["offset"] for r in regions} == {0} for _, regions in multi)
    # A 32x32x32 R10G10B10A2 volume: one 4096-byte chunk per z slice, and the
    # 3840x2036 R8G8B8A8 render target in 15 row bands. Both tile exactly.
    volume = next(d_r for d_r in multi
                  if d_r[0]["Dimension"] == "TEXTURE3D" and d_r[0]["Width"] == 32)
    assert len(volume[1]) == 32
    assert sum(r["size"] for r in volume[1]) == 32 * 32 * 32 * 4
    target = next(d_r for d_r in multi
                  if d_r[0]["Width"] == 3840 and d_r[0]["Format"] == "R8G8B8A8_UNORM")
    assert sum(r["size"] for r in target[1]) == 3840 * 2036 * 4
