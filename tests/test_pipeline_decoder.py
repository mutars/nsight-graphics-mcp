"""Input-layout decoding, pinned against Generate-C++-Capture ground truth.

Every descriptor below is a verbatim packed ``ID3D12PipelineState`` descriptor
lifted from ``ACBlackFlag_2026_09_03_21_04_07.ngfx-capture`` (zlib + base64 so
the bytes travel with the test). The expected layouts are what Nsight's own
``Generate C++ Capture`` of the same game emits for the PSO of the same name --
the raw capture and the C++ project are independent renderings of one truth, so
agreeing with the C++ side is the assertion, not plausibility.
"""

from __future__ import annotations

import base64
import zlib

from nsight_graphics_mcp import pipeline_decoder as pd

# UI batcher. C++ ground truth: 4 elements, POSITION0/COLOR0/TEXCOORD0 on slot 0
# per-vertex plus a per-instance TEXCOORD1 on slot 1.
UI_BATCHER = (
    "eNrTYMAEPxiIAr+VoAxTBmMGZwZzBkcGNwYzIG0OpkHQAihnClTBxMDwC107IxSDwBEo/dkgqkzlW77PCo01Lz2S"
    "VFzBGkGYBYg5mBGaBRgRhoCcgm44Ew5xZhziLDjEWXGIsyN5CtlzHGBHMYLtF4C6D8QWgrJB9vBDhBiRpBmRpBmG"
    "rjQnEP8HAi5oSCNHMXJ0gYAoSpD9/8+IpJ4DiQ3jM/BAGKCkwPCbE6o5wD/YM8TT3w/MYcORTmHizv4+/kFglgxU"
    "hAdNJczYENcIZ3//IBdIWoOlOUKKQU7VQvIlctjwQsX4oEHDj+QKXIARaqkIEAsimSsEpYVxJE4RsvLoD7TcD8py"
    "nipMDKQALwLqAVWzOFU="
)
# UI -> swapchain composite: the same first three elements, no instancing.
UI_COMPOSITE = (
    "eNrTYMAEPxiIAr8VoAxzBjcgtGQwZnAEkiYMhgxODAYMrkCeM1CMgYGJgeEXumZGKAaBI1D6s0FUmcq3fJ8VGmte"
    "eiSpuII1gjALEHMwIzT7MCIMATkE3XAmHOLMOMRZcIiz4hBnR/IUsuc4oI5iQvIgMhtkDz9+aYahK80JxP+BgAsa"
    "0shRjBxdICCKEmT//zMiqedAYsP4DDwQxi+Qwb85oZoD/IM9Qzz9/cAcNhypFCbu7O/jHwRmyUBFeNBUwowNcY1w"
    "9vcPcgFzBKCCAmjpiBfK5oPy+ZEMxgUYkcwRRAoQISgtjCO9iZCR6X6gZWZQHkpRYWIgBaQSUA8AMQk0vA=="
)
# One element -- the reference word's short form, which carries no count.
SINGLE_ELEMENT = (
    "eNrTYMAEVkwMxIDfSlCGERC6MLgxODEYMzgzGDI4AtkWQBFLBnMg3xWoAmjgL3TtjFAMAkeg9GeDqDKVb/k+KzTW"
    "vPRIUnEFawRhFiDmYEZo9mBEGAJyCrrhTDjEmXGIs+AQZ8Uhzo7kKWTPcSDZD/MgMptlWEtzAvF/IOCChjQzUhQj"
    "RxcIiIK4jNCgZPz/H2YQMzQU0fkMPBBbQEH9mxNqSIB/sGeIp78fmKOFJXGBMC9UjA9qGj8DcUAAiEWAWBDJ4UJQ"
    "WhhHuhAhK3vAMhyMBnnTSpmJgRRgTUA9AEsULLY="
)
# A present but empty INPUT_LAYOUT: 90 of the joined Black Flag graphics PSOs
# look like this, and inventing elements for them is the failure to avoid.
EMPTY_LAYOUT = (
    "eNrTYMAEPxiIAr+VoAxDBlMGYwYjIHQE0iYMbmC+GxC6AHkuQBVMDAy/0LUzQjEIHIHSnw2iylS+5fus0Fjz0iNJ"
    "xRWsEYRZgJiDGaFZihFhCMgp6IYz4RBnxiHOgkOcFYc4O5KnkD3HAXYUIwMnkgfZkdgge/jxSzPQVBoSNDAhJupK"
    "g2z+DwRc0JBmRopi5OgCAVGUIPv/nxHJMA4kNozPwIMU1LxQvXxQS/iBWIZAcgUZJABlCyK5RQhKC+OIahGyUvwP"
    "tLwESsBpKkwMpIB0AuoB+UUrVA=="
)
# A mesh pipeline (AS/MS + PS): no input assembler, so no INPUT_LAYOUT record.
MESH_PIPELINE = (
    "eNrTYMAEPxiIAr+VoAwLBkcGFwZTBmcg7cpgxGAOFLEAipgxOAF5jkAVTAwMv9C1M0IxCByB0p8NospUvuX7rNBY"
    "89IjScUVrBGEWYB4AhNCcxpUpwTUKeiGS+IQZ8IhzgF1EROSw5DZLISlGYauNCcQ/wcCLiDNDMWM6HEFBaIgLojP"
    "DuL9hxvECA1FdD4DH9RAfiDWIpCkQJoEgFgEiAWR7BWC0sI4ok+ErFT5Ay29s2BJpTDwXJUJq/gLHOIwAABL9Sdq"
)


def _desc(fixture: str) -> dict:
    return pd.decode_pipeline_desc(zlib.decompress(base64.b64decode(fixture)))


def _tuples(layout: dict) -> list[tuple]:
    return [(e["SemanticName"], e["SemanticIndex"], e["Format"], e["InputSlot"],
             e["AlignedByteOffset"], e["InputSlotClass"], e["InstanceDataStepRate"])
            for e in layout["Elements"]]


def test_ui_batcher_decodes_all_four_elements():
    layout = _desc(UI_BATCHER)["InputLayout"]
    assert layout["NumElements"] == 4
    assert _tuples(layout) == [
        ("POSITION", 0, "R32G32B32_FLOAT", 0, 0, "PER_VERTEX_DATA", 0),
        ("COLOR", 0, "R8G8B8A8_UNORM", 0, 12, "PER_VERTEX_DATA", 0),
        ("TEXCOORD", 0, "R32G32_FLOAT", 0, 16, "PER_VERTEX_DATA", 0),
        ("TEXCOORD", 1, "R32_UINT", 1, 0, "PER_INSTANCE_DATA", 1),
    ]


def test_ui_batcher_element_offsets_agree_with_the_bound_vertex_strides():
    """Slot 0 packs to 24 bytes and slot 1 to 4 -- the strides ``IASetVertexBuffers``
    binds before the UI pass, an independent read of the same capture."""
    elements = _desc(UI_BATCHER)["InputLayout"]["Elements"]
    widths = {"R32G32B32_FLOAT": 12, "R8G8B8A8_UNORM": 4, "R32G32_FLOAT": 8, "R32_UINT": 4}
    span: dict[int, int] = {}
    for e in elements:
        end = e["AlignedByteOffset"] + widths[e["Format"]]
        span[e["InputSlot"]] = max(span.get(e["InputSlot"], 0), end)
    assert span == {0: 24, 1: 4}


def test_ui_batcher_format_ids_are_reported_alongside_the_names():
    layout = _desc(UI_BATCHER)["InputLayout"]
    assert [e["FormatId"] for e in layout["Elements"]] == [6, 28, 16, 42]


def test_composite_decodes_three_per_vertex_elements():
    layout = _desc(UI_COMPOSITE)["InputLayout"]
    assert layout["NumElements"] == 3
    assert _tuples(layout) == [
        ("POSITION", 0, "R32G32B32_FLOAT", 0, 0, "PER_VERTEX_DATA", 0),
        ("COLOR", 0, "R8G8B8A8_UNORM", 0, 12, "PER_VERTEX_DATA", 0),
        ("TEXCOORD", 0, "R32G32_FLOAT", 0, 16, "PER_VERTEX_DATA", 0),
    ]


def test_single_element_layout_decodes_without_a_count_field():
    layout = _desc(SINGLE_ELEMENT)["InputLayout"]
    assert _tuples(layout) == [
        ("POSITION", 0, "R32_UINT", 0, 0, "PER_INSTANCE_DATA", 1),
    ]


def test_empty_input_layout_reports_no_elements_rather_than_inventing_them():
    layout = _desc(EMPTY_LAYOUT)["InputLayout"]
    assert layout == {"NumElements": 0, "Elements": []}


def test_mesh_pipeline_reports_no_input_layout_at_all():
    desc = _desc(MESH_PIPELINE)
    assert desc["PipelineType"] == "Graphics"
    assert "InputLayout" not in desc
    assert "input_layout_note" in desc


def test_semantics_list_one_name_per_element_including_repeats():
    """The pre-decoder scraper collapsed ``TEXCOORD0``/``TEXCOORD1`` into a single
    ``TEXCOORD``; the derived list carries one entry per element."""
    assert _desc(UI_BATCHER)["InputLayoutSemantics"] == [
        "POSITION", "COLOR", "TEXCOORD", "TEXCOORD"]
    assert _desc(EMPTY_LAYOUT)["InputLayoutSemantics"] == []


def test_a_count_that_disagrees_with_the_walk_yields_no_layout():
    blob = bytearray(zlib.decompress(base64.b64decode(UI_BATCHER)))
    head = blob.index(b"\x0c\x00\x00\x00\x08\x00\x00\xfa")
    blob[head + 8] = 3
    desc = pd.decode_pipeline_desc(bytes(blob))
    assert "InputLayout" not in desc
    assert "input_layout_note" in desc


def test_a_broken_trailing_num_elements_yields_no_layout():
    blob = bytearray(zlib.decompress(base64.b64decode(UI_BATCHER)))
    head = blob.index(b"\x0c\x00\x00\x00\x08\x00\x00\xfa")
    # NumElements closes the record; corrupting it must reject the whole walk.
    trailer = blob.index(b"\x04\x00\x00\x00\x0d\x00\x00\x00", head)
    blob[trailer] = 5
    desc = pd.decode_pipeline_desc(bytes(blob))
    assert "InputLayout" not in desc


def test_an_unknown_dxgi_format_rejects_the_element():
    blob = bytearray(zlib.decompress(base64.b64decode(UI_BATCHER)))
    head = blob.index(b"\x0c\x00\x00\x00\x08\x00\x00\xfa")
    first = blob.index(b"POSITION\x00", head) + 9
    blob[first + 4:first + 8] = (999).to_bytes(4, "little")
    assert "InputLayout" not in pd.decode_pipeline_desc(bytes(blob))
