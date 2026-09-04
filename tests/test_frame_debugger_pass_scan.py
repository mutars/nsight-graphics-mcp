"""Tests for the pass grouping and depth-pre-pass classifier.

The RPC round trips are exercised live elsewhere; these pin the pure reduction
that turns per-draw ApiInspectorState rows into a pass table and a verdict.
The fixtures below are the shape actually observed in the GoWR control capture
(``GoWR_2026_07_09_18_45_07``): a 1-RT R16G16_FLOAT velocity pre-pass writing a
D32_FLOAT_S8X24_UINT target, then a 5-RT G-buffer re-testing it with EQUAL.
"""

from __future__ import annotations

from nsight_graphics_mcp.frame_debugger_rpc import (
    COMPARE_OP_EQUAL,
    COMPARE_OP_LESS_OR_EQUAL,
    classify_depth_prepass,
    group_passes,
)

DEPTH = {"target": 8, "name": "Resource_258009", "accessor": 3701, "misc": 258009,
         "view_format_id": 235}


def _row(event_index: int, *, rt_accessors: tuple[int, ...] = (), dsv: dict | None = DEPTH,
         depth_write: bool = True, compare_op: int = 2, depth_test: bool = True,
         ps_bound: bool = True) -> dict:
    return {
        "event_index": event_index,
        "rt_count": len(rt_accessors),
        "render_targets": [{"target": i, "name": f"Resource_{a}", "accessor": a,
                            "misc": a + 1000, "view_format_id": 110}
                           for i, a in enumerate(rt_accessors)],
        "dsv": dsv,
        "depth_test_enable": depth_test,
        "depth_write_enable": depth_write,
        "depth_compare_op": compare_op,
        "ps_bound": ps_bound,
        "shader_stages": [1, 7] if ps_bound else [1],
        "pipeline": {"accessor": 1, "misc": 2},
    }


def _gowr_rows() -> list[dict]:
    prepass = [_row(3944 + i * 6, rt_accessors=(44,)) for i in range(709)]
    gbuffer = [_row(8604 + i * 6, rt_accessors=(44, 45, 46, 47, 48),
                    depth_write=False, compare_op=COMPARE_OP_EQUAL) for i in range(709)]
    return prepass + gbuffer


def test_group_passes_collapses_consecutive_identical_bindings() -> None:
    passes = group_passes(_gowr_rows())
    assert len(passes) == 2
    assert passes[0]["draw_count"] == 709
    assert passes[0]["first_event"] == 3944
    assert passes[0]["rt_count"] == 1
    assert passes[1]["rt_count"] == 5
    assert passes[1]["depth_write_enable"] is False


def test_group_passes_splits_on_any_binding_change() -> None:
    rows = [_row(0, rt_accessors=(44,)), _row(1, rt_accessors=(44,)),
            _row(2, rt_accessors=(45,)), _row(3, rt_accessors=(45,), ps_bound=False)]
    assert [p["draw_count"] for p in group_passes(rows)] == [2, 1, 1]


def test_group_passes_skips_error_rows() -> None:
    rows = [_row(0, rt_accessors=(44,)), {"event_index": 1, "error": "timeout"},
            _row(2, rt_accessors=(44,))]
    passes = group_passes(rows)
    assert len(passes) == 1
    assert passes[0]["draw_count"] == 2


def test_classifies_the_gowr_prepass_with_high_confidence() -> None:
    verdict = classify_depth_prepass(group_passes(_gowr_rows()))
    assert verdict["has_depth_prepass"] is True
    assert verdict["confidence"] == "high"
    pair = verdict["pairs"][0]
    assert pair["prepass"]["first_event"] == 3944
    assert pair["consumer"]["rt_count"] == 5
    assert pair["prepass"]["dsv"]["accessor"] == pair["consumer"]["dsv"]["accessor"]


def test_non_strict_compare_consumer_is_medium_confidence() -> None:
    rows = ([_row(i, rt_accessors=()) for i in range(40)] +
            [_row(100 + i, rt_accessors=(44, 45), depth_write=False,
                  compare_op=COMPARE_OP_LESS_OR_EQUAL) for i in range(40)])
    verdict = classify_depth_prepass(group_passes(rows))
    assert verdict["has_depth_prepass"] is True
    assert verdict["confidence"] == "medium"


def test_lone_depth_writing_pass_is_not_a_prepass() -> None:
    rows = [_row(i, rt_accessors=(44, 45, 46)) for i in range(40)]
    verdict = classify_depth_prepass(group_passes(rows))
    assert verdict["has_depth_prepass"] is False
    assert verdict["confidence"] == "none"


def test_consumer_on_a_different_depth_texture_does_not_qualify() -> None:
    other = dict(DEPTH, accessor=9999, misc=9999)
    rows = ([_row(i, rt_accessors=(44,)) for i in range(40)] +
            [_row(100 + i, rt_accessors=(44, 45, 46), dsv=other, depth_write=False,
                  compare_op=COMPARE_OP_EQUAL) for i in range(40)])
    assert classify_depth_prepass(group_passes(rows))["has_depth_prepass"] is False


def test_short_passes_are_ignored_by_min_draws() -> None:
    rows = ([_row(i, rt_accessors=(44,)) for i in range(4)] +
            [_row(100 + i, rt_accessors=(44, 45), depth_write=False,
                  compare_op=COMPARE_OP_EQUAL) for i in range(4)])
    assert classify_depth_prepass(group_passes(rows))["has_depth_prepass"] is False
    assert classify_depth_prepass(group_passes(rows), min_draws=2)["has_depth_prepass"] is True


def test_depth_only_prepass_with_no_colour_targets_qualifies() -> None:
    rows = ([_row(i, rt_accessors=(), ps_bound=False) for i in range(40)] +
            [_row(100 + i, rt_accessors=(44, 45, 46), depth_write=False,
                  compare_op=COMPARE_OP_EQUAL) for i in range(40)])
    verdict = classify_depth_prepass(group_passes(rows))
    assert verdict["has_depth_prepass"] is True
    assert verdict["pairs"][0]["prepass"]["rt_count"] == 0
