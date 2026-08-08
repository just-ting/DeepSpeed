#!/usr/bin/env python3
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "third-party" / "DeepSpeed"))

from deepspeed.runtime.hs_offload.qbclerp import (
    build_qbclerp_schedule,
    qbclerp_runtime_rel_l2_anchors,
    qbclerp_segment_rel_l2,
    qbclerp_segment_rel_l2_matrix,
)


def one_to_zero(values):
    return [int(v) - 1 for v in values]


EXPECTED = {
    (3, 0): [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 32],
    (3, 1): [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 32],
    (3, 2): [1, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32],
    (3, 3): [1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 32],
    (3, 4): [1, 2, 3, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 32],
    (4, 0): [1, 5, 9, 13, 17, 21, 25, 29, 32],
    (4, 1): [1, 5, 9, 13, 17, 21, 25, 29, 32],
    (4, 2): [1, 2, 6, 10, 14, 18, 22, 26, 30, 32],
    (4, 3): [1, 2, 3, 7, 11, 15, 19, 23, 27, 31, 32],
    (4, 4): [1, 2, 3, 4, 8, 12, 16, 20, 24, 28, 32],
    (7, 0): [1, 8, 15, 22, 29, 32],
    (7, 1): [1, 8, 15, 22, 29, 32],
    (7, 2): [1, 2, 9, 16, 23, 30, 32],
    (7, 3): [1, 2, 3, 10, 17, 24, 31, 32],
    (7, 4): [1, 2, 3, 4, 11, 18, 25, 32],
}


def test_schedule():
    for (stride, prefix), expected_1idx in EXPECTED.items():
        anchors, segments = build_qbclerp_schedule(32, prefix, stride)
        expected = one_to_zero(expected_1idx)
        assert anchors == expected, (stride, prefix, anchors, expected)
        assert len(anchors) == len(set(anchors)), (stride, prefix, anchors)
        assert anchors[-1] == 31, (stride, prefix, anchors)
        for layer in range(prefix):
            assert layer in anchors, (stride, prefix, layer, anchors)
        expected_segments = [
            (left, right)
            for left, right in zip(anchors[:-1], anchors[1:])
            if right - left >= 2
        ]
        assert segments == expected_segments, (stride, prefix, segments, expected_segments)
        assert len(segments) == sum(1 for left, right in zip(anchors[:-1], anchors[1:]) if right - left >= 2)


def _scalar_hidden(values):
    return [torch.tensor([[[float(v)]]], dtype=torch.float16) for v in values]


def test_runtime_rel_l2_linear_path_uses_endpoints():
    anchors = qbclerp_runtime_rel_l2_anchors(
        _scalar_hidden([0, 1, 2, 3, 4, 5]),
        n_mult=3,
        budget_pct=70,
        outlier_pct=99,
        force_prefix_layers=0,
    )
    assert anchors == [0, 5]


def test_runtime_rel_l2_segment_score_uses_worst_inner_layer():
    # layer 1 has a tiny reference norm and a large reconstruction error;
    # global rel-L2 would be diluted by layer 2's much larger reference norm.
    score = qbclerp_segment_rel_l2(_scalar_hidden([0, 1, 100, 3]), 0, 3)
    assert score > 40.0


def test_segment_rel_l2_matrix_matches_segment_scores():
    hidden = _scalar_hidden([0, 1, 100, 3])
    payload = qbclerp_segment_rel_l2_matrix(hidden, n_mult=3, budget_pct=70, outlier_pct=99)
    matrix = payload["matrix"]
    records = payload["records"]
    calibration = payload["calibration"]

    assert payload["num_layers"] == 4
    assert matrix[0][0] is None
    assert matrix[0][1] == 0.0
    assert matrix[0][3] == qbclerp_segment_rel_l2(hidden, 0, 3)
    assert len(records) == 6
    assert calibration["target_gap"] == 3
    assert calibration["window_errors"][0]["start_layer"] == 0
    assert calibration["window_errors"][0]["end_layer"] == 3


def test_runtime_rel_l2_splits_high_error_gap():
    linear_anchors = qbclerp_runtime_rel_l2_anchors(
        _scalar_hidden([0, 1, 2, 3, 4, 5, 6, 7]),
        n_mult=2,
        budget_pct=70,
        outlier_pct=99,
        force_prefix_layers=0,
    )
    jump_anchors = qbclerp_runtime_rel_l2_anchors(
        _scalar_hidden([0, 1, 2, 3, 100, 101, 102, 103]),
        n_mult=2,
        budget_pct=70,
        outlier_pct=99,
        force_prefix_layers=0,
    )
    assert linear_anchors == [0, 7]
    assert len(jump_anchors) > len(linear_anchors)
    assert 3 in jump_anchors


def test_runtime_rel_l2_force_prefix_pins_layers():
    anchors = qbclerp_runtime_rel_l2_anchors(
        _scalar_hidden([0, 1, 2, 3, 4, 5]),
        n_mult=3,
        budget_pct=70,
        outlier_pct=99,
        force_prefix_layers=3,
    )
    assert anchors[:3] == [0, 1, 2]
    assert anchors[-1] == 5


if __name__ == "__main__":
    test_schedule()
    test_runtime_rel_l2_linear_path_uses_endpoints()
    test_runtime_rel_l2_segment_score_uses_worst_inner_layer()
    test_segment_rel_l2_matrix_matches_segment_scores()
    test_runtime_rel_l2_splits_high_error_gap()
    test_runtime_rel_l2_force_prefix_pins_layers()
    print("QBCLERP schedule tests passed")
