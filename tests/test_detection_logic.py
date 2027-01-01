import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import detection_logic as dl  # noqa: E402

A = (0, 0, 10, 10)      # 중심 (5, 5)
B_NEAR = (8, 0, 18, 10)  # 중심 (13, 5) → 거리 8
B_FAR = (200, 0, 210, 10)  # 중심 (205, 5) → 거리 200


def test_closest_pair_distance():
    assert dl.closest_pair_distance([A, B_NEAR]) == 8.0
    assert dl.closest_pair_distance([A]) is None
    assert dl.closest_pair_distance([]) is None


def test_is_close_pair_normalized_by_width():
    # 너비 640 * 0.15 = 96 → 거리 8은 True, 200은 False
    assert dl.is_close_pair([A, B_NEAR], frame_width=640) is True
    assert dl.is_close_pair([A, B_FAR], frame_width=640) is False
    # 해상도가 커지면 같은 비율 기준이 유지된다 (1400 * 0.15 = 210)
    assert dl.is_close_pair([A, B_FAR], frame_width=1400) is True
    assert dl.is_close_pair([A, B_NEAR], frame_width=0) is False


def test_thief_state_hysteresis():
    state = dl.ThiefState(on_frames=3, off_frames=2)
    assert [state.update(True) for _ in range(2)] == [False, False]
    assert state.update(True) is True        # 3연속 → ON
    assert state.update(False) is True       # 1회 미스 → 유지
    assert state.update(False) is False      # 2연속 미스 → OFF
    assert state.update(True) is False       # 다시 ON하려면 3연속 필요


def test_thief_state_requires_consecutive_hits():
    state = dl.ThiefState(on_frames=3, off_frames=2)
    assert state.update(True) is False
    assert state.update(True) is False
    assert state.update(False) is False      # 중단되면 카운터 리셋
    assert state.update(True) is False
    assert state.update(True) is False
