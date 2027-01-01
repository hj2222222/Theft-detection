"""절도 판정 순수 로직 (T2) — cv2/torch 없이 단위 테스트 가능.

- 거리 임계값은 프레임 너비 대비 비율로 정규화한다 (해상도 무관).
- 히스테리시스: N프레임 연속 조건 충족 시 켜지고, M프레임 연속 미충족 시 꺼진다.
"""
import math


def box_center(box):
    xmin, ymin, xmax, ymax = box
    return ((xmin + xmax) / 2.0, (ymin + ymax) / 2.0)


def closest_pair_distance(boxes):
    """박스 쌍 중 중심 거리가 가장 작은 값. 박스가 2개 미만이면 None."""
    if len(boxes) < 2:
        return None
    best = None
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            xi, yi = box_center(boxes[i])
            xj, yj = box_center(boxes[j])
            d = math.hypot(xj - xi, yj - yi)
            if best is None or d < best:
                best = d
    return best


def is_close_pair(boxes, frame_width, threshold_ratio=0.15):
    """가장 가까운 쌍의 중심 거리가 프레임 너비 * 비율 이내면 True."""
    if not frame_width:
        return False
    d = closest_pair_distance(boxes)
    return d is not None and d <= frame_width * threshold_ratio


class ThiefState:
    """N프레임 연속 조건 → ON, M프레임 연속 미충족 → OFF (깜빡임 방지)."""

    def __init__(self, on_frames=3, off_frames=10):
        if on_frames < 1 or off_frames < 1:
            raise ValueError("on_frames/off_frames는 1 이상이어야 합니다")
        self.on_frames = on_frames
        self.off_frames = off_frames
        self.active = False
        self._hit_streak = 0
        self._miss_streak = 0

    def update(self, condition: bool) -> bool:
        if condition:
            self._hit_streak += 1
            self._miss_streak = 0
            if not self.active and self._hit_streak >= self.on_frames:
                self.active = True
        else:
            self._miss_streak += 1
            self._hit_streak = 0
            if self.active and self._miss_streak >= self.off_frames:
                self.active = False
        return self.active
