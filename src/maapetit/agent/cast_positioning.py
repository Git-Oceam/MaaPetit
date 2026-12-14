"""Per-cast positioning on the locked aiming camera. All distances are in 1280×720 pixels."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

from maapetit.agent.img_types import Frame

if TYPE_CHECKING:
    from maapetit.agent.coastal_vision import FishShadow


type Offset = tuple[float, float]
type Arc = tuple[Literal["red", "miss"], int, int]


def _in_range(hsv: Frame, low: tuple[int, int, int], high: tuple[int, int, int]) -> Frame:
    return cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))


def _bank(frame: Frame) -> Frame:
    # Measure change on the bank rather than following the animated water surface.
    # Exclude the character and HUD. Keep only a small mask between scans.
    hsv = cv2.cvtColor(frame[88:624:2, 120:1160:2], cv2.COLOR_BGR2HSV)
    land = _in_range(hsv, (8, 55, 23), (81, 255, 246))
    mask = cv2.morphologyEx(land, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask[102:228, 209:299] = 0
    return mask


def _still_bank(first: Frame, second: Frame) -> bool:
    area = cv2.countNonZero(first)
    if not 0.045 * first.size <= area <= 0.86 * first.size:
        return False
    changed = cv2.countNonZero(cv2.bitwise_xor(first, second))
    return changed <= max(288, 0.010 * min(area, first.size - area))


def _open_water(frame: Frame, x: int, y: int) -> bool:
    if not (38 <= x < 1242 and 110 <= y < 632):
        return False
    # A blue/teal patch is positive evidence only. Ambiguous lighting falls back
    # to ordinary centering. Allow the fish shadow and white dashes in the patch.
    hsv = cv2.cvtColor(frame[y - 31:y + 32, x - 31:x + 32], cv2.COLOR_BGR2HSV)
    water = _in_range(hsv, (76, 40, 16), (125, 255, 235))
    return cv2.countNonZero(water) >= 0.88 * water.size


@dataclass
class _Sample:
    time: float
    fish: FishShadow
    bank: Frame
    velocity: Offset | None = None


class CastTrack:
    """Estimate a short lead from consecutive, unambiguous live detections."""

    def __init__(self) -> None:
        self._last: _Sample | None = None

    def reset(self) -> None:
        self._last = None

    def observe(
        self, frame: Frame, now: float, hits: list[FishShadow], x: float, y: float, gold: bool,
    ) -> Offset:
        previous, self._last = self._last, None
        # Require the selected center to be present in this very scan. A retained
        # target during a miss, a grade change or overlapping fish breaks the track.
        local = [f for f in hits if math.hypot(f.cx - x, f.cy - y) < 58]
        if len(local) != 1 or frame.shape != (720, 1280, 3):
            return 0.0, 0.0
        fish = local[0]
        span = max(fish.box[2:])
        if (fish.cx, fish.cy, fish.is_gold) != (x, y, gold) or span < 20:
            return 0.0, 0.0
        current = self._last = _Sample(now, fish, _bank(frame))
        if previous is None or previous.fish.is_gold != gold:
            return 0.0, 0.0
        dt = now - previous.time
        old = previous.fish
        dx, dy = x - old.cx, y - old.cy
        distance = math.hypot(dx, dy)
        old_span = max(old.box[2:])
        if (
            not 0.060 <= dt <= 0.36
            or not max(4.5, dt * 25) <= distance <= min(46.0, dt * 195)
            or max(span, old_span) > 1.40 * min(span, old_span)
            or any(f is not fish and math.hypot(f.cx - old.cx, f.cy - old.cy) < distance + 38 for f in hits)
            or not _still_bank(previous.bank, current.bank)
        ):
            return 0.0, 0.0

        vx, vy = current.velocity = (dx / dt, dy / dt)
        if previous.velocity is None:
            # Two samples suffice only for high-confidence detections.
            if any(f.source not in ("ai_fish", "ai_gold") or f.peak_contrast < 44 for f in (fish, old)):
                return 0.0, 0.0
            cap = 6.0
        else:
            px, py = previous.velocity
            if vx * px + vy * py < 0.65 * math.hypot(vx, vy) * math.hypot(px, py):
                return 0.0, 0.0
            vx, vy = 0.64 * vx + 0.36 * px, 0.64 * vy + 0.36 * py
            cap = 12.0
        speed = math.hypot(vx, vy)
        scale = min(cap, 0.15 * min(span, old_span), speed * 0.12, distance * 1.15) / speed
        sx, sy = vx * scale, vy * scale
        if not _open_water(frame, round(x + sx), round(y + sy)):
            current.velocity = None
            return 0.0, 0.0
        return sx, sy


def _arc_dots(mask: Frame, *, white: bool) -> list[Offset]:
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    # Bound work on highly textured frames and skip the background label.
    if count > 512:
        return []
    w, h, area = stats[1:, 2:].T
    keep = (
        (w >= (4 if white else 3)) & (w <= 14) & (h >= 3) & (h <= (11 if white else 14))
        & (area >= (11 if white else 8)) & (area <= 82)
    )
    points = centers[1:][keep]
    if len(points) > 130:
        return []
    return [(float(x), float(y)) for x, y in points]


def _red_arc(frame: Frame) -> Arc | None:
    # The starting red ring can be partly hidden as the camera settles.
    b, g, r = cv2.split(frame[180:565, 150:1130])
    red = ((r >= 138) & (cv2.subtract(r, g) >= 60)
           & (cv2.subtract(r, b) >= 60) & (cv2.absdiff(b, g) <= 53))
    core = np.s_[41:108, 444:535]
    strong = red[core] & (b[core] < 145) & (g[core] < 145) & (r[core] >= 154)
    dots = _arc_dots(strong.astype(np.uint8), white=False)
    for cy, radius in ((254, 23), (246, 21)):
        angles = []
        for x, y in dots:
            dx, dy = (x - 46) / 34, (y + 221 - cy) / radius
            if abs(math.hypot(dx, dy) - 1) < 0.155:
                angles.append(math.degrees(math.atan2(dy, dx)))
        if len(angles) >= 4:
            angles.sort()
            gaps = np.diff(angles, append=angles[0] + 360)
            if np.count_nonzero((gaps >= 15) & (gaps <= 39)) >= 3 and gaps.max() <= 292:
                return "red", 640, cy

    # Away from the initial position, require a center marker and six dashes
    # spanning both ends of the same half-ellipse. Accept either shore.
    count, _, stats, centers = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    if not 8 <= count <= 512:
        return None
    w, h, area = stats[1:, 2:].T
    points = centers[1:]
    marks = points[(area >= 64) & (area <= 225) & (w >= 7) & (w <= 18) & (h >= 8) & (h <= 18)]
    dashes = points[(area >= 8) & (area <= 80) & (w <= 14) & (h <= 14)]
    if not 6 <= len(dashes) <= 130 or len(marks) > 16:
        return None
    found: Arc | None = None
    for mx, my in marks:
        dx, dy = (dashes - (mx, my)).T
        ring = np.abs(np.hypot(dx / 31, dy / 24) - 1.0) < 0.19
        for sign in (1, -1):
            half = ring & (sign * dx >= -10)
            if (half.sum() >= 6 and (half & (dy < -12)).sum() >= 2 and (half & (dy > 12)).sum() >= 2
                    and np.any(half & (sign * dx >= 23) & (np.abs(dy) < 13))):
                if found is not None:
                    return None
                found = ("red", round(float(mx) + 150), round(float(my) + 180))
                break
    return found


def _white_arc(frame: Frame) -> Arc | None:
    # A bank can mask the bobber and lower half of the dashed ellipse. Require
    # its apex, at least four separate dashes on each side, and grass below.
    b, g, r = cv2.split(frame[220:590, 150:1130])
    bright = (b >= 143) & (g >= 136) & (r >= 105) & (cv2.absdiff(g, b) < 60)
    dots = _arc_dots(bright.astype(np.uint8), white=True)
    if len(dots) < 9:
        return None
    points = np.array(dots)
    angles = np.arange(-5, 6) * np.pi / 16
    shape = np.column_stack((np.sin(angles), 0.75 * (1 - np.cos(angles))))
    for apex in points[np.argsort(points[:, 1])]:
        local = points - apex
        if np.count_nonzero((abs(local[:, 0]) < 67) & (abs(local[:, 1] - 13) < 20)) < 9:
            continue
        for radius in (66, 61, 71):
            error = np.max(np.abs(local[None] - radius * shape[:, None]), axis=2)
            fit = error.min(axis=1) <= 5
            if fit[:5].sum() < 4 or fit[6:].sum() < 4 or len(np.unique(error.argmin(axis=1)[fit])) < 9:
                continue
            x, y = round(float(apex[0]) + 150), round(float(apex[1]) + 220 + 0.75 * radius)
            zone = cv2.cvtColor(frame[y - 54:y + 34, x - 48:x + 48], cv2.COLOR_BGR2HSV)
            grass = _in_range(zone, (26, 60, 20), (82, 255, 240))
            if grass[:17].mean() < 55 and grass[-25:].mean() > 175:
                return "miss", x, y
    return None


def partial_arc(frame: Frame) -> Arc | None:
    """Only locate a partial arc while the golden aiming HUD is visible."""
    if frame.shape != (720, 1280, 3):
        return None
    hud = cv2.cvtColor(frame[635:680, 1175:1255], cv2.COLOR_BGR2HSV)
    if cv2.countNonZero(_in_range(hud, (15, 70, 160), (38, 255, 255))) < 280:
        return None
    return _red_arc(frame) or _white_arc(frame)


def same_arc(first: Arc | None, second: Arc | None) -> bool:
    return (
        first is not None and second is not None and first[0] == second[0]
        and max(abs(first[1] - second[1]), abs(first[2] - second[2])) <= 12
    )
