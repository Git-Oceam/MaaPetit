"""八池录像中的便携餐食栏。只在本任务内补充 MaaPetit 的零值判定。"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
from maapetit.agent.food_vision import FoodStatus, FoodVision
from maapetit.agent.img_types import Frame


class PondFoodVision(FoodVision):
    def __init__(self):
        super().__init__()
        # 使用随版本分发的字形，轻微平滑以匹配窗口缩放后的抗锯齿边缘。
        self._soft_zero = (None if self._zero_shape is None else
                           cv2.GaussianBlur(self._zero_shape, (3, 3), .8))

    def _faint_zero(self, frame, key):
        """以 Z 为锚点，看橙字红绿通道差，避免水色、阴影和透明度干扰。"""
        if self._soft_zero is None or key is None:
            return False
        x, y = key
        region = frame[y - 45:y - 14, x - 85:x - 43]
        red = cv2.subtract(region[:, :, 2], region[:, :, 1])
        if cv2.countNonZero(cv2.inRange(red, 49, 255)) < 60:
            return False
        score = cv2.matchTemplate(red, self._soft_zero, cv2.TM_CCOEFF_NORMED)
        _, best, _, (dx, dy) = cv2.minMaxLoc(score)
        h, w = self._soft_zero.shape
        if best < .78 or abs(dx + w / 2 - 24) > 5 or abs(dy + h / 2 - 15) > 5:
            return False
        row = red[dy:dy + h]
        glyph = row[:, dx:dx + w]
        # 同行还有数字、中心实心或笔画太淡时不认作单独的 0。
        return bool(np.count_nonzero(row[:, max(0, dx - 10):dx] > 48) <= 10
                    and np.count_nonzero(row[:, dx + w:dx + w + 6] > 48) <= 10
                    and np.count_nonzero(glyph > 48) >= 60
                    and glyph[3*h//8:5*h//8, w//3:2*w//3].mean() < 25)

    def inspect(self, frame: Frame) -> FoodStatus:
        status, key = self._inspect_with_key(frame)
        if not status.hunger_zero and self._faint_zero(frame, key):
            return replace(status, hunger_zero=True)
        return status

    def refill_visible(self, frame: Frame) -> bool:
        """进食后须实际看到回升的浅色数值或亮起的弧形条。槽位消失不能算恢复。"""
        # beta.5 由原生检查器选择当前 HUD 的缩放模板，兼容旧版的单参数定位器。
        _, key = self._inspect_with_key(frame)
        if key is None:
            return False
        x, y = key
        band = frame[y - 44:y - 14, x - 90:x - 32]
        bright = cv2.inRange(band, (125, 180, 185), (255, 255, 255))
        digits = cv2.connectedComponentsWithStats(bright[:, :38])[2][1:]
        return cv2.countNonZero(bright[:, 40:]) >= 55 or any(
            4 <= w <= 16 and 11 <= h <= 21 and 35 <= area <= 185
            for _, _, w, h, area in digits
        )


def needs_food(status: FoodStatus, note: str = "") -> bool:
    return note == "tired" or status.low_stamina_toast or (status.hud_visible and status.hunger_zero)

