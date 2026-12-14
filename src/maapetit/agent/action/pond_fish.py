"""八池专用的单竿动作。调用方负责选鱼、停步与每竿结束后重新定位。"""
from __future__ import annotations

import math
import time
from inspect import signature
from typing import Callable, Literal

import cv2
import numpy as np

from maapetit.agent import fishing_shared as fs
from maapetit.agent import fishing_vision as fv
from maapetit.agent.coastal_vision import (
    CastReticle, CoastalVision, FishShadow, aim_and_cast_reticle, match_fish_shadow,
)
from maapetit.agent.daily.exploration import DialogueDetector
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.food_vision import VK_Z
from maapetit.agent.game_view import DisplayProfile
from maapetit.agent.img_types import Frame
from maapetit.agent.navigation.controller import relative_camera
from maapetit.agent.network_recovery import detect_network_disconnect_modal
from maapetit.agent.task_control import task_time
from .pond_food import PondFoodVision, needs_food
from .pond_logic import is_school, pond_mask
from .pond_aim import PondAim
from .pond_bank import _rear_lip

# beta.3 与未装扩展的副本继续用原版复核。仅鱼塘默认策略启用跟随。
_FOLLOW_READY = "refine_release" in signature(aim_and_cast_reticle).parameters
_DIRECT_READY = "direct_first_move" in signature(aim_and_cast_reticle).parameters


def _direct_approach(strategy):
    # beta.4 只在切镜后已重新匹配、距离大于 75 px 时进行首段直达。
    # 自定义鱼塘跟随最新中心并复核白圈。用户手动指定的其它策略遵循原版。
    return _DIRECT_READY and (strategy is None or getattr(strategy, "direct_first_move", False))


Result = Literal["done", "timeout", "skip", "recover", "stop"]
# 从确认抛竿开始算。给鱼试探浮漂留出时间，出现正式咬钩图标立即提竿。
SCHOOL_WAIT_S = 10.0
SINGLE_WAIT_S = 11.5
PROBE_GRACE_S = 2.0
Log = Callable[[str], None]
Detector = Callable[[Frame], list[FishShadow]]
_TIRED = (*fv.NO_STAMINA_KEYWORDS, "没有力气", "没力气", "力气不足",
          "体力不足", "饱腹度不足", "饱食度不足", "饱和度不足")
_BLOCKED = (
    *fv.MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS,
    "背包已满", "背包满了", "背包空间不足", "背包容量不足", "背包没有空间",
    "背包放不下", "背包不足", "物品栏已满", "没有足够的背包空间", "inventoryfull",
)


def make_pre_eat_ready_fn(vision, *, dialogue_detector):
    """好友星星的弱提示会命中日光下的黄草。额外核对下方文字和正常游戏 HUD。"""
    base = fv.make_pre_eat_ready_fn(vision, dialogue_detector=dialogue_detector,
                                    check_call_popup=False)
    def ready(frame):
        if not base(frame) or fv.detect_incoming_call_popup(frame) is not None:
            return False
        if not fv.has_fishing_blocking_popup_cue(frame):
            return True
        if fv.has_fishing_guide_popup(frame) or fv.detect_friend_summary_popup(frame) is not None:
            return False
        x, y, w, h = fv.FRIENDSHIP_PROMPT_ROI
        def bright(roi):
            return cv2.countNonZero(cv2.inRange(roi, (175, 175, 175), (255, 255, 255)))
        return (bright(frame[y:y+h, x:x+w]) < 90 and bright(frame[:90, 780:1270]) > 500
                and vision.is_tool_visible(frame) and vision.is_fishing_rod_equipped(frame))
    return ready if base else None


class _OneLift:
    """原版取消瞄准时也可能尝试收回误抛的一竿。与正常提竿共享一次点击预算。"""

    def __init__(self, adapter):
        self._adapter = adapter
        self.used = False

    def __getattr__(self, name):
        return getattr(self._adapter, name)

    def click_mouse(self, button, seconds=.05):
        if self.used or button != 0:
            return False
        self.used = True
        return self._adapter.click_mouse(0, seconds=seconds)


def _red_center(frame):
    """根据游戏里观察到的两种红色虚线弧，估计当前不可抛竿的落点。"""
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[1] != 1280 or frame.shape[0] < 565:
        return None
    roi = frame[180:565, 435:1080]
    b, g, r = cv2.split(roi)
    red = ((r >= 138) & (cv2.subtract(r, g) >= 60) &
           (cv2.subtract(r, b) >= 60) & (cv2.absdiff(b, g) <= 53))
    # 正向持竿的初始红圈在 (640,254) 附近，半轴约 34×23。
    # 树冠可能只露出上沿或右弧。把候选点换算到椭圆上，至少四段
    # 虚线且其中三组间隔与实机点距相符。只将其作为不可抛竿的红圈。
    core = np.s_[41:108, 159:250]
    dots = red[core] & (b[core] < 145) & (g[core] < 145) & (r[core] >= 154)
    _, _, pieces, positions = cv2.connectedComponentsWithStats(dots.astype(np.uint8))
    w, h, area = pieces[:, 2:].T
    # 镜头切进瞄准的最初几帧，花树右侧的红弧比稳定位置高约 6～10px。
    for center_y, radius in ((254, 23), (246, 21)):
        dx, dy = (positions[:, 0]-46)/34, (positions[:, 1]+221-center_y)/radius
        match = ((np.abs(np.hypot(dx,dy)-1) < .155) & (area >= 9) & (area <= 82)
                 & (w >= 3) & (w <= 14) & (h >= 3) & (h <= 14))
        if np.count_nonzero(match) >= 4:
            angles = np.sort(np.rad2deg(np.arctan2(dy[match], dx[match])))
            gaps = np.diff(angles, append=angles[0]+360)
            if np.sum((gaps >= 15) & (gaps <= 39)) >= 3 and np.max(gaps) <= 292:
                return (640, center_y)
    # 右岸仅露出连续四个红点时，按 01:28:43 的实机弧度找圆心。
    # 同时要求弧线左侧为草地、右侧为水。外层还须在连续两帧确认位置。
    if _aiming_hud(frame):
        _,_,pieces,centers=cv2.connectedComponentsWithStats(red[:,155:345].astype(np.uint8))
        w,h,area=pieces[:,2:].T
        dots=centers[(area>=11)&(area<=55)&(w>=3)&(w<=10)&(h>=3)&(h<=10)]
        if 4<=len(dots)<=32:
            pattern=np.array([(0,0),(6,8),(7,17),(3,25)])
            for first in dots:
                err=np.abs(dots[None]-(first+pattern)[:,None]).max(axis=2).min(axis=1)
                if np.max(err)>3.4:
                    continue
                x,y=round(first[0]+590),round(first[1]+193)
                side=cv2.cvtColor(frame[y-22:y+22,x-34:x+52],cv2.COLOR_BGR2HSV)
                dry=cv2.inRange(side[:,:23],(26,50,20),(79,255,228))
                wet=cv2.inRange(side[:,53:],(66,45,20),(115,255,205))
                if dry.mean()>165 and wet.mean()>168:
                    return x-26,y
    if np.count_nonzero(red) < 100:
        return None
    _, _, stats, centers = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    w, h, area = stats[:, 2:].T
    dots = centers[(area >= 8) & (area <= 80) & (w <= 14) & (h <= 14)]
    if not 6 <= len(dots) <= 130:
        return None
    # 树后移出的红圈可能被竖岸挡住左侧，右边相邻两段虚线也会粘在一起。
    # 用中心红标和右半椭圆的上、下、右三段共同定位，忽略单个连通块的长短。
    marks = centers[(area >= 64) & (area <= 225) & (w >= 7) & (w <= 18)
                    & (h >= 8) & (h <= 18)]
    for mx, my in marks:
        if not (190 <= mx <= 510 and 46 <= my <= 352):
            continue
        x, y = (dots - (mx, my)).T
        arc = (x >= -10) & (np.abs(np.hypot(x / 31, y / 24) - 1.) < .19)
        if (arc.sum() >= 6 and np.count_nonzero(arc & (y < -12)) >= 2
                and np.count_nonzero(arc & (y > 12)) >= 2
                and np.any(arc & (x >= 23) & (np.abs(y) < 13))):
            return (round(mx+435), round(my+180))
    # 以弧顶为基准，右半圈约 25×48px，至少六处命中并横跨上下两端。
    shape = np.array([(0,0),(11,4),(19,10),(24,19),(24,29),(19,38),(11,44),(0,48)])
    for dot in dots:
        near = np.abs(dots[None] - (dot + shape)[:,None]).max(axis=2).min(axis=1) <= 5
        if near.sum() >= 6 and near[3:5].any() and near[-2:].any():
            return (round(dot[0]+435), round(dot[1]+180+24))
    return None


def _clipped_red_ring(frame):
    return _red_center(frame) is not None


def _aiming_hud(frame):
    """瞄准时右下角的鱼竿发出金光。延迟切回普通工具栏时不能再驱动镜头。"""
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[0] < 680 or frame.shape[1] != 1280:
        return False
    zone = cv2.cvtColor(frame[635:680, 1175:1255], cv2.COLOR_BGR2HSV)
    return cv2.countNonZero(cv2.inRange(zone, (15, 70, 160), (38, 255, 255))) >= 280


def _canopy_over_reticle(frame):
    """初始红圈整个被花树挡住。检查预期圈内的树叶、周围花瓣及右侧水面。"""
    if not _aiming_hud(frame):
        return False
    crown = cv2.cvtColor(frame[155:349, 442:692], cv2.COLOR_BGR2HSV)
    petals = cv2.inRange(crown, (145, 42, 125), (179, 212, 255))
    center = np.s_[63:137, 159:238]
    leaves = cv2.inRange(crown[center], (34, 74, 33), (69, 255, 210))
    side = cv2.cvtColor(frame[328:501, 805:1005], cv2.COLOR_BGR2HSV)
    # 夜间花瓣偏紫、叶片偏青。要求侧面有大块深水，且圈内同时有花和叶。
    if cv2.inRange(side, (76, 148, 24), (109, 255, 128)).mean() >= 150:
        purple = cv2.inRange(crown, (121, 53, 98), (174, 227, 255))
        green = cv2.inRange(crown[center], (34, 70, 30), (93, 255, 216))
        if (purple.mean() >= 28 and purple[center].mean() >= 18 and green.mean() >= 112
                and cv2.bitwise_or(purple[center], green).mean() >= 166):
            return True
    # 午后水面与树叶色相重叠。必须是花叶遮住中心且目标侧有大块同池水面，
    # 才允许原有的三帧遮挡复查。此处不能产生可抛竿的命中信号。
    # 暖光下花瓣色相会从 179 跨过红色零点，两个区间合并后仅用于遮挡复查。
    warm_petals = petals | cv2.inRange(crown, (0,42,125), (12,212,255))
    if (warm_petals.mean() >= 25 and warm_petals[center].mean() >= 16 and leaves.mean() >= 67
            and cv2.bitwise_or(leaves, warm_petals[center]).mean() >= 180
            and cv2.inRange(side, (31, 44, 24), (64, 185, 141)).mean() >= 190):
        mask = pond_mask(frame)
        if mask is not None and mask[328:501, 805:1005].mean() >= 210:
            return True
    if petals.mean() < 7 or petals[center].mean() < 4:
        return False
    # 正面花朵可能遮去四分之一的叶片。花瓣和叶片都覆盖准星时合并统计，
    # 仍要求有连续的绿叶证据，避免把孤立的粉色图标当作树冠。
    if leaves.mean() < 98 or (leaves.mean() < 146
                              and cv2.bitwise_or(leaves, petals[center]).mean() < 162):
        return False
    return cv2.inRange(side, (51, 48, 24), (109, 199, 193)).mean() >= 175


def _white_arc_center(frame):
    """隔埂遮住浮漂时，按上半圈白色虚线估算位置。此证据永远不能代表命中。"""
    if frame is None or frame.shape != (720, 1280, 3):
        return None
    roi = frame[220:590, 470:1130]
    b, g, r = cv2.split(roi)
    bright = ((b >= 143) & (g >= 136) & (r >= 105) & (cv2.absdiff(g,b) < 60))
    _, _, pieces, centers = cv2.connectedComponentsWithStats(bright.astype(np.uint8))
    w, h, a = pieces[:, 2:].T
    dots = centers[(w >= 4) & (w <= 13) & (h >= 3) & (h <= 11) & (a >= 11) & (a <= 78)]
    if not 9 <= len(dots) <= 80:
        return None
    # 检查弧顶两侧各五段的间隔与弯曲方向，排除水平虚线、涟漪和单个图标。
    angles = np.arange(-5, 6)*np.pi/16
    shape = np.column_stack((np.sin(angles), .75*(1-np.cos(angles))))
    for apex in dots[np.argsort(dots[:, 1])]:
        local = dots-apex
        if np.count_nonzero((abs(local[:, 0]) < 67) & (abs(local[:, 1]-13) < 20)) < 9:
            continue
        for radius in (66, 61, 71):
            error = np.max(np.abs(local[None] - radius*shape[:, None]), axis=2)
            fit = error.min(axis=1) <= 5
            if fit.sum() < 9 or fit[:5].sum() < 4 or fit[6:].sum() < 4:
                continue
            x, y = round(apex[0]+470), round(apex[1]+220+.75*radius)
            zone = cv2.cvtColor(frame[y-54:y+34, x-48:x+48], cv2.COLOR_BGR2HSV)
            grass = cv2.inRange(zone, (26, 60, 20), (82, 255, 240))
            if grass[:17].mean() < 55 and grass[-25:].mean() > 175:
                return x, y
    return None


class PondCastVision(CoastalVision):
    """补充被遮挡的准星位置。白色实线命中判定始终沿用原版。"""

    def __init__(self, rod):
        super().__init__()
        self.rod = rod
        self.last_red = None
        self.last_arc = None
        self.seen_hit = False
        self.extra_arc = 0
        self.extra_red = 0

    def detect_cast_reticle(self, bgr, *, hint_xy=None, vertical_scale=1.0):
        ret = super().detect_cast_reticle(bgr, hint_xy=hint_xy, vertical_scale=vertical_scale)
        if ret is not None and ret.state == "hit":
            self.seen_hit = True
        if ret is not None or not _aiming_hud(bgr) or self.rod.is_tool_visible(bgr):
            self.last_red = self.last_arc = None
            return ret
        center = _red_center(bgr)
        prev, self.last_red = self.last_red, center
        if center is None:
            arc = _white_arc_center(bgr)
            old, self.last_arc = self.last_arc, arc
            if old is not None and arc is not None and max(abs(a-b) for a,b in zip(old,arc)) <= 12:
                self.extra_arc += 1
                return CastReticle(state="miss", cx=arc[0], cy=arc[1], score=0.,
                                   coverage=0., transitions=30, inner_bright=0)
            return None
        self.last_arc = None
        if prev is None or max(abs(a-b) for a,b in zip(prev,center)) > 12:
            return None
        self.extra_red += 1
        return CastReticle(state="red", cx=center[0], cy=center[1], score=0.,
                           coverage=0., transitions=0, inner_bright=0)


def _reveal_reticle(runtime, adapter, vision, target, log, *, coastal=None, rear=None):
    """左键已按住且游戏已进入瞄准，但花树遮住初始落点时，将落点移向右侧池面。

    只在初次找到准星之前试探。直到后续原版闭环重新确认实线才允许正常抛竿。
    """
    missing = nudged = 0
    seen = False
    def blocked_below(frame):
        # 只有抛前已验证横向草埂、按下左键后草埂又明显上移时才允许向水面拉回。
        if rear is None or not 736<=target.cx<=1100 or not 380<=target.cy<=588:
            return False
        lip = _rear_lip(frame)
        return lip is not None and 376<=lip<=min(495, rear-44)
    def observe(frame, reticle):
        nonlocal missing, seen, nudged
        if reticle is not None:
            seen = True
            return
        if seen or nudged >= 2 or runtime.stopped or target.cx < 700 or not adapter.foreground():
            return
        if vision.is_tool_visible(frame) or not _aiming_hud(frame):
            missing = 0
            return
        below = blocked_below(frame)
        clipped = not below and _clipped_red_ring(frame)
        hidden = not (below or clipped) and nudged == 0 and target.cx >= 760 and _canopy_over_reticle(frame)
        if not (below or clipped or hidden):
            missing = 0
            return
        missing += 1
        if (hidden and missing < 3) or (not hidden and missing not in (2, 4)):
            return
        adapter.check()
        latest = runtime.capture()
        if (runtime.stopped or not adapter.foreground() or not _aiming_hud(latest)
                or vision.is_tool_visible(latest)
                or not (blocked_below(latest) if below else
                        _canopy_over_reticle(latest) if hidden else _clipped_red_ring(latest))):
            missing = 0
            return
        # 取景时树冠还在，正常准星可能已经露出。只查原版模板，不把这张
        # 额外采样计入补认次数，也不能用它代替原版抛竿前的复核。
        if coastal is not None and CoastalVision.detect_cast_reticle(
                coastal, latest, vertical_scale=runtime.capture_vertical_scale) is not None:
            missing = 0
            return
        if runtime.stopped or not adapter.foreground():
            return
        adapter.check()
        nudged += 1
        if below:
            if relative_camera(runtime.controller, 0, -370 if nudged==1 else -240, humanize=False):
                log("横埂挡住初始准星，向池内拉回并复核白圈。",detail=True)
            return
        # 中画质第一段小幅移动经常仍把准星留在草地，只露出 4 个红点。
        dx = int(min(820, max(360, (target.cx-640)*3.05))) if nudged==1 else 310
        if relative_camera(runtime.controller, dx, 0, humanize=False):
            log("花树遮住初始落点，向右侧水面移动准星并重新识别。" if hidden
                else "发现红色落点弧线，向池内移动落点再复核。")
    return observe


def _notice(runtime: Runtime, frame: Frame) -> str:
    text = "".join(h.text for h in runtime.ocr(roi=(145, 82, 990, 465), frame=frame))
    text = "".join(text.lower().split())
    if any(k in text for k in _BLOCKED):
        return "blocked"
    return "tired" if any("".join(k.split()) in text for k in _TIRED) else ""


def _eat(runtime, vision, food, dialogue, log: Log) -> Result:
    """仅发一次 Z。确认框、动作未结束和数值不明时都不代点或补按。"""
    adapter = runtime._foreground_input()
    adapter.release()
    if not getattr(runtime, "_pond_auto_eat", True):
        runtime._pond_reason = "体力不足，自动进食已关闭"
        log(runtime._pond_reason + "，已停步。")
        return "stop"
    ready = make_pre_eat_ready_fn(vision, dialogue_detector=dialogue)
    if not ready or not food.ready:
        log("无法确认鱼竿和餐食栏，已停止。")
        return "stop"

    def available(img):
        return vision.is_fishing_rod_equipped(img) and ready(img)

    now = task_time.monotonic
    deadline = now() + 3.0
    low = clear = 0
    # 收竿和工具失败时都可能先显示 0，再恢复空闲。连续检查，丢帧时重新计数。
    while not runtime.stopped and now() < deadline:
        runtime.sleep(.10)
        if runtime.stopped or not adapter.foreground():
            return "stop"
        frame = runtime.capture()
        status = food.inspect(frame)
        if not available(frame) or not status.hud_visible:
            low = clear = 0
            continue
        note = _notice(runtime, frame)
        if note == "blocked":
            log("背包已满或联机生机耗尽，停止补食。")
            return "stop"
        if not needs_food(status, note):
            low = 0
            clear = clear + 1 if food.refill_visible(frame) else 0
            if clear >= 2:
                log("体力已回升，跳过本次进食。")
                return "skip"
            continue
        clear = 0
        if not status.food_configured:
            log("便携餐食栏为空，已停止。")
            return "stop"
        low += 1
        if low < 2:
            continue
        if now() - getattr(runtime, "_pond_last_meal", -1e9) < 10:
            log("刚补过食物又提示无力，停止以免重复消耗。")
            return "stop"
        was_lit = food.refill_visible(frame)
        break
    else:
        if not runtime.stopped:
            log("未能连续确认鱼竿空闲、体力不足和餐食栏，停止。")
        return "stop"

    if runtime.stopped or not adapter.foreground():
        return "stop"
    adapter.check()
    if not runtime.press_key(VK_Z, post_delay=0.0):
        log("未能发送 Z，已停止。")
        return "stop"
    runtime._pond_last_meal = now()
    log("已按一次 Z，等待体力回升及鱼竿空闲。")
    deadline = runtime._pond_last_meal + 5.
    saw_animation = False
    recovered = 0
    while not runtime.stopped and now() < deadline:
        runtime.sleep(.10)
        if runtime.stopped or not adapter.foreground():
            return "stop"
        frame = runtime.capture()
        status = food.inspect(frame)
        if not available(frame):
            saw_animation |= status.hud_visible and not fv.is_idle_hud(vision, frame)
            recovered = 0
            continue
        # 手动样本里 Tab 在体力条亮起前就会返回。无力提示淡出也不足以证明吃到了。
        if (not status.hud_visible or needs_food(status) or not food.refill_visible(frame)
                or (was_lit and not saw_animation)):
            recovered = 0
            continue
        recovered += 1
        if recovered >= 2:
            note = _notice(runtime, frame)
            if note == "blocked":
                log("背包已满或联机生机耗尽，停止巡钓。")
                return "stop"
            if note == "tired":
                recovered = 0
                continue
            if stats := getattr(runtime, "_pond_stats", None):
                stats.meal()
            log("体力已恢复，重新观察鱼池。")
            return "skip"
    if not runtime.stopped:
        log("进食后未确认体力回升和鱼竿空闲，停止。请检查餐食、冷却或确认框。")
    return "stop"


def _gain_candidate(frame):
    """只缓存已有提竿画面。暗树影会让原生提示条的背景亮度检查失效。"""
    if frame.shape != (720,1280,3):
        return False
    hsv = cv2.cvtColor(frame[396:426,68:220],cv2.COLOR_BGR2HSV)
    text = cv2.inRange(hsv,(0,0,206),(179,54,255))
    if not (115<=cv2.countNonZero(text)<=1580 and cv2.countNonZero(text[:,:60])>=65):
        return False
    badge = cv2.cvtColor(frame[390:432,22:64],cv2.COLOR_BGR2GRAY)
    return cv2.countNonZero(cv2.Canny(badge,50,140)) >= 110


def _verify_gain(runtime, frames):
    """原生不足两次时才复查，必须在不同时间的两帧中读到同一个完整图鉴名。"""
    if len(frames)<2:
        return None
    roi=fv.CATCH_TOAST_ROI
    names=[]
    for image in (frames[0], frames[-1]):
        hits=runtime.ocr(roi=roi,frame=image)
        labels=fv.filter_catch_ocr_hits(hits,roi=roi,min_score=.84)
        if len(labels)!=1 or labels[0] not in fv.ALL_KNOWN_FISH_NAMES:
            return None
        names.append(labels[0])
    return names[0] if names[0]==names[1] else None


def _settle(runtime, vision, food, dialogue, log: Log, result: Result,
            *, first_frame=None, after_bite=False) -> Result:
    """每竿只记录一次。只接受咬钩后的获得提示或新鱼展示，空竿不计渔获。"""
    start = task_time.monotonic()
    deadline = start + (25 if after_bite else 12)
    profile = getattr(runtime,"_pond_cost",None)
    stats = getattr(runtime, "_pond_stats", None)
    toasts = []
    toast_hits = 0
    gain_frames = []
    idle_frames = 0
    next_scan = 0.0
    while not runtime.stopped and task_time.monotonic() < deadline:
        if first_frame is None:
            # 提竿动画仍按原间隔观察。已看到空闲界面且渔获提示齐全时加快余下两次确认。
            confirmed = idle_frames and (not after_bite or toast_hits >= 2)
            runtime.sleep(.020 if confirmed else (.065 if after_bite and toast_hits>=2 else .14))
            frame = runtime.capture()
        else:
            frame, first_frame = first_frame, None
        captured = time.monotonic()
        if after_bite and toast_hits<2 and _gain_candidate(frame):
            gain_frames.append(frame)
            del gain_frames[:-3]
        if after_bite and (score := fv.score_catch_toast_frame(frame)) > 0:
            toast_hits += 1
            if stats:
                toasts.append((score, frame))
                toasts.sort(key=lambda item: item[0], reverse=True)
                del toasts[3:]
        hit = dialogue.detect(frame)
        idle = fv.is_idle_hud(vision, frame)
        idle_frames = idle_frames + 1 if idle else 0
        if profile is not None and idle_frames == 1:
            profile["hud_ms"] = round((task_time.monotonic()-start)*1000)
        if hit or idle_frames >= 3 or task_time.monotonic() >= next_scan:
            if (not idle and task_time.monotonic()-start > 6
                    and getattr(runtime, "_pond_network", None) is not None
                    and detect_network_disconnect_modal(runtime, frame, require_visual_hint=True)):
                log("收竿后识别到断线提示，先松键再复查连接状态。")
                return "recover"
            note = _notice(runtime, frame)
            if note == "blocked":
                log("检测到背包已满或联机生机值耗尽，停止巡钓。")
                return "stop"
            next_scan = task_time.monotonic() + .65
            if hit:
                if not after_bite or hit.kind == "choice":
                    log("出现未预期的对话或选项，停止等待人工处理。")
                    return "stop"
                log("出现新鱼展示，等待动画和文字完成。")
                frames = [image for _, image in toasts]
                if stats:
                    stats.catch(runtime, frames, vision=vision, detector=dialogue, dialogue_frame=frame)
                else:
                    fv.finish_catch_dialogue(runtime, vision, dialogue.detect, dialogue_frame=frame)
                runtime._pond_caught = True
                deadline = task_time.monotonic() + 12
                after_bite = False
                idle_frames = 0
                continue
            if idle_frames >= 3:
                if not vision.is_fishing_rod_equipped(frame) or fv.is_map_overlay_frame(frame):
                    log("暂未确认鱼竿空闲，等待画面恢复。")
                    return "recover"
                if profile is not None:
                    profile["ready_ms"] = round((task_time.monotonic()-start)*1000)
                if after_bite and result=="done" and toast_hits<2 and len(gain_frames)>=2:
                    verified=_verify_gain(runtime,gain_frames)
                    if verified:
                        toasts=[(1.,f) for f in gain_frames]
                        toast_hits=2
                        log(f"两帧同名补认渔获（{verified}），本竿只记一次。")
                    # 复查期间画面已过期，下一次选鱼重新获取两帧。
                    captured=0.
                if after_bite and toast_hits >= 2:
                    runtime._pond_caught = True
                    if stats:
                        stats.catch(runtime, [image for _, image in toasts], vision=vision, detector=dialogue)
                if profile is not None:
                    profile["settled_ms"] = round((task_time.monotonic()-start)*1000)
                if needs_food(food.inspect(frame), note):
                    # 已经提过竿，补食成功仍须保留本竿结果，防止试钓模式多抛一竿。
                    return "stop" if _eat(runtime, vision, food, dialogue, log) == "stop" else result
                if after_bite and toast_hits >= 2 and runtime._pond_caught and result == "done":
                    # 第三张空闲画面已经通过背包、对话、鱼竿、地图和餐食检查。
                    # 本轮没有做其他操作时，可以用作下一对静止截图的第一张。
                    runtime._pond_idle_sample = (captured, frame)
                return result
    if not runtime.stopped:
        log("暂未等到鱼竿恢复空闲，不重复点击。")
        return "done" if runtime._pond_caught else "recover"
    return "stop"


def _pond_bobber(frame, hint, cut):
    """用实落水域找漂帽。夜间红色偏紫，保留街市的水面包围检查。"""
    mask = pond_mask(frame, cut)
    if mask is None:
        return None
    # 只看原目标附近，避开角色、工具图标及其他池。颜色按局部通道差判断。
    x0, y0 = max(155, int(hint[0])-195), max(94, int(hint[1])-166)
    x1, y1 = min(1130, int(hint[0])+195), min(639, int(hint[1])+166)
    if x1 <= x0 or y1 <= y0:
        return None
    wet = mask[y0:y1,x0:x1]
    b,g,r = cv2.split(frame[y0:y1,x0:x1].astype(np.int16))
    red = ((r-g >= 10) & (r-b >= -48) & (r >= 78) & (wet > 0)).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(red)
    found = []
    for i in range(1, count):
        x, y, w, h, n = stats[i]
        if not (15 <= n <= 390 and 4 <= w <= 26 and 4 <= h <= 26):
            continue
        cx, cy = np.rint(centers[i]).astype(int)
        if not (28 <= cx < wet.shape[1]-28 and 28 <= cy < wet.shape[0]-28):
            continue
        if wet[cy-27:cy+28,cx-27:cx+28].mean() < 190:
            continue
        # 漂帽旁应有浮漂白边或白色鱼线，排除水里的花瓣和暗色服装。
        line = np.s_[cy-16:cy+17,cx-16:cx+17]
        if np.count_nonzero((g[line] > 146) & (b[line] > 155) & (r[line] > 128)) < 5:
            continue
        found.append((cx+x0,cy+y0))
    return min(found, key=lambda p:math.dist(p,hint), default=None)


def _swam_away(samples):
    """只接受稳定浮漂和同一条清晰鱼影的正面证据。空帧和贴漂都保留等待。"""
    if len(samples) < 4 or any(a and a[2] <= 62 for a in samples):
        return False
    tail=samples[-3:]
    if not all(tail):
        return False
    if (any(math.dist(z[0],tail[0][0])>12 or z[3]!=tail[0][3] for z in tail)
            or any(math.dist(a[1],b[1])>91 for a,b in zip(tail,tail[1:]))):
        return False
    first,middle,last=(a[2] for a in tail)
    return ((95<first and 120<middle and 154<last<286 and middle>=first-3
             and last>=middle-4 and last-first>=26)
            or (min(first,middle,last)>188 and last>=first-5 and last>=middle-6
                and max(first,middle,last)<281))


def _water_empty(frame, pos):
    # 白圈或漂帽可能遮住模型框。漂旁只要有相对偏蓝、偏暗的实体就继续等。
    x,y=map(int,pos)
    if min(x,y,1280-x,720-y)<98:
        return False
    # 限定在漂帽四周。水纹本身也会出现明暗边，须同时满足局部偏蓝和偏暗。
    roi=frame[y-78:y+78,x-78:x+78]
    b,g,r=cv2.split(roi.astype(np.int16))
    blue=b-g
    near=(blue>cv2.boxFilter(blue,-1,(51,51))+6) & (r*2<b) & (g<101)
    dark=(g+9<cv2.boxFilter(g,-1,(51,51))) & (b<=117) & (b>=20)
    body=cv2.morphologyEx((near&dark).astype(np.uint8),cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    return not any(n>=38 for n in cv2.connectedComponentsWithStats(body)[2][1:,4])


class _BiteWatch:
    """原版先检查咬钩。只对末次偏差较大的竿抽查远离，其余仅在超时前检查试探。"""
    def __init__(self, fish, detector, wait, drop=None):
        # 按住左键后视角会变化。以最终确认的白圈查找浮漂，旧版本才退回抛竿前鱼影。
        self.hint = drop if drop is not None else (fish.cx, fish.cy)
        self.detector = detector
        self.wait = wait
        self.recent = []
        self.released = None
        self.probes = []
        self.escaped = False

    def _sample(self,frame):
        pos=_pond_bobber(frame,self.hint,getattr(self.detector,"water_cut",None))
        if pos is None or math.dist(pos,self.hint)>24:
            return None
        def gap(f):
            return math.hypot(f.cx-pos[0],f.cy-pos[1])
        fish=min(self.detector(frame),key=gap,default=None)
        if fish is None:
            return None
        if gap(fish)<=62 or getattr(fish,"is_gold",False):
            return (pos,(fish.cx,fish.cy),0.,False)
        if (getattr(fish,"source","")!="ai_fish" or getattr(fish,"peak_contrast",0)<58
                or not _water_empty(frame,pos)):
            return None
        return (pos,(fish.cx,fish.cy),gap(fish),is_school(fish))

    def observe(self, frame, now, start):
        if self.released is not None and self.detector is not None:
            elapsed=now-self.released
            schedule=(1.97, 3.62, 4.37, 5.04, 5.73, 6.50, 7.28)
            i=len(self.probes)
            if i<len(schedule) and elapsed>=schedule[i]:
                if elapsed-schedule[i]>.27:
                    self.released=None
                    return False
                sample=self._sample(frame)
                self.probes.append(sample)
                if sample and sample[2]<=62:
                    self.released=None
                elif elapsed>=5.7 and _swam_away(self.probes):
                    self.escaped=True
                    return True
        if (self.detector is None or now-start < self.wait-1.05
                or (self.recent and now-self.recent[-1][0] < .19)):
            return False
        # 只留三张现成画面。正常咬钩不跑额外模型，避免阻塞下次咬钩检查。
        self.recent = [*self.recent[-2:], (now, frame.copy())]
        return False

    def probing(self, now):
        newest = None
        for ts, frame in reversed(self.recent):
            if now-ts > (.43 if newest is None else 1.05):
                break
            pos = _pond_bobber(frame, self.hint, getattr(self.detector, "water_cut", None))
            if pos is None:
                continue
            d = min((math.hypot(f.cx-pos[0],f.cy-pos[1]) for f in self.detector(frame)),
                    default=math.inf)
            if newest is None:
                if d > 76:
                    return False
                newest = pos,d
                continue
            anchor, last = newest
            # 漂基本不动，鱼连续贴漂或明显游近，才给一次额外时间。
            if math.dist(pos,anchor) <= 20 and d <= 105 and (
                    (last <= 60 and d <= 64) or d-last >= 14):
                return True
        return False


def _wait_near_hook(runtime, adapter, vision, dialogue, food, cast, fish, detector, log, *, drop=None,
                    released=None):
    wait = SCHOOL_WAIT_S if is_school(fish) else SINGLE_WAIT_S
    watch = _BiteWatch(fish, detector, wait, drop)
    if drop is not None and hasattr(fs,"BiteEscaped") and not getattr(fish,"is_gold",False):
        watch.released=released
    # beta.4 的共享等待器已内置弹窗处理，旧版仍由八池在竿间复核。
    options = {}
    if hasattr(fs, "FishingRuntimeHooks"):
        options["hooks"] = fs.FishingRuntimeHooks(dismiss_fishing_blocking_popup=lambda _r, f: (False, f))
    # 原版先判正式咬钩、对话和体力，再给观察器同一帧，不增加截图和 sleep。
    bite = fs.wait_for_bite(runtime, adapter, vision, dialogue, food, initial_frame=cast.frame,
                            bite_timeout=wait, check_escape=watch.observe, **options)
    if watch.escaped and isinstance(bite,fs.BiteEscaped) and not runtime.stopped and adapter.foreground():
        # 不在观察回调里点击。重新核实鱼线、咬钩和漂旁水面，疑似试咬时保留剩余时间。
        current=runtime.capture()
        if (hit:=vision.detect_bite(current)) is not None:
            return fs.BiteDetected(hit=hit,frame=current),wait
        final=watch._sample(current)
        if (final is not None and final[2]>=144
                and math.dist(final[0],watch.probes[-1][0])<=12
                and math.dist(final[1],watch.probes[-1][1])<=58
                and fv.is_cast_line_active(vision,current) and not dialogue.detect(current)):
            distances=" → ".join(str(round(z[2])) for z in watch.probes[-3:])
            log(f"漂旁连续空出，最近鱼影距离 {distances}px，收回前再核实咬钩。",detail=True)
            return bite,round(task_time.monotonic()-released,2)
        log("准备收回时漂旁画面有变化，保留剩余等钩时间。",detail=True)
        left=max(.2,wait-(task_time.monotonic()-released))
        watch=_BiteWatch(fish,detector,left,drop)
        bite=fs.wait_for_bite(runtime, adapter, vision, dialogue, food, initial_frame=current,
                              bite_timeout=left, check_escape=watch.observe, **options)
    if (isinstance(bite, fs.BiteTimeout) and not runtime.stopped and adapter.foreground()
            and bite.frame is not None and fv.is_cast_line_active(vision,bite.frame)
            and watch.probing(task_time.monotonic()) and not runtime.stopped and adapter.foreground()):
        log(f"浮漂旁连续看到鱼影，追加等待 {PROBE_GRACE_S:g} 秒，仅本竿一次。")
        bite = fs.wait_for_bite(runtime, adapter, vision, dialogue, food, initial_frame=bite.frame,
                                bite_timeout=PROBE_GRACE_S, **options)
        wait += PROBE_GRACE_S
    return bite, wait


def _school_aim_detector(detector, fish, coastal):
    """只约束切入瞄准时的首次匹配。实线复核必须保留所有候选。"""
    if detector is None or fish.is_gold:
        return detector
    previous = []
    acquired = False

    def detect(frame):
        nonlocal acquired, previous
        hits = detector(frame)
        if acquired or coastal.seen_hit:
            return hits
        # 原版初次匹配半径 210px，切镜后第二次会放宽到 460px。八池中相邻
        # 鱼点很密，不能因近处一帧漏检就跟着 300px 以外的另一条鱼移动。
        candidates = []
        distant = []
        for hit in hits:
            shift = math.hypot(hit.cx-fish.cx, hit.cy-fish.cy)
            if shift <= 210:
                candidates.append(hit)
            elif (shift <= 300 and is_school(hit) == is_school(fish)
                  and hit.is_gold == fish.is_gold and 155 <= hit.cy <= 615):
                distant.append(hit)
                if match_fish_shadow(previous, (hit.cx, hit.cy), max_distance=52) is not None:
                    candidates.append(hit)
        previous = distant
        acquired = any(hit.is_gold == fish.is_gold for hit in candidates)
        return candidates
    return detect


def _leaving_corner(first, fresh):
    """右上方远鱼已经继续往外游，先沿当前内岸接近。下缘鱼和回游的鱼照常抛。"""
    # 两次位置来自抛竿前同一视角，主动排除最上沿已向外游的普通单鱼。
    # 仍在边界内或向回游时保留，避免只凭高度放过本来能钓到的鱼。
    if (not first.is_gold and not fresh.is_gold and not is_school(first) and not is_school(fresh)
            and getattr(first,"source",None)=="ai_fish" and getattr(fresh,"source",None)=="ai_fish"
            and 640<=first.cx<=880 and 620<=fresh.cx<=904 and 137<=first.cy<=165
            and fresh.cy<=147 and first.cy-fresh.cy>=6 and abs(fresh.cx-first.cx)<=33):
        return True
    if (first.is_gold or fresh.is_gold or fresh.cx<995 or fresh.cy>332
            or fresh.cx-first.cx<10 or is_school(first)!=is_school(fresh)):
        return False
    def reach(f):
        return math.hypot(f.cx-640,1.15*(f.cy-450))
    return reach(fresh)>=427 and reach(fresh)-reach(first)>=14


def _school_recheck(original, candidates, prior=None):
    """小鱼群在缩放中经常变成单个检测框。只接受连续、唯一的模型目标。"""
    if original.is_gold or not is_school(original):
        return None
    near = [f for f in candidates if math.hypot(f.cx-original.cx,f.cy-original.cy) <= 62]
    if len(near)!=1:
        return None
    hit=near[0]
    if (hit.is_gold or is_school(hit) or getattr(hit,"source","")!="ai_fish"
            or hit.peak_contrast<44 or math.hypot(hit.cx-original.cx,hit.cy-original.cy)>43):
        return None
    if prior is not None and math.hypot(hit.cx-prior.cx,hit.cy-prior.cy)>27:
        return None
    return hit


def _refresh_target(runtime, adapter, fish, detector, ready, vision, *, hint=None):
    """停步、检查食物和识字后，在按下左键前更新位置。此时镜头还未切换。"""
    departing = ungrouped = None
    for attempt in range(2):
        if attempt:
            runtime.sleep(.065)
        if runtime.stopped or not adapter.foreground():
            return None
        fresh = runtime.capture()
        if not ready(fresh) or not vision.is_fishing_rod_equipped(fresh):
            return None
        seen = detector(fresh)
        def nearest(candidates):
            pool = [f for f in candidates if is_school(f) == is_school(fish) and f.is_gold == fish.is_gold
                    and math.hypot(f.cx-fish.cx, f.cy-fish.cy) <= 72]
            if hint is not None and len(pool) > 1:
                # 两条鱼靠在一起时优先匹配游动方向。仍返回最新检测到的真实坐标。
                moving = match_fish_shadow(pool, hint, max_distance=28., is_gold=fish.is_gold)
                if moving is not None:
                    return moving
            return match_fish_shadow(
                pool, (fish.cx, fish.cy), max_distance=72., is_gold=fish.is_gold)
        matched = nearest(seen)
        if matched is None and hasattr(detector,"review"):
            seen = detector.review(fresh,seen,near=fish)
            matched = nearest(seen)
        # 同一条鱼的暗色轮廓有时会分成多块，令“鱼群”标志抖动。
        # 只接受原版模型在同一小范围内独立确认的唯一普通鱼影。
        if matched is None and not getattr(fish,"is_gold",False):
            near = [f for f in seen if not f.is_gold and math.hypot(
                f.cx-fish.cx, f.cy-fish.cy) <= 36]
            if (len(near) == 1 and getattr(near[0], "source", "") == "ai_fish"
                    and near[0].peak_contrast >= 75):
                matched = near[0]
        if matched is None:
            fresh_single=_school_recheck(fish,seen,ungrouped)
            if attempt and ungrouped is not None and fresh_single is not None:
                matched=fresh_single
                runtime.log("小鱼群轮廓变化，双帧确认同一处模型鱼影，按最新中心瞄准。",detail=True)
            ungrouped=fresh_single
        if matched is not None:
            # 鱼群正向右下角快速游动时，先用第二次采样确认仍在范围内。
            # 仅影响这一小部分边缘目标，不给普通抛竿添加等待。
            if (not attempt and is_school(fish) and matched.cx >= 970 and matched.cy >= 565
                    and matched.cx-fish.cx >= 25 and matched.cy-fish.cy >= 25):
                departing = matched
                continue
            if departing is not None and (matched.cx > 1040 or matched.cy > 630 or
                    (matched.cx > departing.cx+12 and matched.cy > departing.cy+12)):
                return None
            return matched
    return None


def fish_once(runtime: Runtime, fish: FishShadow, log: Log,
              *, fish_detector: Detector | None = None, hint=None) -> Result:
    """仅尝试当前一竿。timeout 须离开当前位置，skip 需重新选鱼，stop 必须结束任务。"""
    runtime._pond_caught = False
    runtime._pond_target_lost = False
    runtime._pond_cancel_reason = None
    runtime._pond_release_fish = fish
    follower = None
    drop = None
    aim_status, outcome, hook_elapsed = "start", "unknown", 0.
    started_at = time.monotonic()
    runtime._pond_cost = None
    if runtime.stopped:
        return "stop"
    adapter = _OneLift(runtime._foreground_input())
    adapter.release()
    try:
        adapter.check()
        vision = fv.FishingVision(fullscreen=runtime.display_profile == DisplayProfile.FULLSCREEN)
        coastal = PondCastVision(vision)
        food = PondFoodVision()
        dialogue = DialogueDetector(vertical_scale_fn=lambda: runtime.capture_vertical_scale)
        if not (vision.bite_ready and vision.tool_tab_ready and vision.rod_action_ready
                and coastal.reticle_ready and food.ready):
            log("钓鱼、瞄准或进食模板不完整，停止。")
            return "stop"
        sample = getattr(runtime, "_pond_scan_sample", None)
        runtime._pond_scan_sample = None
        # 仍要检查体力、菜单、鱼竿，再独立截图找鱼，绝不直接对缓存坐标抛竿。
        frame = sample[1] if sample and time.monotonic()-sample[0] < .145 else runtime.capture()
        ready = make_pre_eat_ready_fn(vision, dialogue_detector=dialogue)
        if not ready or not ready(frame) or not vision.is_fishing_rod_equipped(frame):
            log("未确认鱼竿和空闲主界面，先等待画面恢复。")
            return "recover"
        note = _notice(runtime, frame)
        if note == "blocked":
            log("检测到背包已满或联机生机值耗尽，停止巡钓。")
            return "stop"
        status = food.inspect(frame)
        if needs_food(status, note):
            return _eat(runtime, vision, food, dialogue, log)
        if runtime.stopped:
            return "stop"
        strategy = getattr(runtime, "_pond_strategy", None)
        previous=fish
        if fish_detector is not None:
            updated = _refresh_target(runtime, adapter, fish, fish_detector, ready, vision,
                                      hint=hint if not strategy or strategy.predictive_lead else None)
            if runtime.stopped or not adapter.foreground():
                return "stop"
            if updated is None:
                runtime._pond_target_lost = True
                runtime.log("抛竿前未重新找到同类鱼影，取消旧落点，重新选鱼。", detail=True)
                return "skip"
            if strategy is None and _leaving_corner(fish,updated):
                runtime._pond_target_lost=True
                runtime.log("右上鱼影正在游出可抛范围，先看同池其他鱼，沿岸走近再找。", detail=True)
                return "skip"
            if abs(updated.cx-fish.cx) + abs(updated.cy-fish.cy) >= 6:
                runtime.log(f"抛竿前更新鱼影 ({fish.cx:.0f}, {fish.cy:.0f}) → "
                            f"({updated.cx:.0f}, {updated.cy:.0f})。", detail=True)
            fish = updated
            runtime._pond_release_fish = fish
        scan = _school_aim_detector(fish_detector, fish, coastal)
        if _FOLLOW_READY and strategy is None and scan is not None:
            follower = PondAim(scan)
            follower.mark_divider(frame,fish)
            follower.prime(previous,fish,hint,frame)
        rear = _rear_lip(frame) if follower and 380<=fish.cy<=588 else None
        if rear is not None and not -4<=rear-fish.cy<=85:
            rear = None
        if follower:
            runtime._pond_cost = follower.profile
            follower.profile["pre_ms"] = round((time.monotonic()-started_at)*1000)
        aim = aim_and_cast_reticle(
            runtime, adapter, coastal, vision, mode="strict", initial_target=fish,
            # 仅在鱼塘默认策略确认越界且仍看清水上虚线时向岸回拉。其余取消仍向下。
            ocean_side="right", cancel_direction="pond_edge" if follower else "down",
            fish_detector=follower or scan,
            **({"refine_release": follower.refine} if follower else {}),
            tracker=getattr(fish_detector, "tracker", None),
            abort_check=_reveal_reticle(runtime, adapter, vision, fish, log, coastal=coastal, rear=rear),
            target_quality=getattr(runtime, "_pond_quality", "all"),
            verify_fish_before_release=strategy.verify_fish_before_release if strategy else True,
            # 鱼塘只依据连续实测位移在已有指令内微调，关闭海岸单独的较大提前量。
            predictive_lead=strategy.predictive_lead if strategy else False,
            **({"direct_first_move": True} if _direct_approach(strategy) else {}),
        )
        aim_status = aim.status
        drop = getattr(aim, "drop_xy", None)
        released = task_time.monotonic()
        if follower:
            follower.profile["aim_ms"] = round((time.monotonic()-started_at)*1000)-follower.profile["pre_ms"]
        if coastal.extra_red:
            runtime.log(f"双帧补认红色落点 {coastal.extra_red} 次，瞄准结果 {aim.status}。", detail=True)
        if coastal.extra_arc:
            runtime.log(f"双帧补认隔埂白色虚线 {coastal.extra_arc} 次，瞄准结果 {aim.status}。", detail=True)
        if runtime.stopped or aim.status == "stopped":
            return "stop"
        if aim.status == "stamina":
            return _eat(runtime, vision, food, dialogue, log)
        if aim.status == "cancelled":
            runtime._pond_cancel_reason = aim.cancel_reason
            if getattr(fish_once, "on_cancel", None):
                fish_once.on_cancel(aim)
            log(f"落点未锁定（{aim.cancel_reason or '未知'}），取消本竿，等待空闲。")
            # 落到水中又收回也是空竿，不能把它视为一次成功并原地重试。
            if adapter.used and (stats := getattr(runtime, "_pond_stats", None)):
                stats.cast(fish, cancelled=True)
            return _settle(runtime, vision, food, dialogue, log, "timeout" if adapter.used else "skip")
        if aim.status != "hit_cast" or adapter.used:
            log("抛竿结果不明，等待鱼竿空闲。")
            return "recover"
        cast = fs.confirm_cast_entered(runtime, vision, initial_frame=frame)
        if runtime.stopped:
            return "stop"
        if isinstance(cast, fs.CastConfirmStamina):
            return _eat(runtime, vision, food, dialogue, log)
        if isinstance(cast, fs.CastUnconfirmed) and _notice(runtime, cast.frame) == "tired":
            return _eat(runtime, vision, food, dialogue, log)
        if not isinstance(cast, fs.CastConfirmed):
            log("无法确认抛竿，等待鱼竿空闲。")
            return "recover"
        if stats := getattr(runtime, "_pond_stats", None):
            stats.cast(fish)
        track_far=bool(follower and follower.events and follower.events[-1]["gap"]>=22)
        bite, wait = _wait_near_hook(runtime, adapter, vision, dialogue, food, cast, fish,
                                     fish_detector, log, drop=drop, released=released if track_far else None)
        if runtime.stopped:
            return "stop"
        outcome = type(bite).__name__
        hook_elapsed = task_time.monotonic()-released
        if isinstance(bite, fs.BiteStamina):
            return _eat(runtime, vision, food, dialogue, log)
        if isinstance(bite, fs.BiteCancelled):
            return _settle(runtime, vision, food, dialogue, log, "skip")
        if isinstance(bite, fs.BiteEarlyDialogue):
            return _settle(runtime, vision, food, dialogue, log, "done",
                           first_frame=bite.frame, after_bite=True)
        escaped = isinstance(bite,getattr(fs,"BiteEscaped",()))
        if isinstance(bite, fs.BiteTimeout) or escaped:
            # 在截止处再看一次咬钩。确认有鱼线时才点击，已空闲时直接离开。
            current = runtime.capture()
            if fv.is_idle_hud(vision, current):
                return _settle(runtime, vision, food, dialogue, log, "timeout")
            if not fv.is_cast_line_active(vision, current) or dialogue.detect(current):
                log("等待咬钩超时且鱼线状态不明，不重复点击。")
                return "recover"
            late_bite = vision.detect_bite(current) is not None
            if not adapter.click_mouse(0, seconds=.08):
                return "stop"
            if late_bite:
                log("等待结束时识别到咬钩，已单击提竿。")
                return _settle(runtime, vision, food, dialogue, log, "done", after_bite=True)
            log(f"等了 {wait:g} 秒仍未咬钩，已单击收回空竿。")
            return _settle(runtime, vision, food, dialogue, log, "timeout")
        if not isinstance(bite, fs.BiteDetected) or not fv.is_cast_line_active(vision, bite.frame):
            log("咬钩与鱼竿状态不一致，等待鱼竿空闲。")
            return "recover"
        if not adapter.click_mouse(0, seconds=.08):
            return "stop"
        log("识别到咬钩，已单击左键提竿。")
        return _settle(runtime, vision, food, dialogue, log, "done", after_bite=True)
    finally:
        adapter.release()
        runtime._pond_cost = None
        if follower is not None:
            from maapetit.agent.fishing_stats import ROOT
            follower.report(ROOT, aim_status, "caught" if runtime._pond_caught else outcome,
                            hook_elapsed, drop, is_school(fish))
