"""Local, screen-relative decisions for the inner bank. No keyboard/mouse access."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import time
import cv2
import numpy as np


def pond_mask(frame, cut=None):
    """Choose one water body at the player's right. Do not merge across grass dividers."""
    from .pond_bank import extend_water, cool_grass_masks
    if frame is None or frame.shape != (720, 1280, 3):
        return None
    if cut is None:
        hsv = cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2HSV)
        cool = cool_grass_masks(hsv)
        water = cool[1] if cool is not None else extend_water(
            hsv, cv2.inRange(hsv, (66, 47, 20), (115, 255, 205)))
    else:
        from .pond_bank import local_masks, water_features
        _, small = local_masks(*water_features(frame), cut)
        water = cv2.resize(small, (640,360), interpolation=cv2.INTER_NEAREST)
    water[:36] = 0
    water[337:] = 0
    water = cv2.morphologyEx(water, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    water = cv2.morphologyEx(water, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(water, 8)
    # The larger region below the nearest divider gets precedence, even when
    # more distant water occupies most of the top of the screenshot.
    weight = np.bincount(labels[155:244, 333:498].ravel(), minlength=count)
    weight += np.bincount(labels[96:155, 334:490].ravel(), minlength=count) // 3
    weight[stats[:, cv2.CC_STAT_AREA] < 3800] = 0
    weight[0] = 0
    best = int(weight.argmax())
    if weight[best] < 1200:
        return None
    # Fill enclosed holes from reflections, float, and fish shadow.
    outlines, _ = cv2.findContours((labels == best).astype("uint8"),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(water)
    cv2.drawContours(mask, outlines, -1, 255, -1)
    return cv2.resize(mask, (1280, 720), interpolation=cv2.INTER_NEAREST)


# 每次只提交当前帧，并在返回前取回，避免旧帧积压。所有 Maa 调用留在动作线程。
_shadow_worker = ThreadPoolExecutor(max_workers=1,thread_name_prefix="pond-shadow")


class PondDetector:
    def __init__(self, *, parallel=True):
        self.parallel = parallel
        from maapetit.agent.coastal_vision import CoastalAdaptiveTracker
        self.tracker = CoastalAdaptiveTracker()
        self.quality = "all"
        self.water_cut = None

    def __call__(self, frame):
        from maapetit.agent.coastal_vision import detect_fish_shadows, select_fish_shadows
        from .pond_shadow import enrich_shadows, prepare_shadows
        mask = pond_mask(frame, self.water_cut)
        if mask is None:
            return []
        work = None
        if self.parallel:
            try:
                work = _shadow_worker.submit(prepare_shadows,frame,mask)
            except (RuntimeError, OSError):
                self.parallel = False
        fish = detect_fish_shadows(frame, ocean_mask=mask, max_y=665, tracker=self.tracker)
        fringe = cv2.dilate(mask, np.ones((27, 27), np.uint8))
        original = [f for f in fish if fringe[int(f.cy), int(f.cx)] and
                    (not f.source.startswith("ai_") or f.peak_contrast >= 32)]
        parts = work.result() if work is not None else None
        return select_fish_shadows(enrich_shadows(frame, mask, original, prepared=parts), self.quality)

    def review(self, frame, hits, *, near=None):
        from maapetit.agent.coastal_vision import select_fish_shadows
        from .pond_shadow import review_water
        return select_fish_shadows(review_water(frame,hits,near=near), self.quality)


def in_bend(bank):
    return bool(bank and (bank.wall_ahead or bank.angle <= -23 or bank.bend_ahead or bank.turn_only
                          or bank.corner_exit or bank.face_on))


def needs_review(bank):
    return bool(in_bend(bank) or (bank and (bank.gap or bank.divider_near or bank.approaching)))


def _seen_before(fish, previous):
    # 夜间仅凭水色补出的鱼群，不能用前一帧擦过同一位置的单条暗影作证。
    group = is_school(fish) and getattr(fish, "source", "") == "pond_night"
    return any((not group or is_school(p)) and
               math.hypot(fish.cx-p.cx, fish.cy-p.cy) <= 52 for p in previous)


def motion_hint(previous, fish):
    """仅用停步后的同类、同品质且唯一的前帧鱼影推测方向。"""
    matches = [p for p in previous if is_school(p) == is_school(fish)
               and getattr(p,"is_gold",False) == getattr(fish,"is_gold",False)
               and math.hypot(fish.cx-p.cx, fish.cy-p.cy) <= 52]
    if len(matches) != 1:
        return None
    dx,dy = fish.cx-matches[0].cx, fish.cy-matches[0].cy
    length = math.hypot(dx,dy)
    if not 6 <= length <= 36:
        return None
    scale = min(1.5,24/length)
    return fish.cx+scale*dx, fish.cy+scale*dy


def _sweep_key(fish):
    """角色脚边为原点，从右下沿逆时针方向扫到前方。同一小扇区优先近鱼。"""
    x, y = fish.cx - 640, (450 - fish.cy) * 1.15
    # 屏幕 y 轴朝下。右下为负角，正右为零，上方为正角。
    angle = math.degrees(math.atan2(y, x))
    if x < 0 and y < 0:
        angle += 360
    return (math.floor((angle + 5) / 10), math.hypot(x, y))


def stable_target(previous, current, bank=None, *, quality="all", after_meal=None,
                  before=None, sweep_trace=None):
    """Require two independent frames from the same standstill."""
    def eligible(f):
        if bank and (bank.face_on or bank.angle <= -42) and 252 <= f.cx < 545 and 94 <= f.cy <= 428:
            return math.hypot(f.cx-640, f.cy-455) <= 480
        if bank and (_can_close_side(bank, f) or bend_side(bank, f)):
            return True
        return (545 <= f.cx <= 1120 and 92 <= f.cy <= 660
                and math.hypot(f.cx - 640, f.cy - 455) <= 495)
    def distance(f):
        return math.hypot(f.cx - 640, (f.cy - 455) * 1.2)
    stable = [f for f in current if eligible(f) and _seen_before(f, previous)]
    if quality == "gold_priority":
        stable = [f for f in stable if f.is_gold] or stable
    if after_meal is not None:
        # 绕桥任务进食后会重找刚才的鱼。八池复用相同的匹配器和现有的两帧检查。
        from maapetit.agent.coastal_vision import match_fish_shadow
        matched = match_fish_shadow(
            (f for f in stable if is_school(f) == is_school(after_meal)),
            (after_meal.cx, after_meal.cy), max_distance=75., is_gold=after_meal.is_gold)
        if matched is not None and (bank is None or decide(bank, bank, matched).action == "fish"):
            return matched
    if bank and len(stable) > 1:
        # 先处理当下能抛的鱼。前方的鱼可以继续走近，下缘的鱼再前进就会出画。
        # 这里只排序，实际动作需再次通过两帧岸线和游戏内准星的独立检查。
        ready = [f for f in stable if decide(before or bank, bank, f).action == "fish"]
        side = [f for f in stable if _can_close_side(bank, f)]
        # 同池能抛的目标不止一个时，先钓仍留在可达区的鱼。
        # 预测只影响选择，真正落点由刷新后的鱼影和游戏实线确认。
        def in_reach(f):
            x,y = motion_hint(previous,f) or (f.cx,f.cy)
            # 右侧的边缘目标须同时满足原有驻足条件及当前、预测两次距离上限。
            limit = 444 if f.cx >= 680 and f.cy >= 340 else 428
            # 弯道入口的右侧鱼已通过两帧驻足判断，原地可抛半径是 444。
            # 前方另有目标时，不再用 428 的排序门槛把清晰侧鱼排到后面。
            if (limit==428 and before and before.wall_ahead and bank.wall_ahead
                    and min(before.confidence,bank.confidence)>=.63
                    and max(abs(before.angle),abs(bank.angle))<=10
                    and 938<=f.cx<=1070 and 236<=f.cy<340
                    and getattr(f,"source","") in ("ai_fish","ai_gold")
                    and getattr(f,"peak_contrast",0)>=62
                    and any(other.cx<906 and other.cy<233 for other in ready)
                    and any(p.cx>=928 and p.cy>=233 and math.hypot(p.cx-f.cx,p.cy-f.cy)<=32
                            and getattr(p,"source","")==f.source and is_school(p)==is_school(f)
                            and math.hypot(p.cx-640,1.15*(p.cy-450))<=444 for p in previous)):
                limit=444
            return (math.hypot(x-640,1.15*(y-450)) <= limit
                    and math.hypot(f.cx-640,1.15*(f.cy-450)) <= limit)
        safe = [f for f in ready if in_reach(f)]
        # 每次收竿重新取得两张画面。仅改变能在原地抛到的目标顺序，不增加转身或移步。
        if len(safe)>1 and any(f.cx>=650 for f in safe):
            selected=min(safe,key=_sweep_key)
            if sweep_trace is not None:
                sweep_trace(selected, safe)
            return selected
        stable = safe or ready or side or stable
    return min(stable, key=distance, default=None)


def _can_close_side(bank, fish):
    """贴岸前，右下方的远鱼有机会通过一次岸距调整进入抛竿范围。"""
    # 岸距略超出直接抛竿上限时，下缘目标再往前走一小步就会移出有效画面。
    at_edge = (1040 < fish.cx <= 1140 and 340 <= fish.cy <= 660)
    passing = (bank.distance > 110 and 650 <= fish.cx <= 1040 and 510 <= fish.cy <= 660)
    return ((at_edge or passing)
            and 86 <= bank.distance <= 148 and abs(bank.angle) <= 9
            and bank.clear_ahead and not (bank.gap or bank.approaching or bank.dry_crossing)
            and math.hypot(fish.cx-640, fish.cy-455) <= 500 + bank.distance - 86)


def is_school(fish):
    return getattr(fish, "members", 1) >= 3


def bend_side(bank, fish):
    """旧岸转镜前最后可见的右侧水面。只接受强模型候选，不改变行走边界。"""
    return bool(bank and fish is not None and (bank.wall_ahead or bank.angle <= -38)
                and -65 <= bank.angle <= -26 and 28 <= bank.distance <= 99 and bank.confidence >= .56
                and not (bank.gap or bank.divider_near or bank.approaching or bank.dry_crossing
                         or bank.grass_to_right or bank.canopy or bank.resident_step or bank.face_on)
                and 1045 <= fish.cx <= 1176 and 288 <= fish.cy <= 556
                # 前方远鱼还可以靠近，以免在超过抛竿半径的位置抢先停住。
                and (fish.cx <= 1120 or fish.cy >= 356)
                and math.hypot(fish.cx-640, 1.15*(fish.cy-455)) <= 538
                and getattr(fish,"source","") in ("ai_fish","ai_gold")
                and getattr(fish,"peak_contrast",0) >= 56)


def bend_front(bank, fish):
    # 只有折角的一小块中上方水面在转镜后会立刻落到右侧边缘。
    # 直岸仍按原来的高度走近，过埂、花树和远岸不放宽。
    return bool(bank and fish is not None and (bank.wall_ahead or bank.angle<=-28)
                and not (bank.dry_crossing or bank.gap or bank.divider_near or bank.canopy
                         or bank.grass_to_right or bank.face_on or bank.resident_step)
                and 640<=fish.cx<=906 and 137<=fish.cy<233
                and getattr(fish,"source","") in ("ai_fish","ai_gold")
                and getattr(fish,"peak_contrast",0)>=55
                and ((fish.cy>=155 and math.hypot(fish.cx-640,1.15*(fish.cy-450))<=367)
                     # 02:51 录像第 18 秒。拐角上方单鱼先后位于 (808,141)、(838,148)。
                     # 转镜后它会直接移到屏幕最右端，故仅在稳定强轮廓时多保留这一小带。
                     or (bank.angle<=-30 and 674<=fish.cx<=851 and fish.cy<192
                         and bank.confidence>=.46 and 28<=bank.distance<=88
                         and getattr(fish,"peak_contrast",0)>=66
                         and math.hypot(fish.cx-640,1.15*(fish.cy-450))<=403)))


def braking_range(fish, bank, *, sprint=False):
    """用停步后的选鱼规则刹车，避免刚松 W 就判定同一条鱼还要走近。"""
    if bank.canopy or bank.dry_crossing or bank.corner_exit or bank.resident_step:
        return False
    if _can_close_side(bank, fish) or bend_side(bank, fish):
        return True
    left = 522 if bank.wall_ahead and bank.angle <= -42 else 545
    if not (left <= fish.cx <= 1120 and 92 <= fish.cy <= 660
            and math.hypot(fish.cx-640, fish.cy-455) <= 495):
        return False
    if decide(bank, bank, fish).action in ("fish", "right"):
        return True
    # 只在确实奔跑时为刹车滑行留量。隔埂上不能抛竿，不为对岸远鱼急停。
    return bool(sprint and bank.clear_ahead and not (bank.approaching or bank.divider_near)
                and 24 <= bank.distance <= 102 and 650 <= fish.cx <= 1040
                and (305 if fish.cx > 954 else 238) <= fish.cy < 355)


@dataclass
class PassGuard:
    """超时后沿单向内岸离开落点。只根据确实向前走的画面解除，不用秒数猜一圈。"""
    active: bool = False
    reached_divider: bool = False
    crossing: bool = False
    passed: int = 0
    clear_steps: int = 0
    forward_steps: int = 0
    missed_school: bool = False
    crossed_on_stride: bool = False
    # 已知同一池中还有一处明显更靠前的目标时，离开原位置后仍可钓它。
    limit_y: float = 0
    missed_x: float = 0
    following: tuple[float, float] | None = None
    local_skips: tuple[tuple[float, float], ...] = ()
    other_caught: bool = False
    checked_pair: bool = False
    retracted_only: bool = False
    rechecked_pass: int = -1
    # 记录直岸远侧失败落点，避免刚按一下 W 就在几乎同一位置重抛。
    edge_miss: tuple[float, float, float] | None = None
    edge_avoided: bool = False

    def remember_edge(self, target, reason):
        self.edge_miss = None
        self.edge_avoided = False
        if (not self.active and reason in ("no_reticle","out_of_range")
                and 340<=target.cy<=634 and (target.cx>=940 or
                    (reason=="no_reticle" and target.cy>=550 and target.cx>=885))
                and not is_school(target) and not getattr(target,"is_gold",False)):
            self.edge_miss=(target.cx,target.cy,time.monotonic()+2.25)

    def _edge_filter(self,hits):
        x,y,until=self.edge_miss
        if time.monotonic()>=until:
            self.edge_miss=None
            return hits
        # 前进时鱼影向画面下方移动。只匹配一处，两个相近目标无法区分就不拦。
        close=[f for f in hits if abs(f.cx-x)<=48 and -26<=f.cy-y<=114
               and not is_school(f) and not getattr(f,"is_gold",False)]
        if len(close)!=1:
            return hits
        if not self.local_skips:
            self.edge_avoided=True
        return [f for f in hits if f is not close[0]]

    def exclude_here(self, target):
        # 没有出竿时仅排除当前坐标。同池其他鱼无需通过过埂条件。
        self.local_skips = (*self.local_skips[-3:], (target.cx,target.cy))
        self.following = None

    def defer(self, target, *, retracted=False):
        # 已经有真正的等钩超时时，同池后续超距不能解除原有保护。
        self.retracted_only = bool(retracted and (not self.active or self.retracted_only))
        # 同一钓位连续遇到两处不咬钩的鱼时保留前一处，避免 A、B 来回选。
        self.local_skips = (*self.local_skips[-2:], (target.cx, target.cy))
        self.active = True
        self.edge_miss = None
        self.reached_divider = False
        self.forward_steps = 0
        self.missed_school = is_school(target)
        self.other_caught = self.checked_pair = False
        self.limit_y = min(355., target.cy - 126.)
        self.missed_x = target.cx
        self.following = None

    def new_front(self, previous, current, bank):
        """连续前进期间，分清从画面上方进来的新鱼和仍在下方的旧落点。"""
        if (not self.active or self.following or self.reached_divider or not previous
                or not bank or abs(bank.angle)>14 or bank.dry_crossing or bank.divider_near
                or bank.gap or bank.face_on or bank.grass_to_right):
            return False
        # 只接受从原有许可范围进入的上方目标。两帧必须都能看到可信的独立轮廓。
        def clear(f):
            return (getattr(f,"source","") in ("ai_fish","ai_gold")
                    and getattr(f,"peak_contrast",0)>=52 and 590<=f.cx<=1090)
        for f in current:
            if not clear(f) or not 123<=f.cy<=328:
                continue
            near=[p for p in previous if abs(f.cx-p.cx)<53 and -15<=f.cy-p.cy<=85]
            if len(near)!=1:
                continue
            p=near[0]
            if (not clear(p) or p.cy>=min(250,self.limit_y) or p.cy<84
                    or not 4<=f.cy-p.cy<=80 or abs(f.cx-p.cx)>33
                    or p.is_gold!=f.is_gold or is_school(p)!=is_school(f)):
                continue
            if any(q is not f and math.hypot(q.cx-f.cx,q.cy-f.cy)<63 for q in current):
                continue
            if any(math.hypot(p.cx-x,p.cy-y)<=96 for x,y in self.local_skips):
                continue
            self.following=(f.cx,f.cy)
            return True
        return False

    def follow(self, hits):
        """只跟随已经双帧确认在前方的另一条鱼。丢失、交叉、转镜时立即放弃跟踪。"""
        if self.following is None:
            return
        x, y = self.following
        matches = [f for f in hits if abs(f.cx-x) <= 52 and -36 <= f.cy-y <= 76]
        self.following = ((matches[0].cx, matches[0].cy) if self.active and not self.reached_divider
                          and len(matches) == 1 and matches[0].cy <= 525 else None)

    def advance(self, *, moved, before, after):
        confirmed, self.crossed_on_stride = self.crossed_on_stride, False
        if not moved or before is None or after is None:
            return
        self.local_skips = ()
        if self.active:
            self.forward_steps += 1
        if before.divider_near or after.divider_near:
            self.crossing = True
            if self.active:
                self.reached_divider = True
        # 经过隔埂时可能断续看到同一条草带。离开并连走两步只记一次。
        if self.crossing and (confirmed or not (after.gap or after.approaching)):
            # 奔跑时松键前可能已抵达下一埂。已看清中间整段直岸就记下前一埂。
            self.clear_steps += 2 if confirmed else 1
            if self.clear_steps >= 2:
                self.passed += 1
                self.crossing = bool(confirmed and after.divider_near)
                self.clear_steps = 0
                if self.reached_divider:
                    self.active = self.reached_divider = False
        else:
            self.clear_steps = 0

    def after_retraction(self, before, bank, first, current, quality):
        """只有超距被迫收回、已经另有渔获且换过站位时，复核本池靠近的一处鱼影。"""
        if (not self.active or not self.retracted_only or not self.other_caught
                or self.rechecked_pass == self.passed or self.checked_pair or self.reached_divider
                or self.local_skips or not self.forward_steps or not in_bend(bank) or not in_bend(before)
                or abs(before.angle-bank.angle)>10 or abs(before.distance-bank.distance)>24):
            return None
        if any(b.gap or b.divider_near or b.dry_crossing or b.grass_to_right or b.canopy
               or b.confidence<.46 for b in (before,bank)):
            return None
        def clear(f):
            return (getattr(f, "source", "") in ("ai_fish","ai_gold")
                    and getattr(f, "peak_contrast", 0)>=48 and 670<=f.cx<=1015 and 236<=f.cy<=540
                    and math.hypot(f.cx-640, 1.15*(f.cy-450))<=382)
        if len(first)!=1 or len(current)!=1 or not clear(first[0]) or not clear(current[0]):
            return None
        a,b=first[0],current[0]
        # 水纹偶尔压低一帧反差，此时另一帧须足够清楚，两次中心也要更接近。
        near=math.hypot(a.cx-b.cx,a.cy-b.cy)
        if min(a.peak_contrast,b.peak_contrast)<55 and (max(a.peak_contrast,b.peak_contrast)<68 or near>20):
            return None
        if is_school(a)!=is_school(b) or a.is_gold!=b.is_gold or near>41:
            return None
        target=stable_target(first,current,bank,quality=quality,before=before)
        if target is None or decide(before,bank,target).action!="fish":
            return None
        self.rechecked_pass=self.passed
        return target

    def separate_target(self, before, bank, first, current, quality):
        """超时后已钓起别的鱼，弯角里两组鱼影都被屏蔽时，最多找回一处异类目标。"""
        if (not self.active or not self.other_caught or self.checked_pair or self.reached_divider
                or self.local_skips or not self.forward_steps or not in_bend(bank) or not in_bend(before)
                or bank.dry_crossing or before.dry_crossing or bank.divider_near or before.divider_near):
            return None
        def strong(f):
            # 画面远端出现隔埂时，只比较同在脚边水面下半区的两个目标。
            return (not ((bank.gap or before.gap) and f.cy<400)
                    and getattr(f,"source","") in ("ai_fish","ai_gold")
                    and getattr(f,"peak_contrast",0)>=54)
        both=[]
        for f in current:
            if not strong(f):
                continue
            near=[p for p in first if strong(p) and math.hypot(f.cx-p.cx,f.cy-p.cy)<39]
            if (len(near)==1 and is_school(near[0])==is_school(f)
                    and near[0].is_gold==f.is_gold):
                both.append(f)
        # 两帧都要能将单鱼和鱼群分开。看不清哪一处该跳过时，维持原有跳过策略。
        pool=[f for f in both if is_school(f)!=self.missed_school and any(
              is_school(q)==self.missed_school and math.hypot(q.cx-f.cx,q.cy-f.cy)>=108
              for q in both)]
        other=stable_target(first,pool,bank,quality=quality,before=before)
        if other is not None and decide(before,bank,other).action=="fish":
            self.checked_pair=True
            return other
        return None

    def allowed(self, hits):
        if self.edge_miss is not None and not self.active:
            hits=self._edge_filter(hits)
        if not self.active:
            return [f for f in hits if not any(math.hypot(f.cx-x,f.cy-y) <= 56
                                               for x,y in self.local_skips)] if self.local_skips else hits
        # 同一池里另一条鱼也可能是同类。只跳过旧落点，明显更前或横向分离
        # 的目标仍可选。进入下一池后由过埂证据解除，避免反复追同一群鱼。
        if self.reached_divider:
            return []
        return [f for f in hits if not any(math.hypot(f.cx-x, f.cy-y) <= 75 for x,y in self.local_skips)
                and ((self.local_skips and self.forward_steps == 0) or f.cy < self.limit_y or
                (self.following and math.hypot(f.cx-self.following[0], f.cy-self.following[1]) <= 52) or
                (abs(f.cx-self.missed_x) >= 188 and f.cy < 505)
                or (is_school(f) != self.missed_school and abs(f.cx-self.missed_x) >= 98))]


@dataclass(frozen=True)
class Decision:
    action: str
    value: float
    reason: str


def shore_yaw(before, bank):
    """目标为近竖直稍偏左，已贴岸时不因约 4° 的左倾反复转镜。"""
    if (not before or not bank or abs(bank.angle-before.angle) > 5
            or abs(bank.distance-before.distance) > 30):
        return 0
    for b in (before, bank):
        if (b.canopy or b.bend_ahead or b.corner_exit or b.turn_only or b.wall_ahead
                or b.resident_step or b.grass_to_right or b.confidence < .48
                or not 22 <= b.distance <= 152 or abs(b.angle) > 13):
            return 0
    distance = min(before.distance, bank.distance)
    angle = (before.angle+bank.angle)/2
    # 离岸时透视会让平行岸线本身看起来略向左。先慢慢靠回，贴边后只需接近竖直。
    aim = -1 if distance < 72 else -4 if distance < 94 else -6 if distance < 116 else -8
    if (-4 <= angle <= 0 and distance < 72) or abs(angle-aim) < 3:
        return 0
    return int(np.clip((angle-aim)*13, -140, 205))


def bend_lane(bank):
    """旧岸尚未结束且方向仍能直行。新岸显露后立即退出，禁止斜穿草埂。"""
    return bool(bank and bank.bend_ahead and not (bank.gap or bank.dry_crossing or bank.turn_only
                or bank.canopy or bank.face_on or bank.resident_step or bank.grass_to_right)
                and 0 <= bank.angle <= 26 and 32 <= bank.distance <= 126 and bank.confidence >= .48)


def aligned_bank(bank):
    """能按住 W 通行的内岸。冲刺仍单独要求前方有连续的长直岸。"""
    if (not bank or bank.face_on or bank.bend_ahead or bank.turn_only or bank.wall_ahead
            or bank.resident_step or bank.grass_to_right):
        return False
    if bank.clear_ahead:
        return True
    if bank.canopy:
        return abs(bank.angle) <= 12 and 59 <= bank.distance <= 164 and bank.confidence >= .46
    if bank.corner_exit:
        return abs(bank.angle) < 10 and 40 <= bank.distance <= 152 and bank.confidence > .48
    if bank.gap or bank.dry_crossing:
        return (abs(bank.angle) <= 10 and 21 <= bank.distance <= 152
                and (bank.next_bank or bank.confidence >= .44))
    return (abs(bank.angle) <= (12 if bank.confidence >= .58 and not bank.approaching else 9)
            and 24 <= bank.distance <= 148
            and bank.confidence >= (.45 if bank.approaching else .43))


def linked_bank(previous, bank):
    """遮挡前后的岸向和距离必须相接。只有实际识别到草水分界才延续行进。"""
    if previous and bank and (previous.wall_ahead or bank.wall_ahead):
        # 此时 angle 可能代表下一条斜岸，判断能否衔接要看脚边水面的连续性。
        return abs(previous.distance-bank.distance) <= 40 and all(
            (b.wall_ahead or aligned_bank(b) or bend_lane(b)) and
            not (b.canopy or b.gap or b.approaching or b.dry_crossing or b.resident_step
                 or b.grass_to_right or b.face_on or b.corner_exit) for b in (previous, bank))
    if bend_lane(previous) or bend_lane(bank):
        return bool((aligned_bank(previous) or bend_lane(previous))
                    and (aligned_bank(bank) or bend_lane(bank))
                    and abs(previous.angle-bank.angle) <= 9
                    and abs(previous.distance-bank.distance) <= 27)
    return bool(aligned_bank(previous) and aligned_bank(bank)
                and abs(previous.angle-bank.angle) <= 10
                and abs(previous.distance-bank.distance) <=
                (26 if previous.canopy or bank.canopy else 40))


def entering_bend(previous, bank):
    """刚沿清晰内岸直行时出现的下一段斜岸，排除隔埂、遮挡和交互提示。"""
    if not bank or bank.wall_ahead:
        return False
    if previous and previous.wall_ahead:
        # 旧岸已滑到脚下。允许继续按 W，下一帧仍确认同一条斜岸才转镜。
        return bool(not (bank.gap or bank.canopy or bank.approaching or bank.face_on or
                         bank.grass_to_right or bank.bend_ahead or bank.resident_step or bank.corner_exit)
                    and -64 <= bank.angle <= -28 and bank.confidence >= .54 and 26 <= bank.distance <= 138
                    and abs(bank.distance-previous.distance) <= 34)
    return bool(bank and aligned_bank(previous) and not previous.canopy and abs(previous.angle) <= 8
                and not (previous.gap or previous.approaching or bank.gap or bank.approaching
                         or bank.canopy or bank.resident_step or bank.grass_to_right or bank.face_on
                         or bank.bend_ahead or bank.turn_only)
                and -64 <= bank.angle <= -44 and 26 <= bank.distance <= 138
                and abs(bank.distance-previous.distance) <= 34 and bank.confidence >= .54)


def bend_transition(previous, bank):
    """凸角刚划过脚边时两条边交替占优。只给连续水边一次复核机会。"""
    return bool(previous and previous.wall_ahead and bank and not bank.wall_ahead
                and not (bank.gap or bank.approaching or bank.canopy or bank.resident_step or
                         bank.face_on or bank.bend_ahead or bank.corner_exit or bank.grass_to_right)
                and -64 <= bank.angle <= -28 and .44 <= bank.confidence < .54
                and 32 <= bank.distance <= 118 and abs(bank.distance-previous.distance) <= 26)


def corner_yaw(angle):
    """135° 内角在俯视画面里通常约为 −56°。按实测转镜总量一次转向新岸。"""
    # 只套用于典型左弯，其他小幅纠偏仍按当前误差计算。
    if -66 <= angle <= -44:
        return int(np.clip((angle+3)*16.0, -892, -650))
    return int(np.clip((angle+2)*14.5, -600, -90))


@dataclass
class ShoreAdjustment:
    """横移后只有两帧都显示更接近合适的岸距，才算校正取得进展。"""
    attempts: int = 0
    unchanged: int = 0
    error: float | None = None

    def allow(self, before, bank):
        distance = (before.distance + bank.distance) * .5
        error = abs(distance - 63)
        if self.error is not None:
            improved = max(abs(before.distance - 63), abs(bank.distance - 63)) <= self.error - 10
            self.unchanged = 0 if improved else self.unchanged + 1
        self.attempts += 1
        self.error = error
        return self.attempts <= 5 and self.unchanged < 3


def _side_cast(before, bank, target, angle, dist, fine_tune):
    """已确认的侧方鱼影快要出画时，直岸与弯角入口采用同一套钓位判断。"""
    if target is None:
        return None
    if fine_tune and _can_close_side(bank, target) and _can_close_side(before, target):
        return Decision("right", .105, "靠近侧方鱼影，重新确认落点")
    # 花树旁实录中，岸距停在 104 或 116 px。两次横移后再前进会重置微调计数，
    # 让同一条鱼在右下角等上数秒。只在清晰直岸试瞄，松手仍由白圈和新鱼影决定。
    if (not fine_tune and 102 < dist <= 124 and abs(angle) <= 9
            and 890 <= target.cx <= 1112 and 363 <= target.cy <= 558
            and math.hypot(target.cx-640, 1.15*(target.cy-455)) <= 474
            and getattr(target, "source", "") in ("ai_fish","ai_gold")
            and getattr(target, "peak_contrast", 0) >= 55
            and all(b.clear_ahead and 100 <= b.distance <= 124 and b.confidence >= .63
                    and abs(b.angle) <= 9 and not (b.gap or b.wall_ahead or b.approaching
                    or b.bend_ahead or b.canopy or b.dry_crossing or b.grass_to_right
                    or b.resident_step or b.face_on or b.corner_exit or b.turn_only)
                    for b in (before,bank))):
        return Decision("fish", 0, "横移后仍有侧鱼，原地复核")
    if (650 <= target.cx <= 1120
            and (510 <= target.cy <= 660 or (target.cx > 1040 and 340 <= target.cy < 510))
            and math.hypot(target.cx-640, target.cy-455) <= 495
            and 22 <= dist <= 110 and abs(angle) <= 22 and not (bank.dry_crossing or before.dry_crossing)):
        if target.cx > 1010 and dist > 76 and fine_tune and not bank.gap:
            return Decision("right", .105, "下缘鱼影靠近后再抛竿")
        return Decision("fish", 0, "驻足复核侧方或下缘鱼影")
    return None


def decide(before, bank, target=None, *, fine_tune=True):
    if before is None or bank is None:
        return Decision("hold", 0, "看不清内岸")
    wall = bank.wall_ahead and before.wall_ahead and linked_bank(before, bank)
    if (not wall and abs(bank.angle - before.angle) > 15) or abs(bank.distance - before.distance) > 43:
        return Decision("hold", 0, "两帧岸线不一致")
    angle = (bank.angle + before.angle) * .5
    dist = (bank.distance + before.distance) * .5
    if bank.resident_step or before.resident_step:
        if bank.resident_step != before.resident_step:
            return Decision("hold", 0, "等候岸边居民位置稳定")
        if bank.resident_step == "left":
            return Decision("left", .18, "居民挡住转角，向内侧草地让一步")
        return Decision("forward", .21, "前方草地畅通，绕过岸边居民")
    if bank.face_on or before.face_on:
        if bank.face_on and before.face_on:
            reason = ("左前方发现鱼影，原地转向新岸再锁定" if target is not None and target.cx < 545
                      else "正对水面，原地左转重新确认内岸和鱼影")
            return Decision("yaw", -1270, reason)
        return Decision("hold", 0, "等待正面岸线稳定")
    # 只扩大旧岸仍在的弯角侧方范围，不向右横穿。原生白实线与松手复核仍需通过。
    if bend_side(before, target) and bend_side(bank, target):
        return Decision("fish", 0, "转镜前复核右侧边缘鱼影")
    # 转弯前先处理已经能钓到的目标。画面下方的鱼尤其容易转到背后。
    if (target is not None and not (bank.canopy or before.canopy or bank.dry_crossing or
            before.dry_crossing or bank.grass_to_right or before.grass_to_right)
            and 22 <= dist <= 115 and -67 <= angle <= 30
            and min(bank.confidence,before.confidence) >= .46
            and ((632 <= target.cx <= 1070 and 233 <= target.cy <= 614)
                 or (bend_front(before,target) and bend_front(bank,target))
                 or (angle <= -42 and 522 <= target.cx < 632 and 205 <= target.cy <= 332))
            and math.hypot(target.cx-640, 1.15*(target.cy-450)) <= 444
            and (wall or bank.bend_ahead or bank.turn_only or bank.approaching or bank.corner_exit
                 or bank.divider_near or angle <= -24)):
        return Decision("fish", 0, "先钓弯角近鱼，再转向下一岸")
    if wall:
        return (_side_cast(before, bank, target, angle, dist, fine_tune)
                or Decision("forward", .16, "沿连续水边走到拐点"))
    if target is not None and target.cx < 545 and angle <= -38:
        return Decision("yaw", corner_yaw(angle), "转向前方岸边鱼影")
    if bank.bend_ahead or before.bend_ahead:
        if not (bank.bend_ahead and before.bend_ahead):
            return Decision("hold", 0, "复核前方拐点")
        if 30 <= angle <= 48 and min(before.distance,bank.distance) >= 88:
            return Decision("diagonal", .14, "沿脚边草岸斜行接近拐点")
        # 同一处折角可能轮流读到前方新岸和脚边旧岸。两张图均已通过
        # bend_ahead 的草地与两岸交汇检查时，贴岸走近一些，避免马上反转镜头。
        if (36 <= angle <= 48 and min(before.distance,bank.distance) >= 72
                and min(before.confidence,bank.confidence) >= .55
                and abs(before.angle-bank.angle) <= 6 and abs(before.distance-bank.distance) <= 12
                and not any(b.gap or b.dry_crossing or b.canopy or b.turn_only for b in (before,bank))):
            return Decision("diagonal", .10, "沿已确认的近岸走到拐点")
        if angle <= 26 and dist <= 126:
            return Decision("forward", .15, "沿旧岸走近拐点再转镜")
        return Decision("yaw", 185, "沿脚边草岸调整视角")
    if bank.turn_only or before.turn_only:
        if -68 <= angle <= -10 and 20 <= dist <= 172:
            return Decision("yaw", corner_yaw(angle), "转向下一段内岸")
        return Decision("hold", 0, "转角方向未确认")
    if bank.canopy or before.canopy:
        if (bank.canopy and before.canopy and 12 < abs(angle) <= 26
                and min(before.confidence, bank.confidence) >= .65
                and abs(bank.angle-before.angle) <= 5 and abs(bank.distance-before.distance) <= 22):
            return Decision("yaw", int((angle+2)*13), "按花树外侧的草水分界原地转正")
        if (abs(angle) <= 12 and 59 <= dist <= 164 and min(before.confidence, bank.confidence) >= .43
                and abs(bank.distance-before.distance) <= 24):
            return Decision("forward", .10, "花树遮住人物，沿已确认的草岸前进")
        return Decision("hold", 0, "花树遮挡，等待双帧确认")
    if bank.corner_exit or before.corner_exit:
        # 从旧岸转到已经对正的新岸，脚后方那条岸不再作为横移依据。
        if (bank.corner_exit and before.corner_exit and abs(angle) < 10
                and 40 <= dist <= 200 and min(before.confidence,bank.confidence) > .48):
            return Decision("forward", .105, "新岸已对正，短步走过转角")
        return Decision("hold", 0, "等待转角前方岸线稳定")
    if bank.grass_to_right and before.grass_to_right:
        return Decision("right", .165 if dist >= 170 else .115, "右侧草地清晰，靠近新岸")
    if angle > 36 or angle < -78 or dist > 190:
        return Decision("hold", 0, "朝向或岸距偏差过大")
    # 过埂时继续按 W。即使脚贴到下一池的边界，也不预先横移。
    if (bank.divider_near or before.divider_near or bank.dry_crossing or before.dry_crossing):
        if abs(angle) <= 11 and (21 <= dist <= 157 or (before.next_bank and bank.next_bank)):
            return Decision("forward", .22, "沿内岸直行越过分界点")
        if bank.dry_crossing or before.dry_crossing:
            return Decision("hold", 0, "复核内岸方向")
    side = _side_cast(before, bank, target, angle, dist, fine_tune)
    if side:
        return side
    # 直岸优先用镜头把 W 的前进方向对准岸边，不能让小幅右偏不断累积。
    # 已经能直接抛竿时保持当前视角，避免把目标甩出画面。
    within_reach = (target is not None and 236 <= target.cy <= 525 and target.cx <= 1070
                    and not (target.cx > 954 and target.cy < 338))
    if not within_reach:
        correction = shore_yaw(before, bank)
        if correction and not (before.clear_ahead and bank.clear_ahead):
            return Decision("yaw", correction, "微调朝向后贴岸前进")
    # 鱼在抛竿极限附近游动时多走一点。让转身后的鱼仍处在抛竿范围内。
    if (target is not None and target.cy < 268 and abs(angle) < 10
            and not (bank.gap or bank.approaching) and 24 <= dist <= 148):
        return Decision("forward", .21, "沿岸走到鱼影侧前方")
    # 远角的鱼横向距离已接近抛竿极限，先沿岸走到侧面。
    if target is not None and target.cx > 954 and target.cy < 338 and abs(angle) < 10 and 32 <= dist <= 102:
        return Decision("forward", .18, "先沿岸接近远角鱼影")
    # The avatar can cast to its right even at a bend. Complete that cast
    # before reorienting, otherwise the fish may disappear behind the player.
    if (target is not None and not bank.approaching and abs(angle) <= 53 and 27 <= dist <= 99
            and target.cx <= 1040 and 236 <= target.cy <= 510):
        return Decision("fish", 0, "驻足瞄准")
    if bank.gap and before.gap and abs(angle) <= 11 and 25 <= dist <= 144:
        return Decision("forward", .22, "沿内岸直行越过分界点")
    if abs(angle) >= 10:
        # Bounded yaw, no forward movement until a fresh pair of frames agrees.
        if -68 <= angle <= -26:
            return Decision("yaw", corner_yaw(angle), "转向下一段内岸")
        gain = 9 if abs(angle) <= 14 else 12 if bank.gap else 15.5
        return Decision("yaw", int(np.clip(angle * gain, -580, 320)), "顺着内岸转镜")
    if dist < 20:
        return Decision("hold", 0, "复核脚边岸线")
    if dist > 102 and not bank.gap:
        if (not within_reach and dist <= 148 and -9 <= angle <= 4
                and min(before.confidence,bank.confidence) >= .52):
            return Decision("forward", .16, "保持前进，顺着微斜的岸线靠近")
        return Decision("right", .10, "靠近岸边")
    if bank.approaching:
        return Decision("forward", .19, "沿内岸接近下一池")
    if target is not None:
        if target.cy < 236:
            return Decision("forward", .18, "沿岸接近前方鱼影")
        if fine_tune and target.cx > 1020 and dist > 75 and not bank.gap:
            return Decision("right", .105, "岸上微调钓位")
        if target.cx <= 1070 and target.cy <= 525:
            return Decision("fish", 0, "驻足瞄准")
    straight = not bank.gap and abs(angle) <= 6 and 46 <= dist <= 92 and bank.confidence > .65
    return Decision("forward", .11 if bank.gap else .24 if straight else .16,
                    "短步通过分隔草埂" if bank.gap else "沿内圈前进")


def slope_room(bank, *, moving=False):
    """斜岸交点之前可沿现有方向继续的距离，单位为 720p 画面像素。"""
    if (not bank or bank.gap or bank.divider_near or bank.approaching or bank.canopy
            or bank.resident_step or bank.grass_to_right or bank.dry_crossing
            or bank.corner_exit or bank.face_on or not -64<=bank.angle<=8
            or bank.confidence<(.41 if moving or not bank.wall_ahead else .50) or not 28<=bank.distance<=108):
        return 0
    run=getattr(bank,'wall_run_px',0)
    return run if (48 if moving else 72)<=run<=200 else 0


def slope_priority(hits):
    # 先保留右下、三点钟和近身鱼影，不能因为前方有鱼就跳过。
    return any((getattr(h,"is_gold",False) or (754<=h.cx<=1175 and 155<=h.cy<=663)
                or (505<=h.cx<754 and 274<=h.cy<=640)) for h in hits)


def corner_risk(hits, remaining):
    """只在当前右侧的鱼还能留在抛竿范围内时，才值得一起向前。"""
    for f in hits:
        if getattr(f, "is_gold", False):
            return True
        x, y = f.cx, f.cy
        if not (492 <= x <= 1176 and 75 <= y <= 665):
            continue
        if y >= 462 or (x >= 740 and y >= 374 and y+remaining >= 477):
            return True
        # 靠近时画面会放大。右边缘的鱼和已经贴脚的鱼不拿来冒险。
        if (x >= 740 and y >= 210 and
                (x > 1028 or math.hypot((x-640)*1.08, 1.15*(y+remaining-450)) > 430)):
            return True
    return False


def shared_corner(before, bank, target, prior, hits, *, moving=False):
    """估计往同一凸角走一小段能覆盖的目标数，不缓存鱼位。"""
    room, old = slope_room(bank), slope_room(before, moving=True)
    if (room < 84 or not old or abs(room-old)>44 or abs(before.distance-bank.distance)>22
            or len(prior)<2 or len(hits)<2 or corner_risk(hits,room) or corner_risk(prior,old)):
        return 0
    # 没有当前钓点的稳定单鱼和鱼群，不能用一片暗色/一群小鱼的多个框凑数。
    def solid(f):
        return (getattr(f,"source","")=="ai_fish" and getattr(f,"peak_contrast",0)>=45
                and 373<=f.cx<=1028 and 70<=f.cy<=395)
    pairs=[]
    used=set()
    for f in hits:
        if not solid(f):
            continue
        match=min(((math.hypot(p.cx-f.cx,p.cy-f.cy),i) for i,p in enumerate(prior)
                   if i not in used and solid(p)
                   # 鱼群边缘散开时模型会把同一鱼影判为单鱼，只在很近时允许作走位证据。
                   and (is_school(p)==is_school(f) or math.hypot(p.cx-f.cx,p.cy-f.cy)<=16)
                   and abs(p.cx-f.cx)<=40 and -18<=f.cy-p.cy<=(78 if moving else 32)),default=None)
        if match is None or any(math.hypot(g.cx-f.cx,g.cy-f.cy)<88 for g in pairs):
            continue
        if math.hypot(1.08*(f.cx-640),1.15*(f.cy+.80*(room-24)-450))>418:
            continue
        used.add(match[1])
        pairs.append(f)
    if len(pairs)<2 or (target is not None and not any(f is target for f in pairs)):
        return 0
    # 远端与侧方都要有鱼。都在一个方向、现在就能连钓时维持原站位。
    if not any(493<=p.cx<=932 and p.cy<=232 and
               any(q.cx>=744 and 185<=q.cy<=372 and
                   (q.cy-p.cy>=58 or q.cx-p.cx>=166) for q in pairs if q is not p)
               for p in pairs):
        return 0
    return len(pairs)


def slope_front(f):
    return (f is not None and not getattr(f,"is_gold",False)
            and 514<=f.cx<754 and 113<=f.cy<=263
            and getattr(f,"source","")=="ai_fish" and getattr(f,"peak_contrast",0)>=49)


def approach_slope(before,bank,target,prior,hits):
    """两帧均有余地，前方有鱼却尚未贴到斜岸。新钓位要重选目标。"""
    a,b=slope_room(before,moving=True),slope_room(bank)
    if (not a or not b or abs(a-b)>49 or abs(before.distance-bank.distance)>25
            or not slope_front(target) or slope_priority(hits) or slope_priority(prior)):
        return False
    return (any(slope_front(f) and math.hypot(f.cx-target.cx,f.cy-target.cy)<28 for f in hits)
            and any(slope_front(f) and abs(f.cx-target.cx)<=54
                    and -29<=target.cy-f.cy<=91 for f in prior))


def straight_corner_cast(before, bank, target, prior, hits):
    """折角前方水域被近岸挡住时，沿当前直岸走近再抛。"""
    if (target is None or len(hits)!=1 or len(prior)!=1
            or not linked_bank(before,bank)
            or not all(b.wall_ahead and b.clear_ahead and abs(b.angle)<=8
                       and 54<=b.distance<=102 and b.confidence>=.56
                       and not (b.turn_only or b.divider_near or b.bend_ahead)
                       for b in (before,bank))
            or abs(before.distance-bank.distance)>14 or abs(before.angle-bank.angle)>5
            or decide(before,bank).action!="forward"):
        return False
    # 单鱼在内岸延长线的近陆一侧时，准星容易一直处于红叉。
    # 两次都只看见该鱼，且当前岸线允许直行，才沿墙靠近一次。
    def blocked(b,f):
        edge=640+b.distance+math.tan(math.radians(b.angle))*(455-f.cy)
        return (getattr(f,"source","")=="ai_fish" and not is_school(f) and not f.is_gold
                and f.peak_contrast>=60 and 640<=f.cx<=732 and 148<=f.cy<=202
                and -72<=f.cx-edge<=18 and f.cx<=640+b.distance+5)
    return (blocked(before,prior[0]) and blocked(bank,target) and blocked(bank,hits[0])
            and math.hypot(target.cx-prior[0].cx,target.cy-prior[0].cy)<=25
            and math.hypot(target.cx-hits[0].cx,target.cy-hits[0].cy)<=15)


def approach_high_corner(before, bank, target, prior, hits):
    """两帧都能沿原岸前进，且唯一目标贴近远端时，先沿岸走近再重新看鱼。"""
    if (target is None or len(hits)!=1 or len(prior)!=1 or not linked_bank(before,bank)
            or not (before.wall_ahead and bank.wall_ahead)
            or not all(-45<=b.angle<=-26 and 28<=b.distance<=100 and b.confidence>=.5
                       and not (b.bend_ahead or b.face_on or b.canopy or b.resident_step)
                       for b in (before,bank))
            or decide(before,bank).action!="forward"):
        return False
    def high(f):
        return (getattr(f,"source","")=="ai_fish" and not is_school(f)
                and not getattr(f,"is_gold",False) and 718<=f.cx<=870
                and 125<=f.cy<=178 and getattr(f,"peak_contrast",0)>=55)
    return (high(target) and high(prior[0]) and abs(target.cx-prior[0].cx)<=33
            and -16<=target.cy-prior[0].cy<=6 and abs(before.angle-bank.angle)<=9)


def _clear_straight(before, bank):
    """只有两帧都看清同一段直岸时，才可把找鱼的下一帧放在行走中。"""
    return (linked_bank(before, bank) and all(
        b.clear_ahead and not (needs_review(b) or b.canopy or b.dry_crossing)
        and abs(b.angle) <= 9 and 24 <= b.distance <= 110 and b.confidence >= .55
        for b in (before, bank)))


def _urgent(fish, bank):
    return (getattr(fish, "is_gold", False) or fish.cy >= 490
            or _can_close_side(bank, fish))


def verify_on_stride(before, bank, hits, previous, *, elapsed):
    """已停过又起步时，不为第一张图里的前方孤立鱼影立即松开 W。"""
    if (elapsed>=.32 or not hits or not linked_bank(before,bank)
            or not all(abs(b.angle)<=9 and 30<=b.distance<=116 and b.confidence>=.47
                       and not (b.canopy or in_bend(b) or b.dry_crossing or b.resident_step or
                                b.grass_to_right or b.approaching or b.gap and not b.next_bank)
                       for b in (before,bank))):
        return False
    for f in hits:
        if (_urgent(f,bank) or f.cy>=400 or f.cx<640 or f.cx>1040
                or math.hypot(f.cx-640,f.cy-455)<190
                or any(abs(q.cx-f.cx)<60 and -40<=f.cy-q.cy<=112 for q in previous)):
            return False
    return True


def splitter_brake(before, bank, hits, previous_hits):
    """隔埂冲刺时，仅预判松开 W 的时机。停稳后必须重拍两帧才能选鱼。"""
    if not hits or not previous_hits or not all(
            b and b.gap and b.next_bank and b.divider_near and abs(b.angle)<=10
            and 26<=b.distance<=117 and b.confidence>=.5 and not (
                b.canopy or b.wall_ahead or b.turn_only or b.resident_step or
                b.grass_to_right or b.face_on or b.approaching or b.corner_exit)
            for b in (before,bank)):
        return False
    def strong(f):
        return (getattr(f,'source','') in ('ai_fish','ai_gold')
                and getattr(f,'peak_contrast',0)>=55)
    for fish in hits:
        if not (strong(fish) and 1000<=fish.cx<=1120 and 358<=fish.cy<=470):
            continue
        for prev in previous_hits:
            if not (strong(prev) and fish.is_gold==prev.is_gold and is_school(prev)==is_school(fish)):
                continue
            dx,dy=fish.cx-prev.cx,fish.cy-prev.cy
            # 15:01 花树旁，单鱼两帧下移 44 和 59 像素。等隔埂完全消失才刹车，
            # 惯性会把它送至餐食栏。只为持续向右下移动、即将进入遮挡区的对象松键。
            if (-6<=dx<=43 and 23<=dy<=99 and fish.cx+2*dx>=1080 and fish.cy+2*dy>=449):
                return True
    return False


def stride_brake(before, bank, hits, *, sprint, walking, pending=False, previous_hits=None):
    """返回 stop / check / go。直岸步行时给不稳定的补检鱼影一帧时间。"""
    close = [f for f in hits if braking_range(f, bank, sprint=sprint)]
    if not close:
        return "go"
    if walking and not sprint and not pending and _clear_straight(before, bank):
        for f in close:
            if _urgent(f,bank):
                return "stop"
            source = getattr(f, "source", "")
            if source in ("pond_night", "pond_school", "pond_single"):
                continue
            # 新进入视野的普通单鱼在远侧只出现一帧，适合边走边确认。
            # 已在靠近的目标、金色、下缘和近身目标不额外延迟。
            if (source != "ai_fish" or previous_hits is None or f.cy > 395
                    or math.hypot(f.cx-640,f.cy-455) < 205
                    or any(abs(h.cx-f.cx) <= 54 and -32 <= f.cy-h.cy <= 98
                           for h in previous_hits)):
                return "stop"
        return "check"
    return "stop"


def travel_plan(plan, before, bank, hits, *, skip_steps=False, prior_hits=None):
    if skip_steps or not linked_bank(before, bank):
        return plan
    # 小角度纠偏交给行进中的镜头，不在每个观测周期抬键。
    if plan.action != "forward" and not (plan.action == "yaw" and abs(plan.value) <= 145
                                         and shore_yaw(before, bank) == plan.value):
        return plan
    # 已经停下看了两帧。如果前一帧有影、后一帧已消失，旧坐标不应再把
    # 长按退回 0.16 秒短步。对快出画、金色和侧方的当前鱼影仍立即处理。
    if (prior_hits is not None and plan.action == "forward" and not hits
            and not (in_bend(before) or in_bend(bank))):
        # 过埂时旧池会从画面下方消失。当前帧已空且内岸相接，沿途重新观察。
        braking = []
    elif prior_hits is not None and plan.action == "forward" and _clear_straight(before, bank):
        braking = [f for f in hits if _urgent(f, bank) or _seen_before(f, prior_hits)]
    else:
        braking = hits if prior_hits is None else prior_hits + hits
    if any(braking_range(f, bank) for f in braking):
        return plan
    if bank.wall_ahead:
        return Decision("cruise", 4.50, "保持 W 贴边过弯，走到折角再转镜")
    if bend_lane(bank):
        return Decision("cruise", .78, "沿旧岸连续走到拐点")
    if hits or prior_hits:
        return Decision("cruise", 4.50, "沿岸连续接近前方鱼影")
    return Decision("cruise", 4.50, "沿内岸持续前进，沿途找鱼")


def scene_moved(previous, current):
    """Ignore the character, HUD and most of the animated surface when checking progress."""
    def patches(frame):
        img = cv2.cvtColor(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2GRAY)
        return np.hstack((img[51:145, 76:142], img[51:145, 174:207]))
    diff = cv2.absdiff(patches(previous), patches(current))
    if np.count_nonzero(diff > 7) > .032 * diff.size:
        return True
    # 贴近草角时，人物两旁可能都是净色草地。用池面与隔埂的长边
    # 复核位移，忽略单个波光、鱼影、小片花瓣和屏幕中央的人物动作。
    def boundary(frame):
        view = cv2.resize(frame[120:620, 680:1100], (105, 125), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
        grass = cv2.inRange(hsv, (19, 125, 58), (49, 255, 255))
        return cv2.medianBlur(grass, 5)
    changed = cv2.absdiff(boundary(previous), boundary(current))
    strips = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 10), np.uint8))
    return cv2.countNonZero(strips) >= 160
