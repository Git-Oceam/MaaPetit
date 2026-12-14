"""MaaPetit eight-pond inner-bank patrol, foreground only."""
from __future__ import annotations

import threading
import time

from maa.custom_action import CustomAction
from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.coastal_vision import normalize_fish_target_quality, resolve_coastal_cast_strategy
from maapetit.agent.daily.exploration import DialogueDetector
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.fishing_shared import FishingModeConfig, pitch_to_top_down
from maapetit.agent.fishing_stop import FishingStopController, parse_fishing_stop_policy
from maapetit.agent.fishing_vision import FishingVision
from maapetit.agent.game_view import DisplayProfile
from maapetit.agent.game_keys import Binding
from maapetit.agent.navigation.beacon_nav import VK_LSHIFT, sprint_button_state
from maapetit.agent.network_recovery import NetworkReconnectGuard
from maapetit.agent.registration import agent_action
from maapetit.agent.task_control import task_time
from .pond_bank import analyze_bank, divider_stride, lower_edge_cast, retry_divider_stride, _rear_lip
from .pond_logic import (Decision, PassGuard, PondDetector, ShoreAdjustment, aligned_bank, bend_front, bend_lane, bend_transition, braking_range,
                         corner_yaw, decide, entering_bend, in_bend, is_school, linked_bank, needs_review, scene_moved, shore_yaw,
                         motion_hint, stable_target, stride_brake, travel_plan, verify_on_stride, bend_side,
                         splitter_brake, approach_high_corner, straight_corner_cast,
                         slope_room, slope_front, slope_priority, approach_slope, shared_corner, corner_risk)
from .pond_motion import pan, pan_duration
from .pond_overlay import RunPanel
from .pond_fish import fish_once, _eat, make_pre_eat_ready_fn
from .pond_food import PondFoodVision, needs_food
from .pond_recovery import BankRecovery, relink_stride, weak_straight
from .pond_stats import start_stats


class _PondContext:
    """沿用原版的日志落盘和客户端通知，只对本次八池消息取消动作前后各 200 ms。"""

    def __init__(self, context):
        self._context = context

    def __getattr__(self, name):
        return getattr(self._context, name)

    def run_task(self, entry, pipeline_override=None):
        if entry == "MaaPetit_Daily_Message":
            overrides = dict(pipeline_override or {})
            overrides[entry] = {**overrides.get(entry, {}), "pre_delay": 0, "post_delay": 0}
            pipeline_override = overrides
        return self._context.run_task(entry, pipeline_override)


# 单节点任务直接返回失败。额外调用 post_stop 会把保护停步抢先当成手动停止。
@agent_action("maapetit.pond8")
class PondPatrol(CustomAction):
    # 独立试跑器可在试跑结束前要求收尾。客户端的持续运行没有预设终点。
    finish_requested = None
    trace = None
    stride_trace = None
    fish_trace = None
    def run(self, context, argv):
        self.completed = False
        params = parse_custom_param(argv.custom_action_param)
        mode = params.get("mode", "observe")
        if mode not in ("observe", "walk", "one", "loop", "count", "minutes", "custom"):
            return False
        rt = Runtime(_PondContext(context))
        bound = 0
        if mode in ("count", "minutes"):
            raw = str(params.get(mode, "")).strip()
            if (not raw.isascii() or not raw.isdigit() or len(raw) > 4
                    or not 1 <= int(raw) <= (1440 if mode == "minutes" else 9999)):
                rt.log("请检查阎无殇鱼塘任务的时长或条数，数值无效，已停止。")
                return False
            bound = int(raw)
        rt._pond_policy = parse_fishing_stop_policy(
            {"custom_stop": mode == "custom",
             "custom_target_catches": params.get("custom_target_catches"),
             "custom_max_duration_minutes": params.get("custom_max_duration_minutes"),
             "no_catch_stop_minutes": params.get("no_catch_stop_minutes", 0)},
            mode="coastal", patrol_only=mode in ("observe", "walk"))
        if (rt._pond_policy.is_invalid_custom or rt._pond_policy.target_catches > 9999
                or rt._pond_policy.max_duration_minutes > 1440):
            rt.log("请填写目标条数（1 至 9999）或最长分钟（1 至 1440），至少一项。")
            return False
        # 与海岸、鱼塘原生任务共用全局开关和次数上限。整个任务只创建一次计数器。
        if mode in ("loop", "count", "minutes", "custom"):
            rt._pond_network = NetworkReconnectGuard.from_context(context, params=params)
        rt._pond_quality = normalize_fish_target_quality(params.get("target_quality"))
        rt._pond_strategy = (resolve_coastal_cast_strategy(params["cast_strategy"])
                             if params.get("cast_strategy") in ("center_recheck", "classic", "flick_cast") else None)
        rt._pond_auto_eat = params.get("auto_eat", True)
        rt._pond_auto_sprint = params.get("auto_sprint", True)
        rt._pond_stats = start_stats(mode, enabled=params.get("record_stats", True),
                                     names=params.get("record_harvest", True),
                                     radiant=params.get("auto_radiant_screenshot") is True,
                                     trial=PondPatrol.trace is not None)
        try:
            self.completed = patrol(rt, mode, bound)
            return self.completed
        finally:
            # patrol 的清理先松开所有输入。统计结算不再访问控制器。
            if getattr(rt, "_pond_panel", None):
                rt._pond_panel.close()
            if rt._pond_stats:
                rt._pond_stats.finish(self.completed, rt)


def along_bank(rt, adapter, detector, idle, bypass, budget, start_bank, *, aim_slope=False, together=0):
    """按住前进的同时看岸找鱼。返回沿途的隔埂或起点，后续需再确认位移。"""
    key = adapter.bindings.get("forward")
    if key.kind != "key" or key.code in adapter.held or not adapter.foreground():
        return None
    finished = threading.Event()
    expired = threading.Event()
    start = time.monotonic()
    end = start + min(budget, 4.50)
    heartbeat = start + .24
    def pulse():
        nonlocal heartbeat
        now = time.monotonic()
        if now >= min(heartbeat, end):
            expired.set()
        if expired.is_set() or key.code not in adapter.held:
            return False
        heartbeat = now + .24
        return True
    def guard():
        # Maa 的 Agent 控制器只能由动作线程收发请求。并行 post_key_up 会
        # 与截图的 WaitReverseResponse 串线。这里仅用 Win32 本地应急松键，
        # 不触碰控制器、任务状态和 held 集合，正常收尾始终在动作线程完成。
        while not finished.wait(.015):
            if time.monotonic() >= min(heartbeat, end + .055) or not adapter.foreground():
                expired.set()
                adapter.force_key_up(key.code)
                return
    watcher = threading.Thread(target=guard, daemon=True, name="pond-native-release")
    frames = 0
    distance_ref = start_bank
    previous = start_bank
    last_yaw = start - 1
    corrections = 0
    sprint_tap = False
    running = saw_run = False
    pending_shadow = False
    previous_hits = []
    prior_visible = []
    new_front = None
    transition = False
    corner_checks = 0
    flickers = 0
    empty = 0
    held_across = False
    approach = None
    corner = None
    corner_result = None
    follow_until = 0.
    clean_after = 0
    covered = rechecks = relinks = 0
    at_bend = None
    wall_frames = 0
    wall_since = None
    slope_until = end if aim_slope else None
    slope_from = slope_room(start_bank) if aim_slope else 0
    last_progress = None
    skipped_at = None
    checked_at = start
    reason = "连续段结束"
    adapter.check()
    try:
        adapter._down(key)
        watcher.start()
        while not expired.is_set() and time.monotonic() + .040 < end and not rt.stopped:
            if not adapter.foreground() or key.code not in adapter.held:
                return None
            frame = rt.capture()
            if expired.is_set() or time.monotonic() >= end:
                break
            if not idle(frame):
                reason = "复核游戏画面"
                break
            cut = getattr(detector, "water_cut", None)
            bank = analyze_bank(frame, exiting=previous.corner_exit, cut=cut)
            # 仅在刚刚对正的直岸上允许一次立即重拍。没有延长松键保护时间，
            # 两次都缺岸、遇到菜单、失焦或出现明确拐角时不盲走。
            just_turned = corner is not None and corner_result is None
            if (weak_straight(bank) and (bank is None or not linked_bank(previous,bank))
                    and aligned_bank(previous) and abs(previous.angle) <= 8
                    and not (previous.corner_exit or previous.approaching or approach)
                    and min(end, heartbeat)-time.monotonic() > .085):
                rechecks += 1
                first = frame
                frame = rt.capture()
                if expired.is_set() or time.monotonic() >= end or not idle(frame):
                    reason = "复核游戏画面"
                    break
                bank = analyze_bank(frame, cut=cut)
                if weak_straight(bank) and min(end, heartbeat)-time.monotonic() > .055:
                    recovered = relink_stride(first, frame, previous, cut, turned=just_turned)
                    if recovered is not None:
                        bank, detector.water_cut = recovered
                        relinks += 1
            glow = sprint_button_state(frame)
            if glow is not None:
                running = bool(glow)
                saw_run |= running
            if PondPatrol.stride_trace:
                PondPatrol.stride_trace(bank, glow)
            # 已走在隔埂上时，身后旧岸会先消失。前方岸线延续即可保持 W。
            follow = (bank and previous.gap and bank.gap and bank.divider_near
                      and not (bank.canopy or bank.turn_only or bank.resident_step)
                      and (bank.next_bank or (previous.clear_ahead and bank.confidence >= .47))
                      and abs(bank.angle) <= 14 and abs(bank.angle-previous.angle) <= 12
                      and (24 <= bank.distance <= 152 or bank.next_bank)
                      and abs(bank.distance-previous.distance) <= 32)
            # 水边有碰撞。连续两帧看见典型内角时贴着旧岸再走一帧，
            # 把这段时间用来检查鱼影，然后按两帧的平均方向转一次镜头。
            turning = (corner is None and end-time.monotonic() > .75
                       and entering_bend(previous, bank))
            straight = linked_bank(previous, bank) or (time.monotonic() <= follow_until and aligned_bank(bank))
            bridge = (not transition and corner is None and approach is None
                      and bend_transition(previous,bank) and not running and end-time.monotonic() > .90)
            # 保持 W 接近前方斜边时先检查剩余空间，不能沿新岸一直冲过去。
            if slope_until is not None:
                remaining=slope_room(bank,moving=True)
                if not remaining or remaining>slope_from+28 or running or time.monotonic()>=slope_until:
                    reason="接近斜岸或岸形改变，松开 W 原地重新选鱼"
                    break
            if slope_until is None and not (straight or follow or turning or bridge):
                reason = ("接近转角" if bank and (bank.turn_only or bank.bend_ahead or bank.angle <= -24)
                          else f"复核岸线 {bank.angle:+.0f}°/{bank.distance:.0f}px/{bank.confidence:.2f}"
                          if bank else "暂未看清岸线")
                break
            if bank.wall_ahead:
                if wall_since is None:
                    wall_since = time.monotonic()
                if time.monotonic() - wall_since >= 1.5:
                    reason = "贴边后仍未到达拐点，复核位置"
                    break
                wall_frames += 1
                at_bend = None
            elif bend_lane(bank):
                if at_bend is None:
                    at_bend = time.monotonic()
                if time.monotonic()-at_bend >= .70:
                    reason = "已到旧岸尽头，复核拐点"
                    break
            else:
                at_bend = None
            if not bank.clear_ahead:
                covered += 1
            # 在同一次长按内也检查卡脚，毋须等到连续多轮均无位移。
            if last_progress is None or time.monotonic()-checked_at >= .85:
                if last_progress is not None and not scene_moved(last_progress, frame):
                    reason = "地面未见位移，复核脚边"
                    break
                last_progress, checked_at = frame, time.monotonic()
            if corner is not None and corner_result is None:
                corner_result = bank.angle
            if bank.divider_near and previous.divider_near:
                distance_ref = bank
            if distance_ref.divider_near:
                clean_after = clean_after+1 if not (bank.gap or bank.approaching) else 0
                held_across |= clean_after >= 2
            frames += 1
            hits = detector(frame)
            # 直岸直接走进弯角时也给旧池一次补检。刚从停步选鱼起步则已经查过。
            if bank.wall_ahead and wall_frames == 1 and not start_bank.wall_ahead and hasattr(detector, "review"):
                if min(end, heartbeat)-time.monotonic() < .090:
                    reason = "贴边前停步复查本池"
                    break
                hits = detector.review(frame, hits)
            left = 522 if bank.wall_ahead else 545
            visible = [f for f in hits if left <= f.cx <= 1140 and 65 <= f.cy <= 660 or bend_side(bank,f)]
            # 起步不等于已经换了钓位。保留未见准星的旧点，直到实际看到地面移动。
            if bypass.local_skips and not bypass.active:
                if skipped_at is None:
                    skipped_at = frame
                elif time.monotonic()-start >= .20 and scene_moved(skipped_at,frame):
                    bypass.local_skips = ()
            if in_bend(bank):
                bypass.edge_miss = None
            bypass.follow(visible)
            if bypass.active and not turning and not held_across and bypass.new_front(prior_visible,visible,bank):
                new_front=bypass.following
            prior_visible=visible
            # 正在走路且两帧确认前方鱼时，接着按 W 走完这一小段，无需抬键重按。
            if (slope_until is None and not running and not turning and not just_turned
                    and not bypass.active and not bypass.local_skips and not sprint_tap
                    and slope_room(bank)):
                together = shared_corner(previous,bank,None,previous_hits,visible,moving=True)
                if together or any(approach_slope(previous,bank,f,previous_hits,visible)
                                   for f in visible if slope_front(f)):
                    slope_from=slope_room(bank)
                    slope_until=min(end,time.monotonic()+.49)
            if slope_until is not None:
                if together and corner_risk(visible, slope_room(bank,moving=True)):
                    reason="靠近转角时出现近身或边缘鱼，停下优先复查"
                    break
                if not together and slope_priority(visible):
                    reason="右侧近鱼进入视野，结束靠近斜岸"
                    break
                if not pulse():
                    break
                previous, previous_hits, empty = bank, visible, 0
                finished.wait(.018)
                continue
            if turning:
                close = any((186 <= f.cy <= 626 and 520 <= f.cx <= 1110) or bend_front(bank, f) or bend_side(bank,f)
                            for f in bypass.allowed(hits))
                # 快速转镜不会经过停步选鱼。给旧池一次局部补检，仅用来决定是否刹车。
                # 不续长按键保护期限，剩余时间不够就先松键，再原地复查。
                if not close and approach is None and hasattr(detector, "review"):
                    if min(end,heartbeat)-time.monotonic() < .090:
                        reason = "转镜前停步复查本池"
                        break
                    extra = detector.review(frame,hits)
                    close = any((186 <= f.cy <= 626 and 520 <= f.cx <= 1110) or bend_front(bank, f) or bend_side(bank,f)
                                for f in bypass.allowed(extra))
                if close:
                    reason = "弯角有鱼，转镜前停步复查本池"
                    break
            allowed = bypass.allowed(visible)
            if (running and not turning and not bypass.active and not bypass.local_skips
                    and splitter_brake(previous, bank, allowed, previous_hits)):
                reason="跨埂冲刺提前松开 W，停稳复核右下鱼影"
                break
            brake = stride_brake(previous, bank, allowed, sprint=running,
                                 walking=(glow is False and not turning and not bypass.active
                                          and not approach and not just_turned),
                                 pending=pending_shadow, previous_hits=previous_hits)
            if (brake=="stop" and not pending_shadow and not running and glow is False
                    and straight and not (turning or bridge or approach or just_turned or sprint_tap)
                    and not (bypass.active or bypass.local_skips)
                    and verify_on_stride(previous,bank,allowed,previous_hits,elapsed=time.monotonic()-start)):
                brake="check"
            previous_hits = allowed
            if brake == "stop" or (pending_shadow and not straight):
                reason = "鱼影接近抛竿范围"
                break
            if pending_shadow:
                flickers += 1
                pending_shadow = False
            if brake == "check":
                # 原地松键再起步比多看一帧慢。保留原有松键保护，复查前不加速、不转镜。
                if not pulse():
                    reason = "复查鱼影前松键"
                    break
                previous, pending_shadow = bank, True
                empty = 0
                continue
            if held_across and bypass.active:
                reason = "已离开跳过的鱼池，恢复选鱼"
                break
            if expired.is_set() or time.monotonic() >= end or rt.stopped or not adapter.foreground() or key.code not in adapter.held:
                break
            if bridge:
                # 保留上一次可信的旧岸，下一帧必须恢复明确的直岸或转弯信号。
                if not pulse():
                    break
                transition = True
                corner_checks += 1
                empty = 0
                continue
            transition = False
            if turning:
                if approach is None:
                    if not pulse():
                        reason = "转弯前松键，重新确认内岸"
                        break
                    approach = bank
                    continue
                if abs(approach.angle-bank.angle) > 8 or abs(approach.distance-bank.distance) > 36:
                    reason = "复核转角"
                    break
                angle = (approach.angle+bank.angle)/2
                dx = corner_yaw(angle)
                bypass.following = bypass.edge_miss = None
                if not pan(rt, adapter, dx, pulse=pulse):
                    if expired.is_set() or time.monotonic() >= end:
                        reason = "转弯中松键，重新确认新岸"
                        break
                    return None
                corner = (angle, dx)
                previous_hits = []
                prior_visible = []
                approach = None
                follow_until = time.monotonic() + .28
                last_yaw = time.monotonic()
                heartbeat = last_yaw + .24
                finished.wait(.045)
                continue
            approach = None
            if bank.wall_ahead:
                # 让水面碰撞带着角色沿旧岸滑行。保留每帧找鱼、失焦和位移保护。
                if not pulse():
                    break
                previous, empty = bank, 0
                finished.wait(.018)
                continue
            # 先按 W。只有无鱼、前方连续可见且图标确认在步行时才轻点一次左 Shift。
            empty = empty + 1 if not visible and bank.runway else 0
            now = time.monotonic()
            if (getattr(rt, "_pond_auto_sprint", True) and empty >= 2 and not sprint_tap and not saw_run
                    and glow is False and now-start >= .14 and end-now > .55
                    and now-getattr(rt, "_pond_shift_time", -100.) >= 2.6
                    and VK_LSHIFT not in adapter.held):
                heartbeat = now + .24
                try:
                    adapter._down(Binding("key", VK_LSHIFT))
                    sprint_tap = True
                    rt._pond_shift_time = now
                    expired.wait(.055)
                finally:
                    adapter.release_key(VK_LSHIFT)
            # 普通微调在持续移动时完成，转镜间隔给画面留出跟随时间。
            elif corrections < 5 and now-last_yaw >= .48:
                dx = max(-105, min(145, shore_yaw(previous, bank)))
                if dx and end-now > pan_duration(dx)+.095 and not expired.is_set():
                    if rt.stopped or not adapter.foreground() or key.code not in adapter.held:
                        return None
                    if not pan(rt, adapter, dx, pulse=pulse):
                        if expired.is_set() or time.monotonic() >= end:
                            reason = "微调后重新确认岸线"
                            break
                        return None
                    last_yaw = time.monotonic()
                    corrections += 1
            previous = bank
            heartbeat = time.monotonic() + .24
            finished.wait(.018)
    finally:
        finished.set()
        if watcher.ident is not None:
            watcher.join()
        adapter.release_key(key.code)
    if expired.is_set() and time.monotonic() < end:
        reason = "画面响应较慢，已提前松键"
    rt.log(f"连续前进 {time.monotonic()-start:.2f} 秒，沿途检查 {frames} 帧，{reason}。", detail=True)
    if slope_from:
        if together:
            rt._pond_corner_stand = True
            rt.log(f"同弯 {together} 处鱼影，靠近转角后原地重选，保留右侧优先。")
        rt.log(f"前方鱼影先贴斜岸，起始余距约 {slope_from}px，已松 W，重新确认鱼位。",detail=True)
    if new_front:
        rt.log(f"上方新鱼连续进入视野 ({new_front[0]:.0f},{new_front[1]:.0f})，保留旧落点排除，单独复核新鱼。",detail=True)
    if flickers:
        rt.log(f"直岸行进中复核，{flickers} 次短暂鱼影未再次进入抛竿范围。", detail=True)
    if wall_frames:
        rt.log(f"弯角保持 W 贴边 {wall_frames} 帧，未横移或提前转镜。", detail=True)
    if corner_checks:
        rt.log(f"经过折角时保持前进复核新岸 {corner_checks} 次。", detail=True)
    if covered or rechecks:
        rt.log(f"按住 W 通过局部遮挡或隔埂 {covered} 帧，即时复查 {rechecks} 次。", detail=True)
    if relinks:
        rt.log(f"行进时双帧重新确认水色 {relinks} 次，保持 W。", detail=True)
    if corner is not None:
        result = "松键复核" if corner_result is None else f"新岸 {corner_result:+.0f}°"
        rt.log(f"保持 W 转弯，转前 {corner[0]:+.0f}°，转镜 {corner[1]}，{result}。", detail=True)
    if sprint_tap or saw_run:
        rt.log(f"空岸移动，点按 Shift {int(sprint_tap)} 次，奔跑图标{'已确认' if saw_run else '未确认'}。", detail=True)
    if held_across:
        bypass.crossed_on_stride = True
        rt.log("保持 W 通过隔埂，前方再次识别到连续内岸。", detail=True)
    if corrections:
        rt.log(f"保持 W 期间微调朝向 {corrections} 次。", detail=True)
    return distance_ref if not rt.stopped and adapter.foreground() else None


def _trial_window(root,mode):
    """专项实测一次性收尾条件，只能缩短这一轮，不覆盖客户端选项。"""
    if mode != "loop" or PondPatrol.trace is not None:
        return None
    import json
    path=root/"cache/pond8/test-once.json"
    try:
        data=json.loads(path.read_bytes())
        expires,deadline,count,version=data["accept_until"],data["deadline"],data["count"],data["version"]
        wall=time.time()
        if not (isinstance(count,int) and 0<=count<=9999 and wall<expires<=wall+120
                and wall<deadline<=wall+12*3600 and isinstance(version,str)
                and len(version)==16 and all(c in "0123456789abcdef" for c in version)):
            return None
        path.replace(path.with_name("test-claimed.json"))
        return deadline,count,version
    except (OSError,KeyError,TypeError,ValueError):
        return None


def patrol(rt, mode, bound=0):
    log = rt.log
    stats = getattr(rt, "_pond_stats", None)
    if rt.display_profile != DisplayProfile.WINDOWED:
        log("当前只校准了 16:9 窗口画面，请切换后再试。")
        return False
    vision = FishingVision()
    food = PondFoodVision()
    detector = PondDetector()
    quality = getattr(rt, "_pond_quality", "all")
    if quality != "all":
        detector.quality = quality
    dialogue = DialogueDetector(vertical_scale_fn=lambda: rt.capture_vertical_scale)
    ready = make_pre_eat_ready_fn(vision, dialogue_detector=dialogue)
    if not (vision.rod_action_ready and vision.tool_tab_ready and vision.bite_ready and ready):
        log("钓鱼模板未就绪，停止。")
        return False
    fishing = mode in ("one", "loop", "count", "minutes", "custom")
    if fishing and not food.ready:
        log("进食模板未就绪，停止。")
        return False
    def idle(frame):
        return (frame.shape == (720, 1280, 3) and vision.is_fishing_rod_equipped(frame)
                and ready(frame))

    observe = mode == "observe"
    adapter = None if observe else rt._foreground_input()
    if fishing and getattr(adapter, "hwnd", None) and PondPatrol.trace is None:
        try:
            from maapetit.agent.fishing_stats import ROOT
            rt._pond_panel = RunPanel(ROOT, adapter.hwnd, stats)
        except Exception as error:
            log(f"本场浮窗未启动（{type(error).__name__}），巡钓继续。")
    pitch_pending = not observe
    recover = BankRecovery() if mode in ("loop","count","minutes","custom") else None
    limits = {"observe": 12, "walk": 30, "one": 120}
    if mode == "minutes":
        limits[mode] = bound * 60
    from maapetit.agent.fishing_stats import ROOT as ledger_root
    trial = _trial_window(ledger_root,mode)
    if trial:
        log(f"实测版本 {trial[2]}，本轮目标 {trial[1] or '按时收尾'}，最迟 {time.strftime('%H:%M:%S',time.localtime(trial[0]))} 开始收尾。")
    policy = getattr(rt, "_pond_policy", None)
    stop = FishingStopController(policy) if policy is not None else None
    if stop:
        if stats:
            stats.configure(stop, {
                **({"pond_build":trial[2]} if trial else {}),
                "target_quality": rt._pond_quality,
                "cast_strategy": rt._pond_strategy.key if rt._pond_strategy else "pond",
                "auto_sprint": rt._pond_auto_sprint, "auto_eat": rt._pond_auto_eat,
            })
        stop.start()
        if policy.max_duration_seconds:
            limits["custom"] = policy.max_duration_seconds
    now = task_time.monotonic
    start = last_cycle = now()
    approach_at = start - 4.
    rt._pond_corner_stand = False
    last_log = last_display = -100.
    last_frame = None
    forward_from = None
    bypass = PassGuard()
    held = stuck = turns = skips = cycles = caught = 0
    # 换鱼和原地转镜不能解除同一钓位的准星遮挡。
    reticle_misses = 0
    rescans = 0
    last_turn = 0
    last_seen = None
    shifts = ShoreAdjustment()
    previous_reason = ""
    advance_steps = 0
    after_meal = None
    detours = 0
    review_next = False
    review_yaw = False
    facing_along_bank = False
    faced_at = -100.
    missed_lip = None
    cleared_at = -100.
    recheck_lip = False
    log({"observe": "只观察 12 秒，无移动、抛竿或进食。",
         "walk": "试走最多 30 秒，只沿右侧内岸移动，不钓鱼。",
         "one": "试钓模式，至多寻找 120 秒，单次收竿后停止。",
         "count": f"目标 {bound} 条，按获得提示和新鱼展示计数，空竿不计。",
         "minutes": f"巡钓 {bound} 分钟，到时完成当前一竿后停止。",
         "loop": "持续运行，逆时针沿内岸巡钓，直到手动停止或触发保护。",
         "custom": policy.startup_target_note() if policy else ""}[mode])
    if stop and policy.no_catch_stop_minutes:
        log(f"连续 {policy.no_catch_stop_minutes} 分钟没有确认渔获时停步。")

    def due():
        return bool((trial and time.time() >= trial[0])
                    or (mode in limits and now()-start >= limits[mode])
                    or (stop and stop.timed_stop())
                    or (mode == "loop" and PondPatrol.finish_requested and PondPatrol.finish_requested()))

    def relocate(reason, *, force=False):
        nonlocal last_frame, forward_from, held, stuck, turns, skips, shifts, detours
        nonlocal advance_steps, after_meal, last_turn, rescans, facing_along_bank
        nonlocal review_next, review_yaw, reticle_misses
        if recover is None:
            log(reason + "，已停步。")
            return False
        # 只清理与旧画面绑定的状态，保留过埂次数、跳过的池、渔获和所有停止条件。
        last_frame = forward_from = after_meal = bypass.following = None
        bypass.local_skips = ()
        bypass.edge_miss = None
        bypass.crossed_on_stride = False
        held = stuck = turns = skips = detours = last_turn = rescans = reticle_misses = 0
        advance_steps = 1 if force else 0
        facing_along_bank = False
        review_next = review_yaw = False
        shifts = ShoreAdjustment()
        def budget():
            left = limits[mode] - (now()-start) if mode in limits else float("inf")
            if trial:
                left = min(left, trial[0]-time.time())
            return left

        recover.search(rt, adapter, idle, detector, reason, last_seen=last_seen, due=due,
                       force=force, vision=vision, budget=budget)
        if recover.network_stopped:
            return False
        # 退出恢复只回到主循环，在同一处处理手动停止及用户设置的期限。
        return True

    try:
        while not rt.stopped:
            if trial and (time.time()>=trial[0] or (trial[1] and caught>=trial[1])):
                log(f"专项实测已收尾，处理 {cycles} 竿，确认渔获 {caught} 条。")
                return True
            if mode == "loop" and PondPatrol.finish_requested and PondPatrol.finish_requested():
                log(f"本轮试跑收尾，已收竿，处理 {cycles} 竿，确认渔获 {caught} 条。")
                return True
            if stop and stop.timed_stop() == "no_catch_reached":
                rt._pond_reason = stop.no_catch_reason_label()
                log(rt._pond_reason + "，停止巡钓。")
                return False
            if mode in limits and now() - start >= limits[mode]:
                if mode in ("minutes", "custom"):
                    log(f"已达到 {int(limits[mode] // 60)} 分钟，完成 {cycles} 竿，确认渔获 {caught} 条。")
                else:
                    log("本次观察或试走已结束。" if mode != "one" else "试钓等待超时，未完成收竿。")
                return mode != "one"
            if now() - last_cycle >= 300:
                if not relocate("连续五分钟未确认过埂或正常收竿", force=True):
                    return False
                last_cycle = now()
                continue
            sample = getattr(rt, "_pond_idle_sample", None)
            rt._pond_idle_sample = None
            age = time.monotonic()-sample[0] if sample else 1.
            if 0 <= age < .215 and not observe and not pitch_pending and adapter.foreground():
                first, first_at = sample[1], now()-age
            else:
                first = rt.capture()
                first_at = now()
            ok = idle(first)
            if stats and ok:
                old_key = stats.tracker.account_key
                stats.idle(rt, first)
                if old_key != stats.tracker.account_key and getattr(rt, "_pond_panel", None):
                    rt._pond_panel.sync(stats, cycles, caught)
            exiting = forward_from is not None and forward_from.corner_exit
            cut = getattr(detector, "water_cut", None)
            b1 = analyze_bank(first, exiting=exiting, cut=cut) if ok else None
            scan = mode != "walk" and (not advance_steps or
                                       (advance_steps == 1 and forward_from is not None))
            # 初次俯视校准后才使用鱼影。识别第一张所花的时间也计入双帧间隔。
            hits = detector(first) if b1 and scan and not pitch_pending else []
            remaining = .060 - (now() - first_at)
            if remaining > 0:
                rt.sleep(remaining)
            if rt.stopped:
                return False
            frame = rt.capture()
            scanned_at = time.monotonic()
            ok = ok and idle(frame)
            if pitch_pending and ok:
                # 和海岸巡逻一样先校准俯视。抛弃校准前的两帧，绝不照旧方向迈步。
                if rt.stopped or not adapter.foreground():
                    return False
                pitch_pending = False
                log("已确认手持鱼竿，原地校准俯视角，重新识别内岸。")
                pitch_to_top_down(rt, adapter, FishingModeConfig(mode_label="阎无殇鱼塘"),
                                  steps=24, dy_step=120)
                continue
            bank = analyze_bank(frame, exiting=exiting, cut=cut) if ok else None
            if recover and ok:
                # 两张新图已就绪，先在本轮验证水色，避免等待三轮再原地搜索。
                if b1 is None or bank is None:
                    found = recover.locate(first, frame, now(), exiting=exiting)
                    if found and found[1] != cut:
                        bank, detector.water_cut = found
                        b1 = analyze_bank(first, exiting=exiting, cut=detector.water_cut)
                        hits = detector(first) if b1 and scan else []
                recover.learn(frame, b1, bank, now())
            current = detector(frame) if bank and scan else []
            # 切到下一条岸前，放大检查旧池及隔埂另一侧。转过弯后再从新角度查一次。
            # 仅在停步的两帧运行补检，持续按 W 和等待咬钩时不占用截图周期。
            inspected = bool(fishing and scan and b1 and bank and hasattr(detector, "review")
                             and (review_next or review_yaw or needs_review(bank) or needs_review(b1)))
            if (inspected and not (review_next or review_yaw or advance_steps or bypass.active
                                   or bypass.local_skips or after_meal is not None)
                    and quality == "all" and hits and current):
                # 弯角只有前方目标时，同一对截图仍补查右侧小鱼。已经锁定右下方时不增加识别。
                direct = stable_target(hits, current, bank, before=b1)
                if (direct is not None and decide(b1, bank, direct).action == "fish"
                        and not (in_bend(bank) and (direct.cy<450 or direct.cx<670))
                        and not (facing_along_bank and bank.face_water and b1.face_water)):
                    inspected = False
            if inspected:
                original = len(current)
                hits = detector.review(first, hits)
                current = detector.review(frame, current)
                if review_next or len(current)>original:
                    log(f"复查当前池，鱼影 {len(current)} 处，局部补检增加 {len(current)-original} 处。", detail=True)
                review_next = review_yaw = False
            if last_frame is not None and bank and b1:
                moved = scene_moved(last_frame, frame)
                stuck = 0 if moved else stuck + 1
                if forward_from is not None:
                    if moved:
                        reticle_misses = 0
                        if advance_steps:
                            advance_steps -= 1
                    passed, deferred = bypass.passed, bypass.active
                    bypass.advance(moved=moved, before=forward_from, after=bank)
                    if bypass.passed > passed:
                        last_cycle = now()
                        laps, extra = divmod(bypass.passed, 8)
                        message = f"估计已通过 {bypass.passed} 道隔埂，约 {laps} 圈又 {extra} 道。"
                        if deferred and not bypass.active:
                            message += "恢复搜索下一池。"
                        log(message)
                last_frame, forward_from = None, None
                if stuck >= 4:
                    if not relocate("连续四次未确认位移", force=True):
                        return False
                    continue
            if in_bend(bank) or in_bend(b1):
                bypass.edge_miss = None
            if bypass.edge_avoided:
                log("短距离前进后仍是刚失败的远侧落点，继续找同池其他鱼。",detail=True)
                bypass.edge_avoided=False
            bypass.follow(hits)
            bypass.follow(current)
            def trace_choice(chosen, options):
                points = " ".join(f"({f.cx:.0f},{f.cy:.0f})" for f in options)
                log(f"同池逆时针选鱼，优先 ({chosen.cx:.0f},{chosen.cy:.0f})，可抛 {points}", detail=True)

            target = None if advance_steps else stable_target(
                bypass.allowed(hits), bypass.allowed(current), bank, quality=quality, after_meal=after_meal,
                before=b1, sweep_trace=trace_choice)
            if not advance_steps and target is None and b1 and bank:
                target=bypass.separate_target(b1,bank,hits,current,quality)
                if target is not None:
                    log("弯角双帧分清单鱼与鱼群，保留超时排除，补钓另一处。",detail=True)
                else:
                    target=bypass.after_retraction(b1,bank,hits,current,quality)
                    if target is not None:
                        log("超距收回后已移动并另有渔获，双帧复核弯角近鱼，补钓一次。",detail=True)
            after_meal = None
            # 到达可抛范围后不为一条向外游的鱼重复横移。五次上限只用于
            # 必要的岸距纠正，已经微调过两次时直接交给准星判断。
            plan = decide(b1, bank, target, fine_tune=shifts.attempts < 2)
            plan = travel_plan(plan, b1, bank, bypass.allowed(current),
                               prior_hits=bypass.allowed(hits), skip_steps=advance_steps)
            # 只替代原本会立刻抛出的那一竿。沿墙走一步后重拍，不用上一次的鱼位。
            can_approach = (fishing and plan.action=="fish" and not bypass.active
                            and not advance_steps and now()-approach_at>=4.)
            # 先选共同钓位，再按原来的顺序选鱼。直至真正换位都不重复走向同一个角。
            together = (shared_corner(b1,bank,target,hits,current)
                        if can_approach and not bypass.local_skips and not rt._pond_corner_stand else 0)
            slope = bool(together or (can_approach and not rt._pond_corner_stand
                                      and approach_slope(b1,bank,target,hits,current)))
            shielded = can_approach and straight_corner_cast(b1,bank,target,hits,current)
            if slope:
                plan=Decision("cruise",min(.78,.32+.0032*slope_room(bank)),
                              "同弯多鱼先走到转角" if together else "前方鱼先沿 W 贴近斜岸")
                approach_at=now()
                review_next=True
            elif can_approach and not rt._pond_corner_stand and (shielded or approach_high_corner(b1,bank,target,hits,current)):
                duration = .28 if shielded else (.22 if target.cy<155 else .17)
                plan=Decision("forward",duration,"绕过近岸遮挡再抛" if shielded else "沿弯角近岸走近上沿远鱼")
                approach_at=now()
                review_next=True
                log(f"上沿单鱼 ({target.cx:.0f},{target.cy:.0f})，沿墙走近 {plan.value:.2f} 秒后重新选鱼。",detail=True)
            if (fishing and plan.action=="right" and not bypass.active and not advance_steps
                    and lower_edge_cast(first, frame, b1, bank, target)):
                plan=Decision("fish",0,"横埂下沿近鱼先试瞄")
                log("下沿鱼影仍在半径内，原地复核，避免移步遮住鱼影。",detail=True)
            # 抛竿会切换镜头并把下岸抬高。靠近横埂时先沿已核实的内岸前移，再重新选鱼。
            clearing = 0.
            blocked, missed_lip = missed_lip, None
            clearing_target = target
            # 实录里在花树旁前移过一次，横埂仍处在 516 像素。只允许紧接着的
            # 一对新画面再次验证同一障碍，累计额外位移有上限，不为找鱼盲走。
            retry_lip = recheck_lip and now()-cleared_at < .85
            recheck_lip = False
            if (blocked and fishing and not bypass.active and not slope
                    and plan.action in ("forward","right","cruise","fish")
                    and now()-cleared_at>=12. and decide(b1,bank).action in ("forward","right")):
                clearing=retry_divider_stride(first,frame,b1,bank,blocked,now(),current)
                if clearing:
                    clearing_target=blocked[2]
                    plan=Decision("forward",clearing,"准星被同一横埂遮挡，先走近再复核")
                    log("丢圈后横埂位置未变，沿直岸让位一次。",detail=True)
            if (fishing and plan.action in ("fish","right") and target is not None
                    and not bypass.active and not advance_steps and (now()-cleared_at >= 12. or retry_lip)
                    and decide(b1, bank).action in ("forward","right")):
                clearing = divider_stride(first, frame, b1, bank, target)
                if clearing:
                    if retry_lip:
                        clearing=min(.21, clearing)
                    plan = Decision("forward", clearing, "下方草埂可能挡住准星，沿岸让出抛竿视野")
            if plan.action in ("yaw", "hold", "fish") or not bypass.active:
                bypass.following = None
            elif target and target.cy < bypass.limit_y and not bypass.reached_divider:
                bypass.following = (target.cx, target.cy)
            if (plan.action == "fish" and facing_along_bank and not rt._pond_corner_stand
                    and bank.face_water and b1.face_water
                    and shifts.attempts == 0 and target is not None and 268 <= target.cy <= 465
                    and now()-faced_at >= 4.0 and now()-cleared_at >= 1.5):
                plan = Decision("right", .055, "直行后转向水池，停步复核鱼影")
                faced_at = now()
            reason = plan.reason if ok else "请手持鱼竿，退出菜单、收起鱼线，保持俯视"
            hungry = ok and mode != "walk" and needs_food(food.inspect(frame))
            if PondPatrol.trace:
                PondPatrol.trace(bank, plan, ok, target)
            if PondPatrol.fish_trace and current:
                PondPatrol.fish_trace(current, target, plan, bypass)
            if (fishing and current and b1 and bank and plan.action != "fish"
                    and any(525 <= f.cx <= 1176 and 205 <= f.cy <= 656 for f in current)):
                positions = " ".join(f"({q.cx:.0f},{q.cy:.0f})" for q in current[:6])
                log(f"沿途复核 {plan.action} 岸向 {bank.angle:+.0f}°，鱼影 {positions}，"
                    f"前帧 {len(hits)} 处，可选 {len(bypass.allowed(current))} 处，"
                    f"推进 {advance_steps}，{plan.reason}", detail=True)
            if hungry:
                reason = "发现体力不足，等待复核餐食栏"
            if now() - last_log >= (1.6 if observe else 5) or (
                    reason != previous_reason and now() - last_log > .65):
                status = f"岸向 {bank.angle:+.0f}°，岸距约 {bank.distance:.0f}px，" if bank else ""
                if bank and scan:
                    status += f"鱼影 {len(current)} 处，其中鱼群 {sum(map(is_school, current))} 处，"
                show = observe or hungry or not ok or now()-last_display >= 8
                log(("观察 · " if observe else "") + status + reason, detail=not show)
                if show:
                    last_display = now()
                previous_reason, last_log = reason, now()
            if observe:
                rt.sleep(.24)
                continue
            if hungry:
                # 岸线被花树遮挡时也能补食，但仍要求两帧鱼竿空闲、没有弹窗。
                if rt.stopped or not adapter.foreground():
                    return False
                if mode in limits and now() - start >= limits[mode]:
                    continue
                if _eat(rt, vision, food, dialogue, log) == "stop":
                    return False
                if getattr(rt, "_pond_panel", None):
                    rt._pond_panel.sync(stats, cycles, caught)
                after_meal = target
                last_frame, forward_from, advance_steps, held = None, None, 0, 0
                continue
            if plan.action == "hold":
                held += 1
                if recover and held >= 3:
                    if not relocate(reason):
                        return False
                    continue
                # 确认过岸线且刚走动过，才可原地改变取景。最多向左、向右、
                # 回中各一次。不能把镜头旋转当成过埂，也不在未知位置试走。
                if (held >= 3 and ok and rescans < 3 and last_seen is not None
                        and 27 <= last_seen.distance <= 175 and last_seen.confidence >= .42
                        and not rt.stopped and adapter.foreground()):
                    adapter.check()
                    dx = (-105, 210, -105)[rescans]
                    if not pan(rt, adapter, dx):
                        return False
                    bypass.local_skips = ()
                    bypass.edge_miss = None
                    last_frame, forward_from = None, None
                    rescans, held = rescans + 1, 0
                    log(f"岸线暂时被遮挡，原地转镜复查 {rescans}/3。")
                    rt.sleep(.32)
                    continue
                if held >= 6:
                    log("连续六次无法确认位置，已停步。请回到有清晰草岸的直池，水在右侧。")
                    return False
                rt.sleep(.25)
                continue
            held = 0
            if rt.stopped or not adapter.foreground():
                return False
            adapter.check()
            if trial and time.time()>=trial[0]:
                continue
            if (mode in limits and now() - start >= limits[mode]) or (stop and stop.timed_stop()):
                continue
            if plan.action == "fish":
                if not fishing or target is None:
                    return False
                facing_along_bank = False
                if rt._pond_corner_stand:
                    log("转角原地选鱼，本竿重新确认鱼位。",detail=True)
                # 收竿后若人物遮挡岸线，保留本次真实钓位作为原地转镜复查的依据。
                last_seen = bank
                rescans = 0
                label = "鱼群中心" if is_school(target) else "近鱼"
                log(f"锁定{label} ({target.cx:.0f}, {target.cy:.0f})，停止行走。")
                if getattr(target,"source","") == "pond_night":
                    log("夜间水色补检选中目标，抛竿前重新核对位置。",detail=True)
                if bend_front(bank,target):
                    log("转镜前先钓弯角上方鱼影，按最新中心复核。",detail=True)
                if bend_side(bank,target):
                    log("弯角旧岸仍可见，原地复核右侧远鱼。",detail=True)
                if plan.reason == "横移后仍有侧鱼，原地复核":
                    log(f"横移后仍有侧鱼，原地复核，岸距约 {bank.distance:.0f}px。",detail=True)
                bypass.edge_miss = None
                meal_before = getattr(rt, "_pond_last_meal", None)
                rt._pond_scan_sample = (scanned_at, frame)
                result = fish_once(rt, target, log, fish_detector=detector,
                                   hint=motion_hint(bypass.allowed(hits),target))
                if stats:
                    stats.end_attempt(result)
                if getattr(rt, "_pond_panel", None):
                    rt._pond_panel.sync(stats, cycles+int(result in ("done","timeout")),
                                        caught+int(result=="done" and getattr(rt,"_pond_caught",False)))
                if result == "stop":
                    return False
                if result == "recover":
                    if not relocate("抛竿或收竿状态暂时不清楚"):
                        return False
                    continue
                if result == "skip" and getattr(rt, "_pond_last_meal", None) != meal_before:
                    # 补给不算瞄准失败，重新确认鱼的位置后再决定是否走动。
                    after_meal = target
                    advance_steps = 0
                    continue
                if result in ("done", "timeout"):
                    # 完成一竿即结束这次钓位微调，不把调整次数带到下一条岸。
                    shifts, turns = ShoreAdjustment(), 0
                    cycles += 1
                    if result == "done" and getattr(rt, "_pond_caught", False):
                        caught += 1
                        if stop:
                            stop.note_catch()
                    detail = stats.summary() if stats else ""
                    log(f"已处理 {cycles} 竿，确认渔获 {caught} 条。" + (detail or ""))
                    if mode == "one" or (mode == "count" and caught >= bound) or (stop and stop.catch_reason(caught)):
                        return True
                    skips = reticle_misses = 0
                    if result == "timeout" or not getattr(rt, "_pond_caught", False):
                        bypass.defer(getattr(rt,"_pond_release_fish",target),
                                     retracted=getattr(rt,"_pond_cancel_reason",None)=="out_of_range")
                        log("跳过当前落点，沿内圈继续前进，经过隔埂后恢复完整搜索。")
                    else:
                        if bypass.active:
                            bypass.other_caught = True
                        last_cycle = now()
                else:
                    skips += 1
                    if (not in_bend(bank) and not in_bend(b1) and abs(bank.angle)<=10
                            and abs(b1.angle)<=10):
                        bypass.remember_edge(getattr(rt,"_pond_release_fish",target),
                                             getattr(rt,"_pond_cancel_reason",None))
                    if skips >= 8:
                        bypass.defer(target)
                        if not relocate("连续换过多个钓位仍无法抛竿", force=True):
                            return False
                        continue
                    # 弯角的不同鱼影可能都被同一花树或横埂遮挡。仍让第一次换鱼，
                    # 第二次只要求一次确认位移，不延迟到整池结束，不突破双帧岸线校验。
                    if getattr(rt, "_pond_cancel_reason", None) == "no_reticle":
                        reticle_misses += 1
                        missed_lip = (now(),_rear_lip(frame),target)
                        if reticle_misses >= 2:
                            bypass.exclude_here(target)
                            advance_steps = 1
                            review_next = True
                            log("同一钓位连续两次未见准星，贴岸换位后复查鱼影。")
                            rt.sleep(.09)
                            continue
                    elif not getattr(rt, "_pond_target_lost", False):
                        reticle_misses = 0
                    # 旧落点失效不能直接跳过全部选鱼。先屏蔽这一个落点，原地取得两张新图。
                    # 无论鱼影数如何，都由连续失败上限和过埂保护兜底。
                    if (getattr(rt, "_pond_target_lost", False) or in_bend(bank) or len(current)>1):
                        bypass.exclude_here(target)
                        advance_steps = 0
                        review_next = True
                        log("只跳过刚才的落点，留在本池重新选鱼。", detail=True)
                        # 尚未按下左键的丢失目标没有取消动画，可直接开始下一对截图。
                        if not getattr(rt, "_pond_target_lost", False):
                            rt.sleep(.09)
                        continue
                    # 同一草角附近最多两次。只根据识别到的实际前进解除，
                    # 避免一个被遮挡的鱼群耗尽整轮巡钓的重试次数。
                    advance_steps = 1 if skips % 2 else 0
                    if not advance_steps:
                        bypass.defer(target)
                        log("两次未锁定落点，暂时跳过此处，继续找同池其他鱼。")
                # 正常收竿和收回空竿已在 _settle 连续确认空闲，直接检查下一对新帧。
                # 取消瞄准等未确认状态仍给界面留出恢复时间。
                if result not in ("done", "timeout"):
                    rt.sleep(.40)
                continue
            if plan.action == "yaw":
                bypass.local_skips = ()
                bypass.edge_miss = None
                facing_along_bank = False
                if abs(plan.value) >= 180:
                    shifts = ShoreAdjustment()
                turns += 1
                delta = int(plan.value)
                if last_turn * delta < 0:
                    # 同处来回反向时减半，防止反复越过正确朝向。
                    delta = int(delta * .5)
                last_turn = delta
                if turns > 7:
                    if not relocate("镜头纠偏未收敛", force=True):
                        return False
                    continue
                if not pan(rt, adapter, delta):
                    log("镜头控制不可用，停止。")
                    return False
                review_yaw = abs(delta) >= 320
            elif plan.action in ("left", "right", "forward", "diagonal", "cruise"):
                # 未见准星的落点由实际位移解除。超时目标仍用过埂和相对位置保护。
                if bypass.active or plan.action in ("left","right","diagonal"):
                    bypass.local_skips = ()
                    bypass.edge_miss = None
                rt._pond_corner_stand = False
                last_turn = 0
                traveling = plan.action in ("forward", "diagonal", "cruise")
                progress_from = bank
                if bank.resident_step:
                    detours += 1
                    if detours > 5:
                        if not relocate("岸边居民仍然挡路", force=True):
                            return False
                        continue
                elif traveling:
                    detours = 0
                if traveling:
                    shifts = ShoreAdjustment()
                elif not shifts.allow(b1, bank):
                    if not relocate("多次调整岸距仍不稳定", force=True):
                        return False
                    continue
                if plan.action == "cruise":
                    budget = min(plan.value, limits[mode] - (now()-start)) if mode in limits else plan.value
                    if budget <= 0:
                        continue
                    if slope:
                        progress_from = along_bank(rt, adapter, detector, idle, bypass, budget, bank, aim_slope=True, together=together)
                    else:
                        progress_from = along_bank(rt, adapter, detector, idle, bypass, budget, bank)
                    if progress_from is None:
                        return False
                    if rt._pond_corner_stand:
                        review_next = True
                elif plan.action == "diagonal":
                    side = adapter.bindings.get("right")
                    if side.kind != "key" or side.code in adapter.held:
                        return False
                    try:
                        adapter._down(side)
                        if not rt.hold_key("forward", plan.value):
                            return False
                    finally:
                        adapter.release_key(side.code)
                elif not rt.hold_key(plan.action, plan.value):
                    return False
                if clearing:
                    cleared_at = now()
                    recheck_lip = not retry_lip and clearing <= .26
                    review_next = True
                    action_name="复核横埂仍在，补走" if retry_lip else "隔埂让位"
                    log(f"{action_name} {clearing:.2f} 秒，原目标 ({clearing_target.cx:.0f},{clearing_target.cy:.0f})，重新核对本池。", detail=True)
                last_seen = bank
                facing_along_bank = plan.action in ("forward", "cruise")
                if traveling:
                    forward_from = progress_from
                    rescans = 0
                    turns = 0
            else:
                return False
            last_frame = frame
            rt.sleep(.085 if plan.action == "yaw" or (plan.action == "right" and plan.value <= .055)
                     else .055 if plan.action == "cruise"
                     else .10 if traveling else .14)
        return False
    finally:
        if adapter is not None:
            adapter.release()
