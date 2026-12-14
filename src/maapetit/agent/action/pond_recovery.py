"""八池运行时定位。只使用当前画面重新找岸，不保存账号、地图坐标或截图。"""
from __future__ import annotations

import numpy as np

from .pond_bank import analyze_bank, local_cut, water_features, local_masks
from .pond_logic import aligned_bank, decide, linked_bank
from maapetit.agent.fishing_shared import FishingModeConfig, pitch_to_top_down
from .pond_motion import pan
from maapetit.agent.network_recovery import (
    NetworkFatal, NetworkRecovered, NetworkStopped, detect_center_prompt_modal,
)
from maapetit.agent.task_control import task_time


def _confirmed(a, b, *, adaptive=False):
    if not (a and b) or abs(a.angle-b.angle) > 9 or abs(a.distance-b.distance) > 25:
        return False
    if adaptive:
        # 新估计的水色必须能让两帧通过同一套几何检查。禁止仅凭新颜色向外横移。
        if min(a.confidence,b.confidence) < .47 or max(a.distance,b.distance) > 155:
            return False
        if a.gap != b.gap or a.canopy != b.canopy:
            return False
    action = decide(a, b).action
    return action in ("yaw","forward") if adaptive else action != "hold"


def weak_straight(bank):
    """脚边仍是直岸，水色或阴影令判定在合格线附近波动。"""
    return bank is None or (bank.confidence < .49 and abs(bank.angle) <= 9
            and 22 <= bank.distance <= 112 and not (bank.gap or bank.bend_ahead or bank.turn_only
                or bank.corner_exit or bank.wall_ahead or bank.canopy or bank.approaching
                or bank.grass_to_right or bank.resident_step or bank.face_on))


def relink_stride(first, frame, previous, cut, *, turned=False):
    """按住 W 时校验另一种水色。只接受两张画面均与行进方向一致的直岸。"""
    x, y = local_cut(first), local_cut(frame)
    candidates = []
    if x is not None and y is not None and abs(x-y) <= 12:
        current = (x+y)*.5
        if cut is None or abs(current-cut) >= 2:
            candidates.append(current)
    if cut is not None:
        candidates.append(None)
    for candidate in candidates:
        a = analyze_bank(first, cut=candidate)
        b = analyze_bank(frame, cut=candidate)
        # 夜间近岸一侧被水中倒影遮住时，两帧复核局部水色和来向。
        # 只有三次岸距都接近、没有缺口的直线可用较弱的单帧证据。
        near_lane = (candidate is not None and not turned and previous and a and b
                     and all(abs(q.angle) <= 7 and 32 <= q.distance <= 105
                             and not (q.gap or q.canopy or q.approaching or q.corner_exit)
                             for q in (previous,a,b))
                     and abs(a.angle-b.angle) <= 4 and abs(a.distance-b.distance) <= 12
                     and max(abs(previous.distance-q.distance) for q in (a,b)) <= 18)
        if not (aligned_bank(a) and aligned_bank(b) and linked_bank(a,b)
                and min(a.confidence,b.confidence) >= (.46 if near_lane else .54)
                and a.gap == b.gap and abs(a.angle-b.angle) <= 6
                and abs(a.distance-b.distance) <= 22
                and abs(b.angle) <= 9 and 24 <= b.distance <= 148):
            continue
        if turned:
            if not (a.clear_ahead and b.clear_ahead and not (a.gap or b.gap)):
                continue
        elif not (linked_bank(previous,a) and linked_bank(previous,b)):
            continue
        return b, candidate
    return None


def _distant_edge(frame, cut):
    """只在找岸状态检查。验证脚边到右侧水面之间有连续草地，非隔埂。"""
    bank=analyze_bank(frame,cut=cut)
    if (not bank or bank.confidence<.55 or not 158<=bank.distance<=300
            or not -54<=bank.angle<=16 or bank.canopy or bank.gap or bank.face_on
            or bank.resident_step or bank.turn_only or bank.dry_crossing or bank.grass_to_right):
        return None
    hsv,score=water_features(frame)
    grass,water=local_masks(hsv,score,cut)
    grass[water!=0]=0
    edges=[]
    # 每列与每行均以 4 像素为单位。脚边阴影可暗，但不允许有房屋、横埂或水缝。
    for y in range(95,125,3):
        wet=water[y-1:y+2,164:278].mean(axis=0)>164
        starts=np.flatnonzero(np.convolve(wet.astype(np.int16),np.ones(17,dtype=np.int16),"valid")>=16)
        if not len(starts):
            return None
        x=int(starts[0])+164
        if not 177<=x<=241 or water[y-1:y+2,x:x+27].mean()<225:
            return None
        lane=grass[y-1:y+2,171:x-2]
        if (lane.size==0 or lane.mean()<211 or np.any(lane.max(axis=0)==0)
                or np.any(water[y-1:y+2,169:x-3])
                or np.median(score[y-1:y+2,x+3:x+19])-np.median(score[y-1:y+2,171:x-2])<40):
            return None
        edges.append(x)
    if max(abs(i-j)for i,j in zip(edges,edges[1:]))>6 or abs(4*(edges[6]-160)-bank.distance)>16:
        return None
    return bank


def verified_right_edge(first, frame):
    """两次实测均须看见同一条岸线。只返回距离，常规行走不使用此放宽条件。"""
    if any(f is None or getattr(f,"shape",None)!=(720,1280,3) or f.dtype!=np.uint8 for f in (first,frame)):
        return None
    x,y=local_cut(first),local_cut(frame)
    if x is None or y is None or abs(x-y)>9:
        return None
    cut=(x+y)/2
    a,b=(_distant_edge(f,cut) for f in (first,frame))
    if not (a and b and abs(a.angle-b.angle)<=5 and abs(a.distance-b.distance)<=12):
        return None
    return min(a.distance,b.distance)


def edge_step(distance, previous, attempts):
    """返回已双帧核准的右岸靠近时长。低位移只允许第一步转身后复测一次。"""
    if distance is None or not 158<=distance<=300 or attempts>=3:
        return 0.
    if previous is not None:
        progress=previous-distance
        if progress<18:
            # 21:34 实测首次 160ms 仅转身，岸距从 268 变为 260。
            # 确认确有靠近且仍在远处，允许一次短补步。无进展立即停止。
            return .24 if attempts==1 and progress>=7 and distance>=218 else 0.
    if distance>=240:
        return .34 if attempts==0 else .28
    return .26 if distance>=200 else .20


def _friend_screen(frame):
    # 只匹配已经完成的“结成星空好友”展示。两颗黄星、标题两侧小星和页脚缺一不可。
    if frame.shape != (720,1280,3):
        return False
    def yellow(x,y,w,h):
        b,g,r=frame[y:y+h,x:x+w].transpose(2,0,1)
        return np.mean((r>215)&(g>168)&(b<143))
    return (yellow(576,152,133,82)>.33 and yellow(500,346,26,29)>.24
            and yellow(759,346,26,29)>.24
            and np.mean(np.min(frame[630:653,581:699],axis=2)>119)>.09)


def _friend_complete(rt,first,frame):
    if not (_friend_screen(first) and _friend_screen(frame)):
        return False
    for roi,text in (((528,332,218,54),'结成星空好友'),((558,615,168,52),'点击空白处关闭')):
        words=''.join(h.text.strip() for h in rt.ocr(roi=roi,frame=frame) if h.score>=.80)
        if words.rstrip('!！')!=text:
            return False
    return True


class BankRecovery:
    """记住近期草水差异。丢岸时原地复核，在一个任务中恢复巡钓。"""
    def __init__(self):
        self.learned = None
        self.learned_at = -1e9
        self.recovered = 0
        self.network_stopped = False
        self.last_recovery = -1e9
        self.repeats = 0
        self._yaw_views = []
        self._last_stand = None
        self._edge_pause_until = -1e9

    def learn(self, frame, before, bank, now):
        if (now-self.learned_at < .9 or not before or not bank or not before.clear_ahead
                or not bank.clear_ahead or abs(before.angle-bank.angle)>6
                or abs(before.distance-bank.distance)>20):
            return
        cut = local_cut(frame, bank)
        if cut is not None:
            self.learned = (cut if self.learned is None or now-self.learned_at > 30
                            else round(.65*self.learned + .35*cut, 1))
            self.learned_at = now

    def locate(self, first, frame, now, *, exiting=False):
        """先复查常规检测，再交叉验证当前画面和短期记忆，始终要求两张新图。"""
        a = analyze_bank(first, exiting=exiting)
        b = analyze_bank(frame, exiting=exiting)
        if _confirmed(a,b):
            return b, None
        candidates = []
        x, y = local_cut(first), local_cut(frame)
        if x is not None and y is not None and abs(x-y) <= 18:
            candidates.append((x+y)*.5)
        if self.learned is not None and now-self.learned_at < 90:
            if not candidates or abs(self.learned-candidates[0]) >= 4:
                candidates.append(self.learned)
        for cut in candidates:
            a = analyze_bank(first, exiting=exiting, cut=cut)
            b = analyze_bank(frame, exiting=exiting, cut=cut)
            if _confirmed(a,b,adaptive=True):
                return b, cut
        return None

    def search(self, rt, adapter, idle, detector, reason, *, last_seen, due, force=False,
               vision=None, budget=None):
        """先松键。只有原生断线提示能触发重连，回到原地后以两张新图确认内岸。"""
        adapter.release()
        detector.water_cut = None
        now = task_time.monotonic
        start = now()
        self.repeats = min(5, self.repeats+1) if start-self.last_recovery < 12 else 0
        # 主循环只在实际移动或准备抛竿时更新 last_seen。刚恢复便又丢岸，且
        # 仍停在原地时，防止把刚才导致丢岸的转镜起点反复当成恢复成功。
        if last_seen is None or last_seen is not self._last_stand or start-self.last_recovery > 4:
            self._yaw_views.clear()
        self._last_stand = last_seen
        rt.log(f"{reason}。已松键，原地重新定位，保留本轮进度。")
        # 每轮相对同一个朝向左右搜索，末尾回中。曾见到内岸才扩大范围。
        offsets = (0, -115, 115, -280, 280, -490, 490, 0) if last_seen else (0,-115,115,0)
        if self._yaw_views:
            # 换一组采样角度，小幅连续扫过两侧。仍只转镜，不靠猜测按方向键。
            offsets = (0, 155, 225, 355, 490, 270, 0, -155, -225, -355, -490, -270, 0)
        turn = 0
        position = 0
        cycle = 0
        next_scan = start + (.20 if self._yaw_views else min(8., .55*self.repeats**2))
        next_note = start+12
        pitch = True
        guard = getattr(rt, "_pond_network", None)
        attempts, prior_edge = 0, None
        checked_friend = False
        while not rt.stopped and not due():
            if not adapter.foreground():
                rt.sleep(.36)
                continue
            first = rt.capture()
            rt.sleep(.095)
            if rt.stopped or due():
                break
            frame = rt.capture()
            ready = idle(first) and idle(frame)
            current = now()
            if (not ready and last_seen is not None and not checked_friend and current-start>.75
                    and adapter.foreground() and not rt.stopped and not due()
                    and _friend_complete(rt,first,frame)):
                # OCR 后重拍，画面离开、其他选项、请求和邀请都不点。一次恢复只尝试一次。
                checked_friend=True
                fresh=rt.capture()
                if (_friend_screen(fresh) and adapter.foreground() and not due() and not rt.stopped
                        and np.mean(np.abs(fresh[630:653,581:699].astype(float)-frame[630:653,581:699]))<12):
                    rt.log("已确认结成星空好友展示，仅点底部空白处关闭，重新确认鱼竿与内岸。")
                    rt.click(640,641,post_delay=.42)
                continue
            # 仅在已确认过内岸、主界面消失且两帧都有提示框时才走原生 OCR。
            # 不在正常赶路、抛竿、等咬钩时做额外识别，未知弹窗保持原地。
            if (not ready and guard is not None and last_seen is not None
                    and detect_center_prompt_modal(first, vertical_scale=rt.capture_vertical_scale)
                    and adapter.foreground() and not rt.stopped and not due()):
                remaining = budget() if budget else None
                if remaining is not None and remaining < 2:
                    rt.sleep(.15)
                    continue
                result = guard.check_and_recover(
                    rt, frame, fishing_vision=vision, adapter=adapter, require_visual_hint=True,
                    max_wait_override=remaining, dismiss_overlay_fn=lambda _: False,
                )
                if isinstance(result, (NetworkFatal, NetworkStopped)):
                    self.network_stopped = True
                    if isinstance(result, NetworkFatal):
                        rt._pond_reason = result.message
                    return False
                if isinstance(result, NetworkRecovered):
                    # 丢弃断线前鱼位、转镜状态及水色。不能根据登录中画面直接移动。
                    self._yaw_views.clear()
                    self.learned = None
                    last_seen = None
                    attempts, prior_edge = 0, None
                    self._last_stand = None
                    pitch, turn, position, cycle = True, 0, 0, 0
                    next_scan, next_note = now(), now()+12
                    rt.log("重连后原地重新确认鱼竿和内岸，不补点也不补记未结算的鱼。")
                    continue
            if ready:
                found = self.locate(first,frame,current,exiting=bool(last_seen and last_seen.corner_exit))
                if found and not (force and position == 0 and cycle == 0):
                    bank, cut = found
                    yaw = decide(bank, bank).action == "yaw"
                    # 花树后刚恢复的右偏视角可能只维持两帧。复核后再允许右转，
                    # 避免错误偏角把同一钓位再次带回找岸流程。
                    if yaw and bank.angle >= 12 and last_seen is not None and abs(last_seen.angle) <= 10:
                        rt.sleep(.075)
                        if rt.stopped or due() or not adapter.foreground():
                            return False
                        third = rt.capture()
                        stable = analyze_bank(third,cut=cut) if idle(third) else None
                        if not (_confirmed(bank,stable) and abs(bank.angle-stable.angle) <= 5):
                            self._yaw_views = [*self._yaw_views[-2:], (bank.angle,bank.distance)]
                    repeated = yaw and any(abs(bank.angle-a) <= 6 and abs(bank.distance-d) <= 24
                                           for a,d in self._yaw_views)
                    if not repeated:
                        if yaw:
                            self._yaw_views = [*self._yaw_views[-2:], (bank.angle, bank.distance)]
                        else:
                            self._yaw_views.clear()
                        detector.water_cut = cut
                        self.recovered += 1
                        self.last_recovery = current
                        method = "按当前草水色差重新定位" if cut is not None else "双帧确认内岸"
                        rt.log(f"第 {self.recovered} 次自动恢复，{method}，岸向 {bank.angle:+.0f}°，"
                               f"岸距约 {bank.distance:.0f}px，继续巡钓。")
                        return True
                # 原地转镜不会缩短人物到岸边的真实距离。只有普通定位失败并
                # 通过两帧近身草带验证才小步靠岸。每步松键重测，无进展时停止横移。
                if (not found and attempts<3 and current>=self._edge_pause_until
                        and not rt.stopped and not due() and adapter.foreground()):
                    edge=verified_right_edge(first,frame)
                    if edge is not None:
                        duration=edge_step(edge,prior_edge,attempts)
                        if not duration:
                            attempts=3
                        else:
                            if not rt.stopped and not due() and adapter.foreground():
                                adapter.check()
                                rt.log(f"双帧确认右侧连续草地和水边，岸距约 {edge:.0f}px，向右靠岸 {duration:.2f} 秒后重新测量。")
                                if not rt.hold_key("right",duration):
                                    return False
                                rt.sleep(.28)
                                attempts+=1
                                prior_edge=edge
                                self._edge_pause_until=now()+.06
                                self._yaw_views.clear()
                                next_scan=now()+.28
                                continue
                if current >= next_scan and not rt.stopped and adapter.foreground():
                    adapter.check()
                    if pitch:
                        pitch = False
                        pitch_to_top_down(rt,adapter,FishingModeConfig(mode_label="阎无殇鱼塘原地重定位"),
                                          steps=8,dy_step=100)
                    else:
                        position += 1
                        # 同一位置反复卡住时换一侧观察，避免连续同向转镜。
                        step = offsets[position] * (-1 if self.repeats % 2 else 1)
                        dx = step-turn
                        if not pan(rt, adapter, dx):
                            rt.sleep(.5)
                            position -= 1
                            continue
                        turn = step
                        if position == len(offsets)-1:
                            cycle += 1
                            turn = position = 0
                            # 原地不动时仍看画面。多次找不到会降低扫视频率，避免反复摇头。
                            next_scan = now()+min(24, 3*2**min(3,cycle-1))
                            pitch = True
                    rt.sleep(.30)
                    continue
            if current >= next_note:
                state = "等待岸线重新出现" if ready else "等待游戏主画面和鱼竿空闲"
                rt.log(f"{state}，已等待 {int(current-start)} 秒，识别稳定后自动继续。")
                next_note = current+30
            rt.sleep(.25 if ready and not cycle else .80)
        return False
