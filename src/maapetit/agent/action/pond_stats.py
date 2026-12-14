"""八池巡钓接入 MaaPetit 渔获日报。只使用任务线程已有的画面，不发输入。"""
from __future__ import annotations

from functools import wraps
import json
import os
from pathlib import Path

from maapetit.agent import fishing_stats as ledger
from maapetit.agent import fishing_shared as fs
from maapetit.agent.fish_rarity import lookup_species_rarity, resolve_fish_rarity
from maapetit.agent.fishing_vision import format_harvest_summary, radiant_screenshot_dir
from maapetit.agent.daily.clock import server_day_key
from maapetit.agent.task_control import active_clock

# 旧客户端直接用未知模式的键显示单次流水。独立分组，避免并到定点或海岸。
MODE = "阎无殇鱼塘"
POND_MODES = (MODE, "八池内圈")  # 兼容旧版和历史补录。
ledger.VALID_MODES = tuple(dict.fromkeys((*ledger.VALID_MODES, *POND_MODES)))


def session_meta(mode, trial):
    return {"source": "pond8", "task": "MaaPetit_Pond8", "run_mode": mode,
            "trial": trial, "name": MODE}


def ordinary_tier(name, observed):
    """沿用原生结算的图标颜色。金紫优先服从图鉴，未知数据不推算成白鱼。"""
    if resolve_fish_rarity(name, observed):
        return None
    if observed == "blue":
        return "blue"
    if observed == "normal" or lookup_species_rarity(name) == "normal":
        return "white"
    return None


def handbook_prices(root):
    """本版 139 种鱼的图鉴价等于材料表首档。悬浮窗按鱼种合计后乘 0.8 取整。"""
    table = Path(root) / "resource/data/material_prices.json"
    try:
        data = json.loads(table.read_text(encoding="utf-8-sig"))
        return {item["name"]: int(item["sellPrices"][0]) for item in data["items"]
                if item.get("category") == "aquatic" and item.get("sellPrices")}
    except (OSError, KeyError, ValueError, TypeError):
        return {}


def estimate(fish, prices):
    value = priced = 0
    for name, count in fish.items():
        if name in prices:
            value += (prices[name] * count * 4 + 2) // 5
            priced += count
    return value, priced


def _optional(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as error:
            self.warn(type(error).__name__)
    return guarded


class PondStats:
    """只在空闲、确认提竿结果和结束时写盘。等待咬钩时只更新内存。"""

    def __init__(self, mode, *, trial=False, names=True, radiant=False, root=None):
        self.meta = session_meta(mode, trial)
        self.names = names
        self.root = root
        self.prices = handbook_prices(root or ledger.ROOT) if names else {}
        self.screenshot_dir = radiant_screenshot_dir(None) if radiant else None
        self.clock = active_clock()
        self.warned = False
        self.ordinary = {"blue": 0, "white": 0}  # 按整轮累计，06:00 切日时保留。
        self._start("default")

    @_optional
    def configure(self, stop, options):
        # 与海岸、定点共用停止控制器。附加信息读取失败不能中断巡钓。
        options = {**stop.stats_meta(), **options}
        self.meta.update(options)
        self.tracker.sync(meta=options)

    @_optional
    def report(self, *, force=False):
        if not self.tracker.casts or (not force and self.clock() < self.next_report):
            return
        self.next_report = self.clock() + 10
        from .pond_compare import publish
        self.coastal_cph = publish(self.root or ledger.ROOT, self.tracker.account_key)

    def _start(self, account):
        self.tracker = ledger.FishingSessionTracker(
            MODE, record_harvest=self.names, meta=self.meta, clock=self.clock,
            root=self.root, account_key=account, min_flush_interval_s=5.0)
        self.tracker.session_id = "pond8-" + self.tracker.session_id.rsplit("-", 1)[1]
        self.uid_checks = 0
        self.start_time = self.clock()
        self.next_report = 0
        self.coastal_cph = None
        self.pending = False
        self.gold_shadow = False

    def warn(self, reason):
        if not self.warned:
            self.warned = True
            print(f"{MODE}日报更新异常（{reason}），继续巡钓，后续会再次尝试保存。", flush=True)

    @_optional
    def idle(self, runtime, frame):
        # 跨日的一竿整体归在下竿日，收竿后再切日，保证成功率的分子和分母在同一天。
        t = self.tracker
        if not self.pending and server_day_key() != t.day_key:
            if not t.finish(stop_reason="06:00 游戏日切换") and t.casts:
                self.warn("日切保存失败")
            self._start(t.account_key)
            t = self.tracker
        if t.account_key == "default" and self.uid_checks < 2 and not t.casts:
            self.uid_checks += 1
            t.try_detect_account(runtime, frame=frame)
            if t.account_key == "default":
                # 暗水或浪花会让 UID 前缀和部分数字过小。放大原有画面中的文字，
                # 沿用原版的完整前缀和置信度检查。只有匹配已有账号才可补绑。
                import cv2
                strip = cv2.resize(frame[-20:, -150:-11], None, fx=3, fy=3,
                                   interpolation=cv2.INTER_CUBIC)
                hits = runtime.ocr(frame=strip, roi=(0, 0, strip.shape[1], strip.shape[0]))
                uid = ledger.extract_uid_from_texts(
                    hit.text for hit in sorted(hits, key=lambda hit: hit.box[0])
                    if hit.score >= ledger.UID_OCR_MIN_SCORE)
                key = ledger.normalize_account_key(uid)
                if key != "default" and ledger.stats_path(self.root, key).is_file():
                    t.bind_account_key(key)
        if not self.pending and t.casts:
            t.flush()
            self.report()

    def cast(self, fish, *, cancelled=False):
        if not self.pending:
            self.pending = True
            self.cancelled = cancelled
            self.gold_shadow = bool(getattr(fish, "is_gold", False))
            self.tracker.casts += 1

    @_optional
    def meal(self):
        t = self.tracker
        t.eats += 1
        if t.casts and not t.flush(force=True):
            self.warn("进食保存失败")

    def catch(self, runtime, frames, *, vision, detector, dialogue_frame=None):
        if not self.pending:
            return
        # 和海岸钓鱼共用结算入口。新鱼多页对话只由这个入口处理一次。
        new = dialogue_frame is not None
        try:
            info = fs.settle_catch_outcome(
                runtime, vision, detector, reel_outcome="new_catch" if new else "caught",
                cast_idx=self.tracker.casts, red_pauses=0, record_harvest=self.names,
                dialogue_frame=dialogue_frame, toast_frames=frames,
                screenshot_dir=self.screenshot_dir, mask_screenshot_uid=True)
        except Exception:
            if new:
                # 处理对话需要按键。输入异常交还上层停机保护，不重复跳过对话。
                raise
            info = fs.CastCaught()
        self._record(info)

    @_optional
    def _record(self, info):
        self.pending = False
        self.tracker.record_catch(
            info.name if self.names else None, rarity=info.rarity, is_gold=self.gold_shadow,
            is_radiant=info.is_radiant, is_new=info.is_new)
        tier = ordinary_tier(info.name if self.names else None, info.rarity)
        if tier:
            self.ordinary[tier] += 1

    @_optional
    def end_attempt(self, result):
        if not self.pending:
            return
        self.pending = False
        t = self.tracker
        if result == "timeout" and not self.cancelled:
            t.timeouts += 1
        if not t.flush(force=True):
            self.warn("空竿保存失败")

    @_optional
    def summary(self):
        t = self.tracker
        last = t.last_catch or {}
        name = last.get("name")
        parts = []
        if name and last.get("cast_no") == t.casts:
            label = ("焕彩" if last.get("radiant") else "") + name
            unit = self.prices.get(name)
            price = f"（图鉴价 {unit}）" if unit else ""
            parts.append(f"{label}{price}，本场第 {t.fish[name]} 条")
        value, priced = estimate(t.fish, self.prices)
        if priced:
            parts.append(f"本场已估价 {priced}/{t.catches} 条，约 {value} 碎钱")
        seconds = self.clock() - self.start_time
        if seconds >= 30:
            parts.append(f"{MODE} {t.catches * 3600 / seconds:.1f} 条/时")
            if self.coastal_cph is not None:
                parts.append(f"今日海岸 {self.coastal_cph:.1f} 条/时")
        if t.fish and last.get("cast_no") == t.casts and t.catches % 5 == 0:
            parts.append("本场鱼种 " + format_harvest_summary(t.fish, t.catches, t.fish_rarity))
        return " · ".join(parts)

    @_optional
    def finish(self, completed, runtime):
        t = self.tracker
        status = "completed" if completed else "failed"
        if not completed:
            try:
                if runtime.stopped:
                    status = "stopped"
            except Exception:
                pass
        reason = {"completed": f"{MODE}巡钓结束", "stopped": f"{MODE}巡钓停止",
                  "failed": f"{MODE}巡钓保护停止或中断"}[status]
        if not t.finish(status=status, stop_reason=getattr(runtime, "_pond_reason", reason)) and t.casts:
            self.warn("结算保存失败")
        self.report(force=True)


def start_stats(mode, *, enabled, names, trial, radiant=False):
    if not enabled or mode in ("observe", "walk") or os.environ.get("PI_MAAPETIT_FISHING_STATS") == "0":
        return None
    try:
        return PondStats(mode, names=names, trial=trial, radiant=radiant)
    except Exception as error:
        print(f"{MODE}日报启动失败（{type(error).__name__}），本次继续巡钓。", flush=True)
        return None
