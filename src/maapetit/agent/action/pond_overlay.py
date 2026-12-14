"""向 MaaPetit 原生钓鱼悬浮窗发布本轮数字。窗口、交互与样式全部由客户端负责。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4
import threading

from maapetit.agent.task_control import active_clock

_KEYS = ("casts", "catches", "eats", "gold_rarity_catches", "purple_catches", "radiant_catches")


class RunTotals:
    """切换游戏日时日报另起一条记录，本次运行的浮窗仍然累计。"""
    def __init__(self):
        self.previous = {}
        self.current = {}
        self.session = None
        self.latest = ""
        self.rated_catches = 0
        self.rate = 0.0

    def snapshot(self, stats, cycles=0, caught=0, *, elapsed=0.0):
        data = self._counts(stats, cycles, caught)
        # 等鱼、空竿和进食都计入下一条的用时。只有新增渔获才更新紧凑条的效率。
        if data["catches"] > self.rated_catches and elapsed > 0:
            self.rated_catches = data["catches"]
            self.rate = round(self.rated_catches * 3600 / elapsed, 1)
        return dict(data, rate=self.rate)

    def _counts(self, stats, cycles, caught):
        if stats is None:
            return dict(casts=cycles, catches=caught, gold=-1, purple=-1, radiant=-1, eats=-1,
                        latest="本场渔获记录已关闭", detail="本场仅显示条数和效率")
        t = stats.tracker
        if self.session != t.session_id:
            self.previous = self.current
            self.session = t.session_id
        self.current = {k: self.previous.get(k, 0) + getattr(t, k) for k in _KEYS}
        fish = dict(self.previous.get("fish", {}))
        for name, n in t.fish.items():
            fish[name] = fish.get(name, 0) + n
        self.current["fish"] = fish
        if t.last_catch:
            name = t.last_catch.get("name") or "未识别鱼名"
            unit = stats.prices.get(name)
            self.latest = ("焕彩 " if t.last_catch.get("radiant") else "") + name
            if unit is not None:
                self.latest += f"  ·  图鉴价 {unit}"
        main = sorted(fish.items(), key=lambda x: -x[1])
        detail = "   ".join(f"{name} ×{n}" for name,n in main[:5])
        if len(main) > 5:
            detail += f"   共 {len(main)} 种"
        c = self.current
        return dict(casts=c["casts"], catches=c["catches"], eats=c["eats"],
                    gold=c["gold_rarity_catches"], purple=c["purple_catches"],
                    radiant=c["radiant_catches"] if stats.names or stats.screenshot_dir else -1,
                    latest=self.latest or "等待首条渔获",
                    detail=detail or ("本场暂无已识别鱼种" if stats.names else "鱼名统计已关闭"))



class RunPanel:
    """原子替换本轮快照。仅在数据变化时发布，空闲时触碰文件以便客户端排除异常退出。"""
    def __init__(self, root, game, stats):
        self.clock = active_clock()
        self.began = self.clock()
        self.totals = RunTotals()
        self.path = Path(root) / "cache/pond8/live.json"
        self.run_id = uuid4().hex
        self.tmp = self.path.with_suffix("." + self.run_id + ".tmp")
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.data = None
        self.sync(stats, 0, 0)
        self.worker = threading.Thread(target=self._publish, name="pond8-report", daemon=True)
        self.worker.start()

    def sync(self, stats, cycles, caught):
        try:
            now = self.totals.snapshot(stats, cycles, caught, elapsed=self.clock() - self.began)
            data = {key: max(0, now[key]) for key in ("catches", "rate", "gold", "purple", "radiant")}
            data["id"] = self.run_id
            if stats is not None:
                data.update(stats.ordinary)
                data["account"] = stats.tracker.account_key
            if data != self.data:
                self.data = data
                self.wake.set()
        except Exception as exc:
            print(f"阎无殇鱼塘本轮汇总暂未更新（{type(exc).__name__}）。", flush=True)

    def close(self):
        self.stop.set()
        self.wake.set()
        self.worker.join(timeout=1.25)

    def _publish(self):
        sent = None
        warned = False
        try:
            while not self.stop.is_set():
                self.wake.clear()
                data = self.data
                try:
                    if data is not None and (sent != data or not self.path.exists()):
                        self.path.parent.mkdir(exist_ok=True, parents=True)
                        self.tmp.write_text(json.dumps(data), encoding="utf8")
                        self.tmp.replace(self.path)
                        sent = data
                    elif sent is not None:
                        os.utime(self.path, None)
                except OSError:
                    if not warned:
                        print("本轮悬浮窗数据暂时无法保存，巡钓继续。", flush=True)
                        warned = True
                    sent = None
                self.wake.wait(4 if sent is not None else .5)
        finally:
            try:
                self.tmp.unlink(missing_ok=True)
                if json.loads(self.path.read_text("utf8")).get("id") == self.run_id:
                    self.path.unlink(missing_ok=True)
            except (OSError, ValueError, AttributeError):
                pass
