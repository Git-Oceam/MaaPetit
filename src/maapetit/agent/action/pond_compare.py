"""同账号八池与海岸、官方鱼塘对比。只读渔获账本，不读取游戏、不传输数据。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from maapetit.agent import fishing_stats as ledger
from maapetit.agent.daily.clock import server_day_key, server_now
from maapetit.agent.file_io import read_json


def get_rows(root, account):
    from .pond_stats import MODE, POND_MODES, handbook_prices, estimate
    prices = handbook_prices(root)
    sources = [root]
    settings = read_json(root / "config/pond8-reference.json", {}) or {}
    reference = settings.get("coast_root")
    if reference and account.startswith("CN:"):
        path = Path(reference)
        if path.is_absolute() and not path.drive.startswith("\\\\") and path != root:
            sources.append(path)
    sessions = {}
    # 只读取对应账号。不扫描迁移归档，相同场次只取最新记录。
    for source in sources:
        doc = read_json(ledger.stats_path(source, account), {}) or {}
        if doc.get("account_key") != account:
            continue
        for day, data in doc.get("days", {}).items():
            for entry in data.get("sessions", []):
                mode = entry.get("mode")
                if source == root and mode in POND_MODES:
                    mode = MODE
                elif mode not in ("coastal", "inland_lake"):
                    continue
                sid = entry.get("session_id") or entry.get("id")
                if not sid:
                    continue
                key = (day, mode, sid)
                if key not in sessions or (entry.get("updated_at") or "") > (sessions[key].get("updated_at") or ""):
                    sessions[key] = entry
    rows = []
    for (day, mode, _), s in sessions.items():
        meta = s.get("meta") or {}
        value, priced = estimate(s.get("fish") or {}, prices)
        rows.append(dict(day=day, start=s["started_at"][:19], pond=mode == MODE, mode=mode,
                         trial=bool(meta.get("trial")), old=bool(meta.get("recovered")),
                         casts=s["casts"], caught=s["catches"], seconds=s["duration_secs"],
                         meals=s.get("eats", 0), misses=s.get("timeouts", 0),
                         purple=s.get("purple_catches", 0), gold=s.get("gold_rarity_catches", 0),
                         radiant=s.get("radiant_catches", 0), value=value, priced=priced))
    return sorted(rows, key=lambda row: row["start"], reverse=True)


def publish(root, account):
    root = Path(root)
    if not (root / ".pond8-local-build").is_file() or not (root / "八池与海岸对比.html").is_file():
        return None
    rows = get_rows(root, account)
    day = server_day_key()
    snapshot = {"day": day, "updated": server_now().strftime("%Y-%m-%d %H:%M:%S"), "rows": rows}
    output = root / "config/pond8-view.js"
    # 本地页面无需启动服务器。只发布用于显示的数字，不导出账号、路径和日志。
    text = "window.pondData=" + json.dumps(snapshot, ensure_ascii=True, separators=(",", ":")) + ";\n"
    with tempfile.NamedTemporaryFile("w", encoding="ascii", dir=output.parent, delete=False) as fp:
        fp.write(text)
        tmp = Path(fp.name)
    try:
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    coast = [row for row in rows if row["mode"] == "coastal" and row["day"] == day]
    seconds = sum(row["seconds"] for row in coast)
    return sum(row["caught"] for row in coast) * 3600 / seconds if seconds >= 30 else None


def refresh_local():
    root = Path(ledger.ROOT)
    if not (root / ".pond8-local-build").is_file():
        raise ValueError("请选择阎无殇鱼塘实验版")
    files = [p for p in (ledger.stats_dir(root) / "CN").glob("*.json") if p.stem.isdigit()]
    if ledger.stats_path(root).is_file():
        files.append(ledger.stats_path(root))
    latest = max(files, key=lambda p: p.stat().st_mtime, default=None)
    account = "CN:" + latest.stem if latest and latest.stem.isdigit() else "default"
    publish(root, account)
    return root / "八池与海岸对比.html"


if __name__ == "__main__":
    import sys
    page = refresh_local()
    if "--open" in sys.argv:
        os.startfile(page)
