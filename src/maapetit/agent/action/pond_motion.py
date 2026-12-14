"""八池巡钓的水平转镜。准星跟踪和提竿保持独立的时序。"""
from __future__ import annotations

import time

from maapetit.agent.navigation.controller import relative_camera
from maapetit.agent.task_control import active_session


def pan_duration(dx):
    # 约 100 px 的修正 0.12 秒，典型内角 848 px 约 0.44 秒。
    return min(.62, .078 + abs(dx) * .00043)


def pan_steps(dx):
    """在累计位置上取整，最后精确落在已校准的总转量上。"""
    steps = max(3, round(pan_duration(dx) * 60))
    sent = 0
    for i in range(1, steps + 1):
        u = i / steps
        point = round(dx * u * u * (3 - 2 * u))
        if point != sent:
            yield point - sent, (i - 1) / (steps - 1)
            sent = point


def pan(rt, adapter, dx, *, pulse=None):
    """仅在动作线程发鼠标事件。停机、失焦或中途暂停后丢弃剩余位移。"""
    session = active_session()
    generation = session.generation if session is not None else None
    duration = pan_duration(dx)
    origin = time.monotonic()
    for delta, fraction in pan_steps(dx):
        due = origin + duration * fraction
        delay = due - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        if (rt.stopped or not adapter.foreground()
                or (session is not None and session.generation != generation)
                or (pulse is not None and not pulse())):
            return False
        # 每次只发曲线中的一段，避免全局鼠标设置再次拆分或引入抖动。
        if not relative_camera(rt.controller, delta, 0, humanize=False):
            return False
        # 请求阻塞时顺延后续动作，避免补发一连串位移。
        origin += max(0., time.monotonic() - due - .010)
    return True
