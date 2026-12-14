"""八池内圈草岸估计。输入为未抛竿时的 BGR 图，所有坐标按 1280×720。

在角色脚边枚举短直线，左边应是草地，右边应是水。转角优先看前方，
两池间的隔埂允许岸线短暂中断。低置信度时不猜测移动方向。
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Bank:
    angle: float  # 相对画面正上方向，左转为负
    distance: float  # 脚底所在行到水边的水平距离（接近水平岸时限幅）
    confidence: float
    points: tuple[tuple[int, int], ...]
    gap: bool
    approaching: bool = False  # 池尾清晰，但隔埂另一侧暂时在视野外
    divider_near: bool = False
    turn_only: bool = False  # 转角只确认了新的岸向，不允许直接前进
    grass_to_right: bool = False
    canopy: bool = False
    corner_exit: bool = False
    bend_ahead: bool = False
    clear_ahead: bool = False
    dry_crossing: bool = False
    resident_step: str = ""
    face_water: bool = False
    runway: bool = False  # 前方有长直岸，允许空岸加速
    face_on: bool = False  # 人物面对水池，需先左转恢复右岸视角
    next_bank: bool = False  # 近岸离开画面后仍然可见的下一段内岸
    wall_ahead: bool = False  # 旧岸仍在脚前，右侧水面连续，可按住 W 贴边通过
    wall_run_px: int = 0  # 沿屏幕正上方到右侧折点的行距；无有效连续岸为 0


# 逆时针沿内圈，允许左侧直角，右转只用于修正镜头偏差。
_A = np.arange(-92, 49, 2, dtype=np.float32)  # 角度
_D = np.arange(4, 269, 8, dtype=np.float32)  # 角色到候选直线的法向距离
_T = np.arange(-208, 385, 16, dtype=np.float32)  # 保留宽隔埂前后两侧的证据
_OFFSETS = np.array([-48, -12, 12, 48, 100], dtype=np.float32)
_WEIGHTS = np.select([_T < 0, _T < 192], [0.56, 1.0], default=0.40)
_WEIGHTS[(_T < -96) | (_T > 352)] = 0


def _rays():
    """用实际法向距离参数化，避免近水平的岸线在斜率表示时发散。"""
    a = np.deg2rad(_A[:, None, None, None])
    d = _D[None, :, None, None] + _OFFSETS[:, None]
    return (
        (np.cos(a) * d + np.sin(a) * _T) / 4,
        (np.sin(a) * d - np.cos(a) * _T) / 4,
    )


_X, _Y = _rays()


def _warm_water(hsv, water):
    """斜阳下的水和草会同时偏黄。只从大块低亮度水面扩展，避开树叶和草影。"""
    h, w = water.shape
    # 以当前帧为准。实测傍晚水面 H 约 38、S 约 148，草地 H 约 29、S 约 212。
    right = hsv[h//6:9*h//10, w//2:9*w//10]
    seed = cv2.inRange(right, (20, 62, 26), (52, 180, 106))
    if cv2.countNonZero(seed) < seed.size * .11:
        return None
    lawn = cv2.inRange(hsv[h//4:9*h//10, :w*5//8], (19, 181, 58), (42, 255, 238))
    if cv2.countNonZero(lawn) < lawn.size * .08:
        return None
    # 在池水样本的主色附近扩展。允许水面反光、深浅变化，保留高饱和度草埂。
    hue = int(np.argmax(cv2.calcHist([right], [0], seed, [180], [0, 180])))
    # 同一池靠瀑布的一面偏橙，背光面偏绿。草和水色相重叠时靠饱和度及亮度分开。
    pool = cv2.inRange(hsv, (max(15, hue-13), 42, 18), (hue+13, 191, 123))
    strong = cv2.inRange(hsv, (max(19, hue-7), 72, 26), (hue+7, 180, 106))
    # 大树旁的隔埂比亮处暗，色相同样偏绿，亮度和饱和度仍高于两端的水。
    # 用较稳定的池水中值限制亮度，再按联合上限切断水池间的草带。
    wet = cv2.inRange(right, (max(19, hue-7), 56, 24), (hue+7, 170, 107))
    if cv2.countNonZero(wet) < right.shape[0]*right.shape[1]*.04:
        return None
    level = float(np.median(right[:,:,2][wet != 0]))
    v = hsv[:,:,2]
    pool[(v > min(121, level*1.38+14)) | (hsv[:,:,1].astype(np.int16)*2 + v > 432)] = 0
    kernel = np.ones((3,3), np.uint8)
    pool = cv2.morphologyEx(pool, cv2.MORPH_CLOSE, kernel)
    pool = cv2.morphologyEx(pool, cv2.MORPH_OPEN, kernel)
    n, labels = cv2.connectedComponents(pool)
    strong[:, :w*3//8] = 0
    support = np.bincount(labels[strong != 0], minlength=n)
    support[0] = 0
    pool[support[labels] < water.size * .020] = 0
    return pool if cv2.countNonZero(pool) >= water.size * .035 else None


def _dim_water(hsv):
    """暮色里水面的颜色很淡，有时接近灰色。测量暗水和旁边草地的饱和度差。"""
    h, w = hsv.shape[:2]
    right = hsv[h//6:9*h//10, w//2:9*w//10]
    gray = cv2.inRange(right, (0, 0, 18), (179, 90, 83))
    if cv2.countNonZero(gray) < gray.size * .11:
        return None
    ground = hsv[h//4:9*h//10, :w*5//8]
    grass = cv2.inRange(ground, (19, 144, 44), (71, 255, 211))
    if cv2.countNonZero(grass) < grass.size * .08:
        return None
    seed = cv2.inRange(hsv, (0, 0, 16), (179, 111, 78))
    # 低饱和度水面可以偏蓝或偏红。以中间的草地为界分池。
    limit = int(np.clip(np.median(ground[:,:,1][grass!=0])-32, 120, 146))
    water = cv2.inRange(hsv, (11, 0, 13), (112, limit, 87)) | cv2.inRange(hsv,(0,0,14),(179,65,75))
    kernel = np.ones((3, 3), np.uint8)
    water = cv2.morphologyEx(water, cv2.MORPH_OPEN, kernel)
    water = cv2.morphologyEx(water, cv2.MORPH_CLOSE, kernel)
    n, labels = cv2.connectedComponents(water)
    seed[:, :w*3//8] = 0
    support = np.bincount(labels[seed != 0], minlength=n)
    support[0] = 0
    water[support[labels] < water.size * .017] = 0
    return water if cv2.countNonZero(water) >= water.size * .042 else None


def extend_water(hsv, water, *, grass=None):
    """偏黄的浅水只在与大块青色水面相连时采纳。深色树冠不能独立充当水池。"""
    # 阴凉池的水面偏青，此时绿色树冠即便与水面接壤也不能算作浅水。
    hh, ww = water.shape
    right = hsv[hh//4:hh*7//8, ww*9//16:ww*7//8]
    cold = cv2.inRange(right, (71, 62, 29), (100, 245, 176))
    # 同一池可能一半在树荫、一半受日照，不能由深水区的色调否决近岸浅水。
    lit = cv2.inRange(right, (51, 70, 71), (65, 155, 162))
    if cv2.countNonZero(cold) >= cold.size * .47 and cv2.countNonZero(lit) < lit.size * .06:
        return water
    # 入夜后大块草地也可能落入浅水色相范围。左侧有成片青绿草地、右侧
    # 同时有成片偏蓝池水时，用两区的实测色差确认，避免把整座岛并入水面。
    if cv2.countNonZero(cold) >= cold.size * .34:
        lawn = hsv[hh//3:hh*5//6, ww//5:ww*7//16]
        cool_lawn = cv2.inRange(lawn, (55,102,41), (65,204,141))
        if (cv2.countNonZero(cool_lawn) >= cool_lawn.size * .44
                and np.median(right[:,:,0][cold!=0])-np.median(lawn[:,:,0][cool_lawn!=0]) >= 14):
            return water
    dim_pool = _dim_water(hsv)
    if dim_pool is not None:
        if grass is not None:
            grass |= cv2.inRange(hsv, (18, 125, 37), (67, 255, 234))
        return cv2.bitwise_or(water, dim_pool)
    warm_pool = _warm_water(hsv, water)
    if warm_pool is not None:
        water = cv2.bitwise_or(water, warm_pool)
        if grass is not None:
            grass |= cv2.inRange(hsv, (18, 155, 50), (26, 255, 247))
    shallow = cv2.inRange(hsv, (50, 54, 37), (65, 178, 166))
    if cv2.countNonZero(shallow) < 500:
        return water
    full = cv2.bitwise_or(water, shallow)
    full = cv2.morphologyEx(full, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels = cv2.connectedComponents(full)
    core = cv2.inRange(hsv, (60, 62, 55), (65, 156, 145))
    strong = np.bincount(labels[(water | core) != 0], minlength=n)
    # 宽隔埂后方的水在日照下可整片偏黄。只使用屏幕右侧、至少占画面
    # 2% 的连续低饱和水面作为附加依据，小块树叶及角色阴影不参与。
    bright = cv2.inRange(hsv, (51, 70, 56), (65, 155, 162))
    bright[:, :ww*9//16] = 0
    warm = np.bincount(labels[bright != 0], minlength=n)
    strong[warm >= water.size * .02] += warm[warm >= water.size * .02]
    strong[0] = 0
    return cv2.bitwise_or(water, np.where(strong[labels] >= water.size * .014,
                                         shallow, 0).astype(np.uint8))


def _foot_edge(water, x0, y0):
    """单独量脚底行的近岸距离。不能用转角之后的延长线当作当前岸边。"""
    cx, cy = x0 // 4, y0 // 4
    strip = water[cy - 5 : cy + 6, cx : cx + 90]
    # 区域至少有约 80 像素连续水面，排除衣物和悬浮文字。
    seen = cv2.boxFilter(strip, -1, (24, 1), anchor=(0, 0),
                         borderType=cv2.BORDER_CONSTANT) > 197
    first = np.argmax(seen & (strip != 0), axis=1)
    rows = first[first > 0]
    return float(np.median(rows) * 4) if len(rows) >= 6 else None


def _pass_resident(hsv, grass, water, near):
    """右侧三字交互提示、岸边人物轮廓、池水与草带需同时可见。只从内侧避让。"""
    if near is None or not 58 <= near <= 196 or water[43:75, 202:246].mean() < 173:
        return ""
    panel = hsv[107:115, 221:264]
    if cv2.countNonZero(cv2.inRange(panel, (0, 0, 26), (179, 100, 86))) < 230:
        return ""
    label = hsv[107:115, 224:256, 2]
    if (any(np.count_nonzero(label[:, x:x+5] > 142) < 5 for x in (0, 5, 10))
            or np.count_nonzero(label[:, 18:] > 140) > 3):
        return ""
    body = hsv[46:74, 132:215, 2] < 86
    if np.count_nonzero(body) < 135:
        return ""
    if (np.sum(body[:, :43]) >= 82 and near <= 134 and
            grass[93:125, 126:148].mean() > 221 and water[93:125, 126:148].max() == 0):
        return "left"
    if (np.sum(body[:, :43]) < 50 and np.sum(body[:, 43:]) >= 130
            and grass[52:79, 146:168].mean() > 210 and water[52:108, 146:169].max() == 0):
        return "forward"
    return ""


def cool_grass_masks(hsv):
    """冷绿草地配蓝池水。先核对两大片取样区，避免把黄昏的浅绿水当作草地。"""
    h, w = hsv.shape[:2]
    land = hsv[h*23//100:h*83//100, w*18//100:w*48//100]
    pool = hsv[h*23//100:h*81//100, w*61//100:w*83//100]
    if cv2.inRange(land, (52, 80, 29), (75, 255, 224)).mean() < 38:
        return None
    if cv2.inRange(pool, (86, 85, 25), (114, 255, 203)).mean() < 90:
        return None
    # 直射光下旧号的草也可能偏青。只有暗处草带与高色相树冠或
    # 成簇的黄花同时出现才改分色，不改原来正常的斜岸和横埂。
    shade = cv2.inRange(land, (61, 78, 27), (74, 255, 186))
    leaves = cv2.inRange(land, (75, 78, 24), (90, 255, 174))
    petals = cv2.inRange(land, (20, 87, 60), (39, 255, 250))
    if not ((shade.mean() >= 18 and leaves.mean() >= 22)
            or (leaves.mean() >= 28 and petals.mean() >= 5)):
        return None
    grass = cv2.inRange(hsv, (18, 64, 26), (76, 255, 255))
    water = cv2.inRange(hsv, (81, 52, 20), (115, 255, 210))
    # 蓝衣、发饰与树叶也会进水色范围。只采纳与成片池面连通的区域。
    k = np.ones((3, 3), np.uint8)
    water = cv2.morphologyEx(water, cv2.MORPH_OPEN, k)
    n, labels, areas, _ = cv2.connectedComponentsWithStats(water)
    counts = np.bincount(labels[h//9:9*h//10, 56*w//100:9*w//10].ravel(), minlength=n)
    keep = (counts >= h*w//105) & (areas[:, cv2.CC_STAT_AREA] > h*w//48)
    keep[0] = False
    water[~keep[labels]] = 0
    return grass, water


def water_features(frame):
    """用颜色比例减小亮度变化的影响，保留草地和水面的局部色差。"""
    small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    b, g, _ = cv2.split(small.astype(np.float32))
    v = hsv[:, :, 2].astype(np.float32)
    score = b * 180 / np.maximum(v, 12) + (b - g) * .35 - v * .12
    return hsv, cv2.medianBlur(score, 3)


def _rear_lip(frame):
    """草埂在脚边时，找出右岸水面下缘。用分界上下的色差适应水色变化。"""
    if frame is None or frame.shape != (720, 1280, 3):
        return None
    hsv, score = water_features(frame)
    band = score[76:167, 195:270].reshape(91, 5, 15).mean(axis=2)
    green = cv2.inRange(hsv[76:167, 195:270], (15, 54, 19), (81, 255, 255))
    grass = green.reshape(91, 5, 15).mean(axis=2)
    # 5 个横向采样区，边缘上方连续 36 px 水面，下方连续 48 px 草地。
    def side(rows, lo, hi):
        return np.lib.stride_tricks.sliding_window_view(rows, hi-lo, axis=0)[18+lo:76+lo].mean(axis=2)
    wet = side(band, -10, -1)
    dry = side(band, 1, 13)
    delta = wet - dry
    valid = (delta >= 36) & (wet > 29) & (dry < 107) & (side(grass, 1, 13) >= 185)
    best = np.where(valid, delta, -1).argmax(axis=0)
    ends = (best[valid.any(axis=0)] + 94) * 4
    if len(ends) < 4:
        return None
    edge = int(np.median(ends))
    return edge if np.count_nonzero(np.abs(ends-edge) <= 14) >= 4 else None

def lower_edge_cast(first, frame, before, bank, target):
    """旧岸下沿已在半径内的短暂目标。只把一次横移换成试瞄，仍需松手复核。"""
    if (target is None or not (898<=target.cx<=1040 and 510<=target.cy<=556)
            or getattr(target,'source','') not in ('ai_fish','ai_gold')
            or getattr(target,'peak_contrast',0)<61
            or not all(b and b.clear_ahead and 110<b.distance<=124 and b.confidence>=.66
                       and abs(b.angle)<=9 and not (b.dry_crossing or b.gap or b.approaching
                       or b.canopy or b.face_on or b.bend_ahead or b.wall_ahead or b.resident_step
                       or b.grass_to_right or b.turn_only or b.corner_exit) for b in (before,bank))):
        return False
    lip=_rear_lip(frame)
    if lip is None or not (544<=lip<=603 and 14<=lip-target.cy<=42):
        return False
    old=_rear_lip(first)
    return old is not None and abs(old-lip)<=24


def retry_divider_stride(first, frame, before, bank, last_miss, now, current):
    """取消后有时只完成转身。仍是同一条横埂，才把原短步改为一次让位。"""
    if last_miss is None:
        return 0.
    when,edge,missed=last_miss
    if (edge is None or not 0<=now-when<=2.7 or not 405<=edge<=506
            or any(h.is_gold or (730<h.cx<1160 and h.cy>=512) for h in current)
            or not (before and bank and before.clear_ahead and bank.clear_ahead)
            or before.gap or bank.gap or before.divider_near or bank.divider_near):
        return 0.
    fresh=_rear_lip(frame)
    if fresh is None or abs(fresh-edge)>16:
        return 0.
    return divider_stride(first,frame,before,bank,missed)


def divider_stride(first, frame, before, bank, target):
    """仅在两帧都确认右侧直岸和下方草埂时，跨过遮挡准星的短段。"""
    if target is None or not (752 <= target.cx <= 1090 and 355 <= target.cy <= 525):
        return 0.
    for b in (before, bank):
        if (b is None or abs(b.angle) > 9 or not 34 <= b.distance <= 115 or b.confidence < .56
                or (b.distance > 102 and not (b.clear_ahead and -9 <= b.angle <= 1))
                or b.resident_step or b.face_on or b.turn_only or b.canopy or b.bend_ahead
                or b.corner_exit or b.dry_crossing or b.grass_to_right or b.wall_ahead
                or not (b.clear_ahead or (b.divider_near and b.next_bank))):
            return 0.
    edge = _rear_lip(frame)
    if edge is None or not 392 <= edge <= 544:
        return 0.
    # 14:21 的三次取消都在 520 px 处，换目标挡住的是同一片水面。
    if not -5 <= edge - target.cy <= (80 if edge < 528 else 52):
        return 0.
    prior = _rear_lip(first)
    if prior is None or not -14 <= edge-prior <= 68:
        return 0.
    # 普通步行实测约 270 px/s。留出约一个准星直径，不追加冲刺或侧移。
    return round(max(.14, min(.37, (564-edge)/270)), 3)


def local_cut(frame, bank=None):
    """优先在已确认的岸线两边采样。初次定位则从近草和右侧池面估计。"""
    hsv, score = water_features(frame)
    if bank is not None:
        if not bank.points or not bank.clear_ahead or bank.gap or bank.confidence < .58:
            return None
        a = math.radians(bank.angle)
        line = np.asarray(bank.points[:15], dtype=float) / 4
        def samples(offsets):
            xy = np.rint(line[:, None, :] + np.array([math.cos(a), math.sin(a)])
                         * np.asarray(offsets)[None, :, None]).astype(int)
            x, y = xy.reshape(-1,2).T
            use = (x>1) & (x<318) & (y>20) & (y<165)
            return score[y[use], x[use]]
        land, water = samples([-6,-10,-16]), samples([10,17,25])
    else:
        # 无法拟合原岸线时，先用大范围估计分界。这个值不能直接作为行走依据。
        ground = hsv[50:155, 62:176]
        valid = cv2.inRange(ground, (16, 90, 31), (75, 255, 245))
        land = score[50:155, 62:176][valid != 0]
        water = score[52:149, 194:264].ravel()
        if land.size < 1250:
            return None
    if min(len(land),len(water)) < 25:
        return None
    a, b = float(np.median(land)), float(np.median(water))
    if b < a+34 or b < 26 or a > 110:
        return None
    return round(.5*(a+b), 1)


def local_masks(hsv, score, cut):
    """保留有大块水色支撑的连通区域，避免把零星树叶和鱼影当作另一条岸。"""
    grass = cv2.inRange(hsv, (15, 68, 26), (81, 255, 255))
    grass[score > cut+5] = 0
    water = cv2.inRange(hsv, (0, 0, 13), (122, 255, 201))
    water[score < cut] = 0
    k = np.ones((3,3), np.uint8)
    water = cv2.morphologyEx(water, cv2.MORPH_OPEN, k)
    water = cv2.morphologyEx(water, cv2.MORPH_CLOSE, k)
    n, labels, sizes, _ = cv2.connectedComponentsWithStats(water)
    strong = np.bincount(labels[score > cut+9], minlength=n)
    keep = (strong > 565) & (sizes[:, cv2.CC_STAT_AREA] > 840)
    keep[0] = False
    water[~keep[labels]] = 0
    return grass, water


def shaded_petals(hsv, cx, cy):
    """夜色会把粉花染成蓝紫色。要求近景足够暗，且能看到多簇分散的花瓣。"""
    if cv2.mean(hsv[cy-52:cy+33, cx-60:cx+82, 2])[0] > 132:
        return False
    roi = hsv[cy-32:cy+22, cx-38:cx+21]
    mask = cv2.inRange(roi, (121, 45, 49), (173, 221, 255))
    if cv2.countNonZero(mask) < 154:
        return False
    _, _, sizes, centers = cv2.connectedComponentsWithStats(mask)
    flowers = centers[1:][sizes[1:, cv2.CC_STAT_AREA] >= 14]
    return len(flowers) >= 3 and np.ptp(flowers[:,0]) >= 18 and np.ptp(flowers[:,1]) >= 14


def _slope_run(grass, water, cx, cy, near):
    """角色遮住折点时，用左前方水草分界估算交点。只供前方鱼走近，不放宽巡逻。"""
    if not (122<=cx<=204 and 90<=cy<=145 and near is not None and 36<=near<=102):
        return 0
    # 仅看脚前，拟合九列上水下草的边缘。池埂缺口和水平岸不能通过。
    xs=cx+np.arange(-42,-9,4)
    ys=np.arange(cy-77,cy-9)
    land=cv2.blur(grass,(5,8))
    wet=cv2.blur(water,(6,8))
    cross=(land[ys[:,None]+6,xs]>160)&(wet[ys[:,None]-6,xs]>164)
    valid=cross.any(axis=0)
    if valid.sum()<7:
        return 0
    top=ys[cross.argmax(axis=0)]
    bottom=ys[-1]-cross[::-1].argmax(axis=0)
    if np.max((bottom-top)[valid])>10:
        return 0
    x=xs[valid]-cx
    y=(top[valid]+bottom[valid])*.5
    dx=x-x.mean()
    slope=float(dx@(y-y.mean())/(dx@dx))
    if not .47<=slope<=1.08 or np.max(np.abs(y-y.mean()-slope*dx))>2.7:
        return 0
    span=round(4*(cy-y.mean()+slope*x.mean())-slope*near)
    if not 52<=span<=200:
        return 0
    # 右侧近岸仍须有同一条直边。只接受紧邻草地的连续水面。
    edge=cx+round(near/4)
    rows=cy-np.arange(0,span-14,12)//4
    # 贴边行走时脚和衣服会挡住右侧窄草带。只在人物宽度内向左取第二处草样。
    dry=land[rows,edge-6]>153
    dry |= ((np.abs(edge-6-cx)<=13)&(rows>=cy-38)&(land[rows,cx-20]>176))
    if (np.any(wet[rows,edge+6]<200) or np.mean(dry)<.76
            or np.any(water[rows,edge+3:edge+16].mean(axis=1)<198)):
        return 0
    return span


def _wall_run(grass, water, cx, cy, near):
    """在脚前区分连续的凸角和被隔埂截断的岸线。坐标按原图像素解释。"""
    # 全段拟合容易直接选中下一条斜岸。每隔 16px 横扫一次，单独看脚边这段
    # 是否仍然近直或向右延伸，然后才看远处是否折向左上方。
    rows = cy - np.arange(17) * 4
    strip = cv2.blur(water, (7, 3))[rows, cx-34:cx+52] > 165
    # 角色衣物可能也是蓝色。先排除右边没有成片水面的孤立小块。
    strip &= cv2.blur(water, (17, 3), anchor=(0, 1))[rows, cx-34:cx+52] > 174
    xs = strip.argmax(axis=1) + cx - 34
    dx = (xs - cx) * 4
    if abs(dx[0] - near) > 16:
        return False
    # 平行岸受透视影响会微微左倾。看首次明显左折的位置，不能只取最右点。
    step = np.diff(dx)
    tip = int(np.argmax(step <= -12))
    if not 3 <= tip <= 12 or not 36 <= dx[tip] <= 136:
        return False
    end = tip + 5
    outgoing = step[tip:tip+4]
    if (np.any(step[:tip] > 16) or dx[tip] < dx[0] - 16
            or np.any((outgoing < -40) | (outgoing > 0)) or np.count_nonzero(outgoing <= -8) < 3
            or dx[tip] - dx[tip+4] < 36):
        return False
    # 前后两段均需左草右水，水侧不能有一行断开。容许人物遮住少量草地。
    rows, xs = rows[:end], xs[:end]
    land = cv2.blur(grass, (7, 3))[rows, xs-6] > 130
    behind_player = (np.abs(xs - cx) <= 13) & (rows >= cy - 37)
    land |= behind_player & (cv2.blur(grass, (10, 3))[rows, xs-22] > 185)
    wet = cv2.blur(water, (17, 3))[rows, xs+12] > 174
    if (strip[:end].any(axis=1).all() and wet.all()
            and land[:tip+1].mean() >= .68 and land[tip+1:].sum() >= 3):
        return tip*16
    return 0


def analyze_bank(frame: np.ndarray, foot=(640, 455), *, exiting=False, cut=None) -> Bank | None:
    """从一帧估计逆时针行走时的右岸。无法定位时由调用方停步复查。"""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        return None
    h, w = frame.shape[:2]
    if h < 360 or abs(w / h - 16 / 9) > 0.02:
        return None
    if cut is None:
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        cool = cool_grass_masks(hsv)
        if cool is not None:
            grass, water = cool
        else:
            grass = cv2.inRange(hsv, (26, 50, 35), (63, 255, 255))
            water = extend_water(hsv, cv2.inRange(hsv, (66, 50, 21), (108, 255, 208)), grass=grass)
    else:
        hsv, score = water_features(frame)
        grass, water = local_masks(hsv, score, cut)
    grass[water != 0] = 0
    if cv2.countNonZero(water) < 2500 or cv2.countNonZero(grass) < 4000:
        return None
    x0, y0 = map(int, foot)
    if not (400 <= x0 <= 880 and 300 <= y0 <= 600):
        return None
    # 抛竿镜头切换后人物通常偏左。脚下被判成水时不能假设角色还在中间。
    cx, cy = x0 // 4, y0 // 4
    shaded = shaded_petals(hsv, cx, cy)
    if shaded and cut is None:
        # 暗处草叶也会落进水的色相范围。改用同一帧的草水差，仍需通过下方几何检查。
        adapted = local_cut(frame)
        if adapted is not None:
            grass, water = local_masks(*water_features(frame), adapted)
            grass[water != 0] = 0
            if cv2.countNonZero(water) < 2500 or cv2.countNonZero(grass) < 4000:
                return None
    canopy = bool(water[cy - 4 : cy + 5, cx - 4 : cx + 5].mean() > 158)
    narrow_lane = close_lane = False
    if canopy:
        # 花树的深绿叶片可能被判成脚下水面。必须同时看到特征花瓣和
        # 角色右边一条连续的草地，随后再核对两池的真实岸线。
        roi = hsv[cy-32:cy+22, cx-38:cx+21]
        petals = cv2.inRange(roi, (146, 40, 110), (179, 210, 255))
        lane = grass[cy-17:cy+18, cx+12:cx+26]
        wide = lane.mean(axis=0)
        narrow_lane = np.count_nonzero(wide > 136) < 3
        if not shaded and cv2.countNonZero(petals) < 88:
            return None
        if narrow_lane and (not shaded or np.count_nonzero(wide > 90) < 4):
            # 花冠覆盖脚边时，草带可能在右侧 32～60 px，原采样从 48 px 才开始。
            # 要求至少有四列连续的草地并且外侧一直为水，后面还要核对整条岸线。
            inner = grass[cy-17:cy+18, cx+8:cx+18].mean(axis=0)
            close_lane = (shaded and np.convolve((inner > 150).astype(np.int32),
                          np.ones(4,dtype=np.int32),"valid").max() == 4
                          and water[cy-17:cy+18,cx+18:cx+35].mean() > 215)
            if not close_lane:
                return None
    near = None if canopy else _foot_edge(water, x0, y0)
    x = np.rint(_X + (x0 - 1.5) / 4).astype(np.int32)
    y = np.rint(_Y + (y0 - 1.5) / 4).astype(np.int32)
    valid = (x >= 0) & (x < 320) & (y >= 16) & (y < 170)
    pos = np.clip(y * 320 + x, 0, water.size - 1)
    land = cv2.blur(grass, (5, 5)).reshape(-1)[pos[:, :, :2]] / np.float32(255)
    wet = cv2.blur(water, (5, 5)).reshape(-1)[pos[:, :, 2:]] / np.float32(255)
    dry_left = 0.4 * land[:, :, 0] + 0.6 * land[:, :, 1]
    water_right = 0.40 * wet[:, :, 0] + 0.35 * wet[:, :, 1] + 0.25 * wet[:, :, 2]
    evidence = dry_left * water_right * valid.all(axis=2)
    score = (evidence * _WEIGHTS).sum(axis=2) / _WEIGHTS.sum()
    quality = score - 0.0015 * np.abs(_A[:, None]) - 0.0005 * _D
    if near is not None:
        quality -= np.minimum(0.28, np.maximum(0, _D - near - 12) * 0.004)
    # 宽草埂加上岸壁可遮掉约 240px。单独核对同一直线上前、后两片水面，
    # 中间须连续为干地，两头都要满足左草右水。通过时不会往隔埂外侧横移。
    ai = np.where(np.abs(_A) <= 26)[0]
    dj = np.where((_D >= 28) & (_D <= 124))[0]
    sub = np.ix_(ai, dj)
    support = evidence[sub]
    outer = wet[:, :, 2][sub]
    back = np.sum((support > .42) & (_T <= -48), axis=2)
    ahead = np.sum((support > .42) & (_T >= 80), axis=2)
    dry = np.sum((outer < .26) & (np.abs(_T) <= 144), axis=2)
    joined = ((back >= 3) & (ahead >= 4) & (dry >= 6)
              & (np.min(outer[:, :, np.abs(_T) <= 32], axis=2) < .26))
    combined = (support.sum(axis=2) / len(_T) - .002 * np.abs(_A[ai, None]))
    i, j = np.unravel_index(np.argmax(quality), quality.shape)
    # 弯岸的两条边也能拟合出一条横穿陆地的“隔埂”。如果正常拟合的
    # 岸线外侧前后已有连续水面，保留它，避免在弯角选中这条短线。
    visible = wet[i, j, 2, (_T >= -64) & (_T <= 144)]
    uninterrupted = score[i, j] > .48 and np.min(visible) > .55
    paired = np.any(joined) and quality[i, j] < .57 and not uninterrupted
    if paired:
        ia, jd = np.unravel_index(np.argmax(np.where(joined, combined, -1)), joined.shape)
        i, j = ai[ia], dj[jd]
    confidence = float(score[i, j])
    # 连续四个外侧采样点为非水面，且更前方再次看到岸线，才跨越分隔埂。
    outside = wet[i, j, 2]
    bridge = (outside < 0.3) & (_T >= -64) & (_T <= 240)
    starts = np.flatnonzero(np.convolve(bridge, np.ones(4), "valid") >= 4)
    gap = bool(starts.size)
    approaching = divider_near = turn_only = False
    # 正好站在折角时，脚后的旧岸和前方新岸可能同时胜出，导致左右摆头。
    # 旧岸在脚边依然清晰时也可能已经走到折角。沿其延长线检查旧岸
    # 是否消失，再找一段足够长、与近岸相交且左草右水的新岸。
    corner_exit = bend_ahead = False
    # 岸边的居民和鱼竿可能挡住整个折角。近处脚后连续分界和遮挡物
    # 另一侧的远岸都清晰，并且两线在前方交汇时，只允许先向左转镜。
    if (not (gap or paired or canopy) and near is not None and 38 <= near <= 144
            and .24 <= confidence < .48 and -8 <= _A[i] <= 46
            and evidence[i, j, (_T >= -144) & (_T <= 0)].mean() >= .78
            and evidence[i, j, (_T >= 96) & (_T <= 192)].mean() < .30):
        far = evidence[:, :, (_T >= 176) & (_T <= 288)]
        support = far.mean(axis=2)
        a, b = np.deg2rad(_A[i]), np.deg2rad(_A[:, None])
        crossing = (_D / np.maximum(.4, np.cos(b)) - _D[j]/np.cos(a)) / np.maximum(
            .1, np.tan(a)-np.tan(b))
        separation = _A[i] - _A[:, None]
        fits = ((_A[:, None] >= -62) & (_A[:, None] <= -12)
                & (separation >= 30) & (separation <= 76)
                & (crossing >= 14) & (crossing <= 132) & (_D >= 52) & (_D <= 164)
                & (support >= .76) & ((far > .56).sum(axis=2) >= 6))
        if np.any(fits):
            i, j = np.unravel_index(np.argmax(np.where(fits, support, -1.)), support.shape)
            confidence = float(support[i, j])
            turn_only = True
    if (not gap and not paired and not canopy and near is not None and 36 <= near <= 208
            and 0 <= _A[i] <= 48 and confidence >= .38
            and np.mean(evidence[i, j, (_T >= -64) & (_T <= 48)]) >= .65):
        front = (_T >= 96) & (_T <= 192)
        outgoing = evidence[:, :, front].mean(axis=2)
        alt = np.deg2rad(_A[:, None])
        old = np.deg2rad(_A[i])
        vertex = (_D / np.maximum(.4, np.cos(alt)) - _D[j] / np.cos(old)) / np.maximum(
            .1, np.tan(old) - np.tan(alt))
        separation = _A[i] - _A[:, None]
        close_bend = (confidence <= .72) & (vertex <= 120) & (outgoing >= .74)
        # 若旧岸仍有较高得分，只接受远端也连续的拐角。必须能看到
        # 旧岸的延长线已进入水面，以免把遮挡、分隔埂误判成弯道。
        far = (_T >= 288) & (_T <= 352)
        old_ends = (evidence[i, j, far].mean() < .32 and
                    wet[i, j, 0, far].mean() > .68)
        extended = (old_ends & (vertex <= 164) & (outgoing >= .80)
                    & (evidence[:, :, (_T >= 160) & (_T <= 240)].mean(axis=2) >= .68))
        good = ((_A[:, None] <= 6) & (_A[:, None] >= -56) &
                (separation >= 31) & (separation <= 74) & (vertex >= 12)
                & ((close_bend & (_D <= 204)) | extended) & (_D >= 52))
        # 转完镜头时，新的直岸已经对正，但脚边旧岸可能离得较远。
        # 只有两岸能在前方相交、远处连续左草右水、斜前方全是草地时，
        # 才沿旧岸向右前方走一小步。对其他远岸保留原来的距离限制。
        continuation = evidence[:, :, (_T >= 144) & (_T <= 272)]
        far_exit = ((np.abs(_A[:,None]) <= 12) & (_D >= 172) & (_D <= 236)
                    & (vertex >= 16) & (vertex <= 110) & (outgoing >= .79)
                    & (continuation.mean(axis=2) >= .89)
                    & (np.count_nonzero(continuation > .67, axis=2) >= 8))
        if (146 <= near <= 208 and 36 <= _A[i] <= 48 and _D[j] >= 92
                and confidence >= .55 and np.any(far_exit)
                and grass[cy-23:cy-4,cx+9:cx+24].mean() >= 211
                and water[cy-20:cy+3,cx+7:cx+24].max() == 0
                and wet[i,j,2,(_T>=0)&(_T<=96)].min() > .66):
            bend_ahead = True
        elif near <= 172 and np.any(good):
            ni, nj = np.unravel_index(np.argmax(np.where(good, outgoing, -1.)), outgoing.shape)
            # 远处新岸方向正确也不能提前转过去。先用脚边的旧岸走近折角，
            # 在右前方可见草地上斜行，避免镜头在两段岸线间来回切换。
            if (_D[nj] >= 164 and vertex[ni, nj] >= 60 and 56 <= near <= 172
                    and confidence >= .56 and _D[j] >= 52
                    and grass[cy-22:cy-4, cx+9:cx+19].mean() > 185
                    and wet[i,j,2,(_T >= 0) & (_T <= 96)].min() > .58):
                bend_ahead = True
            elif _D[nj] <= 204:
                i, j = ni, nj
                confidence = float(outgoing[i, j])
                turn_only = bool(_A[i] <= -10)
                corner_exit = not turn_only
    # 已沿新岸走出第一小步时，脚边可能还在旧岸，前方却已经是平直的新岸。
    # 仅在这一步复核较远的岸线。新岸连续、脚边有草地且前方草地通畅时，
    # 才能再走一小步。不能根据新岸延长线向水侧横移。
    if (exiting and not (gap or paired or canopy or turn_only or corner_exit or bend_ahead)
            and near is not None and 144 <= near <= 200
            and (_A[i] >= 10 or _D[j] >= 212)):
        front = evidence[:, :, (_T >= 96) & (_T <= 304)]
        support = front.mean(axis=2)
        fits = ((np.abs(_A[:, None]) <= 8) & (_D >= near + 8) & (_D <= near + 48)
                & (_D <= 228) & (support >= .88) & (front.min(axis=2) > .50))
        # 跳过居中的角色，分别查看角色前方、右前方和右脚旁的草地。
        if (np.any(fits) and grass[cy-46:cy-34, cx-10:cx+10].mean() > 190
                and grass[cy-32:cy+6, cx+13:cx+29].mean() > 210):
            i, j = np.unravel_index(np.argmax(np.where(fits, support, -1.)), support.shape)
            confidence = float(support[i, j])
            corner_exit = True
    # 树冠位于镜头前、完全挡住脚边时，不能依赖脚边测到的“水面”。
    # 右侧必须同时看到上下两个池、横向草埂和足够长的一段远岸。
    # 只用远岸估算转镜方向，绝不根据这条延长线直接走动。
    if (not turn_only and not paired and (near is None or near < 42) and
            (confidence < .37 or (gap and _D[j] <= 36) or _D[j] > 160)
            and np.mean(water[25:48, 182:228]) > 165
            and np.mean(grass[66:81, 182:228]) > 156
            and np.mean(water[116:155, 222:264]) > 90):
        side = wet[:, :, 2]
        far = (_T >= 160) & (_T <= 352)
        long_bank = (evidence[:, :, far] > .62).sum(axis=-1)
        strip = (side[:, :, (_T >= -64) & (_T < 112)] < .35).sum(axis=-1)
        below = (side[:, :, _T < -80] > .6).sum(axis=-1)
        fits = ((long_bank >= 8) & (strip >= 7) & (below >= 3) &
                (_A[:, None] <= -22) & (_A[:, None] >= -40) & (_D >= 48) & (_D <= 156))
        if np.any(fits):
            rating = np.where(fits, evidence[:, :, far].sum(axis=-1) - np.abs(_A[:, None]) * .02, -1.)
            i, j = np.unravel_index(np.argmax(rating), rating.shape)
            confidence = float(evidence[i, j, far].mean())
            near, gap, divider_near, turn_only = None, True, True, True
    if gap and paired:
        divider_near = True
        turn_only = bool(_A[i] < -16)
        near = None
        confidence = min(1., float(evidence[i,j].sum() / max(1, (outside > .3).sum())))
    elif gap and not turn_only:
        if confidence < 0.29:
            return None
        if np.count_nonzero(evidence[i, j, starts[0] + 4 :] > 0.45) < 2:
            # 高树、岸墙会挡住远处的水。只有近岸连续且前方仍有足够距离才能试探一小步。
            close = evidence[i, j, (_T >= -64) & (_T <= 80)]
            # 斜岸拐角处玩家会遮住中间几段草边。若向前的草水分界和
            # 近处右侧水面相互印证，只允许原地转镜，转完再找岸。
            front = evidence[i,j,(_T >= 32) & (_T <= 192)]
            turn_only = bool(-66 <= _A[i] <= -18 and near is not None and 24 <= near <= 161
                             and _T[starts[0]] >= 100 and confidence >= .39
                             and np.sum(front > .42) >= 4 and np.sum(outside[(_T >= -32) & (_T <= 96)] > .6) >= 7)
            # 转镜收竿后，角色和竿子会遮住正前方的一段草边。分别核实脚后
            # 和人物上方的两段岸线以及右侧连续水面，只允许原地消除余角。
            if (not turn_only and not canopy and -24 <= _A[i] <= -10
                    and near is not None and 24 <= near <= 112 and abs(near - _D[j]) <= 32
                    and _T[starts[0]] >= 160 and confidence >= .39):
                behind = evidence[i,j,(_T >= -96) & (_T <= 0)]
                beyond = evidence[i,j,(_T >= 112) & (_T <= 208)]
                turn_only = bool(np.sum(behind > .45) >= 5 and np.sum(beyond > .62) >= 3
                                 and np.min(outside[(_T >= -64) & (_T <= 144)]) > .60)
            # 树冠和拾取提示会降低全段均值。临近宽隔埂时单独验证脚旁约
            # 144px 的连续岸线和向前 80px 的外侧水面，只允许靠近池尾的小步。
            near_straight = (near is not None and 35 <= near <= 112 and abs(_A[i]) <= 10
                             and _T[starts[0]] >= 96 and .33 <= confidence
                             and np.sum(close > .37) >= 8 and np.mean(close) >= .51
                             and np.min(outside[(_T >= 0) & (_T <= 80)]) > .62)
            if not (turn_only or near_straight) and (near is None or _T[starts[0]] < 112 or confidence < .45
                    or np.count_nonzero(close > .42) < 7 or not -58 <= _A[i] <= 26):
                return None
            if near_straight:
                confidence = max(confidence, float(np.mean(close)) * .82)
            approaching, gap = True, False
        else:
            divider_near = bool(_T[starts[0]] <= 80)
            confidence = min(1.0, confidence / (1 - 0.6 * _WEIGHTS[bridge].sum() / _WEIGHTS.sum()))
    if not (turn_only or canopy or gap or paired) and near is not None:
        resident = _pass_resident(hsv, grass, water, near)
        if resident and -16 <= _A[i] <= 48 and confidence >= .28:
            return Bank(float(_A[i]), near, confidence, (), False, resident_step=resident)
    if confidence < 0.39 or j == len(_D) - 1:
        return None
    angle = float(_A[i])
    d = float(_D[j])
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    projected = d / max(0.55, cos)
    distance = min(near, projected + 24) if near is not None else projected
    points = tuple(
        (round(x0 + cos * d + sin * t), round(y0 + sin * d - cos * t))
        for t in range(-80, 341, 20)
    )
    # 刚离开宽隔埂可能距岸两个身位。只有脚边行和法向测距相符、
    # 中间整块可见草地、右岸前后有水时才允许小幅侧移。
    corridor = grass[cy-9:cy+10, cx+13:cx+33]
    # 135° 角的旧岸可能从脚后方切掉一小块草地，地面花纹也会降低草色比例。
    # 对较远的新岸，交叉核对脚边草带、前方草带、无水的横移区和完整的新岸。
    open_corner = bool(near is not None and 152 <= near <= 224 and abs(near-projected) <= 14
                       and confidence >= .60 and corridor.mean() > 162
                       and grass[cy-30:cy-4, cx+6:cx+38].mean() > 194
                       and water[cy-10:cy+2, cx+15:cx+41].mean() < 6
                       and evidence[i, j, (_T >= 0) & (_T <= 128)].mean() > .68)
    grass_to_right = bool(not (gap or paired or canopy or approaching or bend_ahead or turn_only or corner_exit)
                          and abs(angle) < 10 and
                          near is not None and 152 <= near < 255 and abs(near - projected) <= 26
                          and ((confidence >= .62 and corridor.mean() > 213) or open_corner)
                          and np.mean(outside[(_T >= -48) & (_T <= 80)]) > .74)
    if d >= 212 and not (grass_to_right or corner_exit):
        return None
    if narrow_lane and (confidence < .55 or gap or abs(angle) > 12
                        or np.count_nonzero(evidence[i,j,(_T >= 80) & (_T <= 272)] > .50) < 6):
        return None
    # 夜间转镜搜索时可能偏向旧岸。大偏角仅供原地回正，不能据此按 W。
    canopy_limit = 26 if shaded and confidence >= .65 and not gap else 13
    close_verified = (canopy and shaded and not (gap or approaching or turn_only or divider_near)
                      and confidence >= .58 and abs(angle) <= 10 and 59 <= distance <= 105
                      and np.count_nonzero(evidence[i,j,(_T >= 80) & (_T <= 272)] > .50) >= 8
                      and np.min(outside[(_T >= -64) & (_T <= 128)]) > .7)
    if close_lane and not close_verified:
        return None
    if canopy and not close_verified and (abs(angle) > canopy_limit or not 66 <= distance <= 162 or confidence < .46):
        return None
    run = evidence[i, j, (_T >= 0) & (_T <= 176)]
    clear_ahead = bool(not (canopy or gap or approaching or bend_ahead or turn_only or corner_exit)
                       and near is not None and 24 <= distance <= 148 and abs(angle) <= 9
                       and abs(near-projected) <= 30
                       and confidence >= .54 and np.count_nonzero(run > .48) >= 9
                       and np.min(outside[(_T >= 0) & (_T <= 176)]) > .52)
    # 右侧水面有碰撞边界。隔埂前后能连成同一条内岸时允许贴边继续走。
    next_bank = False
    if (gap and not (turn_only or canopy or approaching or bend_ahead or corner_exit)
            and abs(angle) <= 10 and 24 <= distance <= 152 and confidence >= .47):
        across = evidence[i, j]
        next_bank = bool(divider_near and confidence >= .54 and
                         np.count_nonzero(across[(_T >= 64) & (_T <= 304)] > .44) >= 6)
        clear_ahead = bool(np.sum(across[_T <= 16] > .42) >= 3
                           and np.sum(across[_T >= 80] > .42) >= 3)
    if (approaching and not (canopy or turn_only or bend_ahead or corner_exit)
            and near is not None and abs(angle) <= 9 and 28 <= distance <= 148
            and confidence >= .49 and abs(near-projected) <= 24
            and np.min(outside[(_T >= 0) & (_T <= 80)]) > .62):
        clear_ahead = True
    # 脚在隔埂上时可能离下一池的边线只有十几个像素。以远处的草水分界
    # 确认内圈方向，不因为脚边测距接近零就向左让开或停止。
    if (gap and divider_near and not (turn_only or canopy or bend_ahead or corner_exit)
            and abs(angle) <= 6 and 4 <= distance < 25 and confidence >= .42
            and np.count_nonzero(evidence[i, j, (_T >= 128) & (_T <= 320)] > .60) >= 8
            and grass[cy-68:cy-35, cx-16:cx-2].mean() >= 196
            and water[cy-63:cy-36, cx+14:cx+46].mean() >= 170):
        next_bank = clear_ahead = True
    runway = bool(clear_ahead and not approaching and abs(angle) <= 6 and distance <= 125
                  and np.count_nonzero(evidence[i, j, (_T >= 176) & (_T <= 336)] > .46) >= 6)
    # 刚看到对面鱼影时，角色右侧可能还是整片隔埂。确认抛竿方向
    # 是否被草地挡住，不能只依据鱼在屏幕中的坐标停下。
    side = np.s_[cy-17:cy+4, cx+37:cx+68]
    dry_crossing = bool(divider_near and gap and abs(angle) <= 11
                        and water[side].mean() < 92 and grass[side].mean() > 128)
    # 直行后常朝向草地。仅允许在没有隔埂、右脚有余量且紧邻水面的
    # 直岸做一次小调整；同时看脚边水平距离和垂直岸线的实测距离。
    face_water = bool(not (gap or approaching or canopy or turn_only or bend_ahead or corner_exit)
                      and near is not None and 72 <= near <= 110 and d >= 64
                      and confidence >= .57 and abs(angle) <= 8
                      and grass[cy-8:cy+5, cx+8:cx+14].mean() >= 190
                      and water[side].mean() >= 157)
    # 贴岸直走时初始准星会落在前方的花树里。两帧都满足这一条件、且已经
    # 选中鱼时才允许转身朝池面，空岸巡逻不增加横移。隔埂处不向右转身。
    if (not face_water and not (gap or paired or canopy or turn_only or bend_ahead or corner_exit)
            and near is not None and 46 <= near <= 106 and abs(near-projected) <= 19
            and confidence >= .57 and abs(angle) <= 8
            and grass[cy-4:cy+5, cx+7:cx+10].mean() >= 194 and water[side].mean() >= 190):
        petals = cv2.inRange(hsv[22:95,96:178], (145,42,116), (179,216,255))
        face_water = cv2.countNonZero(petals) >= 60
    # 转角处镜头可能完全正对池面。只在前方大片水面、脚下左侧连续
    # 草地和近水平边线共同成立时，允许原地左转找回右岸。
    face_on = bool(not (gap or paired or canopy or bend_ahead or corner_exit)
                   and -92 <= angle <= -76 and 22 <= d <= 100 and confidence >= .53
                   and water[cy-57:cy-27,cx-39:cx+33].mean() > 179
                   and grass[cy+3:cy+16,cx-48:cx-12].mean() > 178
                   and np.count_nonzero(evidence[i,j,(_T>=32)&(_T<=244)]>.52) >= 8)
    wall_run_px = int(not (gap or paired or canopy or approaching or corner_exit or grass_to_right)
                      and near is not None and 32 <= near <= 104 and confidence >= .44
                      and -64 <= angle <= 34 and (turn_only or bend_ahead or angle <= -18
                                                 or (abs(angle) <= 8 and not runway))
                      and _wall_run(grass, water, cx, cy, near))
    wall_ahead = wall_run_px>0
    if (not wall_ahead and -63<=angle<=-27 and confidence>=.41
            and not (gap or paired or canopy or approaching or corner_exit or grass_to_right or face_on)):
        wall_run_px = _slope_run(grass,water,cx,cy,near)
    # 斜阳下同一池会同时出现暖黄浅水和深绿阴影。旧掩膜有时把阴影边缘
    # 当作远岸。只有近岸消失、黄绿色水面成片缺失时才在本帧重新分色。
    if (cut is None and not exiting and (x0,y0)==(640,455) and near is None
            and 132 <= distance <= 202 and confidence <= .65 and -30 <= angle <= 14
            and not (canopy or turn_only or corner_exit or bend_ahead or grass_to_right
                     or dry_crossing or wall_ahead or face_on or shaded)):
        warm = cv2.inRange(hsv[49:108,185:242], (22,54,31), (62,180,152))
        if warm.mean() >= 180:
            local = local_cut(frame)
            if local is not None and -5 <= local <= 35:
                _, alternate = local_masks(*water_features(frame),local)
                strip = np.s_[56:108,170:221]
                missing = (alternate[strip] != 0) & (water[strip] == 0)
                if np.count_nonzero(missing) >= 410:
                    # cut 已给定，重算只会进行一次。只接纳明确的横埂和近岸。
                    close = analyze_bank(frame, foot, cut=local)
                    if (close and close.gap and close.divider_near and 36 <= close.distance <= 108
                            and abs(close.angle) <= 27 and close.confidence >= .45
                            and not (close.turn_only or close.canopy or close.resident_step
                                     or close.grass_to_right or close.face_on or close.dry_crossing)):
                        return close
    return Bank(angle, distance, float(confidence), points, gap, approaching, divider_near,
                turn_only, grass_to_right, canopy, corner_exit, bend_ahead, clear_ahead,
                dry_crossing, face_water=face_water, runway=runway, next_bank=next_bank, face_on=face_on,
                wall_ahead=wall_ahead, wall_run_px=wall_run_px)
