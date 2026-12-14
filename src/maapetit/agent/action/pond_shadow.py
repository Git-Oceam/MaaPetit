"""八池鱼影补检。用邻近的水色作比较，避开瀑布、岸墙和大片阴影。"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import cv2
import numpy as np

from maapetit.agent.coastal_vision import FishShadow


@dataclass(frozen=True)
class PondShadow(FishShadow):
    # 可分离的局部轮廓数，仅用来选择鱼群中心，不代表实际鱼数。
    members: int = 1


@dataclass(frozen=True)
class _Body:
    x: float
    y: float
    box: tuple[int, int, int, int]
    size: int
    shift: float
    drop: float


def night_water(frame):
    """用成片暗蓝池水判断光照，不依赖游戏的钟点。"""
    sample = frame[75:660:8,280:1170:8]
    hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
    dark = cv2.inRange(hsv, (80,165,26), (112,255,111))
    return cv2.countNonZero(dark) >= dark.size * .08


def _night_body_support(frame, fish):
    """只复核夜间颜色候选，保留模型识别的小鱼群及金色鱼。"""
    if fish.is_gold or fish.source.startswith("ai_"):
        return True
    x, y = round(fish.cx), round(fish.cy)
    patch = frame[max(0, y-36):y+36, max(0, x-36):x+36]
    if not patch.size:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    core = cv2.inRange(hsv, (100, 218, 30), (112, 255, 124))
    raw = cv2.countNonZero(core)
    if raw < 130:
        return False
    # 人影上叠加的水纹有很多高饱和碎点，去掉细线后留下的面积很小。
    body = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    sizes = cv2.connectedComponentsWithStats(body)[2][1:, cv2.CC_STAT_AREA]
    largest = sizes.max(initial=0)
    kept = cv2.countNonZero(body)
    if largest >= 650 or (largest >= 140 and kept >= raw * .78):
        return True
    return (getattr(fish, "members", 1) >= 3 and np.count_nonzero(sizes >= 32) >= 2
            and kept >= 130 and kept >= raw * .70)


def _reflection(frame, fish):
    """夜间人影和鱼影都比水暗，但人影保留水色，真鱼身上有连续的深蓝色。"""
    # 转镜会把投影从脚边拉到远岸，不能按离角色的距离豁免。
    if fish.is_gold:
        return False
    if not _night_body_support(frame, fish):
        return True
    x,y,w,h = map(round,fish.box)
    crop = frame[max(0,y):y+h,max(0,x):x+w]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 画面上缘的雾会降低饱和度。允许低饱和的深蓝，避开偏青的人影。
    blue = cv2.inRange(hsv, (99,181,30), (112,255,123))
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    if cv2.countNonZero(blue) >= min(52,max(16,w*h//22)):
        return False
    # 再确认局部有暗水。保留金色鱼、清晰模型结果和非夜间的原有规则。
    water = cv2.inRange(hsv, (78,155,24), (109,255,112))
    return cv2.countNonZero(water) >= water.size*.42 and (
        not fish.source.startswith("ai_") or fish.peak_contrast < 65)


def _night_bodies(frame, mask):
    """逆光时鱼身可能比树影里的水更亮，只比较蓝绿差和周围水色。"""
    x0, y0 = 300, 76
    roi = np.s_[y0:670,x0:1190]
    bgr = frame[roi]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    water = cv2.erode(mask[roi], np.ones((5,5), np.uint8))
    core = cv2.inRange(hsv, (100,217,36), (109,255,117))
    core = cv2.bitwise_and(core,water)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(core)
    for i, (x,y,w,h,size) in enumerate(stats[1:],1):
        if not (39 <= size <= 3550 and 5 <= min(w,h) and max(w,h) <= 108
                and max(w,h) <= 4*min(w,h) and .23 <= size/(w*h) <= .93):
            continue
        u,v = centers[i]
        cx,cy = u+x0,v+y0
        if (cy < 90 or cy > 660 or cx > 1150 or (cx < 520 and cy > 400)
                or (570 <= cx <= 687 and 324 <= cy <= 522)):
            continue
        region = np.s_[max(0,y-17):y+h+17,max(0,x-17):x+w+17]
        local = bgr[region]
        # 瀑布边缘也会出现深蓝轮廓，紧邻成片亮蓝水花或岸墙时不能单靠颜色选中。
        if np.count_nonzero(local[:,:,0] > 145) > local.shape[0]*local.shape[1]*.035:
            continue
        other = (water[region] != 0) & (core[region] == 0)
        if np.count_nonzero(other) < other.size*.39:
            continue
        body = labels[region] == i
        if np.median(hsv[region][:,:,1][body]) < 220:
            continue
        blue = cv2.subtract(local[:,:,0],local[:,:,1],dtype=cv2.CV_16S)
        shift = float(np.median(blue[body])) - float(np.median(blue[other]))
        if shift < 9:
            continue
        drop = float(np.median(local[:,:,1][other])) - float(np.median(local[:,:,1][body]))
        yield _Body(cx,cy,(int(x+x0),int(y+y0),int(w),int(h)),int(size),shift,drop)


def _bodies(frame, mask):
    # 全部坐标按 1280 × 720。瞄准时相机会平移，因此保留画面中央的一部分。
    x0, y0 = 246, 42
    roi = np.s_[y0:706, x0:1176]
    b, g, r = cv2.split(frame[roi])
    water = cv2.erode(mask[roi], np.ones((13, 13), np.uint8))
    blue = cv2.subtract(b, g, dtype=cv2.CV_16S)
    local = cv2.boxFilter(blue, -1, (57, 57))
    # 影子会使整片池水一起变暗。鱼身相对四周偏蓝，绿通道通常也更暗。
    candidate = ((water != 0) & (b >= 40) & (b <= 99) & (g < 94) & (r * 2.67 < b)
                 & (blue >= -3) & (blue >= local + 6))
    # 日光下的绿色反光会让小鱼轮廓断裂。限于亮水内相对更暗、更蓝的像素。
    surrounding = cv2.boxFilter(g, -1, (57, 57))
    candidate |= ((water != 0) & (surrounding >= 120) & (b >= 44) & (b < 100)
                  & (g < 97) & (r * 2.32 < b) & (blue >= -10) & (blue >= local + 19))
    # 夕照中鱼身的蓝通道实测只有 20～28。局部水面偏黄且明显更亮时，
    # 用相对周围池水的蓝绿差提取暗色鱼影，后面仍需轮廓、背景和双帧验证。
    dark = cv2.inRange(frame[roi], (10, 10, 0), (48, 50, 35))
    if cv2.countNonZero(cv2.bitwise_and(dark, water)) >= 44:
        candidate |= ((dark != 0) & (water != 0) & (r <= b + 4)
                      & (blue >= -11) & (local <= -13) & (blue >= local + 10))
    core = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(core)
    for i, (x, y, w, h, size) in enumerate(stats[1:], 1):
        if not (46 <= size <= 1400 and 6 <= min(w, h) and max(w, h) <= 76
                and max(w, h) <= 4 * min(w, h) and .21 <= size / (w * h) <= .93):
            continue
        cx, cy = centers[i]
        u, v = int(cx), int(cy)
        if x0 + u < 310 or y0 + v > 661 or (x0 + u < 520 and y0 + v > 400):
            continue
        if u < 36 or v < 36 or u + 36 >= g.shape[1] or v + 36 >= g.shape[0]:
            continue
        ring = np.s_[v-35:v+36, u-35:u+36]
        bright = np.mean(g[ring] > 127) > .16
        # 午后亮水中小鱼周围的绿通道可达 140。只给能组成鱼群的小轮廓放行，
        # 要求比同片水域明显更暗、更蓝，单条鱼及岸边倒影沿用原有过滤。
        if bright and (size > 285 or max(w, h) > 38):
            continue
        wet = (core[ring] == 0) & (water[ring] != 0)
        if np.count_nonzero(wet) < 1800:
            continue
        part = np.s_[y:y+h, x:x+w]
        shape = labels[part] == i
        shift = float(np.median(blue[part][shape])) - float(np.median(blue[ring][wet]))
        drop = float(np.median(g[ring][wet])) - float(np.median(g[part][shape]))
        if bright and (shift < 17 or drop < 24):
            continue
        if shift >= 7 and drop >= 0:
            box = (int(x+x0), int(y+y0), int(w), int(h))
            yield _Body(cx+x0, cy+y0, box, int(size), shift, drop)


def _groups(parts, *, night=False):
    # 相邻的小轮廓合并成一个落点。可少看见一两条，不固定要求恰好五条。
    remaining = [p for p in parts if p.size <= 320 and max(p.box[2:]) <= 41]
    while remaining:
        group = [remaining.pop()]
        for a in group:
            for b in list(remaining):
                # 靠近画面底部时透视会拉开小鱼，另以整体跨度和水色复核。
                reach = (84 if min(a.drop, b.drop) >= 24 and min(a.shift,b.shift) >= 17
                         else 72 if min(a.y, b.y) >= 510 else 65)
                if math.hypot(a.x - b.x, a.y - b.y) <= reach:
                    remaining.remove(b)
                    group.append(b)
        if not 3 <= len(group) <= 6:
            continue
        width = max(p.x for p in group) - min(p.x for p in group)
        height = max(p.y for p in group) - min(p.y for p in group)
        clear = len(group) >= 4 and min(p.drop for p in group) >= 24 and min(p.shift for p in group) >= 17
        if (min(width, height) >= 12 and max(width, height) <= (181 if clear else 110)
                and sum(p.size for p in group) >= (167 if night or clear else 240)
                and np.median([p.shift for p in group]) >= 8
                and (night or np.median([p.drop for p in group]) >= 1)):
            yield group


def _target(group, *, night=False):
    left = min(p.box[0] for p in group)
    top = min(p.box[1] for p in group)
    width = max(p.box[0]+p.box[2] for p in group) - left
    height = max(p.box[1]+p.box[3] for p in group) - top
    x, y = (float(np.mean([getattr(p, attr) for p in group])) for attr in ("x", "y"))
    return PondShadow(x, y, sum(p.size for p in group), max(p.shift for p in group),
                      (left, top, width, height), math.hypot(x-640, y-420),
                      source="pond_night" if night else "pond_school" if len(group) > 1 else "pond_single",
                      members=len(group))


def _separate_night_pair(hits, bodies):
    """仅处理一个大框同时包住两条有独立轮廓的鱼，保留金边与正常鱼群。"""
    for i, hit in enumerate(hits):
        x, y, w, h = hit.box
        if (hit.is_gold or hit.source != "ai_fish" or getattr(hit, "members", 1) > 1
                or max(w, h) < 120):
            continue
        pair = [p for p in bodies if p.size >= 240 and p.shift >= 12 and min(p.box[2:]) >= 12
                and x <= p.x <= x+w and y <= p.y <= y+h]
        if len(pair) != 2:
            continue
        a, b = sorted(pair, key=lambda p: p.size, reverse=True)
        # 远离碎水纹和小鱼群，两个实际鱼身之间还须有空隙。
        x1, y1, w1, h1 = a.box
        x2, y2, w2, h2 = b.box
        if (a.size < 650 or math.hypot(a.x-b.x, a.y-b.y) < 68
                or max(x2-x1-w1, x1-x2-w2, y2-y1-h1, y1-y2-h2) < 2):
            continue
        # 原来的大框只代表大鱼，小鱼用已有模型框或独立颜色补检，避免重复。
        if any(j != i and math.hypot(f.cx-a.x, f.cy-a.y) < 36 for j,f in enumerate(hits)):
            continue
        hits[i] = replace(hit, cx=a.x, cy=a.y, box=a.box, area_px=a.size,
                          dist_to_player=math.hypot(a.x-640, a.y-420))


def prepare_shadows(frame, mask):
    """只读分析一帧的水色、阴影和小鱼群，不碰控制器和识别模型。"""
    night = night_water(frame)
    deep = []
    parts = list(_bodies(frame, mask))
    additions = [_target(group) for group in _groups(parts)]
    additions.extend(_target([p]) for p in parts
                     if p.size >= 295 and max(p.box[2:]) >= 24 and min(p.box[2:]) >= 13
                     and p.shift >= 10 and p.drop >= 3)
    if night:
        deep = list(_night_bodies(frame,mask))
        additions.extend(_target(group,night=True) for group in _groups(deep,night=True))
        additions.extend(_target([p],night=True) for p in deep if p.size >= 240
                         and max(p.box[2:]) >= 23 and min(p.box[2:]) >= 12)
    return night,deep,additions


def _dim_school(b,g,r,wet,green,tint):
    """暗水中的小鱼比周边偏蓝。只看原模型的宽框，不新增候选。"""
    if not (41<=green<76 and -22<=tint<=9):
        return 0
    # 水纹通常连成亮线，鱼的蓝绿差更大，且有多个彼此分离的暗核。
    mask=wet & (g<=green-12) & (b-g>=tint+12) & (b-r>=5) & (g-r>=-1)
    mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    _,_,stats,centers=cv2.connectedComponentsWithStats(mask)
    dots=[]
    for (_,_,w,h,n),(x,y) in zip(stats[1:],centers[1:]):
        if n>360:
            return 0
        if 38<=n<=268 and 5<=min(w,h) and max(w,h)<=34 and .21*w*h<=n<=.94*w*h:
            dots.append((x,y,n))
    # 同一小鱼和倒影可能各有一个暗核，先合并正下方的重复轮廓。
    if len(dots)>5:
        kept=[]
        for x,y,n in sorted(dots,key=lambda p:p[1]):
            if not any(abs(x-u)<=9 and 8<=y-v<=21 for u,v,_ in kept):
                kept.append((x,y,n))
        dots=kept
    if not 4<=len(dots)<=6:
        return 0
    xs,ys,areas=zip(*dots)
    width,height=max(xs)-min(xs),max(ys)-min(ys)
    if (min(width,height)<10 or max(width,height)<.40*max(mask.shape) or
            max(areas)>min(areas)*4.5 or sum(areas)<205 or
            math.hypot(np.mean(xs)-mask.shape[1]/2,np.mean(ys)-mask.shape[0]/2)>28):
        return 0
    return len(dots)


def _local_school(frame, mask, fish):
    """只复核模型已看见的普通宽框。用框内水色作参照，不在水面额外造候选。"""
    if (fish.is_gold or fish.source != "ai_fish" or isinstance(fish, PondShadow)
            or fish.peak_contrast < 51 or (570<=fish.cx<=687 and 324<=fish.cy<=522)):
        return fish
    x,y,w,h=map(int,fish.box)
    if (not (78 <= max(w,h) <= 210 and min(w,h)>=44 and w*h>=4600)
            or x<0 or y<72 or x+w>1245 or y+h>667):
        return fish
    wet=mask[y:y+h,x:x+w]!=0
    if np.count_nonzero(wet)<w*h*.82:
        return fish
    b,g,r=cv2.split(frame[y:y+h,x:x+w].astype(np.int16))
    tint=b-g
    water_green=int(np.median(g[wet]))
    water_tint=int(np.median(tint[wet]))
    if water_green<76:
        count=_dim_school(b,g,r,wet,water_green,water_tint)
        return PondShadow(**vars(fish),members=count) if count else fish
    if water_tint>-13:
        return fish
    # 绿色池水中小鱼蓝通道可能比绿通道低十几级，但相对附近池水明显偏蓝。
    fg=(wet & (g<water_green-22) & (tint>=water_tint+18)
        & (b-r>=7) & (g-r>=8))
    fg=cv2.morphologyEx(fg.astype(np.uint8),cv2.MORPH_OPEN,
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    _,_,shape,centers=cv2.connectedComponentsWithStats(fg)
    cores=[]
    for (_,_,bw,bh,area),p in zip(shape[1:],centers[1:]):
        if area>480 or (area>=220 and max(bw,bh)>49):
            return fish
        if (78<=area<=440 and 7<=min(bw,bh) and max(bw,bh)<=47
                and max(bw,bh)<=4*min(bw,bh) and .19*bw*bh<=area<=.90*bw*bh):
            cores.append((p[0]+x,p[1]+y,int(area)))
    if not 3<=len(cores)<=6:
        return fish
    xx,yy,aa=zip(*cores)
    spanx,spany=max(xx)-min(xx),max(yy)-min(yy)
    if (min(spanx,spany)<13 or max(spanx,spany)<.48*max(w,h)
            or max(aa)>min(aa)*2.75 or sum(aa)<360
            or math.hypot(sum(xx)/len(xx)-fish.cx,sum(yy)/len(yy)-fish.cy)>26):
        return fish
    # 原框决定落点，白圈或树影挡住一两条小鱼时不让瞄准中心跳动。
    return PondShadow(**vars(fish),members=len(cores))


def enrich_shadows(frame, mask, original, *, prepared=None):
    """用同帧补检结果完善原生模型候选。保留独立调用时的串行接口。"""
    night,deep,additions = prepare_shadows(frame,mask) if prepared is None else prepared
    result = [f for f in original if not (night and _reflection(frame,f))]
    if night and result:
        _separate_night_pair(result, deep)
    for fish in additions:
        # 第三人称镜头下角色脚部、手套的局部反差也会被拼成一组小鱼。
        # 只屏蔽贴近脚下的颜色补检，保留模型在角色附近确认的真鱼。
        if 570 <= fish.cx <= 687 and 324 <= fish.cy <= 522:
            continue
        if night and _reflection(frame,fish):
            continue
        nearest = min(result, key=lambda f: math.hypot(f.cx-fish.cx, f.cy-fish.cy), default=None)
        if nearest is not None and math.hypot(nearest.cx-fish.cx, nearest.cy-fish.cy) <= 66:
            if fish.members > 1 and not isinstance(nearest, PondShadow) and not nearest.is_gold:
                tagged = PondShadow(**vars(nearest), members=fish.members)
                # 仅在四条以上的轮廓明显偏在模型框一侧时小幅修正。
                # 保留常规宽框的连续轨迹，避免有一条鱼被白圈遮住就反向修正。
                offset = math.hypot(nearest.cx-fish.cx, nearest.cy-fish.cy)
                if (fish.source == "pond_school" and fish.members >= 4
                        and max(nearest.box[2:]) >= 88 and 16 < offset <= 48):
                    scale = min(.55, (offset-16)/offset)
                    x = nearest.cx + (fish.cx-nearest.cx)*scale
                    y = nearest.cy + (fish.cy-nearest.cy)*scale
                    tagged = replace(tagged, cx=x, cy=y, dist_to_player=math.hypot(x-640, y-420))
                result[result.index(nearest)] = tagged
            continue
        result.append(fish)
    if not night:
        result=[_local_school(frame,mask,f) for f in result]
    return result


def review_water(frame, hits, *, near=None):
    """只在停步时放大看弯角和隔埂两侧，补检仍使用随程序发布的鱼影模型。"""
    from maapetit.agent.coastal_vision import get_fish_detector
    model = get_fish_detector()
    if model is None:
        return hits
    result = list(hits)
    night = night_water(frame)
    zones = [(425,55,1280,435), (635,200,1190,670)]
    if near is not None:
        zones = [zones[int(near.cy > 370)]]
    # 单池掩码适用于沿岸瞄准。此处单独检查候选周围水色，避免整片远水被排除。
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    wet = cv2.inRange(hsv, (67,37,14), (117,255,204))
    for x, y, right, bottom in zones:
        part = frame[y:bottom,x:right]
        candidates = model.detect(part,conf_fish=.39,conf_gold=.50,min_y=0,max_y=bottom-y,
                                  player_xy=(640-x,455-y))
        for item in candidates:
            cx, cy = item.cx+x, item.cy+y
            bx, by, w, h = item.box
            if (bx < 3 or by < 3 or bx+w >= right-x-2 or by+h >= bottom-y-2
                    or cy < 93 or (cx > 1140 and cy > 508)
                    or (570 <= cx <= 685 and 325 <= cy <= 520)
                    or min(w,h) < 10 or max(w,h) > 140):
                continue
            i, j = round(cx), round(cy)
            if wet[j-9:j+10,i-9:i+10].mean()<165 or wet[j-32:j+33,i-32:i+33].mean()<130:
                continue
            if any(math.hypot(cx-f.cx,cy-f.cy) < 54 for f in result):
                continue
            fish = FishShadow(cx, cy, item.area_px, round(item.confidence*100,1),
                              (bx+x, by+y, w, h), math.hypot(cx-640, cy-455),
                              is_gold=item.is_gold,source="ai_gold" if item.is_gold else "ai_fish")
            if not (night and _reflection(frame,fish)):
                result.append(fish)
    return result

