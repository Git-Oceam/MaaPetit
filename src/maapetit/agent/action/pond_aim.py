"""阎无殇鱼塘的松手复核，只使用进入抛竿视角后的画面。坐标统一为 1280 × 720。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import json
import os
import time

import cv2
import numpy as np

from maapetit.agent.task_control import task_time
from .pond_logic import is_school, pond_mask
from .pond_bank import _rear_lip


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    group: bool
    gold: bool
    span: float = 0.
    reliable: bool = False


def _dot(a,b):
    return a[0]*b[0]+a[1]*b[1]


def _velocity(track):
    """最近两次位移方向一致才延伸。急停、反向、切镜跳变都不继承旧速度。"""
    if len(track) < 2:
        return None
    t,f = track[0]
    vectors = []
    for stamp,other in track[1:3]:
        dt = t-stamp
        dx,dy = f.x-other.x, f.y-other.y
        speed = math.hypot(dx,dy)/max(.001,dt)
        if not .045 <= dt <= .38 or speed > 232 or speed < 24 or math.hypot(dx,dy)<3.0:
            if not vectors:
                return None
            break
        vectors.append((dx/dt,dy/dt))
        t,f = stamp,other
    vx,vy = vectors[0]
    if len(vectors)==2:
        second=vectors[1]
        if _dot(vectors[0],second) < .65*math.hypot(vx,vy)*math.hypot(*second):
            return None
        vx,vy = .64*vx+.36*second[0], .64*vy+.36*second[1]
    # 保留相邻两段位移一致的速度，方向突变时不向前延伸。
    if len(vectors)<2:
        return None
    return vx,vy


def _still_bank(before, current):
    """用水草交界排除相机移动，避免把转镜当成整群鱼同时游动。"""
    def grass(frame):
        roi=frame[88:624:2,216:1160:2]
        hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
        mask=cv2.inRange(hsv,(24,58,23),(81,255,246))
        return cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    first=grass(before)
    area=cv2.countNonZero(first)
    if not .045*first.size<=area<=.86*first.size:
        return False
    # 只比较较长边缘，两帧水纹亮度变化与角色摆动不参与。
    second=grass(current)
    diff=cv2.bitwise_xor(first,second)
    diff[102:228,161:251]=0
    return cv2.countNonZero(diff)<=max(288,.010*min(area,first.size-area))


def _background_shift(before, current, point):
    """用草地及岸线的角点分辨镜头位移，避开人物、鱼漂与界面。"""
    base=cv2.resize(before,(640,360),interpolation=cv2.INTER_AREA)
    grey=cv2.cvtColor(base,cv2.COLOR_BGR2GRAY)
    mask=cv2.inRange(cv2.cvtColor(base,cv2.COLOR_BGR2HSV),(22,55,22),(82,255,248))
    mask[:53,:]=mask[316:,:]=mask[:,:74]=mask[:,576:]=0
    mask[102:282,108:354]=0
    cv2.circle(mask,(round(point.x/2),round(point.y/2)),76,0,-1)
    pts=cv2.goodFeaturesToTrack(grey,maxCorners=60,qualityLevel=.013,minDistance=12,mask=mask,blockSize=5)
    if pts is None or len(pts)<7:
        return None
    latest=cv2.cvtColor(cv2.resize(current,(640,360),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    nxt,ok,err=cv2.calcOpticalFlowPyrLK(grey,latest,pts,None,winSize=(17,17),maxLevel=2)
    if nxt is None:return None
    valid=((ok>0)&(err<12)).reshape(-1)
    if valid.sum()<max(6,.68*len(pts)):return None
    pts=pts[valid].reshape(-1,2)
    drift=2*(nxt[valid].reshape(-1,2)-pts)
    center=np.median(drift,axis=0)
    same=np.linalg.norm(drift-center,axis=1)<=2.6
    if same.sum()<max(7,.66*len(pts)) or np.ptp(pts[same],axis=0).max()<94:return None
    return tuple(map(float,center))


def _small_lead(track,history,frames,velocity,mask=None,trace=None):
    """以最新实测中心为基准。两帧位移只给很小的修正，三帧同向才允许略多。"""
    def center(reason):
        if trace is not None:
            trace["hold"]=reason
        return (0.,0.)
    if len(track)<2 or len(frames)<2 or len(history)<2:
        return center("单帧")
    (t,p),(prev,q)=track[:2]
    dt=t-prev
    if prev!=history[-2][0] or not .060<=dt<=.36 or p.group!=q.group:
        return center("非相邻")
    dx,dy=p.x-q.x,p.y-q.y
    delta=math.hypot(dx,dy)
    if not 4.5<=delta<=min(46.,dt*195.) or delta<dt*25:
        return center("速度")
    # 掉帧、检测框伸缩、鱼群分裂和近距离交叉时都保留当前中心。
    if (min(p.span,q.span)<20 or max(p.span,q.span)>1.40*min(p.span,q.span)
            or (len(track)==2 and not (p.reliable and q.reliable))):
        return center("轮廓")
    for pts,a,b in ((history[-2][1],q,p),(history[-1][1],p,q)):
        if any(f is not a and (math.hypot(f.x-b.x,f.y-b.y)<delta+38
                    or math.hypot(f.x-a.x,f.y-a.y)<58) for f in pts):
            return center("交叉")
    if len(track)>2:
        if not velocity:
            return center("转向")
        vx,vy=velocity
        cap=8. if p.group else 12.
    else:
        vx,vy=dx/dt,dy/dt
        cap=5. if p.group else 6.
    speed=math.hypot(vx,vy)
    scale=min(cap,.15*min(p.span,q.span),speed*.12,delta*1.15)/max(speed,.01)
    sx,sy=vx*scale,vy*scale
    cx,cy=round(p.x+sx),round(p.y+sy)
    if not (38<=cx<1242 and 110<=cy<632):
        return center("边缘")
    if not _still_bank(frames[-2],frames[-1]):
        drift=_background_shift(frames[-2],frames[-1],p)
        if trace is not None and drift is not None:trace["scene"]=[round(v,2)for v in drift]
        if drift is None or math.hypot(*drift)>2.5:
            return center("画面变化")
        # 有纹理的静止岸边，水波和光斑会触发色块差异。只保留几像素，去掉整体漂移。
        ax,ay=dx-drift[0],dy-drift[1]
        mag=math.hypot(ax,ay)
        if mag<5. or _dot((ax,ay),(sx,sy))<=0:
            return center("整体漂移")
        size=min(5.,math.hypot(sx,sy),mag*.72)
        sx,sy=ax*size/mag,ay*size/mag
        cx,cy=round(p.x+sx),round(p.y+sy)
    if mask is None:
        mask=pond_mask(frames[-1])
    if (mask is None or not mask[cy,cx] or mask[cy-31:cy+32,cx-31:cx+32].mean()<248):
        return center("贴岸")
    return sx,sy


def _project_pond(before, current, x, y):
    """首段移镜也会推走整个鱼池。以水陆轮廓估计位移，只用于在新图里重新匹配鱼。"""
    def rim(frame):
        m=pond_mask(frame)
        if m is None:
            return None
        small=cv2.resize(m,(320,180),interpolation=cv2.INTER_NEAREST)
        return cv2.morphologyEx(small,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    first=rim(before)
    if first is None:
        return None
    tile=first[38:142,91:269]
    if not 25<tile.mean()<230:
        return None
    last=rim(current)
    if last is None:
        return None
    score,point=.915,None
    for scale in (1.,1.08,1.16):
        pattern=cv2.resize(tile,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
        result=cv2.matchTemplate(last,pattern,cv2.TM_CCOEFF_NORMED)
        _,value,_,(u,v)=cv2.minMaxLoc(result)
        if value>score:
            score=value
            point=((x-364)*scale+u*4,(y-152)*scale+v*4)
    if point and 82<=math.dist(point,(x,y))<=305:
        return point
    return None


class PondAim:
    """每竿独立，检测沿用原版扫描，最多补看一次、微调两次，避免无限追逐。"""
    def __init__(self, detect):
        self.detect=detect
        self.history=deque(maxlen=5)
        self.profile={}
        self.scans=self.checks=self.moves=0
        self.extra=False
        self.started=None
        self.samples=[]
        self.events=[]
        self.last_gap=None
        self.late=False
        self.follow_steps=0
        self.frames=deque(maxlen=2)
        self.divider_steps=0
        self.low_bank=False
        self.pre_cast=self.pre_report=None
        self.relocked=False
        self.pending_pan=None
        self.lip_waits=0
        self.red_count=self.red_trials=0
        self.rolling_red=deque(maxlen=8)
        self.pinned=0
        self.pin=None
        self.last_red=self.red_origin=None

    def mark_divider(self, frame, fish):
        """切到抛竿镜头之前区分正常的侧方目标和紧挨下方隔埂的目标。"""
        x,y=round(fish.cx),round(fish.cy)
        if 734<=x<=1110 and 468<=y<=602:
            lip=_rear_lip(frame)
            if lip is not None and 0<=lip-y<=59:
                self.low_bank=True
                self.divider_steps=2
                self.samples.append(f"下岸保护{lip}")
                return
        if not (670<=x<=1100 and 538<=y<=656):
            return
        roi=cv2.cvtColor(frame[y-28:y+62,x-24:x+24],cv2.COLOR_BGR2HSV)
        wet=cv2.inRange(roi[:26],(66,36,16),(116,255,224))
        grass=cv2.inRange(roi[-22:],(21,55,20),(82,255,246))
        if wet.mean()>=140 and grass.mean()>=132:
            self.divider_steps=2

    def prime(self, previous, fresh, hint, frame):
        """停步双帧加上按键前的复核。两段同向才给第一次瞄准很小的提前量。"""
        # 记录目标附近水面的颜色分位数，只记数字，不把地面或系统时钟当作天气。
        self.profile.update(locked_group=bool(is_school(previous)),init=[previous.cx,previous.cy],
                            refreshed=[fresh.cx,fresh.cy])
        if frame is not None and getattr(frame,'shape',None)==(720,1280,3):
            x,y=round(previous.cx),round(previous.cy)
            area=frame[max(70,y-72):min(666,y+73):3,max(0,x-78):min(1234,x+79):3]
            mask=pond_mask(frame)
            if mask is not None and area.size:
                # 目标本身在黄绿色池水里常比水面更蓝。使用当前池的连通区，
                # 避开鱼身中央、白色准星和亮斑，不用蓝通道是否大于红通道选水。
                region=mask[max(70,y-72):min(666,y+73):3,max(0,x-78):min(1234,x+79):3]
                b,g,r=cv2.split(area.astype(np.int16))
                yy,xx=np.ogrid[max(70,y-72):min(666,y+73):3,max(0,x-78):min(1234,x+79):3]
                wet=(region!=0) & (np.maximum(np.maximum(b,g),r)<210) & (g>15)
                wet &= ((xx-x)**2+(yy-y)**2>=36**2)
                if np.count_nonzero(wet)>=310:
                    self.profile.update(water_g=[int(k) for k in np.percentile(g[wet],[15,50,85])],
                                        water_bg=int(np.median((b-g)[wet])),
                                        water_samples=int(np.count_nonzero(wet)),water_method="pond_ring")
        if (hint is None or self.divider_steps or is_school(previous)!=is_school(fresh)
                or previous.is_gold!=fresh.is_gold or abs(fresh.cy-405)>209
                or not 522<=fresh.cx<=1040):
            return
        for fish in (previous,fresh):
            if getattr(fish,"source","") not in ("ai_fish","ai_gold") or fish.peak_contrast<55:
                return
        a=(hint[0]-previous.cx,hint[1]-previous.cy)
        b=(fresh.cx-previous.cx,fresh.cy-previous.cy)
        na,nb=math.hypot(*a),math.hypot(*b)
        if not 7<=na<=25 or not 5<=nb<=30 or _dot(a,b)<.87*na*nb:
            return
        scale=min((4 if is_school(fresh) else 6)/nb,.58)
        dx,dy=b[0]*scale,b[1]*scale
        tx,ty=fresh.cx+dx,fresh.cy+dy
        if math.hypot(tx-640,1.15*(ty-450))>374:
            return
        mask=pond_mask(frame)
        x,y=round(tx),round(ty)
        if mask is None or mask[y-38:y+39,x-38:x+39].mean()<247:return
        self.pre_cast=(fresh.cx,fresh.cy,dx,dy)
        self.pre_report=dict(start=[previous.cx,previous.cy],last=[fresh.cx,fresh.cy],hint=list(hint),
                             offset=[round(dx,2),round(dy,2)],applied=False)

    def _first_move(self,ret,target,servo,delta):
        x,y,dx,dy=self.pre_cast
        self.pre_cast=None
        # 切进瞄准视角后必须仍是同一个目标。只合并到原本要走的第一步。
        if (ret.state not in ("red","miss") or not getattr(target,"live_synced",False)
                or math.hypot(target.x-x,target.y-y)>46 or math.hypot(target.x-ret.cx,target.y-ret.cy)<63
                or _dot((target.x-x,target.y-y),(dx,dy)) < -6*math.hypot(dx,dy)):
            return delta
        mx=round(dx*min(7.,servo.gain_x)*.82)
        my=round(dy*min(7.,servo.gain_y)*.82)
        if not (mx or my) or abs(delta[0]+mx)>1750 or abs(delta[1]+my)>1180:return delta
        self.pre_report.update(applied=True,command=[mx,my])
        return delta[0]+mx,delta[1]+my

    def _red_step(self,ret,target,servo,delta):
        """持续红叉时，向同一片水域中可抛的一侧偏移，避免反复把准星拉回无效点。"""
        # 全程使用已按住的左键。失去红叉立即停止这一路修正。
        if ret.state!="red" or not self.frames or getattr(ret,"cx",None) is None:
            self.red_count=self.pinned=0
            self.pin=None
            self.rolling_red.clear()
            return delta
        cx,cy=int(ret.cx),int(ret.cy)
        # 14:55 两处鱼影在同一个岸角来回换目标，原来的误差计数随之重置。
        # 只限制连续八次仍在同一小片内岸的红叉。虚线和白圈均不受影响。
        if getattr(target,"is_gold",False) or not (476<=cx<=817 and 156<=cy<=408):
            self.rolling_red.clear()
        else:
            self.rolling_red.append((cx,cy))
            if len(self.rolling_red)==8 and max(math.hypot(cx-x,cy-y) for x,y in self.rolling_red)<78:
                self.profile["red_stop"]=[cx,cy]
                self.samples.append("内岸红叉反复")
                return None
        # 白圈出现后永远不会进此分支。只拦截红叉已重合、控制量接近零的死循环。
        tiny = (not getattr(target,"is_gold",False) and math.hypot(target.x-cx,target.y-cy)<=4
                and math.hypot(*delta)<=12)
        if not tiny or self.pin is None or math.hypot(cx-self.pin[0],cy-self.pin[1])>5:
            self.pinned=0
            self.pin=(cx,cy) if tiny else None
        if tiny:
            self.pinned+=1
            if self.pinned>=6:
                self.samples.append("红叉停滞")
                return None
        if (not 510<=cx<=1020 or not 144<=cy<=585
                or not getattr(target,'live_synced',False)
                or math.hypot(target.x-cx,target.y-cy)>41):
            self.red_count=0
            return delta
        if self.last_red and math.hypot(cx-self.last_red[0],cy-self.last_red[1])>90:
            self.red_count=0
        self.last_red=cx,cy
        self.red_count+=1
        if self.red_count>=8 and self.red_trials and not getattr(target,"is_gold",False):
            # 只有本帧仍是红叉才允许走原生的取消路径。不会触发落水后的提竿。
            return None
        if self.red_trials or self.red_count<2:
            return delta
        mask=pond_mask(self.frames[-1])
        if mask is None:return delta
        # 限制在准星周围，先比较沿岸与离岸方向可用的水面宽度。
        radius=126
        roi=mask[cy-radius:cy+radius+1,cx-radius:cx+radius+1]
        if roi.shape!=(2*radius+1,)*2:return delta
        depth=cv2.distanceTransform(roi,cv2.DIST_L2,3)
        best=None
        for dx,dy in ((56,0),(48,-25),(48,25),(26,-44),(26,44),(0,-49),
                      (0,49),(-29,-39),(-29,39),(-48,-22),(-48,22),(-54,0)):
            if math.hypot(cx+dx-target.x,cy+dy-target.y)>75:continue
            open_at=float(depth[radius+dy,radius+dx])
            if open_at<44:continue
            if mask[cy+dy//2-9:cy+dy//2+10,cx+dx//2-9:cx+dx//2+10].mean()<234:continue
            # 人物右侧内岸优先离岸，接近外壁时则往回收。
            toward=1 if cx<865 else -1
            score=min(open_at,118)+.6*dx*toward-.28*abs(dy)
            if best is None or score>best[0]:best=(score,dx,dy)
        if not best:return delta
        _,dx,dy=best
        self.red_trials+=1
        self.red_origin=(cx,cy)
        self.samples.append(f"红叉离开{cx}/{cy}")
        return (round(dx*max(4.,min(7.,servo.gain_x))),round(dy*max(4.,min(8.,servo.gain_y))))

    def shore_step(self, ret, target, servo, delta):
        # 下沿切镜的头两帧还在自动抬高准星。原位置比新水面低，按旧位置
        # 向右下修正反而会把准星推出画面。最多沿用两个原有采样周期。
        if (self.lip_waits<2 and self.frames and ret.state=="miss"
                and not getattr(target,"live_synced",True)
                and not getattr(target,"is_gold",True)
                and self.profile.get("locked_group") is False
                and 895<=target.x<=1100 and 570<=target.y<=636
                and 790<=ret.cx<=1040 and 468<=ret.cy<=585
                and 0<target.x-ret.cx<=180 and 38<=target.y-ret.cy<=172
                and delta[0]>=0 and delta[1]>0):
            lip=_rear_lip(self.frames[-1])
            if lip is not None and 20<=lip-ret.cy<=85:
                self.lip_waits+=1
                self.profile["lip_waits"]=self.lip_waits
                return (0,0)
        if self.pre_cast is not None and not self.divider_steps:
            return self._first_move(ret,target,servo,delta)
        # 人物转向右后方时下岸会上移。先沿水面横移瞄准，下一帧再追实际鱼影。
        if self.divider_steps<1:
            return self._red_step(ret,target,servo,delta)
        self.divider_steps-=1
        dx,dy=delta
        if ret.state not in ("miss","red") or target.y<(460 if self.low_bank else 498) or dy<=0:
            return delta
        horizon=477
        if self.low_bank:
            lip=_rear_lip(self.frames[-1]) if self.frames else None
            # 切镜时横埂上移幅度很大。第一段给抬镜留余地，第二段按新图实际水边修正。
            horizon = 450 if self.divider_steps else 475
            if lip is not None:
                horizon=min(horizon,lip-40)
        cap=round((horizon-ret.cy)*min(7.,servo.gain_y))
        if dy<=cap:
            return delta
        if self.divider_steps and dx<-840:
            dx=round(dx*.82)
        limited=min(dy,max(-460,cap))
        return (dx,limited) if dx or limited else delta

    def __call__(self, frame):
        now=task_time.monotonic()
        hits=self.detect(frame)
        self.observe(now,frame,hits)
        return hits

    def observe(self, now, frame, hits):
        self.scans+=1
        self.frames.append(frame)
        snap=[Point(f.cx,f.cy,is_school(f),f.is_gold,
                    max((getattr(f,"box",None) or (0,0,0,0))[2:]),
                    getattr(f,"source","").startswith("ai_") and getattr(f,"peak_contrast",0)>=44)
              for f in hits]
        self.history.append((now,snap))

    def track(self, fish):
        if not self.history:
            return []
        stamp,points=self.history[-1]
        here=next((p for p in points if p.x==fish.cx and p.y==fish.cy and
                   p.gold==fish.is_gold and p.group==is_school(fish)),None)
        if not here:
            return []
        result=[(stamp,here)]
        for prev,group in list(self.history)[:-1][::-1]:
            dt=stamp-prev
            if dt<.045:
                continue
            if dt>.38 or len(result)>=3:
                break
            matches=[(math.hypot(here.x-f.x,here.y-f.y),f) for f in group
                     if f.gold==here.gold and f.group==here.group]
            matches.sort(key=lambda pair:pair[0])
            if not matches:
                continue
            if matches[0][0]>min(73,dt*232+3) or (
                    len(matches)>1 and matches[1][0]<matches[0][0]+17):
                break
            stamp,here=prev,matches[0][1]
            result.append((stamp,here))
        return result

    def after_pan(self, target, candidates, ret):
        """只在首移后，原位置已没有匹配且同池新位置有唯一实测鱼影时接续。"""
        self.pending_pan=None
        if (ret.state!="miss" or not target.live_synced
                or len(self.frames)<2 or len(self.history)<2):
            return None
        t,_=self.history[-1]
        last,points=self.history[-2]
        if not .08<=t-last<=.92:
            return None
        prior=next((p for p in points if p.gold==target.is_gold and
                    math.hypot(p.x-target.x,p.y-target.y)<3),None)
        if prior is None:
            return None
        # 转镜后第一帧有时刚好失去目标，下一帧才重现。短暂保留原岸线
        # 和邻鱼的位置用于核对，绝不直接把岸线投影当作鱼影。
        if (not self.relocked and prior.reliable and not prior.gold and not prior.group
                and 830<=prior.x<=1110 and 188<=prior.y<=488
                and math.hypot(prior.x-ret.cx,prior.y-ret.cy)<=110
                and any(p.reliable and not p.gold and not p.group and
                        58<=math.hypot(p.x-prior.x,p.y-prior.y)<=260 for p in points)):
            self.pending_pan=(last,self.frames[-2],prior,points,self.scans)
        pool=[q for q in candidates if q.is_gold==prior.gold and is_school(q)==prior.group]
        if not pool or any(math.hypot(q.cx-prior.x,q.cy-prior.y)<67 for q in pool):
            return None
        dest=_project_pond(*self.frames,prior.x,prior.y)
        if dest is None:
            return None
        ranks=sorted((math.dist(dest,(q.cx,q.cy)),i) for i,q in enumerate(pool))
        error,i=ranks[0]
        if (error>min(70,32+75*(t-last)) or (len(ranks)>1 and ranks[1][0]<error+25)):
            return None
        q=pool[i]
        gap=math.hypot(q.cx-ret.cx,q.cy-ret.cy)
        if gap>218:
            # 瀑布一侧的远鱼常随镜头一起向左上方移出旧框。只接续一条
            # 高反差单鱼，池边的投影、位移方向和准星至目标间的水面都要吻合。
            if (gap>278 or prior.group or prior.gold or not prior.reliable or len(pool)!=1
                    or prior.x<1100 or prior.y<350 or q.source!="ai_fish"
                    or q.peak_contrast<65 or not 880<=q.cx<=1085 or not 264<=q.cy<=518
                    or not (prior.x-q.cx>=80 and prior.y-q.cy>=45)
                    or ret.cx<715 or ret.cx>=q.cx or error>59
                    or abs(q.cy-ret.cy)>122 or len(points)!=1):
                return None
            water=pond_mask(self.frames[-1])
            if water is None:
                return None
            for i in range(1,9):
                x=round(ret.cx+(q.cx-ret.cx)*i/8)
                y=round(ret.cy+(q.cy-ret.cy)*i/8)
                if not (85<=y<=641 and water[y-17:y+18,x-17:x+18].mean()>=245):
                    return None
            self.profile["far_pan"]=[round(prior.x),round(prior.y),round(q.cx),round(q.cy)]
        # 这里已经跨过一次镜头位移，不能把这段位移当成鱼速外推。
        self.pending_pan=None
        self.history=deque([self.history[-1]],maxlen=5)
        return q

    def original_after_miss(self, target, nearby, compatible, ret):
        """白圈复核未通过时，防止把原先的右侧单鱼切换为偏左的小鱼群。"""
        if (target is None or not target.live_synced or target.is_gold or ret is None
                or ret.state!="miss" or not is_school(nearby) or nearby.is_gold
                or self.profile.get("locked_group") is not False or self.relocked
                or len(self.history)<2 or not self.frames or target.x<827
                or self.profile.get("kept_primary") or len(compatible)<2):
            return None
        now,_=self.history[-1]
        prev,old=self.history[-2]
        if not .055<=now-prev<=.85 or math.hypot(nearby.cx-ret.cx,nearby.cy-ret.cy)>145:
            return None
        # 首移前的目标和另一处鱼影必须能在新画面中成对找到。只看局部位移差，
        # 不把转镜造成的整体画面移动计入鱼速。存在两种可行匹配时保留原策略。
        matches=[p for p in old if p.reliable and not p.gold and not p.group
                 and math.hypot(p.x-target.x,p.y-target.y)<=19]
        if len(matches)!=1:
            return None
        prior=matches[0]
        pairs=[]
        for hit in compatible:
            if (is_school(hit) or hit.is_gold or hit.source!="ai_fish" or hit.peak_contrast<56
                    or not 727<=hit.cx<=1095 or not 195<=hit.cy<=548
                    or not 86<=hit.cx-nearby.cx<=285 or not 50<=hit.cx-ret.cx<=215
                    or abs(hit.cy-ret.cy)>130 or math.hypot(hit.cx-ret.cx,hit.cy-ret.cy)>219):
                continue
            dx,dy=hit.cx-prior.x,hit.cy-prior.y
            size=max(hit.box[2:])
            if not -208<=dx<=30 or abs(dy)>146 or not .60*prior.span<=size<=1.55*prior.span:
                continue
            for p in old:
                if (p is prior or not p.reliable or p.gold or p.x>prior.x-73
                        or not (p.group or p.span>=1.32*prior.span)):
                    continue
                if math.hypot(p.x+dx-nearby.cx,p.y+dy-nearby.cy)<=51:
                    pairs.append(hit)
        if len(pairs)!=1:
            return None
        q=pairs[0]
        mask=pond_mask(self.frames[-1])
        if mask is None:
            return None
        for i in range(9):
            x=round(ret.cx+(q.cx-ret.cx)*i/8)
            y=round(ret.cy+(q.cy-ret.cy)*i/8)
            if not (70<=y<=635 and mask[y-13:y+14,x-13:x+14].mean()>=235):
                return None
        self.profile["kept_primary"]=[round(nearby.cx),round(nearby.cy),round(q.cx),round(q.cy)]
        self.pending_pan=None
        self.history=deque([self.history[-1]],maxlen=5)
        self.relocked=True
        return q

    def retry_pan(self,target,hits,ret):
        """只有另一条鱼也随镜头同向移动时，才中断对空水面的微扫。"""
        if self.pending_pan is None:
            return None
        start,origin,prior,points,index=self.pending_pan
        age=self.history[-1][0]-start
        if (self.relocked or ret.state!="miss" or self.scans-index>3 or age>.94
                or target.is_gold or not target.live_synced
                or math.hypot(target.x-prior.x,target.y-prior.y)>9):
            self.pending_pan=None
            return None
        if self.scans<=index or not .11<=age or not hits:
            return None
        if any(math.hypot(f.cx-prior.x,f.cy-prior.y)<72 for f in hits):
            self.pending_pan=None
            return None
        pool=[f for f in hits if f.source=="ai_fish" and not f.is_gold
              and not is_school(f) and f.peak_contrast>=42]
        if len(pool)<2:
            return None
        dest=_project_pond(origin,self.frames[-1],prior.x,prior.y)
        if dest is None:
            return None
        ranking=sorted((math.dist(dest,(p.cx,p.cy)),j) for j,p in enumerate(pool))
        err,j=ranking[0]
        q=pool[j]
        dx,dy=q.cx-prior.x,q.cy-prior.y
        if (err>min(54,31+45*age) or ranking[1][0]<err+27 or
                not -270<=dx<=-86 or abs(dy)>92 or not 656<=q.cx<=995
                or not 165<=q.cy<=527 or not 72<=ret.cx-q.cx<=230
                or abs(ret.cy-q.cy)>105):
            return None
        # 两条识别框互相重叠时不能用作旁证。取同一次转镜的位移差。
        if not any(p.reliable and not p.gold and not p.group and
                   58<=math.hypot(p.x-prior.x,p.y-prior.y)<=260 and
                   f is not q and math.hypot(f.cx-q.cx,f.cy-q.cy)>=54 and
                   math.hypot(f.cx-p.x-dx,f.cy-p.y-dy)<=49
                   for p in points for f in pool):
            return None
        water=pond_mask(self.frames[-1])
        if water is None:
            return None
        for i in range(9):
            x=round(ret.cx+(q.cx-ret.cx)*i/8)
            y=round(ret.cy+(q.cy-ret.cy)*i/8)
            if not (80<=y<=636 and water[y-13:y+14,x-13:x+14].mean()>=240):
                return None
        self.profile["delayed_pan"]=[round(prior.x),round(prior.y),round(q.cx),round(q.cy)]
        self.history=deque([self.history[-1]],maxlen=5)
        self.pending_pan=None
        self.relocked=True
        return q

    def _far_after_pan(self,target,hits,ret,now):
        """瀑布远侧的单鱼或鱼群被转镜推向左上。两张现有检测图一致才重锁一次。"""
        locked=self.profile.get("locked_group")
        start=self.profile.get("init")
        if (locked is None or not start or self.relocked or self.scans>5
                or target.is_gold or not target.live_synced or ret.state!="miss"
                or not .42<=now-target.last_seen_at<=1.48 or len(self.history)<2
                or not 1055<=start[0]<=1160 or not 360<=start[1]<=485
                or not 1090<=target.x<=1220 or not 392<=target.y<=522
                or not 806<=ret.cx<=974 or not 320<=ret.cy<=447
                or not 186<=math.hypot(target.x-ret.cx,target.y-ret.cy)<=362):
            return None
        t,live=self.history[-1]
        prev,prior=self.history[-2]
        if not .065<=t-prev<=.40 or not live or not prior:
            return None
        # 旧点仍有鱼、不同模型目标可能混淆或多条路径均吻合，都不改瞄。
        if any(math.hypot(p.x-target.x,p.y-target.y)<115 for p in live+prior):
            return None
        def one(points):
            choices=[p for p in points if p.reliable and not p.gold
                     and 866<=p.x<=1065 and 258<=p.y<=416
                     and 118<=target.x-p.x<=262 and 66<=target.y-p.y<=181]
            if len(choices)!=1:
                return None
            q=choices[0]
            if any(p is not q and (p.reliable or p.gold or p.group)
                   and math.hypot(p.x-q.x,p.y-q.y)<106 for p in points):
                return None
            return q
        old,new=one(prior),one(live)
        if not old or not new or not (-63<=new.x-old.x<=19 and -45<=new.y-old.y<=18):
            return None
        if locked:
            # 鱼群转镜过程中可能暂时合成普通宽框，至少一帧必须确认鱼群。
            if not (old.group or new.group) or min(old.span,new.span)<62:
                return None
        elif old.group or new.group or not .68*old.span<=new.span<=1.45*old.span:
            return None
        matched=[f for f in hits if f.source=="ai_fish" and not f.is_gold
                 and f.peak_contrast>=55 and math.hypot(f.cx-new.x,f.cy-new.y)<3]
        if len(matched)!=1 or not self.frames:
            return None
        hit=matched[0]
        if not (43<=math.hypot(hit.cx-ret.cx,hit.cy-ret.cy)<=176
                and math.hypot(hit.cx-640,1.15*(hit.cy-450))<=414):
            return None
        mask=pond_mask(self.frames[-1])
        if mask is None:
            return None
        for i in range(9):
            x=round(ret.cx+(hit.cx-ret.cx)*i/8)
            y=round(ret.cy+(hit.cy-ret.cy)*i/8)
            if mask[y-17:y+18,x-17:x+18].mean()<245:
                return None
        self.relocked=True
        self.pending_pan=None
        self.history=deque([self.history[-1]],maxlen=5)
        self.profile["far_pair"]=[round(target.x),round(target.y),round(hit.cx),round(hit.cy)]
        return hit

    def reacquire(self,target,hits,ret,now):
        """旧鱼位已失效，次帧同一片水面上有清晰鱼影时只重锁一次。"""
        far=self._far_after_pan(target,hits,ret,now)
        if far is not None:
            return far
        if (self.relocked or ret.state!="miss" or ret.cx<735 or not target.live_synced
            or not .57<=now-target.last_seen_at<=2.15 or target.is_gold
            or not hits or len(self.history)<2 or target.x<866
            or not 28<=math.hypot(ret.cx-target.x,ret.cy-target.y)<=185):
            return None
        t,points=self.history[-1]
        prev,earlier=self.history[-2]
        if not .075<=t-prev<=.37 or not earlier or not points:
            return None
        if any(math.hypot(p.x-target.x,p.y-target.y)<117 for p in points+earlier):
            return None
        candidates=[]
        for f in hits:
            x,y=f.cx,f.cy
            if not (f.source in ("ai_fish","ai_gold") and f.peak_contrast>=55 and not f.is_gold
                    and 675<=x<=1015 and 178<=y<=544 and 148<=math.hypot(x-target.x,y-target.y)<=284
                    and 36<=math.hypot(x-ret.cx,y-ret.cy)<=188
                    and math.hypot(x-640,1.15*(y-450))<=384):
                continue
            old=[p for p in earlier if p.reliable and p.group==is_school(f) and not p.gold
                 and math.hypot(p.x-x,p.y-y)<=54]
            if len(old)==1 and not any((p.x!=x or p.y!=y) and math.hypot(p.x-x,p.y-y)<85 for p in points):
                candidates.append(f)
        if len(candidates)!=1:return None
        f=candidates[0]
        mask=pond_mask(self.frames[-1])
        if mask is None:return None
        # 不跨隔堤，保留距岸余量。只有虚线才能改瞄，实线仍走松手复核。
        for i in range(1,9):
            x=round(ret.cx+(f.cx-ret.cx)*i/8)
            y=round(ret.cy+(f.cy-ret.cy)*i/8)
            if not 80<=y<=636 or mask[y-19:y+20,x-19:x+20].mean()<245:
                return None
        self.relocked=True
        return f

    def approach(self, ret, target, servo, delta, now):
        """首移之后仍差一大段时，用这一帧刚确认的位置补足。微扫和近鱼不走此路径。"""
        if (self.follow_steps>=2 or not servo.calibrated or ret.state!="miss" or
                not target.live_synced or abs(now-target.last_seen_at)>.001):
            return delta
        x,y=target.x-ret.cx,target.y-ret.cy
        if not 74<=math.hypot(x,y)<=260:
            return delta
        # 保留原版命令的方向，避免首移还在滑动时向反方向过度拉扯。
        dx,dy=delta
        if x*dx+y*dy<=0 or abs(x)>20 and x*dx<0 or abs(y)>20 and y*dy<0:
            return delta
        tx=x*min(8.,servo.gain_x)*.79
        ty=y*min(9.,servo.gain_y)*.79
        scale=max(1.,abs(tx)/1080,abs(ty)/780)
        step=(round(tx/scale),round(ty/scale))
        if math.hypot(*step)<=math.hypot(dx,dy)*1.15:
            return delta
        self.follow_steps+=1
        return step

    def refine(self, ret, fish, *, now, deadline):
        self.checks+=1
        if self.started is None:
            self.started=now
        budget=(self.moves<2 and now-self.started<.53 and now+.18<deadline)
        if fish is None:
            self.samples.append("遮挡")
            if budget and not self.extra:
                self.extra=True
                return (0.,0.)
            return None
        track=self.track(fish)
        x,y=fish.cx-ret.cx,fish.cy-ret.cy
        d=math.hypot(x,y)
        v=_velocity(track)
        group=is_school(fish)
        event=dict(ts=round(time.time(),3),target=[fish.cx,fish.cy],circle=[ret.cx,ret.cy],
                   frames=len(track),group=bool(group),gap=round(d,1))
        self.events.append(event)
        if len(track)>=2:
            (t,p),(prev,q)=track[:2]
            event.update(dt=round(t-prev,3),dx=p.x-q.x,dy=p.y-q.y,span=p.span,
                         consecutive=bool(prev==self.history[-2][0]))
        if (self.red_origin and d<=53 and math.hypot(ret.cx-self.red_origin[0],ret.cy-self.red_origin[1])<=99):
            event["rescued"]=True
            self.samples.append(f"离红保留{d:.0f}")
            return None
        # 03:43:57 的弧池白圈经第二次反向修正落在红叉上。一次已贴近水边的修正足够。
        if (self.moves and d<=30 and ret.cx<=780 and ret.cy<320 and x<0 and self.frames):
            event["kept"]=True
            self.samples.append(f"内缘保留{d:.0f}")
            return None
        mask=None
        # 白圈贴着岸角时继续拉杆可能使落点变红。对圈内近鱼保留已确认的白圈。
        if d<=43 and self.frames and (ret.cy<=310 or ret.cy>=540 or abs(ret.cx-640)<132):
            mask=pond_mask(self.frames[-1])
            cx,cy=round(ret.cx),round(ret.cy)
            if mask is not None and 84<=cx<1196 and 84<=cy<636:
                water=mask[cy-84:cy+84,cx-84:cx+84].mean()/255.
                if .53<water<.937:
                    self.samples.append(f"岸角保留{d:.0f}")
                    return None
        # 已明确偏离时把第一段小修正与第二次观测重叠，仍用新画面复核实线。
        # 已经移过一次就用当前画面决定下一步，不再插入额外的空等。
        open_water=False
        # 首次白圈已偏了半个鱼身，实录中通常还得再移一次。清晰单鱼在本帧
        # 先向中心移动，后续仍须在新图确认命中。鱼群、换类、贴岸时保留复看。
        direct_center = (not group and not self.profile.get("locked_group") and not self.moves and self.checks == 1 and 17 <= d < 37
                         and getattr(fish,"source","") in ("ai_fish","ai_gold")
                         and getattr(fish,"peak_contrast",0) >= 55 and not self.divider_steps
                         and not self.red_origin and not self.low_bank
                         and 605 <= fish.cx <= 1080 and 252 <= fish.cy <= 548
                         and len(track) >= 1 and len(self.history) > 0
                         and sum(math.hypot(p.x-fish.cx,p.y-fish.cy)<92
                                 for p in self.history[-1][1]) == 1)
        if self.frames and (d>=37 or direct_center):
            if mask is None:
                mask=pond_mask(self.frames[-1])
            fx,fy=round(fish.cx),round(fish.cy)
            if mask is not None and 58<=fx<1222 and 58<=fy<662:
                open_water=mask[fy-58:fy+58,fx-58:fx+58].mean()>=245
        # 白圈把一条鱼切成多块时单鱼与鱼群标签会抖动。此时不用更大的动作追影。
        changed=bool(len(self.history)>=2 and not v and any(
            p.group!=group and math.hypot(p.x-fish.cx,p.y-fish.cy)<55 for p in self.history[-2][1]))
        if changed:
            open_water=False
        # 首次白圈覆盖中心，且同一条清晰单鱼在两帧相对稳定时省掉一次原地复看。
        # 仍由原生的实线与鱼影双重验证进入，密集、低对比和换类时保留原观测。
        if (self.checks==1 and not changed and not group and not self.low_bank
                and not self.red_origin and not self.divider_steps and not self.moves
                and d<=12 and len(track)>=2 and event.get('consecutive')
                and event.get('dt',1)<=.27 and math.hypot(event['dx'],event['dy'])<=7
                and getattr(fish,"source","")=="ai_fish" and fish.peak_contrast>=60
                and not self.profile.get("locked_group")
                and sum(math.hypot(p.x-fish.cx,p.y-fish.cy)<100 for p in self.history[-1][1])==1):
            event["steady_center"]=True
            self.samples.append("双帧居中")
            return None
        if direct_center and open_water and budget:
            event["direct_center"]=True
        if (budget and (not self.moves or changed) and not self.extra and not v and not open_water
                and (changed or group or d<43) and (
                len(track)<2 or (len(track)==2 and
                math.hypot(track[1][1].x-fish.cx,track[1][1].y-fish.cy)>=5))):
            self.samples.append("复看")
            self.extra=True
            return (0.,0.)
        # 不为预测多等一帧，也不移动已经居中的白圈。仅在已有的修正中顺着实测位移微调。
        sx,sy=(0.,0.)
        if budget and not changed and d>=9:
            sx,sy=_small_lead(track,self.history,self.frames,v,mask,event)
        event.update(lead=[round(sx,2),round(sy,2)],open=bool(open_water))
        ex,ey=x+sx,y+sy
        error=math.hypot(ex,ey)
        self.samples.append(f"{x:.0f}/{y:.0f}:{sx:.0f}/{sy:.0f}:{error:.0f}")
        if error < (19 if group else 14):
            return None
        if not budget:
            # 00:43:38 实测，鱼群在复看和一次接近后仍偏离约 64 px。
            # 只允许同向大偏差用完第二次修正，转向、接近鱼身中心或总时限不足时直接松手。
            if not (self.moves==1 and self.last_gap and now-self.started<.80
                    and now+.26<deadline and d>=46
                    and _dot(self.last_gap,(x,y))>.68*math.hypot(*self.last_gap)*d
                    and not (v and _dot((x,y),v)<-.75*d*math.hypot(*v))):
                return None
            self.late=True
        limit=32. if self.moves==0 else 23.
        # 只在鱼周围有完整水面、准星仍落后于目标时增加单次修正幅度。
        # 靠岸、鱼正在迎面游入白圈和方向不明的急转均保留原来幅度。
        if (open_water and d>=42
                and not (v and _dot((x,y),v)<-.4*d*math.hypot(*v))):
            if not self.moves:
                limit=min(56.,d*.86)
            elif self.last_gap and _dot(self.last_gap,(x,y))>.78*d*math.hypot(*self.last_gap):
                limit=min(37.,d*.81)
        if v and _dot((x,y),v)<-.85*d*math.hypot(*v):
            # 鱼正在游入白圈，操作和下一帧之间也有位移，减小迎面时的反向拉动。
            limit=min(limit,14.)
        fraction=min(.87 if limit>32 else .80, limit/error)
        self.last_gap=(x,y)
        self.moves+=1
        event["command"]=[round(ex*fraction,2),round(ey*fraction,2)]
        return ex*fraction,ey*fraction

    def report(self, root, status, outcome, flight, drop=None, school=False):
        """单竿结束后才写日志，保留数值用于复盘，不写账号与截图。"""
        try:
            path=root/"debug/pond8-aim.tsv"
            if path.exists() and path.stat().st_size > 2_000_000:
                path.replace(path.with_suffix(".prev.tsv"))
            with path.open("a",encoding="utf-8") as stream:
                stream.write("\t".join((time.strftime("%Y-%m-%d %H:%M:%S"),status,outcome,
                    f"{flight:.2f}",str(self.scans),str(self.checks),str(self.moves),
                    " ".join(self.samples), "group" if school else "single",
                    f"{drop[0]}/{drop[1]}" if drop else "-",
                    "late" if self.late else "-", str(self.follow_steps)))+"\n")
        except OSError:
            pass
        # 本地复盘记录以一竿为一行，不保存账号、画面或键盘输入。
        # 预判建议和实际交给瞄准器的请求分开，避免把未下发的偏移当作训练样本。
        try:
            path=root/"debug/pond8-learning.jsonl"
            if path.exists() and path.stat().st_size > 8_000_000:
                path.replace(path.with_suffix(".prev.jsonl"))
            row=dict(schema=1,pid=os.getpid(),end=time.time(),status=status,outcome=outcome,
                     wait=round(flight,3),school=bool(school),drop=drop,scans=self.scans,
                     moves=self.moves,checks=self.checks,observations=self.events,first=self.pre_report,
                     red_trials=self.red_trials,relocked=self.relocked,profile=self.profile)
            with path.open("a",encoding="utf-8") as stream:
                stream.write(json.dumps(row,ensure_ascii=False,default=float,allow_nan=False,separators=(",",":"))+"\n")
        except (OSError,TypeError,ValueError):
            pass
