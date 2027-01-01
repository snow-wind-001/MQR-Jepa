"""Compose two five-minute films from simulator replays and measured data."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import qrcode

FPS = 25
W, H = 1280, 720
INK, PAPER = (9, 22, 37), (243, 249, 250)
ICE, GREEN, AMBER = (169, 196, 207), (77, 231, 193), (255, 187, 87)
BLUE, DARK = (94, 166, 255), (20, 43, 62)
LAB = "沈阳理工大学装备工程学院深度学习实验室"
ORG = "github.com/snow-wind-001/"
REPOS = ["M-bius-Quantum-Ring-Network", "MQR-Jepa"]
SOURCES = ["letters", "stack_learned", "rod_learned", "cube_learned"]
NAMES = ["字母排序", "方块叠塔", "双手搬运", "魔方双面回正"]
TITLES = {
    "method": [
        "夹爪挡住视线之后", "两次观察，一次决策", "预测动作的结果", "模型为什么选这个角度？",
        "正交环如何写入记忆", "保范与可区分性", "学习控制到哪一步？", "方向信息藏在哪里？",
        "四种操作，一个共同问题", "把偏差留给模型学习", "什么时候增加一个环？", "人为改变测角条件",
        "分开保存，能否防止遗忘？", "去掉任务名和切换通知", "为确认新偏差付出的代价",
        "对照一   方块推送", "对照二   LeWM", "对照三   INTACT-JEPA", "代码与复现", "研究团队"],
    "experiment": [
        "九种开局，四个字母", "从乱序到等间距", "检查夹持与松手", "拼字精度",
        "第一层决定塔的位置", "松手之后再计分", "能提起，还要摆正",
        "两只手，一根木棍", "在目标线处同时放下", "仅看终点会漏掉什么？",
        "转动魔方的两个外层", "松手后两个面都要回正", "能复原哪些打乱？",
        "四种操作共享什么？", "主动加入测角偏差", "换过任务，还记得吗？",
        "不给校准模块切换提示", "与公开 JEPA 比到哪一步？", "代码与复现", "研究团队"],
}


@lru_cache(None)
def font(size: int, kind: str):
    if kind == "num":
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    name = "Bold" if kind == "b" else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{name}.ttc", size, index=2)


@lru_cache(800)
def glyph(s: str, size: int, color: tuple, style: str):
    face = font(size, style)
    x, y, right, bot = face.getbbox(s)
    tile = Image.new("RGBA", (right-x+4, bot-y+4))
    ImageDraw.Draw(tile).text((2-x, 2-y), s, font=face, fill=color)
    return tile


def label(frame, x, y, s, size=27, color=PAPER, style="b", align="l", limit=1230):
    item = glyph(str(s), size, color, style)
    if item.width > limit:
        item = glyph(str(s), int(size*(limit-3)/item.width), color, style)
    left = round(x-item.width*{"l":0,"c":.5,"r":1}[align])
    if left < 0 or left+item.width > W:
        raise ValueError((s, left, item.width))
    frame.paste(item, (left, round(y-item.height/2)), item)


def smooth(x):
    x = max(0., min(1., x))
    return x*x*(3-2*x)


def background():
    x, y = np.meshgrid(np.linspace(0,1,W), np.linspace(0,1,H))
    light = (.45+.5*np.cos(x*3+y*1.5))[:,:,None]
    bg = Image.fromarray(np.uint8(np.array(INK) + light*[5,18,19]))
    draw = ImageDraw.Draw(bg, "RGBA")
    for x in range(0,W,48):
        draw.line((x,0,x,H), (136,205,221,12))
    for y in range(0,H,48):
        draw.line((0,y,W,y), (136,205,221,12))
    return bg


def fit(im, width, height):
    return im.resize((width,height), Image.Resampling.BILINEAR)


def pane(im, x, y, width, height, color=DARK):
    ImageDraw.Draw(im).rounded_rectangle((x,y,x+width,y+height), 15, fill=color)


def note(im, x, y, text, color=GREEN, size=20):
    w = glyph(text,size,color,"b").width+31
    ImageDraw.Draw(im).rounded_rectangle((x,y-21,x+w,y+21), 7, fill=INK)
    label(im, x+15, y, text, size, color)


@lru_cache(2)
def qr(index):
    image = qrcode.make("https://"+ORG+REPOS[index], box_size=6, border=4).convert("RGB")
    return image


class Sequence:
    def __init__(self, dest: Path, cache: Path, name: str, chapter: int):
        self.dest, self.cache, self.name, self.j = dest, cache, name, chapter
        self.caps = {}
        self.bg = background()
        self.cues = json.loads((dest/f"{name}.json").read_text())
        self.trial = name == "experiment"

    def clip(self, name: str, t: float, w=1280, h=720):
        if name not in self.caps:
            cap = cv2.VideoCapture(str(self.dest/f"{name}.mp4"))
            assert cap.isOpened(), name
            self.caps[name] = [cap, 0, None]
        cap, pos, frame = self.caps[name]
        k = max(0, min(round(t*FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))-1))
        if k != pos-1:
            if k != pos:
                cap.set(1, k)
            ok, frame = cap.read()
            if not ok:
                raise ValueError((name, k))
            self.caps[name] = [cap,k+1,frame]
        return Image.fromarray(cv2.cvtColor(cv2.resize(frame, (w,h)), cv2.COLOR_BGR2RGB))

    @lru_cache(24)
    def photo(self, name, w, h):
        return fit(Image.open(Path("analysis/skill_checkpoints/cube08/vision.png") if name == "vision" else self.cache/f"{name}.png").convert("RGB"), w, h)

    def header(self, im, t):
        j = self.j
        d = ImageDraw.Draw(im)
        d.rectangle((0,0,W,58), INK)
        for r,c in ((13,GREEN),(8,BLUE)):
            d.ellipse((40-r,29-r,40+r,29+r), outline=c,width=2)
        label(im,68,29,"MQR-JEPA",24,PAPER,"num")
        label(im,246,29,"实验篇" if self.trial else "方法篇",19,GREEN)
        label(im,640,29,TITLES[self.name][j],25,PAPER,"b","c",550)
        label(im,1233,29,f"MuJoCo   /   {j+1:02d} of 20",17,ICE,"num","r")
        d.rectangle((0,628,W,H),INK)
        now = 15*j+t
        for start,end,line in self.cues:
            if start <= now < end:
                label(im,640,667,line,32,PAPER,"b","c",1180)
                break
        d.rectangle((36,705,1243,708),DARK)
        d.rectangle((36,705,36+round(1207*now/300),708),GREEN)
        for i in range(1,20):
            x = 36+round(i*1207/20)
            d.rectangle((x-1,705,x+1,708),INK)

    def bars(self, im, t, title, rows, total, caption, source=None):
        label(im,50,120,title,35)
        label(im,1225,120,"通过局数   /   "+str(total),22,ICE,"b","r")
        width = 550 if source else 752
        for i,(name,n,accent) in enumerate(rows):
            y = 215+i*(292//max(3,len(rows)-1))
            label(im,55,y,name,24,PAPER,"b","l",243)
            d = ImageDraw.Draw(im)
            d.rounded_rectangle((309,y-10,309+width,y+10),10,fill=(37,63,81))
            span = round(width*n/total*smooth((t-.15-i*(8/len(rows)))/1.45))
            if span:
                d.rounded_rectangle((309,y-10,309+span,y+10),min(span//2,10),fill=accent)
            label(im,333+width,y,str(n),32,accent,"num")
        if source:
            im.paste(self.clip(source, min(12.,t), 288,162), (953,224))
            label(im,1097,425,"同任务仿真节选",18,ICE,"r","c")
        label(im,53,573,caption,23,ICE,"r","l",1174)

    def multi(self, im, t, offsets=(2,3,1,2)):
        for k,src in enumerate(SOURCES):
            x,y = 142+(k%2)*502,62+(k//2)*283
            im.paste(self.clip(src,t+offsets[k],496,279),(x,y))
            note(im,x+10,y+27,"0"+str(k+1)+"    "+NAMES[k],GREEN,17)

    def shift(self, im, t):
        for i,(bias,src) in enumerate(zip(("+9°","−9°","+12°"), SOURCES[1:])):
            x = 38+406*i
            pane(im,x,105,391,413)
            im.paste(self.clip(src,t+[9,10,2][i],391,220),(x,119))
            label(im,x+23,382,NAMES[i+1],25)
            label(im,x+22,457,bias,54,AMBER,"num")
            label(im,x+355,457,"增环后回放",19,GREEN,"b","r")
        label(im,640,573,"人为偏置只进入转角决策   /   拼字 0°   /   夹取几何与终态反馈不变",24,ICE,"r","c")

    def diagram(self, im, t, typ):
        if typ == "predict":
            words = [("观测","提取身份和方向"),("记忆","写入抓前历史"),("预测","逐个尝试候选动作"),("执行","选离目标最近的")]
            formula = "P ( z , m , a )     →     预测松手后的表征"
            caption = "模型打分的对象是相对转角，其余关节路径由几何控制器生成"
        elif typ == "grow":
            words = [("3 局","拟合新读出"),("2 局","后续独立验证"),("减半","核验预测误差"),("部署","下局才可使用")]
            formula = "8 维旋转状态     ×     2 维方向读出"
            caption = "有任务名的校准实验   /   原误差需超过对应 3° 的单位圆弦长阈值"
        else:
            words = [("执行","先平移并转向"),("反馈","读取实际末角"),("检索","匹配已有修正"),("验证","新候选再等一局")]
            formula = "不输入偏差值、任务名或切换时间"
            caption = "任务宏由外部调用   /   只有校准决策不知道场景   /   各回合仍有独立复位"
        label(im,640,146,formula,34,GREEN,"b","c")
        d = ImageDraw.Draw(im)
        for i,(title,desc) in enumerate(words):
            x = 44+306*i
            c = [GREEN,BLUE,AMBER,GREEN][i]
            hot = (t*4/15)//1 == i
            pane(im,x,232,267,217, (28,66,83) if hot else DARK)
            label(im,x+21,268,f"0{i+1}",20,c,"num")
            label(im,x+133,325,title,36,c if hot else PAPER,"b","c")
            label(im,x+133,400,desc,22,ICE,"r","c")
            if i < 3:
                d.line((x+267,340,x+306,340),fill=ICE,width=2)
        x = int(52+1176*t/15)
        d.line((52,490,1228,490), fill=(62,100,117),width=2)
        d.ellipse((x-7,483,x+7,497),fill=GREEN)
        label(im,640,563,caption,23,ICE,"r","c")

    def circle(self, im, t, chapter):
        d = ImageDraw.Draw(im)
        x, y, r = 313,340,194
        d.ellipse((x-r,y-r,x+r,y+r), outline=(73,115,134), width=3)
        for i in range(36):
            a = i*math.pi/18
            d.line((x+(r+4)*math.cos(a),y+(r+4)*math.sin(a),
                    x+(r+12)*math.cos(a),y+(r+12)*math.sin(a)),ICE,2)
        if chapter == 4:
            angles = [.5 + 1.75*math.sin(.6*t)]
            lines = ["h′  =  Q(x) h","两组交错的平面旋转","给定输入，保持状态长度","顺序改变，结果可能不同"]
        elif chapter == 5:
            a = .55+.4*math.sin(t*.65)
            angles = [a,a+1.3-1.26*smooth(t/10)]
            lines = ["长度相同  ≠  内容可辨","即使向量都在单位圆上","两个方向也能任意接近","还需检验任务信息与闭环表现"]
        else:
            angles = [1.12, 1.12-1.12*smooth((t-1)/8)]
            lines = ["R(a)  ×  方向表征","刚体转角提供共同先验","正交环读出学习残余偏差","用实际末角检验预测"]
        for i,a in enumerate(angles):
            u,v = round(x+r*math.cos(a)),round(y-r*math.sin(a))
            color = (GREEN,AMBER)[i]
            d.line((x,y,u,v),fill=color,width=5)
            d.ellipse((u-10,v-10,u+10,v+10),fill=color)
        label(im,x,586,"二维示意图",19,ICE,"r","c")
        label(im,605,183,lines[0],40,GREEN)
        for i,s in enumerate(lines[1:]):
            color = PAPER if t >= i*3.3 else ICE
            label(im,610,283+i*89,("0%d    " % (i+1))+s,27,color)

    def comparison(self, im, t):
        j = self.j
        if (not self.trial and j == 12) or (self.trial and j == 15):
            self.bars(im,t,"按任务名检索   /   独立重访",
                      [("冻结基座",6,ICE),("单槽覆盖",12,BLUE),("动态增环",24,GREEN),
                       ("预分配",24,ICE),("两数缓存",24,AMBER)],24,
                      "每项 6 个新起点   /   仅转角模块学习   /   缓存同样保留公共基座")
        elif (not self.trial and j == 14) or (self.trial and j == 16):
            self.bars(im,t,"未知切换   /   4 条连续流",
                      [("冻结",64,ICE),("覆盖单环",107,BLUE),("增环与复用",127,GREEN),
                       ("简单缓存",127,ICE),("即时校准",135,AMBER)],163,
                      "20 次旧偏差重现   /   增环首局 0 次成功，第二局 20 次成功   /   含适应成本")
        elif j == 15:
            self.bars(im,t,"PushCube   /   历史写入实验",
                      [("原基座",199,ICE),("增环",209,GREEN),("三步缓存",199,ICE),
                       ("GRU",223,AMBER)],432,"6 条流   /   预测、动作与价值均有改变   /   增环对基座双侧 p = 0.50")
        elif j == 16:
            self.bars(im,t,"Reacher   /   LeWM 公开起点",
                      [("原版",39,ICE),("即时修正",46,AMBER),("全局在线环",46,GREEN),
                       ("局部自主准入",46,BLUE)],50,"50 步内首次到达   /   附加二维补偿先验及 550 局先行历史   /   双侧 p = 0.065")
        elif not self.trial:
            self.bars(im,t,"Reacher   /   INTACT-JEPA E1",
                      [("Direct 原版",865,ICE),("关闭跨批学习",864,BLUE),("全局在线环",866,GREEN),
                       ("反序写入",868,AMBER)],900,"3 份权重复用起点   /   每份 300 局   /   在线对原版双侧 p = 1")
        else:
            label(im,55,126,"单独测试    /    Reacher 首达",38)
            for i,(name,score,note_) in enumerate([("LeWM","39  →  46   /   50","关闭跨批学习也有 46 次"),
                                                  ("INTACT-JEPA","865  →  866   /   900","3 份权重复用起点")]):
                x = 50+i*603
                pane(im,x,187,577,293)
                label(im,x+30,245,name,28,ICE,"num")
                label(im,x+30,330,score,40,GREEN,"num")
                label(im,x+30,428,note_,24,PAPER,"r")
            label(im,52,561,"各自原版 → 全局在线环   /   四种双臂操作未做公开算法同协议对决",24,AMBER)

    def method(self, im, t):
        j = self.j
        if j == 0:
            src, start = [("detail",0),("stack_learned",12),("rod_learned",10)][int(t//5)]
            im.paste(self.clip(src,t%5+start,736,414),(510,123))
            label(im,47,155,"研究手记     /     08",24,GREEN)
            label(im,45,245,"机器人要记住",51)
            label(im,45,326,"什么？",69,AMBER)
            label(im,48,449,"正交记忆与动作预测",28)
            label(im,48,502,"双臂仿真  ·  跨场景校准",21,ICE,"r")
        elif j == 1:
            for i,(k,s) in enumerate((("head","顶部   0.85 s"),("Lwrist","左腕   2.05 s"),("Rwrist","右腕   8.80 s"))):
                x = 41+i*405
                im.paste(self.photo(k,388,218),(x,90))
                im.paste(self.photo(k+"_depth",388,218),(x,315))
                label(im,x+194,579,s,23,GREEN if int(t/5)==i else ICE,"b","c")
        elif j in (2,10,13):
            self.diagram(im,t,{2:"predict",10:"grow",13:"blind"}[j])
        elif j == 3:
            im.paste(self.clip("detail", t*.64,570,321),(35,166))
            note(im,50,451,"黄色 A   /   抓放慢镜头")
            c = np.load(self.cache/"cost.npy")
            d = ImageDraw.Draw(im)
            label(im,662,151,"545 个相对转角   /   预测代价",26)
            points = [(663+i,437-round(196*v/c.max())) for i,v in enumerate(c)]
            d.line(points,fill=DARK,width=5)
            d.line(points[:max(2,round(len(c)*smooth(t/7)))],fill=GREEN,width=4)
            idx = int(c.argmin())
            u,v = points[idx]
            if t > 5:
                d.ellipse((u-7,v-7,u+7,v+7),fill=AMBER)
                label(im,u-6,v-45,"+30.9°",29,AMBER,"num","c")
            label(im,661,483,"−1.36 rad",19,ICE)
            label(im,1214,483,"+1.36 rad",19,ICE,"b","r")
            label(im,640,569,"代价取预测表征与目标表征的均方距离",24,ICE,"r","c")
        elif j in (4,5,9):
            self.circle(im,t,j)
        elif j == 6:
            im.paste(self.clip("letters",t+4,740,416),(43,135))
            for i,(label_,value) in enumerate([("可复测的探索","688 / 768"),("训练参数","11,547"),("决策变量","相对转角")]):
                label(im,843,160+144*i,label_,22,ICE)
                label(im,843,221+144*i,value,37,GREEN if i==2 else PAPER)
        elif j == 7:
            for i,(name,tag) in enumerate([("ring","正交环   48 / 48"),("clear","同权清空   0 / 48")]):
                x = 42+i*606
                im.paste(self.photo(name,588,331),(x,115))
                label(im,x+294,487,tag,28,(GREEN,AMBER)[i],"b","c")
            label(im,640,570,"两帧缓存 48 / 48   ·   解析几何 48 / 48   ·   图片为同一起点的终态",23,ICE,"r","c")
        elif j == 8:
            self.multi(im,t)
        elif j == 11:
            self.shift(im,t)
        else:
            self.comparison(im,t)

    def experiment(self, im, t):
        j = self.j
        if j in (0,1):
            im.paste(self.clip("grid",t+j*15,1008,567),(136,59))
            for i,word in enumerate(("J","E","P","A")):
                label(im,67,178+107*i,word,46,[BLUE,GREEN,(255,123,115),AMBER][i],"num","c")
            for i,word in enumerate(["原速","同步","9 组"]):
                label(im,1210,265+72*i,word,23,ICE,"b","c")
        elif j == 2:
            im.paste(self.clip("detail",t*.9,976,549),(152,69))
            note(im,171,109,"重积分特写   /   慢放与终态展示")
        elif j == 3:
            im.paste(self.photo("line",722,406),(42,135))
            label(im,814,184,"48 / 48",53,GREEN,"num")
            label(im,815,249,"两轮全排列   /   连续十帧",23)
            label(im,812,376,"0.410 mm",48,AMBER,"num")
            label(im,815,445,"平均绝对间距误差",23)
            label(im,815,508,"目标中心距 89 mm",22,ICE,"r")
        elif j == 12 and t >= 4.:
            im.paste(self.photo("vision",826,473),(35,98))
            label(im,893,166,"独立视觉补测",28,GREEN)
            label(im,893,239,"+12° 偏置   /   增环",23)
            label(im,893,305,"30 / 30",47,AMBER,"num")
            label(im,893,405,"无偏几何同为 30 / 30",23,ICE)
            label(im,893,465,"支架位置与转轴已知",22,ICE)
            label(im,893,525,"固定中层，仅左右两面",22,ICE)
        elif j in (4,5,7,8,10,11,12):
            src, start, title = {1:("stack_learned",4,"积木    校准后"),2:("rod_learned",7,"木棍    校准后"),
                                 3:("cube_learned",10,"左右两面    状态读角")}[1 if j<7 else 2 if j<10 else 3]
            sec = t+15*(j-start)
            im.paste(self.clip(src,sec,1008,567),(136,59))
            note(im,159,97,title)
            if start == 4:
                note(im,160,583,"8300   原速" if sec<26.72 else "8301   第三层特写",AMBER)
            else:
                note(im,160,583,f"{8300+int(sec//(10 if start==7 else 12))}   原速",AMBER)
        elif j == 6:
            im.paste(self.clip("stack_learned",26.72+t*.61,720,405),(35,134))
            note(im,54,495,"重访 8301   /   慢放")
            label(im,799,144,"独立几何对照",25,ICE)
            for i,(key,value) in enumerate((("几何转角","24 / 24"),("禁用相对转角","0 / 24"))):
                label(im,804,243+i*159,key,24)
                label(im,802,307+i*159,value,42,(GREEN,AMBER)[i],"num")
            label(im,800,556,"两组都能提起三块积木",23,ICE,"r")
        elif j == 9:
            im.paste(self.clip("rod_learned",30+t*.655,744,419),(38,124))
            note(im,56,505,"双握 8303   /   慢放")
            label(im,833,168,"几何对照   /   24 局",24,ICE)
            label(im,833,265,"80.6 mm",44,GREEN,"num")
            label(im,834,328,"双端夹持下平均抬升",23)
            label(im,833,429,"约 45 mm",41,AMBER)
            label(im,834,492,"单手拖移时的平均抬升",23)
        elif j == 13:
            self.multi(im,t,(7,17,22,19))
        elif j == 14:
            self.shift(im,t)
        else:
            self.comparison(im,t)

    def frame(self, t):
        im = self.bg.copy()
        if self.j == 18:
            for i,name in enumerate(REPOS):
                x = (338,941)[i]
                pane(im,x-286,87,572,506)
                label(im,x,132,["MQR   /   底层网络","MQR-JEPA   /   机器人实验"][i],27,GREEN,"b","c")
                item = qr(i)
                im.paste(item,(x-item.width//2,307-item.height//2))
                label(im,x,502,"https://"+ORG,23,ICE,"b","c")
                label(im,x,547,name,26,PAPER,"num","c")
        elif self.j == 19:
            for k,src in enumerate(SOURCES):
                im.paste(self.clip(src,t+3,306,172),(22+310*k,91))
            label(im,640,324,"算法贡献单位",23,GREEN,"b","c")
            label(im,640,397,LAB,43,PAPER,"b","c")
            label(im,640,498,"真机实验正在开发与验证中",27,AMBER,"b","c")
            label(im,640,557,"论文计划首先在预印本平台发布",25,ICE,"r","c")
        elif self.trial:
            self.experiment(im,t)
        else:
            self.method(im,t)
        self.header(im,t)
        return im


def cut(args):
    dest, cache, name, j, preview = args
    cv2.setNumThreads(1)
    seq = Sequence(dest,cache,name,j)
    if preview:
        seq.frame(8.44).resize((448,252)).save(dest/f"{name}_{j:02}.jpg",quality=91)
        return
    out = dest/f"{name}_{j:02}.mp4"
    pipe = subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
                             "-s","1280x720","-r","25","-i","-","-c:v","libx264","-threads","3",
                             "-preset","veryfast","-crf","17","-maxrate","2200k","-bufsize","3300k",
                             "-pix_fmt","yuv420p","-an",str(out)],stdin=subprocess.PIPE)
    for k in range(FPS*15):
        pipe.stdin.write(seq.frame(k/FPS).tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError(out)
    print(name,j,flush=True)


def join(dest: Path, out: Path, name: str):
    refs = dest/f"{name}_list.txt"
    refs.write_text("".join(f"file '{name}_{i:02}.mp4'\n" for i in range(20)))
    subprocess.run(["ffmpeg","-loglevel","error","-y","-f","concat","-safe","0","-i",str(refs),
                    "-i",str(dest/f"{name}.wav"),"-map","0:v:0","-map","1:a:0","-c:v","copy",
                    "-c:a","aac","-b:a","112k","-ar","48000","-movflags","+faststart",
                    str(out/f"{name}.mp4")],check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--preview",action="store_true")
    p.add_argument("--jobs",type=int,default=5)
    p.add_argument("--parts",type=int,nargs="+",default=list(range(20)))
    p.add_argument("--films",nargs="+",default=list(TITLES),choices=list(TITLES))
    args = p.parse_args()
    jobs = [(args.dest,args.cache,n,j,args.preview) for n in args.films for j in args.parts]
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(cut,jobs))
    for name in args.films:
        if args.preview:
            proof = Image.new("RGB",(448*4,252*5))
            for j in args.parts:
                proof.paste(Image.open(args.dest/f"{name}_{j:02}.jpg"),(448*(j%4),252*(j//4)))
            proof.save(args.dest/f"{name}_proof.jpg",quality=94)
        else:
            join(args.dest,args.out,name)
