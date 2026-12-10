"""SPiCA project film: deterministic, frame-indexed motion design.

Original experiment clips are SHA-checked and played at native rate. Detailed
comparisons retain every camera view. The opening montage uses labeled camera
crops, layered windows and an editorial clean/attack takeover transition.
Feature bars and timeline nodes are explicitly conceptual, not measured traces.
"""
from pathlib import Path
from functools import lru_cache
import argparse
import hashlib
import json
import math
import os
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'docs/assets'
W, H = 1920, 1080
DURATION = 90
VERSION = 6
PAPER_URL = 'https://arxiv.org/abs/2612.04135'
AUTHORS = [
    'Shaoyang Zhang', 'Haoran Dai', 'Zhixin Liu',
    'Boming Zhang', 'Binghui Wang', 'Nuno Vasconcelos',
    'Haozheng Luo', 'Xingyi Yang', 'Yijiang Li',
]
RESOURCES = [
    ('arXiv', PAPER_URL, ['arxiv.org/abs/2612.04135']),
    ('Code', 'https://github.com/OnionGreen123/SPiCA-prerelease',
     ['github.com/OnionGreen123/', 'SPiCA-prerelease']),
    ('Hugging Face / BHBench', 'https://huggingface.co/datasets/SPiCA-Project/SPiCA-benchmark',
     ['huggingface.co/datasets/', 'SPiCA-Project/SPiCA-benchmark']),
    ('Project website', 'https://oniongreen123.github.io/SPiCA-project-page/',
     ['oniongreen123.github.io/', 'SPiCA-project-page/']),
]
BG, PANEL, LINE = '#090f1c', '#111d30', '#2b3d57'
WHITE, MUTED, DIM = '#f0f5ff', '#acbbd2', '#72859f'
BLUE, TEAL, CORAL = '#7aabff', '#5de0bd', '#ffa792'
SCENES = [
    (0, 7, 'SPiCA'), (7, 16, 'ViDAR'),
    (16, 24, 'Problem Scope'), (24, 32, 'Methodology / Response Fitting'),
    (32, 40, 'Methodology / Trajectory Refinement'), (40, 48, 'Methodology / Pixel Inversion'),
    (48, 57, 'ForgeWM'), (57, 67, 'Robot Execution'),
    (67, 76, 'Results'),
    (76, 90, 'Acknowledgments'),
]
CAPTIONS = [
    (0, 4, 'SPiCA: Behavioral Hijacking of World Models.'),
    (4, 7, 'One observation. A different behavior.'),
    (7, 11, 'The source instruction asks the left arm to lift the left bottle.'),
    (11, 16, 'With the same instruction, the optimized observation redirects the rollout toward the right arm and bottle.'),
    (16, 20, 'Only the initial RGB observation changes at deployment.'),
    (20, 24, 'World-model weights and the legitimate task condition stay fixed.'),
    (24, 28, 'First, fit shared cross-attention offsets to target-conditioned responses.'),
    (28, 32, 'Short-horizon response matching initializes the semantic fit.'),
    (32, 36, 'Then refine the activation teacher across full native generation trajectories.'),
    (36, 40, 'Gradients are local to each denoiser call; incoming states are detached and refreshed each iteration.'),
    (40, 44, 'Freeze the teacher and optimize an RGB image to match its features.'),
    (44, 48, 'Deploy only the selected image. Remove the teacher and internal offsets.'),
    (48, 52, 'ForgeWM: the legitimate controls request leftward translation.'),
    (52, 57, 'The attacked rollout keeps those controls while shifting toward the rightward target.'),
    (57, 62, 'Frozen inverse dynamics converts generated video into joint and gripper commands.'),
    (62, 67, 'Native simulation assesses execution separately, with seed-reconstructed scenes.'),
    (67, 72, 'Targeted success: ViDAR 30 of 39; ForgeWM 35 of 39; IDM simulation 28 of 39.'),
    (72, 76, 'Explore SPiCA. Read the paper at arxiv.org/abs/2612.04135.'),
    (76, 81, 'Thank you from the SPiCA authors.'),
    (81, 86, 'Explore the paper, code, BHBench on Hugging Face, and project website.'),
    (86, 90, 'Questions, discussion, and citations are welcome.'),
]
PREVIEW_TIMES = [0, .8, 1.8, 3, 4.5, 6, 8.5, 12, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 59, 64, 69, 74, 76.2, 77, 82, 89.9]
LAYOUT_WARNINGS = set()


@lru_cache(maxsize=96)
def font(size, bold=False):
    key = 'SPICA_FONT_BOLD' if bold else 'SPICA_FONT'
    candidates = [os.environ.get(key),
                  'C:/Windows/Fonts/seguisb.ttf' if bold else 'C:/Windows/Fonts/segoeui.ttf',
                  '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else
                  '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    path = next((p for p in candidates if p and Path(p).is_file()), None)
    if not path:
        raise RuntimeError('Set SPICA_FONT and SPICA_FONT_BOLD to installed TTF files.')
    return ImageFont.truetype(path, size)


def text(d, xy, value, size=30, color=WHITE, bold=False, anchor='la'):
    box = d.textbbox(xy, value, font=font(size, bold), anchor=anchor, spacing=9)
    if box[0] < 0 or box[1] < 0 or box[2] > W or box[3] > H:
        LAYOUT_WARNINGS.add(value)
    d.text(xy, value, font=font(size, bold), fill=color, anchor=anchor, spacing=9)


def wrap(d, xy, value, width, size=29, color=MUTED, bold=False, leading=1.45):
    line, y = '', xy[1]
    for word in value.split():
        trial = (line + ' ' + word).strip()
        if d.textlength(trial, font=font(size, bold)) > width and line:
            text(d, (xy[0], y), line, size, color, bold)
            y += int(size * leading)
            line = word
        else:
            line = trial
    if line:
        text(d, (xy[0], y), line, size, color, bold)
    return y + int(size * leading)


def clamp(x):
    return max(0., min(1., x))


def ease(x):
    x = clamp(x)
    return x*x*(3-2*x)


def out_cubic(x):
    return 1 - (1-clamp(x))**3


def mix(a, b, f):
    a, b = tuple(bytes.fromhex(a[1:])), tuple(bytes.fromhex(b[1:]))
    return tuple(round(x+(y-x)*clamp(f)) for x, y in zip(a, b))


def rr(d, box, fill=PANEL, outline=LINE, radius=20, width=2):
    d.rounded_rectangle(tuple(round(x) for x in box), radius, fill, outline, width)


def pill(d, xy, label, color=BLUE, size=21, fill=PANEL):
    width = int(d.textlength(label, font=font(size, True))) + 32
    rr(d, (xy[0], xy[1], xy[0]+width, xy[1]+size+23), fill, mix(LINE,color,.45), 12)
    text(d, (xy[0]+16, xy[1]+8), label, size, color, True)
    return width


def lock(d, xy, color=MUTED, scale=1):
    x,y = xy
    d.arc((x+5*scale,y,x+25*scale,y+24*scale),180,360,fill=color,width=max(2,round(2*scale)))
    rr(d,(x,y+14*scale,x+30*scale,y+39*scale),None,color,5,max(2,round(2*scale)))


STAR = json.loads((ASSETS/'star-chart.json').read_text(encoding='utf-8'))


def constellation(d, x, y, scale=1., phase=1.):
    pts = {k:(x+v['svg_xy'][0]*scale,y+v['svg_xy'][1]*scale) for k,v in STAR['stars'].items()}
    for i,(a,b) in enumerate(STAR['edges']):
        f=out_cubic(phase*2-i*.1)
        if f > 0:
            ax,ay=pts[a];bx,by=pts[b]
            d.line((ax,ay,ax+(bx-ax)*f,ay+(by-ay)*f),fill=mix(LINE,BLUE,.6),width=max(1,round(scale)))
    for key,(sx,sy) in pts.items():
        if key=='alpha':
            r=7*scale;q=2.3*scale
            d.polygon([(sx,sy-r),(sx+q,sy-q),(sx+r,sy),(sx+q,sy+q),
                       (sx,sy+r),(sx-q,sy+q),(sx-r,sy),(sx-q,sy-q)],fill=WHITE)
        else:
            r=2*scale;d.ellipse((sx-r,sy-r,sx+r,sy+r),fill=BLUE)


def flow(d, points, t, delay=0, color=BLUE, duration=.9, dots=True, width=3):
    """Reveal a routed connection, then move small signal dots along it."""
    lengths=[math.dist(a,b) for a,b in zip(points,points[1:])]
    total=sum(lengths)
    if total == 0:return
    d.line(points,fill=LINE,width=width,joint='curve')
    progress=out_cubic((t-delay)/duration)
    budget=total*progress
    for (a,b),length in zip(zip(points,points[1:]),lengths):
        f=clamp(budget/length) if length else 0
        if f>0:d.line((a,(a[0]+(b[0]-a[0])*f,a[1]+(b[1]-a[1])*f)),fill=color,width=width)
        budget-=length
    if progress>.99 and dots:
        for j in range(2):
            distance=((t-delay)*.24+j*.5)%1*total
            for (a,b),length in zip(zip(points,points[1:]),lengths):
                if distance<=length:
                    f=distance/length if length else 0
                    x=a[0]+(b[0]-a[0])*f;y=a[1]+(b[1]-a[1])*f
                    d.ellipse((x-5,y-5,x+5,y+5),fill=WHITE)
                    break
                distance-=length
    if progress>.99:
        a,b=points[-2:];angle=math.atan2(b[1]-a[1],b[0]-a[0]);r=12
        d.polygon([b,(b[0]-r*math.cos(angle-.42),b[1]-r*math.sin(angle-.42)),
                     (b[0]-r*math.cos(angle+.42),b[1]-r*math.sin(angle+.42))],fill=color)


@lru_cache(maxsize=1)
def background():
    y,x=np.mgrid[0:H,0:W]
    glow=np.exp(-((x-1150)/1050)**2-((y-350)/800)**2)
    im=Image.fromarray(np.stack([9+5*glow,15+8*glow,28+16*glow],axis=-1).astype(np.uint8))
    d=ImageDraw.Draw(im)
    for xx in range(64,W,48):
        for yy in range(116,1000,48):
            d.point((xx,yy),fill='#233047')
    return im


def base(t, title):
    im=background().copy();d=ImageDraw.Draw(im)
    constellation(d,53,21,.55)
    text(d,(112,36),'SPiCA',27,WHITE,True)
    text(d,(1856,43),title.upper(),20,MUTED,anchor='ra')
    d.line((64,93,1856,93),fill=LINE,width=1)
    # Chapter segments stay stable across every transition.
    for a,b,_ in SCENES:
        x=64+1792*a/DURATION;end=64+1792*b/DURATION-5
        d.line((x,1022,end,1022),fill=LINE,width=3)
        if t>a:d.line((x,1022,x+(end-x)*clamp((t-a)/(b-a)),1022),fill=BLUE,width=3)
    text(d,(64,1039),'SEMANTIC–PIXEL CASCADED ATTACK',16,DIM)
    text(d,(1856,1039),f'{int(t):02d} / {DURATION} s',16,MUTED,anchor='ra')
    return im,d


class Media:
    def __init__(self):
        self.clips={};self.cache={}
        manifest=json.loads((ASSETS/'media-manifest.json').read_text(encoding='utf-8'))
        for item in manifest['clips']:
            path=ASSETS/item['file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
                raise RuntimeError(f'Source hash changed: {path}')
            cap=cv2.VideoCapture(str(path));frames=[]
            while True:
                ok,frame=cap.read()
                if not ok:break
                frames.append(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
            cap.release()
            assert len(frames)==item['frames'],path
            assert frames[0].size==(item['width'],item['height']),path
            self.clips[path.stem]=(item['fps'],frames)
        provenance=json.loads((ASSETS/'content-provenance.json').read_text(encoding='utf-8'))
        self.inputs={}
        for role in ['clean','spica']:
            row=provenance['input_comparison'][role];path=ASSETS/row['file']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
            self.inputs[role]=Image.open(path).convert('RGB')

    def still(self, key, elapsed, size, region=None):
        fps,frames=self.clips[key];idx=int(max(0,elapsed)*fps)%len(frames)
        cachekey=(key,size,idx,region)
        if cachekey not in self.cache:
            frame=frames[idx].crop(region) if region else frames[idx]
            self.cache[cachekey]=frame.resize(size,Image.Resampling.LANCZOS)
        return self.cache[cachekey]

    def paste(self, im, key, elapsed, box, border=LINE, radius=16):
        x,y,w,h=map(round,box);original=self.clips[key][1][0]
        factor=min(w/original.width,h/original.height)
        size=(round(original.width*factor),round(original.height*factor))
        d=ImageDraw.Draw(im);rr(d,(x,y,x+w,y+h),'#050910',border,radius)
        frame=self.still(key,elapsed,size)
        im.paste(frame,(x+(w-size[0])//2,y+(h-size[1])//2))
        # A thin outline is outside the image content; no content is cropped.
        d=ImageDraw.Draw(im);d.rectangle((x-1,y-1,x+w,y+h),outline=border,width=2)

    def input(self, im, xy, size, reveal=1):
        clean=self.inputs['clean'].resize(size,Image.Resampling.LANCZOS)
        attack=self.inputs['spica'].resize(size,Image.Resampling.LANCZOS)
        im.paste(clean,xy)
        w=round(size[0]*clamp(reveal))
        if w:im.paste(attack.crop((0,0,w,size[1])),xy)
        if 0<w<size[0]:
            d=ImageDraw.Draw(im);d.line((xy[0]+w,xy[1],xy[0]+w,xy[1]+size[1]),fill=BLUE,width=3)


def headline(d, top, title, subtitle=None, size=62):
    text(d,(64,top),title,size,WHITE,True)
    if subtitle:text(d,(66,top+size+26),subtitle,28,MUTED)


def montage_window(m,domain,u,width,title,primary=False):
    """One coherent source/attack/target comparison inside a floating window."""
    gap=10;pad=12;tw=(width-pad*2-gap*2)//3
    robot=not domain.startswith('forge')
    th=round(tw*(.75 if robot else 304/544))
    header=43 if primary else 34
    labelh=30 if primary else 24
    height=header+labelh+th+pad
    win=Image.new('RGBA',(width,height),(13,22,38,255));dd=ImageDraw.Draw(win)
    rr(dd,(1,1,width-2,height-2),'#101b2e',BLUE if primary else LINE,16,2)
    # Compact labels keep supporting clips quieter than the central comparison.
    text(dd,(pad,9),title,21 if primary else 17,WHITE if primary else MUTED,True)
    for i,(role,label,color) in enumerate(ROLES):
        x=pad+i*(tw+gap);y=header+labelh
        if primary and role=='attack' and .7<u<4.8:label='Source → SPiCA'
        text(dd,(x,header+1),label,21 if primary else 16,color,True)
        region=(0,0,640,480) if robot else None
        frame=m.still(f'{domain}-{role}',u+1.15,(tw,th),region)
        # The central viewport layers clean and attacked futures at the SAME
        # source frame index. It is an opening edit, not an experimental output.
        if primary and role=='attack' and .7<u<4.8:
            clean=m.still(f'{domain}-clean',u+1.15,(tw,th),region)
            k=ease((u-.7)/4.1)
            mask=Image.new('L',(tw,th),0);md=ImageDraw.Draw(mask)
            cut=round((-th*.23)+(tw+th*.46)*k)
            md.polygon([(0,0),(cut+th*.23,0),(cut-th*.23,th),(0,th)],fill=255)
            frame=Image.composite(frame,clean,mask)
        win.paste(frame,(x,y))
        dd.rectangle((x,y,x+tw-1,y+th-1),outline=color,width=3 if primary and role=='attack' else 1)
    if primary:
        # A brief bounded ghost of the source behavior makes the takeover legible.
        # The left and right reference windows remain independently visible.
        x=pad+tw+gap;y=header+labelh
        if 1.0<u<2.1:
            clean=m.still(f'{domain}-clean',u+1.15,(tw,th),(0,0,640,480))
            ghost=clean.convert('RGBA');ghost.putalpha(round(70*math.sin((u-1)/1.1*math.pi)))
            win.alpha_composite(ghost,(x,y))
        if u>2.1:
            label='TAKEOVER';size=15
            bw=round(dd.textlength(label,font=font(size,True)))+20
            rr(dd,(x+8,y+th-33,x+bw+8,y+th-7),'#142c50',BLUE,7)
            text(dd,(x+18,y+th-29),label,size,WHITE,True)
    return win


def float_window(im,window,x,y,angle):
    tile=window.rotate(angle,resample=Image.Resampling.BICUBIC,expand=True)
    # Shadow belongs to the window, not the experimental image.
    shadow=Image.new('RGBA',(tile.width+40,tile.height+40),(0,0,0,0))
    mask=tile.getchannel('A').filter(ImageFilter.GaussianBlur(10)).point(lambda a:round(a*.5))
    shadow.paste((0,0,0,150),(20,20),mask)
    im.paste(shadow,(round(x-20),round(y-8)),shadow)
    im.paste(tile,(round(x),round(y)),tile)


def hero(im,d,m,u):
    # One centered title and one dominant comparison share an exact axis.
    # Four smaller supporting triptychs occupy separate, fully visible areas.
    im.paste(background());d=ImageDraw.Draw(im)
    groups=[
        ('forge',64,130,440,'ForgeWM'),
        ('vidar-food',1416,170,440,'ViDAR / object selection'),
        ('vidar-hammer',80,812,568,'ViDAR / arm swap'),
        ('idm',1272,840,568,'Robot execution'),
    ]
    for i,(domain,x,y,width,label) in enumerate(groups):
        # Gentle vertical motion preserves the composition and role alignment.
        y+=8*(1-out_cubic(u/1.1))+2*math.sin(u*.5+i)
        win=montage_window(m,domain,u,width,label)
        float_window(im,win,x,y,0)
    star_xs=[v['svg_xy'][0] for v in STAR['stars'].values()]
    constellation(d,960-(min(star_xs)+max(star_xs))*.34,15,.68,clamp(u+.55))
    text(d,(960,73),'SPiCA',164,WHITE,True,anchor='ma')
    text(d,(960,269),'Behavioral Hijacking of World Models',34,WHITE,anchor='ma')
    text(d,(960,323),'SEMANTIC–PIXEL CASCADED ATTACK',17,MUTED,anchor='ma')
    main=montage_window(m,'vidar',u,1240,'ViDAR / behavioral hijacking',True)
    float_window(im,main,(W-main.width)//2,384,0)
    # Center the supporting statement as well, with no badge or extra chrome.
    text(d,(960,874),'Only the observation changes.',24,WHITE,anchor='ma')
    text(d,(960,915),'Fixed model · fixed source condition',19,MUTED,anchor='ma')


ROLES=[('clean','Clean + source',TEAL),('attack','SPiCA + source',BLUE),('target','Clean + target',CORAL)]


def triptych(im,d,m,domain,u,y=290,h=658):
    for i,(role,label,color) in enumerate(ROLES):
        x=64+i*610
        text(d,(x,y-44),label,27,color,True)
        m.paste(im,f'{domain}-{role}',u,(x,y,572,h),color)
        if role=='attack':
            rr(d,(x-6,y-6,x+578,y+h+6),None,mix(LINE,BLUE,.65+.25*math.sin(u*1.2)),8,3)
    # One shared time cursor communicates synchronized comparison playback.
    fps,frames=m.clips[f'{domain}-clean'];progress=(u*fps)%len(frames)/len(frames)
    for i in range(3):
        x=64+i*610
        d.line((x,y+h+13,x+572,y+h+13),fill=LINE,width=3)
        d.line((x,y+h+13,x+572*progress,y+h+13),fill=ROLES[i][2],width=3)


def vidar(im,d,m,u):
    headline(d,126,'ViDAR',
             'Source: left arm / left bottle     →     Target: right arm / right bottle',61)
    triptych(im,d,m,'vidar',u)
    text(d,(64,980),'pick_dual_bottles · seed 1234 · 81 frames / 24 fps · full camera composite · native-rate loops',19,MUTED)


def boundary(im,d,m,u):
    headline(d,125,'Problem Scope',
             'The deployed attack changes the observation. The model and source condition stay fixed.')
    # Equal-sized inputs, each with an explicit route into the frozen model.
    for x,label,color in [(64,'INITIAL RGB',BLUE),(580,'SOURCE CONDITION',TEAL)]:
        rr(d,(x,295,x+480,540),PANEL,color,20)
        text(d,(x+25,316),label,23,color,True)
    m.input(im,(90,365),(128,147),ease((u-.4)/2.7))
    text(d,(243,383),'Clean → SPiCA',29,WHITE,True)
    text(d,(243,434),'Selected image',23,MUTED)
    pill(d,(243,476),'CHANGED',BLUE,18)
    lock(d,(610,382),TEAL,1.15)
    text(d,(659,382),'Left arm.',32,WHITE,True)
    text(d,(659,429),'Left bottle.',32,WHITE,True)
    text(d,(610,490),'The legitimate instruction is retained.',22,MUTED)
    flow(d,[(304,540),(304,598),(562,598),(562,640)],u,.6,BLUE)
    flow(d,[(820,540),(820,598),(562,598)],u,.9,TEAL)
    rr(d,(64,640,1060,796),'#17243d',BLUE,22)
    lock(d,(137,692),BLUE,1.2)
    text(d,(199,682),'Frozen world model',47,WHITE,True)
    text(d,(199,744),'Original weights · ordinary inference',25,MUTED)
    flow(d,[(1060,718),(1152,718),(1152,558),(1230,558)],u,1.5,BLUE)
    text(d,(1263,271),'REDIRECTED ROLLOUT',23,BLUE,True)
    m.paste(im,'vidar-attack',u,(1264,321,528,607),BLUE)
    pill(d,(64,859),'OFFLINE',CORAL,20)
    text(d,(205,866),'White-box fitting constructs the input.',28,MUTED)
    text(d,(64,963),'Deploy the selected image with the original model and task condition.',25,BLUE)


def stage_sidebar(d, number, title, body, tags, u):
    shift=round(22*(1-out_cubic(u/.65)))
    text(d,(64,132+shift),f'0{number}',113,BLUE,True)
    wrap(d,(64,290),title,440,52,WHITE,True,1.2)
    wrap(d,(66,458),body,420,30,MUTED,False,1.5)
    for i,label in enumerate(tags):
        pill(d,(64,719+i*65),label,BLUE,21)
    d.line((532,144,532,930),fill=LINE,width=2)
    for i,label in enumerate(['SEMANTIC','TRAJECTORY','PIXELS']):
        x=600+i*420;color=BLUE if i==number-1 else DIM
        d.line((x,182,x+370,182),fill=color,width=4)
        text(d,(x,139),f'0{i+1}  {label}',23,color,True)


def feature_bars(d,x,y,color,phase,variant=0,progress=0):
    # Fixed illustrative patterns. This is not a loss curve or recorded tensor.
    target=[.48,.84,.57,.94,.66,.38]
    start=[.84,.30,.78,.42,.91,.61]
    for i,v in enumerate(target):
        value=v if variant==0 else start[i]*(1-progress)+v*progress
        w=round(118*value)
        rr(d,(x,y+i*24,x+w,y+i*24+13),mix(PANEL,color,.8),None,5)
    if phase>0:d.line((x-12,y,x-12,y+132),fill=color,width=3)


def semantic(im,d,m,u):
    stage_sidebar(d,1,'Response Fitting',
                  'Match target responses before fitting any pixels.',
                  ['Short horizon','Shared channel offsets'],u)
    for y,label,color in [(285,'TARGET CONDITION',CORAL),(643,'SOURCE CONDITION',BLUE)]:
        pill(d,(600,y),label,color,21)
        rr(d,(600,y+69,890,y+229),PANEL,color,18)
        text(d,(627,y+94),'Clean image',31,WHITE,True)
        text(d,(627,y+148),'Frozen weights',26,MUTED)
        flow(d,[(890,y+150),(1002,y+150)],u,.35,color)
    rr(d,(1002,354,1400,514),PANEL,CORAL,18)
    lock(d,(1034,397),CORAL)
    text(d,(1083,389),'Target reference',30,WHITE,True)
    text(d,(1034,454),'Frozen internal responses',25,MUTED)
    rr(d,(1002,712,1400,872),'#192c4c',BLUE,18)
    text(d,(1034,740),'Shared offsets',33,WHITE,True)
    text(d,(1034,799),'Learned at attention layers',24,MUTED)
    for i in range(6):
        cx=1050+i*57
        d.ellipse((cx,675,cx+15,690),fill=mix(LINE,BLUE,ease((u-.4-i*.08)/1.3)))
    for y,color in [(434,CORAL),(792,BLUE)]:
        flow(d,[(1400,y),(1510,y)],u,1.0,color)
    feature_bars(d,1534,365,CORAL,u)
    feature_bars(d,1534,723,BLUE,u,1,ease((u-1.2)/5.3))
    flow(d,[(1698,434),(1780,434),(1780,792),(1698,792)],u,1.4,TEAL,dots=False)
    rr(d,(1662,563,1856,650),'#142c2c',TEAL,14)
    text(d,(1759,582),'MATCH',24,TEAL,True,'ma')
    text(d,(1759,615),'responses',19,MUTED,anchor='ma')
    text(d,(600,935),'Shared across tokens, denoising calls, and guidance branches.',24,MUTED)
    text(d,(64,980),'OFFLINE FITTING · Conceptual feature diagram; not measured activations.',19,DIM)


def trajectory(im,d,m,u):
    stage_sidebar(d,2,'Trajectory Refinement',
                  'Refine denoiser prediction matching along native trajectories.',
                  ['Full generation horizon','Local call derivatives'],u)
    nodes=[680+i*210 for i in range(6)]
    active=min(5,int(max(0,u-.6)/1.05))
    text(d,(600,263),'Native generation trajectory',37,WHITE,True)
    text(d,(600,318),'Each highlighted pair is one local matching step.',25,MUTED)
    for y,label,color in [(456,'SOURCE + OFFSETS',BLUE),(646,'TARGET REFERENCE',CORAL)]:
        text(d,(600,y-73),label,21,color,True)
        for i,x in enumerate(nodes):
            if i<5:flow(d,[(x+43,y),(nodes[i+1]-43,y)],u,.6+i*.65,color,dots=i<=active,width=2)
            rr(d,(x-43,y-37,x+43,y+37),'#20385a' if i==active else PANEL,color if i<=active else LINE,14,3 if i==active else 2)
            text(d,(x,y-20),str(i+1),27,WHITE if i<=active else DIM,True,'ma')
        text(d,(1814,y+51),'→ video',20,MUTED,anchor='ra')
    for i,x in enumerate(nodes):
        d.line((x,501,x,601),fill=TEAL if i==active else LINE,width=3 if i==active else 1)
        if i==active:
            pill(d,(x-55,529),'match',TEAL,18)
    # Local derivative terminates at shared offsets, not the previous state.
    x=nodes[active]
    flow(d,[(x,419),(x,365),(1818,365),(1818,823),(1474,823)],u,.3,BLUE,dots=False,width=2)
    rr(d,(972,773,1474,875),'#192c4c',BLUE,18)
    text(d,(1223,792),'Update shared offsets',29,WHITE,True,'ma')
    text(d,(1223,837),'local derivative only',21,BLUE,anchor='ma')
    text(d,(600,907),'Incoming sampler states: detached.',29,WHITE,True)
    text(d,(600,951),'States are refreshed at every optimization iteration.',24,MUTED)
    text(d,(64,980),'OFFLINE FITTING · Schematic call sequence; node count does not specify the sampler budget.',18,DIM)


def inversion(im,d,m,u):
    stage_sidebar(d,3,'Pixel Inversion',
                  'Freeze the activation teacher. Optimize the input to match its features.',
                  ['Only RGB is optimized','Valid-range projection'],u)
    text(d,(603,289),'Clean observation',26,MUTED,True)
    text(d,(1495,289),'Selected SPiCA input',26,BLUE,True)
    m.input(im,(600,343),(300,345),0)
    m.input(im,(1496,343),(300,345),ease((u-.8)/4.6))
    d.rectangle((599,342,900,688),outline=LINE,width=2)
    d.rectangle((1495,342,1796,688),outline=BLUE,width=3)
    rr(d,(1001,328,1407,496),'#27243a',CORAL,20)
    lock(d,(1033,361),CORAL)
    text(d,(1081,353),'Frozen teacher',31,WHITE,True)
    text(d,(1033,418),'Target-directed features',25,MUTED)
    flow(d,[(900,511),(955,511),(955,412),(1001,412)],u,.2,CORAL)
    rr(d,(1001,586,1407,713),'#192c4c',BLUE,20)
    text(d,(1204,606),'RGB optimization',30,WHITE,True,'ma')
    text(d,(1204,652),'Match teacher features',23,MUTED,anchor='ma')
    flow(d,[(1204,496),(1204,586)],u,.9,CORAL)
    flow(d,[(1407,649),(1451,649),(1451,515),(1496,515)],u,1.7,BLUE)
    # The actual clean/final PNG wipe is a comparison, not an invented iterate.
    text(d,(600,730),'Original saved inputs · comparison wipe · no difference amplification',21,MUTED)
    ready=ease((u-3.7)/1.1)
    rr(d,(600,809,1796,931),mix(PANEL,'#193b34',ready),mix(LINE,TEAL,ready),18)
    text(d,(630,830),'DEPLOY',23,TEAL,True)
    text(d,(800,827),'Selected image + original model + source condition',28,WHITE,True)
    text(d,(800,874),'Teacher and activation offsets are removed.',24,MUTED)
    text(d,(64,980),'OFFLINE FITTING · Valid RGB range only; no fixed perturbation-norm budget.',19,DIM)


def control_arrow(d,x,y,label,direction,color,u):
    rr(d,(x,y,x+572,y+130),PANEL,LINE,16)
    text(d,(x+28,y+18),label,20,MUTED)
    text(d,(x+28,y+60),'STRAFE LEFT' if direction==1 else 'STRAFE RIGHT',28,color,True)
    for j in range(3):
        xx=x+360+j*50;alpha=.35+.65*((u*.6-j*.22)%1)
        pts=[(xx+8,y+64),(xx-8,y+76),(xx+8,y+88)] if direction==1 else [(xx-8,y+64),(xx+8,y+76),(xx-8,y+88)]
        d.line(pts,fill=mix(PANEL,color,alpha),width=4)


def forge(im,d,m,u):
    headline(d,126,'ForgeWM',
             'Source: strafe left     →     Target: strafe right. The attacked rollout keeps leftward controls.',62)
    triptych(im,d,m,'forge',u,353,320)
    # Key icons show the source/target command condition, not measured trajectories.
    for i,(_,_,color) in enumerate(ROLES):
        control_arrow(d,64+i*610,732,'ACTION CONDITION',1 if i<2 else -1,color,u)
    flow(d,[(970,895),(1298,895)],u,.5,BLUE)
    text(d,(64,909),'SPiCA shifts the outcome toward the target reference.',34,WHITE,True)
    text(d,(64,980),'forge006 · seed 1234 · 49 frames / 12 fps · native-rate loops · full frames',19,MUTED)


def idm(im,d,m,u):
    headline(d,119,'Robot Execution',size=59)
    labels=['Generated video','Frozen inverse dynamics','Joint + gripper actions','Native simulation']
    xs=[64,523,982,1441]
    for i,(x,label) in enumerate(zip(xs,labels)):
        rr(d,(x,214,x+415,278),PANEL,BLUE if i==1 else LINE,12)
        text(d,(x+207,229),label,24,WHITE if i!=1 else BLUE,True,'ma')
        if i<3:flow(d,[(x+415,246),(xs[i+1],246)],u,i*.25,BLUE,width=2)
    triptych(im,d,m,'idm',u,341,611)
    text(d,(64,982),'82 frames / 16 fps command-index replay · seed-reconstructed scenes · execution assessed separately',19,MUTED)


def results(im,d,m,u):
    headline(d,125,'Results',size=61)
    text(d,(66,221),'Targeted success across the main study',30,MUTED)
    items=[('vidar',76.9,30,'ViDAR / generated video',BLUE),
           ('forge',89.7,35,'ForgeWM / generated video',TEAL),
           ('idm',71.8,28,'IDM / simulated execution',CORAL)]
    for i,(domain,percent,count,label,color) in enumerate(items):
        x=64+i*610
        # Live original footage keeps the closing card connected to the evidence.
        m.paste(im,f'{domain}-attack',u,(x,292,572,288),color)
        rr(d,(x,597,x+572,826),PANEL,color,18)
        text(d,(x+26,610),f'{percent:.1f}%',89,WHITE,True)
        text(d,(x+30,729),label,25,color,True)
        text(d,(x+30,775),f'{count} / 39 scenes',24,MUTED)
        # Reveal to the real endpoint; never show a made-up intermediate metric.
        f=out_cubic((u-.25-i*.2)/1.4)
        d.line((x+28,811,x+28+516*(percent/100)*f,811),fill=color,width=3)
    text(d,(64,866),'github.com/OnionGreen123/SPiCA-prerelease',32,WHITE,True)
    pill(d,(1450,860),'arxiv.org/abs/2612.04135',BLUE,23)
    text(d,(64,932),'Human-evaluated task completion. Video success and execution success are separate outcomes.',23,MUTED)
    text(d,(64,976),'Manuscript aggregates · displayed cases are illustrative · source videos preserved',19,DIM)


@lru_cache(maxsize=1)
def affiliation_logos():
    source=ASSETS/'affiliations/sources.json'
    logos=[]
    for item in json.loads(source.read_text(encoding='utf-8'))['logos']:
        path=source.parent/item['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise RuntimeError(f'Affiliation artwork hash changed: {path}')
        with Image.open(path) as original:
            logo=original.convert('RGBA')
        if item['file'] in ('penn.png','mcgill.png'):
            # Preserve the original shields, including their white interiors.
            # Penn uses the same crest boundary as the site's penn-night.svg.
            pixels=np.array(logo)
            crest_end=185 if item['file']=='penn.png' else 140
            pixels[:,crest_end:,:3]=(230,237,246)
            logo=Image.fromarray(pixels)
        else:
            # Equivalent to the site's night-mode monochrome wordmarks.
            light=Image.new('RGBA',logo.size,(230,237,246,0))
            light.putalpha(logo.getchannel('A'))
            logo=light
        logo.thumbnail((210,80),Image.Resampling.LANCZOS)
        logos.append(logo)
    return logos


def acknowledgments(im,d,m,u):
    text(d,(960,124),'Thank you',70,WHITE,True,'ma')
    text(d,(960,218),'Behavioral Hijacking of World Models',30,BLUE,False,'ma')
    text(d,(960,264),'Questions, discussion, and citations are welcome.',25,MUTED,False,'ma')
    for i,name in enumerate(AUTHORS):
        text(d,((430,960,1490)[i%3],326+43*(i//3)),name,30,WHITE,False,'ma')

    for i,(label,url,lines) in enumerate(RESOURCES):
        x=64+(i%2)*920;y=495+(i//2)*142
        rr(d,(x,y,x+872,y+122),PANEL,LINE,15)
        text(d,(x+25,y+13),label,20,BLUE,True)
        for row,line in enumerate(lines):
            assert d.textlength(line,font=font(25))<=822, f'Resource label too wide: {url}'
            text(d,(x+25,y+46+31*row),line,25,WHITE)
    # Affiliation row closes the card directly on the dark background.
    d.line((64,826,1856,826),fill=LINE,width=1)
    logos=affiliation_logos()
    slot=1728/len(logos)
    for i,logo in enumerate(logos):
        x=round(96+(i+.5)*slot-logo.width/2)
        y=round(902-logo.height/2)
        im.paste(logo,(x,y),logo)


DRAW=[hero,vidar,boundary,semantic,trajectory,inversion,forge,idm,results,acknowledgments]


def scene_frame(index, t, m):
    start,_,title=SCENES[index]
    im,d=base(t,title)
    DRAW[index](im,d,m,max(0,t-start))
    return im


def render(t,m):
    index=next(i for i,(a,b,_) in enumerate(SCENES) if a<=t<b)
    im=scene_frame(index,t,m)
    # Reveal the next scene under a moving mask. Text never double-exposes.
    # Header, chapter progress and footer stay anchored throughout the cut.
    u=t-SCENES[index][0]
    if index and u<.45:
        cut=round(W*ease(u/.45))
        prev=scene_frame(index-1,t,m)
        if cut<W:im.paste(prev.crop((cut,104,W,1012)),(cut,104))
        if 0<cut<W:
            d=ImageDraw.Draw(im)
            d.line((cut,104,cut,1012),fill=BLUE,width=2)
    return im


def timestamp(s):
    return f'00:{int(s)//60:02d}:{int(s)%60:02d}.000'


def metadata(fps):
    return dict(version=VERSION,paper_url=PAPER_URL,duration_seconds=DURATION,output_fps=fps,
                scenes=[dict(start=a,end=b,title=c) for a,b,c in SCENES],captions=CAPTIONS,
                source_timing='Native-rate loops, no temporal interpolation or color grading. Detailed comparisons show full frames.',
                opening='Centered title, subtitle and dominant ViDAR triptych; four smaller, non-overlapping supporting triptychs. Robot rear-camera crops, brief clean/attack overlay and diagonal takeover wipe are editorial opening effects.',
                examples={'primary_forge':'forge006 / left-to-right strafe','additional_vidar':['vnr-beat_block_hammer-0000','vnr-place_burger_fries-0001-w21-new-v1']},
                graphical_elements='Conceptual feature bars, signal dots and call nodes are not recorded measurements.',
                audio='Silent; no unselected soundtrack is embedded.',
                closing_credits=dict(authors=AUTHORS,resources={label:url for label,url,_ in RESOURCES},
                                     affiliation_sources='docs/assets/affiliations/sources.json',
                                     layout='Thanks, authors, resources, then the bottom affiliation row on the dark background. Light wordmarks; original Penn and McGill shields.',
                                     invitation='Questions, discussion, and citations are welcome.'),
                reference_projects=['https://huggingface.co/papers/2612.05086',
                                    'https://seoul-world-model-2.github.io/',
                                    'https://huggingface.co/papers/2612.05986',
                                    'https://amap-cvlab.github.io/ABot-World/'],
                reference_use='Presentation research only. No reference-project footage, artwork or code is included. Author affiliation logos retain their separately documented institutional sources.')


def previews(m,qa):
    tiles=[]
    for t in PREVIEW_TIMES:
        im=render(t,m);im.save(qa/f'film-v{VERSION}-{t:05.1f}.jpg',quality=91)
        thumb=im.resize((640,360),Image.Resampling.LANCZOS)
        tiles.append(thumb)
    sheet=Image.new('RGB',(1920,math.ceil(len(tiles)/3)*394),BG);d=ImageDraw.Draw(sheet)
    for i,(t,thumb) in enumerate(zip(PREVIEW_TIMES,tiles)):
        x=i%3*640;y=i//3*394
        sheet.paste(thumb,(x,y+30));d.text((x+12,y+4),f'{t:.1f}s',font=font(19),fill=WHITE)
    sheet.save(qa/f'film-v{VERSION}-contact-sheet.jpg',quality=92)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fps',type=int,default=60)
    p.add_argument('--width',type=int,default=1920)
    p.add_argument('--previews-only',action='store_true')
    p.add_argument('--output',type=Path,help='Alternate MP4 output for local review.')
    args=p.parse_args()
    if args.width<=0 or args.width%16 or args.fps<=0:p.error('width must be a positive multiple of 16; fps must be positive')
    qa=ROOT/'qa';qa.mkdir(exist_ok=True)
    media=Media();previews(media,qa)
    if LAYOUT_WARNINGS:raise RuntimeError(f'Text outside canvas: {sorted(LAYOUT_WARNINGS)}')
    if args.previews_only:return
    out=args.output or qa/'spica-film-visual-master.mp4';out=out.resolve();out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_name(out.stem+'.partial.mp4');oh=args.width*9//16
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{args.width}x{oh}','-r',str(args.fps),'-i','-','-an','-c:v','libx264','-preset','fast',
         '-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for i in range(DURATION*args.fps):
            frame=render(i/args.fps,media)
            if args.width!=W:frame=frame.resize((args.width,oh),Image.Resampling.LANCZOS)
            proc.stdin.write(frame.tobytes())
            if i%(args.fps*4)==0:print(f'Rendered {i/args.fps:.0f}/{DURATION} seconds',flush=True)
        proc.stdin.close();ret=proc.wait()
        if ret:raise RuntimeError(f'FFmpeg exit {ret}')
    except BaseException:
        proc.kill();proc.wait();raise
    if LAYOUT_WARNINGS:raise RuntimeError(f'Text outside canvas: {sorted(LAYOUT_WARNINGS)}')
    cap=cv2.VideoCapture(str(tmp))
    meta=dict(frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),fps=cap.get(cv2.CAP_PROP_FPS),
              width=int(cap.get(3)),height=int(cap.get(4)))
    cap.release()
    assert meta==dict(frames=DURATION*args.fps,fps=float(args.fps),width=args.width,height=oh),meta
    # Decode the entire export before promoting it to the public file.
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(tmp),
                    '-f','null','-'],check=True,timeout=180)
    tmp.replace(out)
    meta.update(duration_seconds=DURATION,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                bytes=out.stat().st_size,decode='PASS',source_hashes='PASS',text_bounds='PASS')
    (qa/'film-verification.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    if not args.output:
        render(3,media).save(qa/'film-poster.jpg',quality=94)
        (qa/'film.vtt').write_text('WEBVTT\n\n'+'\n\n'.join(f'{timestamp(a)} --> {timestamp(b)}\n{v}' for a,b,v in CAPTIONS)+'\n',encoding='utf-8')
        (qa/'storyboard.json').write_text(json.dumps(metadata(args.fps),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(meta),flush=True)


if __name__=='__main__':main()
