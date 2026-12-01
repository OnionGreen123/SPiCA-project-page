"""Deterministic code-as-video: Pillow motion graphics + original clips + FFmpeg.

No model inference, generated imagery, or manual video-editor project is needed.
The seven scenes are indexed by output-frame time. Source footage retains its
native frame rate, repeats within its scene, and is fitted without spatial crops.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'docs/assets'
W, H = 1920, 1080
INK, SUB, BLUE, LINE = '#18202d', '#647083', '#265cda', '#dce1e9'
SCENES = [(0, 5, 'SPiCA'), (5, 11, 'Observation-only control'),
          (11, 23, 'ViDAR generation'), (23, 37, 'Semantic to pixel'),
          (37, 47, 'ForgeWM generation'), (47, 58, 'IDM simulation'),
          (58, 64, 'Explore the method')]
CAPTIONS = [
    (0, 5, 'SPiCA: Behavioral Hijacking of World Models.'),
    (5, 11, 'At deployment, only the initial observation changes. The model and legitimate task condition stay fixed.'),
    (11, 17, 'ViDAR: the source instruction requests the left arm and left bottle.'),
    (17, 23, 'The optimized observation redirects the rollout toward the right arm and right bottle.'),
    (23, 28, 'First, fit short-horizon semantic responses with shared internal offsets.'),
    (28, 32, 'Then refine an activation teacher along full native generation trajectories.'),
    (32, 37, 'Finally, freeze the teacher and transfer its features into an RGB observation.'),
    (37, 42, 'ForgeWM: the original controls request forward motion.'),
    (42, 47, 'With SPiCA, the optimized input redirects the generated motion toward the backward target.'),
    (47, 53, 'A frozen inverse dynamics model decodes generated video into robot actions.'),
    (53, 58, 'Native simulation tests downstream behavior. Replay uses seed-based scene reconstruction.'),
    (58, 64, 'Explore the implementation. Code available in the project repository; arXiv coming soon.'),
]


def find_font(bold=False):
    candidates = ([os.environ.get('SPICA_FONT_BOLD'), 'C:/Windows/Fonts/seguisb.ttf',
                   '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'] if bold else
                  [os.environ.get('SPICA_FONT'), 'C:/Windows/Fonts/segoeui.ttf',
                   '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'])
    return next((p for p in candidates if p and Path(p).is_file()), None)


FONTS = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in FONTS:
        path = find_font(bold)
        if not path:
            raise RuntimeError('Set SPICA_FONT and SPICA_FONT_BOLD to local TTF files.')
        FONTS[key] = ImageFont.truetype(path, size)
    return FONTS[key]


def text(draw, pos, value, size=32, color=INK, bold=False, anchor=None):
    draw.text(pos, value, font=font(size, bold), fill=color, anchor=anchor, spacing=12)


def ease(x):
    x = min(1., max(0., x))
    return x * x * (3 - 2 * x)


def wrapped(draw, pos, value, width, size=30, color=SUB, leading=1.5):
    words, line, y = value.split(), '', pos[1]
    for word in words:
        trial = (line + ' ' + word).strip()
        if draw.textlength(trial, font=font(size)) > width and line:
            text(draw, (pos[0], y), line, size, color)
            y += int(size * leading)
            line = word
        else:
            line = trial
    if line:
        text(draw, (pos[0], y), line, size, color)
    return y + int(size * leading)


def base(t, name):
    im = Image.new('RGB', (W, H), 'white');d = ImageDraw.Draw(im)
    text(d, (90, 44), 'SPiCA', 28, bold=True)
    text(d, (1830, 49), name.upper(), 19, SUB, anchor='ra')
    d.line((90, 97, 1830, 97), fill=LINE, width=2)
    d.line((90, 1022, 1830, 1022), fill=LINE, width=2)
    d.line((90, 1022, 90 + int(1740 * t / 64), 1022), fill=BLUE, width=3)
    text(d, (90, 1040), 'BEHAVIORAL HIJACKING OF WORLD MODELS', 16, SUB)
    text(d, (1830, 1040), f'{int(t):02d} / 64', 16, SUB, anchor='ra')
    return im, d


def load_clips():
    clips = {}
    manifest = json.loads((ASSETS / 'media-manifest.json').read_text())
    for item in manifest['clips']:
        path = ASSETS / item['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], path
        cap = cv2.VideoCapture(str(path));frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2];scale = min(548 / w, 626 / h)
            frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()
        assert len(frames) == item['frames'], path
        clips[path.stem] = (item['fps'], frames)
    return clips


def triptych(im, d, clips, domain, elapsed, top):
    labels = [('clean', 'Clean + source', '#18755a'),
              ('attack', 'SPiCA + source', BLUE), ('target', 'Clean + target', '#af3154')]
    panel_h = 626 if domain != 'forge' else 360
    for i, (role, label, color) in enumerate(labels):
        x = 90 + i * 588
        text(d, (x, top - 43), label, 25, color, True)
        fps, frames = clips[domain + '-' + role]
        frame = frames[int(max(0, elapsed) * fps) % len(frames)]
        d.rectangle((x, top, x+548, top+panel_h), fill='#f1f3f7')
        im.paste(frame, (x + (548-frame.width)//2, top + (panel_h-frame.height)//2))
        d.rectangle((x, top, x+548, top+panel_h), outline=color if role=='attack' else LINE, width=2)


def render(t, clips):
    start, end, name = next(s for s in SCENES if s[0] <= t < s[1])
    u = t - start;im, d = base(t, name)
    if start == 0:
        shift = int(25 * (1-ease(u/1.2)))
        text(d, (960, 230+shift), 'SPiCA.', 154, INK, True, 'ma')
        text(d, (960, 435+shift), 'Behavioral Hijacking of World Models', 56, INK, False, 'ma')
        text(d, (960, 560), 'One observation. A different behavior.', 39, SUB, False, 'ma')
        d.line((700, 675, 1220, 675), fill=BLUE, width=4)
        text(d, (960, 735), 'ViDAR   /   ForgeWM   /   Inverse dynamics', 28, SUB, False, 'ma')
    elif start == 5:
        text(d, (90, 148), 'Change the observation.', 66, bold=True)
        text(d, (90, 240), 'Keep the model and task condition fixed.', 38, SUB)
        nodes=[(90,'Optimized image','The attacker’s deployed input'),(678,'Frozen world model','Original weights + source condition'),(1266,'Redirected rollout','A prescribed alternative behavior')]
        for i,(x,title,subtitle) in enumerate(nodes):
            active = ease((u-i*.7)/.8)
            y=420+int(22*(1-active))
            d.rounded_rectangle((x,y,x+548,y+270),radius=8,fill='#f5f7fb',outline=BLUE if i==0 else LINE,width=2)
            text(d,(x+30,y+50),title,36,bold=True)
            wrapped(d,(x+30,y+119),subtitle,470,28)
            if i<2:d.line((x+548,y+135,x+584,y+135),fill=BLUE,width=3)
        text(d,(90,818),'Offline fitting uses white-box access.',30,SUB)
        text(d,(90,873),'Deployment changes only the initial RGB observation.',30,BLUE)
    elif start == 11:
        text(d,(90,135),'Same instruction. Different arm.',59,bold=True)
        text(d,(90,216),'Source: left arm / left bottle     ·     Target: right arm / right bottle',28,SUB)
        triptych(im,d,clips,'vidar',u,323)
        text(d,(90,972),'ViDAR · primary seed 1234 · 81 frames at 24 fps · full camera composite · repeated playback',19,SUB)
    elif start == 23:
        text(d,(90,145),'Learn the behavior. Transfer it to pixels.',61,bold=True)
        text(d,(90,237),'Semantic teacher',29,BLUE,True)
        text(d,(1266,237),'Pixel inversion',29,'#af3154',True)
        d.line((90,295,1226,295),fill=BLUE,width=3);d.line((1266,295,1814,295),fill='#af3154',width=3)
        entries=[('Response initialization','Fit short-horizon internal responses to the target condition.','zero offsets  →  shared response',0),('Activation teacher','Refine target denoiser prediction matching over full trajectories.','response  →  native trajectory',4.5),('RGB inversion','Freeze teacher features and fit the input observation.','teacher features  →  RGB image',9)]
        for i,(title,desc,formula,when) in enumerate(entries):
            x=90+i*588;active=u>=when
            d.rounded_rectangle((x,337,x+548,768),radius=8,fill='#f5f7fb' if active else '#fafbfc',outline=BLUE if active else LINE,width=2)
            text(d,(x+30,375),['INITIALIZE','REFINE','TRANSFER'][i],21,BLUE if active else SUB,True)
            wrapped(d,(x+30,436),title,485,39,INK)
            wrapped(d,(x+30,562),desc,480,28)
            text(d,(x+30,715),formula,22,BLUE)
        text(d,(90,824),'Local call derivatives; incoming sampler states are detached.',29,SUB)
        text(d,(90,878),'Valid-range RGB projection; no fixed perturbation-norm budget.',29,SUB)
        text(d,(90,950),'Ordinary inference after fitting: no activation offsets at deployment.',27,BLUE)
    elif start == 37:
        text(d,(90,145),'Action controls stay the same.',64,bold=True)
        text(d,(90,243),'ForgeWM · source: move forward     /     target: move backward',30,SUB)
        triptych(im,d,clips,'forge',u,400)
        text(d,(90,817),'The middle rollout uses the original forward-action controls.',33,BLUE)
        text(d,(90,893),'forge001 · primary seed 1234 · 49 frames at 12 fps · repeated playback',24,SUB)
        text(d,(90,947),'Illustrative selected RGB result; full untrimmed frames.',23,SUB)
    elif start == 47:
        text(d,(90,135),'From predicted video to robot execution.',55,bold=True)
        text(d,(90,216),'Generated video  →  frozen inverse dynamics  →  native simulation',28,SUB)
        triptych(im,d,clips,'idm',u,323)
        text(d,(90,972),'82-frame replay · 16 fps command-index playback · seed-reconstructed scene · repeated playback',19,SUB)
    else:
        text(d,(90,145),'Observation integrity matters.',70,bold=True)
        text(d,(90,245),'Targeted behavior can change even with frozen weights and controls.',33,SUB)
        for i,(value,label,count) in enumerate([('76.9%','ViDAR video','30 / 39'),('89.7%','ForgeWM video','35 / 39'),('71.8%','IDM simulation','28 / 39')]):
            x=90+i*588
            text(d,(x,393),value,96,bold=True)
            text(d,(x,524),label,32,BLUE)
            text(d,(x,579),count+' targeted successes',25,SUB)
        text(d,(90,728),'github.com/OnionGreen123/SPiCA-prerelease',36,INK,True)
        text(d,(90,798),'arXiv · Coming soon',30,SUB)
        text(d,(90,911),'Main-study results from the manuscript. Examples are individual cases.',25,SUB)
    if u < .45:
        white=Image.new('RGB',(W,H),'white');im=Image.blend(white,im,ease(u/.45))
    return im


def timestamp(s):
    return f'00:{int(s)//60:02d}:{int(s)%60:02d}.000'


def main():
    p=argparse.ArgumentParser();p.add_argument('--fps',type=int,default=30);p.add_argument('--width',type=int,default=1920);p.add_argument('--previews-only',action='store_true');args=p.parse_args()
    assert args.width>0 and args.width%16==0 and args.fps>0
    clips=load_clips();qa=ROOT/'qa';qa.mkdir(exist_ok=True)
    moments=[3,8,17,34,42,54,61]
    for t in moments:render(t,clips).save(qa/f'film-{t:02d}.jpg',quality=90)
    render(3,clips).save(ASSETS/'film-poster.jpg',quality=91)
    (ASSETS/'film.vtt').write_text('WEBVTT\n\n'+'\n\n'.join(f'{timestamp(a)} --> {timestamp(b)}\n{v}' for a,b,v in CAPTIONS)+'\n',encoding='utf-8')
    (ROOT/'storyboard.json').write_text(json.dumps(dict(duration_seconds=64,output_fps=args.fps,scenes=[dict(start=a,end=b,title=c) for a,b,c in SCENES],captions=CAPTIONS,source_timing='Native rate, repeated without temporal interpolation; all camera regions retained.'),indent=2)+'\n',encoding='utf-8')
    if args.previews_only:return
    out=ASSETS/'spica-film.mp4';tmp=ASSETS/'spica-film.partial.mp4';oh=args.width*9//16
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{args.width}x{oh}','-r',str(args.fps),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for i in range(64*args.fps):
            frame=render(i/args.fps,clips)
            if args.width!=W:frame=frame.resize((args.width,oh),Image.Resampling.LANCZOS)
            proc.stdin.write(frame.tobytes())
            if i%(args.fps*8)==0:print(f'Rendered {i//args.fps}/64 seconds',flush=True)
        proc.stdin.close();ret=proc.wait();assert ret==0,ret
        tmp.replace(out)
    except BaseException:
        proc.kill();proc.wait();raise
    cap=cv2.VideoCapture(str(out));meta=dict(frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),fps=cap.get(cv2.CAP_PROP_FPS),width=int(cap.get(3)),height=int(cap.get(4)));cap.release()
    assert meta==dict(frames=64*args.fps,fps=float(args.fps),width=args.width,height=oh),meta
    meta.update(duration_seconds=64,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),bytes=out.stat().st_size)
    (qa/'film-verification.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta),flush=True)


if __name__=='__main__':main()
