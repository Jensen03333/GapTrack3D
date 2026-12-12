"""Render the local, offline GapTrack3D study reel from the replay data.

Usage from the project root on Windows 10/11:
    python tools/render_video.py --input ../../work/demo_data.json --output ../GapTrack3D_demo.mp4

Uses Pillow and the system Media Foundation H.264 encoder. No downloads.
The original box data and derived clips are for local noncommercial research.
"""

from __future__ import annotations

import argparse
import ctypes as ct
from functools import lru_cache
import json
import math
from pathlib import Path
import uuid

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT, FPS = 1600, 900, 20
PROJECT = Path(__file__).resolve().parents[1]
WORK = PROJECT.parents[1] / "work"


def _check(hr):
    if hr < 0:
        raise OSError(f"Windows Media Foundation returned 0x{hr & 0xffffffff:08X}")


def _guid(value):
    return ct.create_string_buffer(uuid.UUID(value).bytes_le)


def _call(obj, slot, *args):
    """Invoke a COM method by its stable interface slot, with typed arguments."""
    ptr = ct.c_void_p
    addr = ct.cast(obj, ct.POINTER(ct.POINTER(ptr))).contents[slot]
    types = [type(x) if isinstance(x, (ct.c_uint32, ct.c_uint64)) else ptr for x in args]
    func = ct.WINFUNCTYPE(ct.c_long, ptr, *types)(addr)
    hr = func(obj, *args)
    if slot != 2:  # IUnknown.Release returns a refcount, not HRESULT.
        _check(hr)


def _media_type(mf, width, height, fps, compressed):
    media = ct.c_void_p()
    _check(mf.MFCreateMediaType(ct.byref(media)))
    subtype = "34363248" if compressed else "3231564e"  # FOURCC H264 or NV12
    suffix = "-0000-0010-8000-00aa00389b71"
    # IMFAttributes SetGUID, SetUINT32 and SetUINT64.
    _call(media, 24, _guid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f"), _guid("73646976" + suffix))
    _call(media, 24, _guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5"), _guid(subtype + suffix))
    _call(media, 21, _guid("e2724bb8-e676-4806-b4b2-a8d6efb44ccd"), ct.c_uint32(2))
    if compressed:
        _call(media, 21, _guid("20332624-fb0d-4d9e-bd0d-cbf6786c102e"), ct.c_uint32(5_000_000))
    for key, upper, lower in (
        ("1652c33d-d6b2-4012-b834-72030849a37d", width, height),
        ("c459a2e8-3d2c-4e44-b132-fee5156c7bb0", fps, 1),
        ("c6376a1e-8d0a-4027-be45-6d9a0ad39bb6", 1, 1),
    ):
        _call(media, 22, _guid(key), ct.c_uint64((upper << 32) | lower))
    return media


class Movie:
    """Streaming NV12 encoder. Repeated video frames reuse one immutable YUV buffer.

    API reference: https://learn.microsoft.com/windows/win32/medfound/tutorial--using-the-sink-writer-to-encode-video
    """

    def __init__(self, path, width=WIDTH, height=HEIGHT, fps=FPS):
        self.width, self.height, self.fps, self.count = width, height, fps, 0
        self.mf = ct.WinDLL("mfplat")
        self.ole = ct.WinDLL("ole32")
        self.rw = ct.WinDLL("mfreadwrite")
        _check(self.ole.CoInitializeEx(None, 0))
        _check(self.mf.MFStartup(0x00020070, 0))
        self.writer, self.stream = ct.c_void_p(), ct.c_uint32()
        _check(self.rw.MFCreateSinkWriterFromURL(str(path.resolve()), None, None, ct.byref(self.writer)))
        out = _media_type(self.mf, width, height, fps, True)
        inp = _media_type(self.mf, width, height, fps, False)
        try:
            _call(self.writer, 3, out, ct.byref(self.stream))  # AddStream
            _call(self.writer, 4, self.stream, inp, None)      # SetInputMediaType
            _call(self.writer, 5)                              # BeginWriting
        finally:
            _call(inp, 2)
            _call(out, 2)

    def write(self, image, repeat=1):
        if image.size != (self.width, self.height):
            raise ValueError("Image size differs from the video resolution")
        y, cb, cr = image.convert("YCbCr").split()
        size = (self.width // 2, self.height // 2)
        uv = [c.resize(size, Image.Resampling.BOX).point(lambda x: 16 + 224*x/255)
              for c in (cb, cr)]
        raw = y.point(lambda x: 16 + 219*x/255).tobytes() + Image.merge("LA", uv).tobytes()
        buf, data = ct.c_void_p(), ct.c_void_p()
        _check(self.mf.MFCreateMemoryBuffer(len(raw), ct.byref(buf)))
        try:
            _call(buf, 3, ct.byref(data), None, None)  # Lock
            ct.memmove(data, raw, len(raw))
            _call(buf, 4)  # Unlock
            _call(buf, 6, ct.c_uint32(len(raw)))
            for _ in range(repeat):
                sample = ct.c_void_p()
                _check(self.mf.MFCreateSample(ct.byref(sample)))
                try:
                    _call(sample, 42, buf)  # AddBuffer
                    t0 = self.count * 10_000_000 // self.fps
                    t1 = (self.count+1) * 10_000_000 // self.fps
                    _call(sample, 36, ct.c_uint64(t0))
                    _call(sample, 38, ct.c_uint64(t1-t0))
                    _call(self.writer, 6, self.stream, sample)  # WriteSample
                    self.count += 1
                finally:
                    _call(sample, 2)
        finally:
            _call(buf, 2)

    def __enter__(self):
        return self

    def __exit__(self, typ, value, traceback):
        try:
            _call(self.writer, 11)  # Finalize
        finally:
            _call(self.writer, 2)
            _check(self.mf.MFShutdown())
            self.ole.CoUninitialize()

BG = "#0A1019"
PANEL, PLOT, LINE = "#151F2C", "#0E1722", "#2A3B4E"
WHITE, SILVER, MUTED = "#F0F5FA", "#C6D3E1", "#8DA1B8"
BLUE, MINT, GOLD, GT, RED = "#8CBFFF", "#65E7C2", "#FFBE6A", "#D9A8FF", "#FF837B"
PANEL_W, PLOT_H = 742, 425
FONTS = Path("C:/Windows/Fonts")


@lru_cache(maxsize=80)
def font(size, bold=False, mono=False):
    family = ("consolab.ttf" if bold else "consola.ttf") if mono else (
        "msyhbd.ttc" if bold else "msyh.ttc")
    return ImageFont.truetype(str(FONTS / family), size)


def text(draw, pos, value, size=20, color=WHITE, bold=False, anchor="lm", mono=False,
         max_width=None):
    face = font(size, bold, mono)
    if max_width:
        while size > 14 and draw.textlength(value, font=face) > max_width:
            size -= 1
            face = font(size, bold, mono)
    draw.text(pos, value, font=face, fill=color, anchor=anchor)


def dash(draw, p, q, color, width=2, spacing=10):
    dx, dy = q[0]-p[0], q[1]-p[1]
    length = math.hypot(dx, dy)
    if length < 1:
        return
    for i in range(0, math.ceil(length), spacing):
        j = min(i + spacing * .56, length)
        draw.line((p[0]+i*dx/length, p[1]+i*dy/length,
                   p[0]+j*dx/length, p[1]+j*dy/length), fill=color, width=width)


def dot(draw, pt, r, color):
    x, y = pt
    draw.ellipse((x-r, y-r, x+r, y+r), fill=color)


def plot(case, idx, method, accent, radius):
    # Draw at twice the output size for clean rotated outlines and dashed trails.
    w, h = PANEL_W * 2, PLOT_H * 2
    image = Image.new("RGB", (w, h), PLOT)
    d = ImageDraw.Draw(image, "RGBA")
    frames = case["controlled"]
    frame, row = frames[idx], frames[idx][method]
    old = row["old_id"]
    xmin, xmax, zmin, zmax = case["bounds"]
    scale = min((w-80)/(xmax-xmin), (h-75)/(zmax-zmin))
    cx, cz = (xmin+xmax)/2, (zmin+zmax)/2

    def xy(x, z, *_):
        return (w/2 + scale*(x-cx), h/2 - scale*(z-cz))

    def poly(box):
        x, z, a, length, width = box
        c, s = math.cos(a), math.sin(a)
        return [xy(x+u*c+v*s, z-u*s+v*c)
                for u, v in ((-length/2, -width/2), (length/2, -width/2),
                             (length/2, width/2), (-length/2, width/2))]

    def car(box, color, weight, dashed=False, fill=None):
        points = poly(box)
        if fill:
            d.polygon(points, fill=fill)
        if dashed:
            for p, q in zip(points, points[1:] + points[:1]):
                dash(d, p, q, color, weight, 19)
        else:
            d.line(points + points[:1], width=weight, fill=color, joint="curve")

    # Metric grid in camera coordinates. Both panels use equal x/z scaling.
    for x in range(math.floor(cx-w/2/scale), math.ceil(cx+w/2/scale)+1):
        px = xy(x, 0)[0]
        d.line((px, 0, px, h), fill="#223447" if x % 5 == 0 else "#172535", width=2 if x % 5 == 0 else 1)
        if x % 5 == 0 and 100 < px < w - 55:
            text(d, (px, h-34), str(x), 27, MUTED, anchor="mm", mono=True)
    for z in range(math.floor(cz-h/2/scale), math.ceil(cz+h/2/scale)+1):
        py = xy(0, z)[1]
        d.line((0, py, w, py), fill="#223447" if z % 5 == 0 else "#172535", width=2 if z % 5 == 0 else 1)
        if z % 5 == 0 and 75 < py < h - 60:
            text(d, (28, py), str(z), 27, MUTED, mono=True)
    text(d, (28, 35), "z / m", 27, MUTED, mono=True)
    text(d, (w-25, h-35), "x / m", 27, MUTED, anchor="rm", mono=True)
    target = next((v for v in frame["gt"] if v["id"] == case["tid"]), None)
    active = next((v for v in row["views"] if v["id"] == old), None)
    lost = active is not None and active["state"] == "lost"
    mistake = case["results"][method]["status"] == "wrong" and active and (
        active["state"] == "confirmed" and frame["frame"] >= case["start"])
    color = RED if mistake else GOLD if lost else accent
    # Only show the E5 physical radius where a second pass is relevant.
    events = [e for e in row["events"] if e["id"] == old]
    if method == "E5" and active and (lost or any(e["event"] == "reactivated" for e in events)):
        xp, yp = xy(*(active["predicted"] or active["box"]))
        r = radius*scale
        d.ellipse((xp-r, yp-r, xp+r, yp+r), fill=(83, 232, 196, 10))
        for angle in range(0, 360, 5):
            d.arc((xp-r, yp-r, xp+r, yp+r), angle, angle+2.7, fill="#407E77", width=3)

    # Each visible path is formed from the saved filter states, without future frames.
    for v in row["views"]:
        box, tid = v["box"], v["id"]
        x, y = xy(*box)
        if not (-150 < x < w+150 and -150 < y < h+150):
            continue
        if tid != old:
            muted = v["state"] == "lost"
            car(box, "#526580" if muted else "#738BA7", 3, muted, "#26384A70")
    for obs in frame["dets"]:
        car(obs["box"], "#C2D2E5", 2)

    if old is not None:
        prior = None
        for fr in frames[max(0, idx-16):idx+1]:
            v = next((t for t in fr[method]["views"] if t["id"] == old), None)
            if not v:
                continue
            pos = xy(*v["box"])
            if prior:
                if v["state"] == "lost":
                    dash(d, prior, pos, GOLD, 5, 18)
                else:
                    d.line([prior, pos], fill=RED if mistake and fr["frame"] >= case["start"] else accent, width=6)
            prior = pos

    if active:
        car(active["box"], color, 6, lost, color+"34")
        px, py = xy(*active["box"])
        # Show the actual input row involved in a rejection or non-overlap recovery.
        for e in events:
            reject = e["reason"].startswith("ambiguous")
            if not reject and not (e["event"] == "reactivated" and e["reason"] == "motion"):
                continue
            obs = next((item for item in frame["dets"] if item["row"] == e["row"]), None)
            if obs:
                a = xy(*(active["predicted"] or active["box"]))
                b = xy(*obs["box"])
                choice = GOLD if reject else color
                dash(d, a, b, choice, 5, 18)
                dot(d, a, 7, choice)
                if reject:
                    for sign in (-1, 1):
                        d.line((b[0]-13, b[1]-sign*13, b[0]+13, b[1]+sign*13), fill=GOLD, width=6)
                else:
                    dot(d, b, 8, color)
    if target:
        gx, gy = xy(*target["box"])
        # Ground truth is an offline reference only, visible even under a matching observation.
        d.ellipse((gx-15, gy-15, gx+15, gy+15), fill=PLOT, outline=GT, width=5)
        dot(d, (gx, gy), 5, GT)

    def label(point, title, title_color, side=1):
        x, y = point
        length = int(d.textlength(title, font=font(34, True))) + 40
        hit = 104
        if x+side*(hit+length) > w-16 or x+side*(hit+length) < 16:
            side = -side
        a = x + side*hit
        b = min(h-95, max(70, y-95))
        d.line((x+side*20, y-10, a, b), fill=title_color, width=3)
        left = a if side == 1 else a-length
        d.rounded_rectangle((left, b-30, left+length, b+30), radius=11,
                            fill="#0D1926", outline=title_color, width=2)
        text(d, (left+length/2, b-2), title, 34, title_color, True, "mm")

    if active:
        label((px, py), f"ID {old}", color)
    if target and (not active or mistake) and frame["frame"] >= case["start"]:
        candidates = [v for v in row["views"] if v["row"] is not None and v["id"] != old
                      and math.dist(v["box"][:2], target["box"][:2]) < 1.0]
        marker = f"新 ID {candidates[0]['id']}" if len(candidates) == 1 else "原车"
        label((gx, gy), marker, GT, -1)
    return image.resize((PANEL_W, PLOT_H), Image.Resampling.LANCZOS)


def status(case, frame, method):
    t = frame["frame"]
    m = frame[method]
    old = m["old_id"]
    v = next((i for i in m["views"] if i["id"] == old), None)
    returned = case["start"] + case["gap"]
    result = case["results"][method]
    if any(e["id"] == old and e["reason"].startswith("ambiguous") for e in m["events"]):
        return "拒绝歧义", "同一检测有两条接近的候选轨迹", GOLD
    if t < case["start"]:
        return ("持续跟踪", "原车有检测框，轨迹随观测更新", SILVER) if v and v["state"] == "confirmed" else (
            "等待建轨", "尚未获得足够的连续检测", MUTED)
    if t < returned:
        if v and v["state"] == "confirmed":
            return "提前接回", "原车仍无检测，旧 ID 已接到旁车", RED
        return "仅有预测", f"目标检测已删除 {t-case['start']+1} 帧，保留旧轨迹", GOLD
    if result["status"] == "wrong" and t >= result["wrong_frame"]:
        return "错误复用", f"ID {old} 跟随旁车，原车由另一条轨迹接管", RED
    if result["status"] == "recovered" and t >= returned + result["wait"]:
        return "恢复成功", f"原车再次获得 ID {old}，等待 {result['wait']} 帧", MINT
    if result["status"] == "missed":
        return "未能恢复", "重现时重叠不足，原车获得新 ID", GOLD
    return "重现观察", "核对旧 ID 与原车的对应关系", SILVER


def render(case, number, idx, radius):
    frame = case["controlled"][idx]
    f = frame["frame"]
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(image)
    # A local geometric mark, echoing the measured / interpolated trajectory.
    d.line((53, 48, 64, 36, 78, 42, 92, 25), fill=MINT, width=4, joint="curve")
    for pt in [(53, 48), (64, 36), (78, 42), (92, 25)]:
        dot(d, pt, 4, MINT)
    text(d, (108, 37), "GapTrack3D", 26, WHITE, True)
    d.line((298, 25, 298, 54), fill=LINE, width=2)
    text(d, (320, 38), "连续漏检与轨迹恢复", 21, SILVER)
    src = "KITTI Tracking   /   真实序列 · 人工删框" if case["kind"] == "real" else "合成机制示例 · 非道路实测"
    text(d, (1552, 38), src, 19, SILVER, anchor="rm")
    d.line((48, 75, 1552, 75), fill=LINE)
    text(d, (48, 117), f"0{number} / 03", 25, MINT, True, mono=True)
    text(d, (183, 114), case["title"], 34, WHITE, True, max_width=820)
    text(d, (1552, 117), f"序列 {case['seq']}    ·    目标 {case['tid']}    ·    连续删框 {case['gap']} 帧", 20, SILVER, anchor="rm")
    for left, method, subtitle, accent in [(48, "E2", "延长轨迹保留期", BLUE),
                                             (810, "E5", "运动匹配与歧义拒绝", MINT)]:
        right = left + PANEL_W
        d.rounded_rectangle((left, 160, right, 702), radius=16, fill=PANEL, outline=LINE, width=2)
        text(d, (left+22, 189), method, 28, accent, True, mono=True)
        text(d, (left+80, 188), subtitle, 22, WHITE, True)
        text(d, (right-23, 188), f"原 ID  {frame[method]['old_id']}", 19, accent, True, "rm")
        image.paste(plot(case, idx, method, accent, radius), (left, 218))
        d.line((left, 217, right, 217), fill=LINE)
        d.line((left, 643, right, 643), fill=LINE)
        result, why, tone = status(case, frame, method)
        dot(d, (left+25, 673), 5, tone)
        text(d, (left+43, 672), result, 21, tone, True)
        text(d, (left+169, 672), why, 19, SILVER, max_width=PANEL_W-190)
    text(d, (48, 740), f"第 {f} 帧", 24, WHITE, True)
    t0, nt = case["first"], len(case["controlled"])
    x0, x1, y = 210, 1310, 742
    step = (x1-x0)/nt
    for k in range(nt):
        t = t0+k
        in_gap = case["start"] <= t < case["start"] + case["gap"]
        shade = (GOLD if in_gap else MINT) if t <= f else ("#684F37" if in_gap else "#34475C")
        d.rounded_rectangle((x0+k*step+2, y-5, x0+(k+1)*step-2, y+5), radius=3, fill=shade)
    dot(d, (x0+(idx+.5)*step, y), 10, WHITE)
    text(d, (1552, 740), ("缺口之前" if f < case["start"] else
          "连续删框" if f < case["start"]+case["gap"] else "原车重现"), 20,
          GOLD if case["start"] <= f < case["start"]+case["gap"] else MINT, True, "rm")
    text(d, (48, 792), case["note"], 23, WHITE, max_width=1500)
    d.line((48, 837, 1552, 837), fill=LINE)
    d.rectangle((49, 863, 75, 875), outline=SILVER, width=1)
    text(d, (86, 868), "检测框", 17, SILVER)
    d.line((196, 869, 231, 869), fill=MINT, width=3)
    text(d, (244, 868), "观测轨迹", 17, SILVER)
    dash(d, (363, 869), (403, 869), GOLD, 3)
    text(d, (413, 868), "暂失预测", 17, SILVER)
    d.ellipse((538, 862, 552, 876), outline=GT, width=2)
    dot(d, (545, 869), 2, GT)
    text(d, (563, 868), "原车真值（离线）", 17, SILVER)
    for angle in range(0, 360, 45):
        d.arc((753, 861, 769, 877), angle, angle+28, fill=MINT, width=2)
    text(d, (781, 868), f"E5 距离上限 {radius:g} m", 17, SILVER)
    text(d, (1552, 868), "KITTI  ·  PointRCNN / AB3DMOT    |    本地非商业研究", 17, MUTED, anchor="rm")
    return image


def duration(case, t):
    # Preserve every source frame. Hold the critical decision and the return in the same way
    # in both panels; no synthetic in-between target positions are introduced.
    holds = {case["first"]: .55, case["start"]-1: .35, case["start"]+case["gap"]-1: 1.10,
             case["start"]+case["gap"]: 1.25, case["last"]: .75}
    return round(FPS*(.35 + holds.get(t, 0.)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=WORK / "demo_data.json")
    parser.add_argument("--output", type=Path, default=PROJECT.parent / "GapTrack3D_demo.mp4")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    cases = data["cases"][:3]
    if len(cases) != 3:
        raise ValueError("The reel requires three cases")
    with Movie(args.output) as movie:
        for i, case in enumerate(cases, 1):
            frames = case["controlled"]
            if not frames or [f["frame"] for f in frames] != list(range(case["first"], case["last"]+1)):
                raise ValueError("Each case needs a contiguous controlled frame timeline")
            for idx, frame in enumerate(frames):
                image = render(case, i, idx, data["config"]["distance_max"])
                movie.write(image, repeat=duration(case, frame["frame"]))
            print(f"{i}/3 sequence {case['seq']}, {len(frames)} source frames", flush=True)
    print(f"{args.output.name} | {WIDTH}x{HEIGHT} | {movie.count} frames at {FPS} fps | "
          f"{movie.count/FPS:.2f} s | {args.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
