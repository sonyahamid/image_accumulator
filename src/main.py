import argparse
import copy
import os
import re
import sys
import time

import cv2
import numpy as np

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")
CLIP_EXTS = VIDEO_EXTS

_v = np.arange(256, dtype=np.float32) / 255.0
SRGB_TO_LIN = np.where(_v <= 0.04045, _v / 12.92, ((_v + 0.055) / 1.055) ** 2.4).astype(np.float32)
LUMA_BGR = np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)


def lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def soft_clip(x, knee=0.85):
    """Identity below the knee, smooth roll-off to 1.0 above it."""
    x = np.maximum(x, 0.0)
    out = x.copy()
    over = x > knee
    r = 1.0 - knee
    out[over] = knee + r * (1.0 - np.exp(-(x[over] - knee) / r))
    return out


def to_display_u8(lin, ev=0.0):
    return (lin_to_srgb(soft_clip(lin * (2.0 ** ev))) * 255.0 + 0.5).astype(np.uint8)


def big_blur(img, sigma):
    if sigma < 0.5:
        return img
    if sigma < 3.0:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    k = max(1, int(sigma / 2.5))
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(2, w // k), max(2, h // k)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


_RING_CACHE = {}
_VIGNETTE_CACHE = {}


def ring_kernel(radius):
    if radius in _RING_CACHE:
        return _RING_CACHE[radius]
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float32)
    r = np.sqrt(xx * xx + yy * yy)
    k = np.zeros_like(r)
    n_rings = 8
    for n in range(1, n_rings + 1):
        rn = radius * np.sqrt(n / n_rings)
        k += (1.0 / n) * np.exp(-((r - rn) ** 2) / (2 * 1.0 ** 2))
    k /= k.sum()
    _RING_CACHE[radius] = k
    return k


def vignette_map(h, w):
    key = (h, w)
    if key not in _VIGNETTE_CACHE:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dx, dy = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
        _VIGNETTE_CACHE[key] = ((dx * dx + dy * dy) / 2.0)[..., None]  
    return _VIGNETTE_CACHE[key]


def warp_scale(ch, scale, w, h):
    if abs(scale - 1.0) < 1e-4:
        return ch
    M = np.float32([[scale, 0, (1 - scale) * w / 2], [0, scale, (1 - scale) * h / 2]])
    return cv2.warpAffine(ch, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def dispersed(ch, scale, spread, taps, w, h):
    if spread < 1e-4 or taps < 2:
        return warp_scale(ch, scale, w, h)
    acc = np.zeros_like(ch)
    for t in np.linspace(-spread, spread, taps):
        acc += warp_scale(ch, scale + float(t), w, h)
    return acc / taps


def zone_plate(lin, a):
    s = float(a.zone_plate)
    ca, haze = float(a.chroma), float(a.haze)
    desat, contrast, vig = float(a.desaturate), float(a.contrast), float(a.vignette)
    if s <= 0 and ca <= 0 and haze <= 0 and desat <= 0 and abs(contrast - 1) < 1e-3 and vig <= 0:
        return lin
    h, w = lin.shape[:2]

    sigma = s * 0.02 * w
    focus = float(a.chroma_focus)
    soft = np.empty_like(lin)
    core = np.empty_like(lin)
    chan_scale = (1.0 + ca, 1.0, 1.0 - ca)       
    chan_blur = (1.6, 0.9, 1.2)                
    for c in range(3):
        mult = 1.0 + focus * (chan_blur[c] - 1.0)
        ch = dispersed(np.ascontiguousarray(lin[..., c]), chan_scale[c], 0.5 * ca,
                       int(a.chroma_taps), w, h)
        soft[..., c] = big_blur(ch, sigma * mult) if sigma > 0.5 else ch
        core[..., c] = big_blur(ch, sigma * mult * 0.25) if sigma > 0.5 else ch 
    if s > 0:
        soft = 0.7 * soft + 0.3 * core  

    out = soft
    if s > 0:
        veil = big_blur(soft, 0.07 * w)
        mid = big_blur(soft, 0.015 * w)
        ghost_scales = (1.05, 0.95, 1.12, 0.90)
        w_veil = min(0.40, 0.30 * s)
        w_ghost = min(0.06, 0.05 * s)
        out = (1.0 - w_veil - len(ghost_scales) * w_ghost) * soft + w_veil * veil
        for sc in ghost_scales:                         
            for c in range(3):
                gs = sc * (1.0 + 1.5 * (chan_scale[c] - 1.0))
                out[..., c] += w_ghost * warp_scale(np.ascontiguousarray(mid[..., c]), gs, w, h)

        hi = np.maximum(0.5 * (soft + core) - 0.45, 0.0)
        if a.bloom > 0:
            out += a.bloom * min(s, 1.5) * 1.2 * big_blur(hi, 0.03 * w)
        if a.rings > 0:
            sw = 256
            sh = max(8, int(h * sw / w))
            small = cv2.resize(hi, (sw, sh), interpolation=cv2.INTER_AREA)
            halo = cv2.filter2D(small, -1, ring_kernel(int(0.22 * sw)), borderType=cv2.BORDER_REFLECT)
            out += a.rings * min(s, 1.5) * 3.0 * cv2.resize(halo, (w, h), interpolation=cv2.INTER_LINEAR)

    if vig > 0:
        out = out * (1.0 - vig * vignette_map(h, w))

    if haze > 0:
        base = veil if s > 0 else big_blur(out, 0.07 * w)
        out = out * (1.0 - haze) + haze * (base * 0.6 + 0.06)

    if desat > 0:
        grey = (out @ LUMA_BGR)[..., None]
        out = out * (1.0 - desat) + grey * desat

    if abs(contrast - 1.0) > 1e-3:
        g = np.power(np.maximum(out, 0.0), 1 / 2.2)
        g = 0.45 + (g - 0.45) * contrast
        out = np.power(np.maximum(g, 0.0), 2.2)
    return out


class Stabilizer:
    MIN_SHIFT_PX = 0.25

    def __init__(self, ref_bgr):
        self.orb = cv2.ORB_create(2000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        self.ref_kp, self.ref_des = self.orb.detectAndCompute(gray, None)
        h, w = ref_bgr.shape[:2]
        self.size = (w, h)
        self.corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        self.last = np.eye(2, 3, dtype=np.float64)

    def _estimate(self, bgr):
        if self.ref_des is None:
            return self.last
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)
        if des is None or len(kp) < 8:
            return self.last
        matches = sorted(self.bf.match(des, self.ref_des), key=lambda m: m.distance)[:400]
        if len(matches) < 8:
            return self.last
        src = np.float32([kp[m.queryIdx].pt for m in matches])
        dst = np.float32([self.ref_kp[m.trainIdx].pt for m in matches])
        M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if M is None:
            return self.last
        self.last = M
        return M

    def _disp(self, M):
        moved = cv2.transform(self.corners[None], M)[0] - self.corners
        return float(np.linalg.norm(moved, axis=1).max())

    def align(self, bgr, lin, strength, want_mask):
        M = self._estimate(bgr)
        full_shift = self._disp(M)
        Mp = (1.0 - strength) * np.eye(2, 3) + strength * M
        if self._disp(Mp) < self.MIN_SHIFT_PX:
            return lin, full_shift, None
        w, h = self.size
        if want_mask:
            out = cv2.warpAffine(lin, Mp, self.size, flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            m = cv2.warpAffine(np.ones((h, w), np.float32), Mp, self.size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            return out, full_shift, (m > 0.999).astype(np.float32)[..., None]
        out = cv2.warpAffine(lin, Mp, self.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return out, full_shift, None


class Processor:
    def __init__(self, args, use_mask=False):
        self.args = args
        self.align_s = args.align
        self.use_mask = use_mask
        self.stab = None
        self.ref_med = None
        self.shifts = []
        self.last_valid = None  

    def __call__(self, bgr):
        a = self.args
        lin = SRGB_TO_LIN[bgr]
        self.last_valid = None

        if a.auto_exposure:
            med = float(np.median(lin[::8, ::8] @ LUMA_BGR))
            if self.ref_med is None:
                self.ref_med = med
            elif med > 1e-4 and self.ref_med > 1e-4:
                g = float(np.clip(self.ref_med / med, 0.5, 2.0))
                if abs(g - 1.0) > 0.01:
                    lin *= g

        lin = zone_plate(lin, a)

        if self.align_s > 0:
            if self.stab is None:
                self.stab = Stabilizer(bgr)        
                self.shifts.append(0.0)
            else:
                lin, s, self.last_valid = self.stab.align(bgr, lin, self.align_s, self.use_mask)
                self.shifts.append(s)
        return lin

    def report(self):
        if len(self.shifts) < 2:
            return
        s = np.array(self.shifts[1:])
        print(f"Camera motion: median {np.median(s):.1f}px, max {s.max():.1f}px "
              f"(alignment strength {self.align_s:.2f})")

class VideoInfo:
    def __init__(self, args):
        self.path = args.input
        cap = cv2.VideoCapture(args.input)
        if not cap.isOpened():
            sys.exit(f"Error: could not open video '{args.input}'")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        self.scale = args.scale
        self.crop = (0, 0, w, h)
        asp = args.aspect.strip().lower()
        if asp in ("", "none", "off"):
            self.out_w = max(2, int(w * self.scale) // 2 * 2)    
            self.out_h = max(2, int(h * self.scale) // 2 * 2)
        else:
            try:
                aw, ah = (int(v) for v in asp.replace("x", ":").split(":"))
                assert aw > 0 and ah > 0
            except (ValueError, AssertionError):
                sys.exit("Error: --aspect must look like 3:4 (or 'none').")
            if w * ah >= h * aw:                  
                cw, ch = max(2, h * aw // ah), h
            else:                                  
                cw, ch = w, max(2, w * ah // aw)
            x0 = int((w - cw) * args.crop_x)
            y0 = int((h - ch) * args.crop_y)
            self.crop = (x0, y0, cw, ch)
            unit = 2 * aw                         
            self.out_w = max(unit, int(cw * self.scale) // unit * unit)
            self.out_h = self.out_w * ah // aw
        self.start = max(0, int(round(args.start * self.fps)))
        end = int(round(args.end * self.fps)) if args.end > 0 else total
        if total > 0:
            end = min(end, total)
        if end <= 0:
            sys.exit("Error: could not read the video length; pass --end <seconds>.")
        if end <= self.start:
            sys.exit("Error: --end must come after --start.")
        self.end = end
        self.n_range = end - self.start
        print(f"Video: {w}x{h} @ {self.fps:.2f} fps | frames {self.start}-{self.end} "
              f"({self.n_range / self.fps:.1f}s) -> working at {self.out_w}x{self.out_h}")


def iter_frames(info, step, processor):
    cap = cv2.VideoCapture(info.path)
    if info.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, info.start)
    try:
        for i in range(info.n_range):
            if i % step:
                if not cap.grab():
                    break
                continue
            ok, f = cap.read()
            if not ok:
                break
            x0, y0, cw, ch = info.crop
            if (cw, ch) != (f.shape[1], f.shape[0]):
                f = f[y0:y0 + ch, x0:x0 + cw]
            if (f.shape[1], f.shape[0]) != (info.out_w, info.out_h):
                f = cv2.resize(f, (info.out_w, info.out_h), interpolation=cv2.INTER_AREA)
            yield processor(f)
    finally:
        cap.release()


def probe_scene_brightness(info):
    cap = cv2.VideoCapture(info.path)
    vals = []
    for k in range(8):
        cap.set(cv2.CAP_PROP_POS_FRAMES, info.start + int((k + 0.5) * info.n_range / 8))
        ok, f = cap.read()
        if ok:
            vals.append(float(np.median(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))))
    cap.release()
    return float(np.median(vals)) if vals else 128.0

class Emitter:
    def __init__(self, args, expected_frames, size):
        self.preview = args.preview
        self.video_path = args.build_video
        self.ev = args.exposure
        self.fps = args.video_fps
        self.hold = args.video_hold if args.video_style == "grow" else 0.0
        self.expected = max(expected_frames, 1)
        self.target = max(2, int(args.video_seconds * self.fps)) if self.video_path else 0
        self.every = max(1, self.expected // 200)
        self.size = size
        self.writer = None
        self.emitted = 0
        self.stop = False

    def _open_writer(self):
        self.writer = cv2.VideoWriter(self.video_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                      self.fps, self.size)
        if not self.writer.isOpened():
            print(f"\n(could not create {self.video_path}; skipping video)")
            self.video_path, self.writer = "", None

    def maybe(self, n, make_linear):
        idx = int(n * self.target / self.expected) if self.video_path else 0
        want_video = bool(self.video_path) and idx > self.emitted
        want_preview = self.preview and n % self.every == 0
        if not (want_video or want_preview):
            return
        img = to_display_u8(make_linear(), self.ev)

        if want_video:
            if self.writer is None:
                self._open_writer()
            if self.writer is not None:
                for _ in range(idx - self.emitted):
                    self.writer.write(img)
                self.emitted = idx

        if want_preview:
            try:
                show = img
                if img.shape[1] > 1280 or img.shape[0] > 900:
                    s = min(1280 / img.shape[1], 900 / img.shape[0])
                    show = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                cv2.imshow("Exposure building - press q to stop", show)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    self.stop = True
            except cv2.error:
                print("\n(preview window not available here; continuing without it)")
                self.preview = False

    def close(self, final_linear=None):
        if self.writer is not None:
            if final_linear is not None and self.hold > 0:
                img = to_display_u8(final_linear, self.ev)
                for _ in range(int(self.hold * self.fps)):
                    self.writer.write(img)
            self.writer.release()
            print(f"Saved timelapse video: {self.video_path}")
        if self.preview:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


def progress(n, expected, t0):
    if n % 5:
        return
    el = time.time() - t0
    pct = 100.0 * n / max(expected, 1)
    eta = el / n * max(expected - n, 0)
    print(f"\r  {n}/{expected} frames ({pct:5.1f}%)  ETA {eta:5.1f}s ", end="", flush=True)

def estimate_background(info, args):
    frame_bytes = info.out_w * info.out_h * 3 * 2
    n = int(min(args.bg_samples, max(9, (args.max_ram_mb * 1_000_000) // frame_bytes), info.n_range))
    step = max(1, info.n_range // max(n, 1))
    print(f"Estimating static scene from {n} sampled frames (every {step}th)...")

    proc = Processor(args, use_mask=False)
    stack = np.empty((n, info.out_h, info.out_w, 3), dtype=np.uint16)
    k = 0
    for lin in iter_frames(info, step, proc):
        if k >= n:
            break
        stack[k] = np.clip(lin * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        k += 1
    if k < 3:
        sys.exit("Error: too few frames to build a scene estimate; use a longer clip.")

    bg = np.empty((info.out_h, info.out_w, 3), dtype=np.float32)
    band = max(1, 6_000_000 // (k * info.out_w * 3))
    for y in range(0, info.out_h, band):
        bg[y:y + band] = np.median(stack[:k, y:y + band], axis=0) / 65535.0
    del stack
    return bg, proc


def combine(mean, screen_mean, bias):
    return (1.0 - bias) * mean + bias * screen_mean

def run_motion_blur(info, args):
    expected = info.n_range // args.step
    proc = Processor(args, use_mask=not args.no_shards)
    emitter = Emitter(args, expected, (info.out_w, info.out_h))
    shape = (info.out_h, info.out_w, 3)

    total = np.zeros(shape, np.float32)    
    logsum = np.zeros(shape, np.float32)   
    wsum = np.zeros((info.out_h, info.out_w, 1), np.float32)

    rolling = bool(emitter.video_path) and args.video_style == "rolling"
    window = args.window or max(2, expected // 6)
    alpha = 1.0 / window
    ema = {"m": None, "l": None}

    def final():
        ws = np.maximum(wsum, 1e-6)
        return combine(total / ws, 1.0 - np.exp(logsum / ws), args.bias)

    def current():
        if rolling:
            return combine(ema["m"], 1.0 - np.exp(ema["l"]), args.bias)
        return final()

    n, t0 = 0, time.time()
    try:
        for lin in iter_frames(info, args.step, proc):
            x = np.minimum(lin, 0.999)
            lg = np.log(1.0 - x)
            w = proc.last_valid
            if w is None:
                total += x
                logsum += lg
                wsum += 1.0
            else:
                total += x * w
                logsum += lg * w
                wsum += w
            if rolling:
                if ema["m"] is None:
                    ema["m"], ema["l"] = x.copy(), lg.copy()
                else:
                    ww = 1.0 if w is None else w
                    ema["m"] += alpha * ww * (x - ema["m"])
                    ema["l"] += alpha * ww * (lg - ema["l"])
            n += 1
            progress(n, expected, t0)
            emitter.maybe(n, current)
            if emitter.stop:
                break
    except KeyboardInterrupt:
        print("\nStopped early - using the exposure so far.")
    print()
    if n == 0:
        sys.exit("Error: no frames were read.")
    result = final()
    emitter.close(result)
    proc.report()
    print(f"Accumulated {n} frames in {time.time() - t0:.1f}s")
    return result


def run_remove_moving(info, args):
    bg, proc = estimate_background(info, args)
    proc.report()
    return bg


def run_light_trails(info, args):
    bg, _ = estimate_background(info, args)
    if args.video_style == "rolling" and args.build_video:
        print("Note: rolling timelapse is only for motion-blur mode; using a growing build-up.")
        args.video_style = "grow"

    expected = info.n_range // args.step
    proc = Processor(args, use_mask=False)
    emitter = Emitter(args, expected, (info.out_w, info.out_h))
    trails = np.zeros_like(bg)
    n, t0 = 0, time.time()
    additive = args.trail_style == "additive"
    try:
        for lin in iter_frames(info, args.step, proc):
            excess = lin - bg
            excess -= args.noise_floor
            np.maximum(excess, 0.0, out=excess)
            if additive:
                trails += excess
            else:
                np.maximum(trails, excess, out=trails)
            n += 1
            progress(n, expected, t0)
            emitter.maybe(n, lambda: bg + trails * args.trail_gain)
            if emitter.stop:
                break
    except KeyboardInterrupt:
        print("\nStopped early - using the exposure so far.")
    print()
    if n == 0:
        sys.exit("Error: no frames were read.")

    trails *= args.trail_gain
    if args.auto_gain and additive:
        tl = trails @ LUMA_BGR
        mask = tl > 0.02
        if mask.mean() > 1e-4:
            p = float(np.percentile(tl[mask], 99.5))
            if p > 1.0:
                trails /= p
                print(f"Auto exposure: scaled accumulated light by {1.0 / p:.3f} to avoid clipping")
    result = bg + trails
    emitter.close(result)
    proc.report()
    print(f"Accumulated {n} frames in {time.time() - t0:.1f}s")
    return result

def save(result, args):
    enc = lin_to_srgb(soft_clip(result * (2.0 ** args.exposure)))
    out_path = args.output
    if args.bit16:
        if not out_path.lower().endswith((".png", ".tif", ".tiff")):
            out_path = os.path.splitext(out_path)[0] + ".png"
            print(f"Note: 16-bit needs PNG/TIFF; writing {out_path}")
        out = (enc * 65535.0 + 0.5).astype(np.uint16)
    else:
        out = (enc * 255.0 + 0.5).astype(np.uint8)
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if out_path.lower().endswith((".jpg", ".jpeg")) else []
    if not cv2.imwrite(out_path, out, params):
        sys.exit(f"Error: could not write '{out_path}'")
    print(f"Saved: {out_path}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Spectre-style long exposure / timelapse accumulation from a video.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Output can be an image (png/jpg/tif) or a video (mp4/mov) - see docstring.",
    )
    p.add_argument("input", help="input video, OR a folder of videos to process and stitch together")
    p.add_argument("output", help="output image (png/jpg/tif) or video (mp4/mov); a video if input is a folder")
    p.add_argument("--mode", choices=["auto", "light-trails", "motion-blur", "remove-moving"],
                   default="auto", help="default: auto scene detection")

    g = p.add_argument_group("zone-plate look (applied to every frame)")
    g.add_argument("--zone-plate", type=float, default=1.0, help="blur / ghost / veil strength 0-1.5 (0 = off)")
    g.add_argument("--chroma", type=float, default=0.045,
                   help="chromatic aberration: blue/red size difference, 0-0.08 (0 = off)")
    g.add_argument("--chroma-focus", type=float, default=1.0,
                   help="how differently red/green/blue are defocused (magenta haze), 0-2")
    g.add_argument("--chroma-taps", type=int, default=5,
                   help="smoothness of the colour smear (1 = three hard copies, 5 = smooth; higher = slower)")
    g.add_argument("--haze", type=float, default=0.35, help="lifted blacks / veiling flare 0-1")
    g.add_argument("--bloom", type=float, default=1.0, help="glow on highlights 0-2")
    g.add_argument("--rings", type=float, default=0.8, help="concentric ring halos on highlights 0-2")
    g.add_argument("--vignette", type=float, default=0.25, help="edge darkening 0-1")
    g.add_argument("--desaturate", type=float, default=0.2, help="colour drained toward grey, 0-1")
    g.add_argument("--contrast", type=float, default=0.8, help="1 = unchanged, lower = flatter")
    g.add_argument("--aspect", default="3:4", help="crop to this width:height ratio (default 3:4 portrait; 'none' = keep)")
    g.add_argument("--crop-x", type=float, default=0.5, help="crop position 0-1 if width is cropped (0.5 = centre)")
    g.add_argument("--crop-y", type=float, default=0.5, help="crop position 0-1 if height is cropped (0.5 = centre)")

    g = p.add_argument_group("accumulation")
    g.add_argument("--bias", type=float, default=0.5,
                   help="motion-blur: 0 = plain average, 1 = light wins (washes out darks)")
    g.add_argument("--align", type=float, default=0.4,
                   help="0 = no stabilisation, 1 = locked to first frame; middle keeps layered shards")
    g.add_argument("--no-shards", action="store_true",
                   help="fill the edges of shifted frames instead of showing hard layer edges")
    g.add_argument("--no-auto-exposure", dest="auto_exposure", action="store_false",
                   help="don't compensate frame-to-frame brightness changes")
    g.add_argument("--exposure", type=float, default=0.0, help="final exposure compensation (EV stops)")

    g = p.add_argument_group("light trails (night footage)")
    g.add_argument("--trail-style", choices=["additive", "peak"], default="additive")
    g.add_argument("--trail-gain", type=float, default=1.0)
    g.add_argument("--noise-floor", type=float, default=0.01)
    g.add_argument("--no-auto-gain", dest="auto_gain", action="store_false")

    g = p.add_argument_group("timelapse video")
    g.add_argument("--video", "--build-video", dest="build_video", default="",
                   help="also save the build-up as a video, e.g. build.mp4")
    g.add_argument("--video-seconds", type=float, default=6.0, help="length of each timelapse (default 6s; lower = faster)")
    g.add_argument("--video-fps", type=float, default=30.0)
    g.add_argument("--video-style", choices=["grow", "rolling"], default="grow",
                   help="grow = exposure accumulates from nothing; rolling = moving long-exposure window")
    g.add_argument("--window", type=int, default=0, help="rolling window length in frames (0 = auto)")
    g.add_argument("--video-hold", type=float, default=1.0, help="seconds to hold the final image (grow)")

    g = p.add_argument_group("range / speed")
    g.add_argument("--start", type=float, default=0.0)
    g.add_argument("--end", type=float, default=0.0, help="0 = end of video")
    g.add_argument("--step", type=int, default=1, help="use every Nth frame")
    g.add_argument("--scale", type=float, default=1.0, help="resize factor, e.g. 0.5 for speed")
    g.add_argument("--bg-samples", type=int, default=48)
    g.add_argument("--max-ram-mb", type=int, default=1500)
    g.add_argument("--preview", action="store_true", help="watch it build live (q = stop early)")
    g.add_argument("--16bit", dest="bit16", action="store_true")

    a = p.parse_args()
    if a.step < 1:
        p.error("--step must be >= 1")
    if not 0.0 < a.scale <= 1.0:
        p.error("--scale must be in (0, 1]")
    if not 0.0 <= a.align <= 1.0 or not 0.0 <= a.bias <= 1.0:
        p.error("--align and --bias must be between 0 and 1")
    a.batch = os.path.isdir(a.input)
    if a.batch:
        if not a.output.lower().endswith(VIDEO_EXTS):
            p.error("when the input is a folder, the output must be a video, e.g. stitched.mp4")
        a.stitch_out = a.output
    elif a.output.lower().endswith(VIDEO_EXTS):        # output is a video: also save a final still
        a.build_video = a.output
        a.output = os.path.splitext(a.output)[0] + "_final.png"
    return a


def process_clip(args):
    if not os.path.exists(args.input):
        sys.exit(f"Error: '{args.input}' not found.")
    info = VideoInfo(args)

    mode = args.mode
    if mode == "auto":
        grey = probe_scene_brightness(info)
        mode = "light-trails" if grey < 70 else "motion-blur"
        print(f"Auto scene detection: median brightness {grey:.0f}/255 -> {mode}")

    if mode == "light-trails":
        result = run_light_trails(info, args)
    elif mode == "motion-blur":
        result = run_motion_blur(info, args)
    else:
        result = run_remove_moving(info, args)
    save(result, args)


def natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def stitch(paths, out_path, fps):
    writer, size, total = None, None, 0
    for path in paths:
        cap = cv2.VideoCapture(path)
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if writer is None:
                size = (f.shape[1], f.shape[0])
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                if not writer.isOpened():
                    sys.exit(f"Error: could not create '{out_path}'")
            if (f.shape[1], f.shape[0]) != size:
                f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
            writer.write(f)
            total += 1
        cap.release()
    if writer is None:
        sys.exit("Error: nothing to stitch.")
    writer.release()
    print(f"Stitched {len(paths)} clips -> {out_path} ({total} frames, {total / fps:.1f}s)")


def run_batch(args):
    names = sorted((n for n in os.listdir(args.input)
                    if n.lower().endswith(CLIP_EXTS) and not n.startswith(".")), key=natural_key)
    if not names:
        sys.exit(f"Error: no video files ({', '.join(CLIP_EXTS)}) found in '{args.input}'.")
    clips_dir = os.path.splitext(args.stitch_out)[0] + "_clips"
    os.makedirs(clips_dir, exist_ok=True)
    print(f"Found {len(names)} videos in '{args.input}': {', '.join(names)}")

    done, skipped = [], []
    for i, name in enumerate(names, 1):
        print(f"\n=== [{i}/{len(names)}] {name} ===")
        a = copy.copy(args)
        a.input = os.path.join(args.input, name)
        stem = os.path.splitext(name)[0]
        a.output = os.path.join(clips_dir, stem + "_final.png")
        a.build_video = os.path.join(clips_dir, stem + ".mp4")
        try:
            process_clip(a)
        except SystemExit as e:                  
            print(f"Skipping {name}: {e.code}")
            skipped.append(name)
            continue
        if os.path.exists(a.build_video):
            done.append(a.build_video)
        else:
            skipped.append(name)

    if not done:
        sys.exit("Error: no clips were processed successfully.")
    print("\n=== Stitching ===")
    stitch(done, args.stitch_out, args.video_fps)
    print(f"Per-clip videos and final stills are in: {clips_dir}")
    if skipped:
        print(f"Skipped: {', '.join(skipped)}")


def main():
    args = parse_args()
    if args.batch:
        run_batch(args)
    else:
        process_clip(args)


if __name__ == "__main__":
    main()