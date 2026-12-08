import argparse
import sys
import time

import cv2
import numpy as np

# color
_v = np.arange(256, dtype=np.float32) / 255.0
SRGB_TO_LIN = np.where(_v <= 0.04045, _v / 12.92, ((_v + 0.055) / 1.055) ** 2.4).astype(np.float32)
LUMA_BGR = np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)


def lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def soft_clip(x, knee=0.85):
    x = np.maximum(x, 0.0)
    out = x.copy()
    over = x > knee
    r = 1.0 - knee
    out[over] = knee + r * (1.0 - np.exp(-(x[over] - knee) / r))
    return out


def to_display_u8(lin, ev=0.0):
    return (lin_to_srgb(soft_clip(lin * (2.0 ** ev))) * 255.0 + 0.5).astype(np.uint8)


# stabilization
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

    def align(self, bgr, lin):
        M = self._estimate(bgr)
        moved = cv2.transform(self.corners[None], M)[0] - self.corners
        shift = float(np.linalg.norm(moved, axis=1).max())
        if shift < self.MIN_SHIFT_PX:
            return lin, shift
        out = cv2.warpAffine(lin, M, self.size, flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)
        return out, shift


# pipeline
class Processor:
    def __init__(self, args):
        self.use_stab = args.stabilize
        self.auto_exp = args.auto_exposure
        self.stab = None
        self.ref_med = None
        self.shifts = []

    def __call__(self, bgr):
        lin = SRGB_TO_LIN[bgr]

        if self.use_stab:
            if self.stab is None:
                self.stab = Stabilizer(bgr)  # first frame is the reference
                self.shifts.append(0.0)
            else:
                lin, s = self.stab.align(bgr, lin)
                self.shifts.append(s)

        if self.auto_exp:
            med = float(np.median(lin[::8, ::8] @ LUMA_BGR))
            if self.ref_med is None:
                self.ref_med = med
            elif med > 1e-4 and self.ref_med > 1e-4:
                g = float(np.clip(self.ref_med / med, 0.5, 2.0))
                if abs(g - 1.0) > 0.01:
                    lin *= g
        return lin

    def stability_report(self):
        if not self.use_stab or len(self.shifts) < 2:
            return
        s = np.array(self.shifts[1:])
        med, mx = float(np.median(s)), float(s.max())
        label = "STABLE" if med < 1.0 else ("OK" if med < 4.0 else "SHAKY")
        print(f"Stability: {label} (median shift {med:.2f}px, max {mx:.2f}px)")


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
        self.out_w, self.out_h = max(2, int(w * self.scale)), max(2, int(h * self.scale))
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
        print(f"Video: {w}x{h} @ {self.fps:.2f} fps | using frames {self.start}-{self.end} "
              f"({self.n_range / self.fps:.1f}s) at {self.out_w}x{self.out_h}")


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
            if info.scale != 1.0:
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


# live preview
class Emitter:
    def __init__(self, args, expected_frames, size):
        self.preview = args.preview
        self.video_path = args.build_video
        self.ev = args.exposure
        self.every = max(1, expected_frames // 200)
        self.size = size
        self.writer = None
        self.stop = False

    @property
    def active(self):
        return self.preview or bool(self.video_path)

    def maybe(self, n, make_linear):
        if not self.active or n % self.every:
            return
        img = to_display_u8(make_linear(), self.ev)

        if self.video_path:
            if self.writer is None:
                self.writer = cv2.VideoWriter(self.video_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                              30.0, self.size)
            self.writer.write(img)

        if self.preview:
            try:
                show = img
                if img.shape[1] > 1280:
                    s = 1280 / img.shape[1]
                    show = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                cv2.imshow("Exposure building - press q to stop", show)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    self.stop = True
            except cv2.error:
                print("\n(preview window not available here; continuing without it)")
                self.preview = False

    def close(self):
        if self.writer is not None:
            self.writer.release()
            print(f"Saved build-up video: {self.video_path}")
        if self.preview:
            cv2.destroyAllWindows()


def progress(n, expected, t0):
    if n % 10:
        return
    el = time.time() - t0
    pct = 100.0 * n / max(expected, 1)
    eta = el / n * max(expected - n, 0)
    print(f"\r  {n}/{expected} frames ({pct:5.1f}%)  ETA {eta:5.1f}s ", end="", flush=True)


# static 
def estimate_background(info, args):
    frame_bytes = info.out_w * info.out_h * 3 * 2
    n = int(min(args.bg_samples, max(9, (args.max_ram_mb * 1_000_000) // frame_bytes), info.n_range))
    step = max(1, info.n_range // max(n, 1))
    print(f"Estimating static scene from {n} sampled frames (every {step}th)...")

    proc = Processor(args)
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


# modes
def run_motion_blur(info, args):
    expected = info.n_range // args.step
    proc, emitter = Processor(args), Emitter(args, expected, (info.out_w, info.out_h))
    total = np.zeros((info.out_h, info.out_w, 3), dtype=np.float32)
    n, t0 = 0, time.time()
    try:
        for lin in iter_frames(info, args.step, proc):
            total += lin
            n += 1
            progress(n, expected, t0)
            emitter.maybe(n, lambda: total / n)
            if emitter.stop:
                break
    except KeyboardInterrupt:
        print("\nStopped early - using the exposure so far.")
    print()
    emitter.close()
    proc.stability_report()
    if n == 0:
        sys.exit("Error: no frames were read.")
    print(f"Merged {n} frames in {time.time() - t0:.1f}s")
    return total / n


def run_remove_moving(info, args):
    bg, proc = estimate_background(info, args)
    proc.stability_report()
    return bg


def run_light_trails(info, args):
    bg, _ = estimate_background(info, args)

    expected = info.n_range // args.step
    proc, emitter = Processor(args), Emitter(args, expected, (info.out_w, info.out_h))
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
    emitter.close()
    proc.stability_report()
    if n == 0:
        sys.exit("Error: no frames were read.")
    print(f"Accumulated {n} frames in {time.time() - t0:.1f}s")

    trails *= args.trail_gain
    if args.auto_gain and additive:
        tl = trails @ LUMA_BGR
        mask = tl > 0.02
        if mask.mean() > 1e-4:
            p = float(np.percentile(tl[mask], 99.5))
            if p > 1.0:
                trails /= p
                print(f"Auto exposure: scaled accumulated light by {1.0 / p:.3f} to avoid clipping")

    return bg + trails

def save(result, args):
    img = soft_clip(result * (2.0 ** args.exposure))
    enc = lin_to_srgb(img)
    out_path = args.output
    if args.bit16:
        if not out_path.lower().endswith((".png", ".tif", ".tiff")):
            out_path = out_path.rsplit(".", 1)[0] + ".png"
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
        description="Spectre-style long exposure / light trails from a video.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("input", help="input video (mp4, mov, avi, mkv...)")
    p.add_argument("output", help="output image (png, jpg, tif...)")

    p.add_argument("--mode", choices=["auto", "light-trails", "motion-blur", "remove-moving"],
                   default="auto", help="processing mode (default: auto scene detection)")

    g = p.add_argument_group("light trails")
    g.add_argument("--trail-style", choices=["additive", "peak"], default="additive",
                   help="additive = sum the light (Spectre-like); peak = brightest value only")
    g.add_argument("--trail-gain", type=float, default=1.0, help="strength of the trails")
    g.add_argument("--noise-floor", type=float, default=0.01,
                   help="ignore light brighter than the scene by less than this (linear, default 0.01)")
    g.add_argument("--no-auto-gain", dest="auto_gain", action="store_false",
                   help="don't scale back summed light that would clip")

    g = p.add_argument_group("stabilisation / exposure")
    g.add_argument("--no-stabilize", dest="stabilize", action="store_false",
                   help="don't align frames (use for tripod footage you trust)")
    g.add_argument("--no-auto-exposure", dest="auto_exposure", action="store_false",
                   help="don't compensate frame-to-frame brightness changes")
    g.add_argument("--exposure", type=float, default=0.0, help="final exposure compensation in stops (EV)")

    g = p.add_argument_group("range / speed")
    g.add_argument("--start", type=float, default=0.0, help="start time (s)")
    g.add_argument("--end", type=float, default=0.0, help="end time (s), 0 = end of video")
    g.add_argument("--step", type=int, default=1, help="use every Nth frame (gaps appear in trails if >1)")
    g.add_argument("--scale", type=float, default=1.0, help="resize factor, e.g. 0.5")
    g.add_argument("--bg-samples", type=int, default=48, help="frames sampled for the static-scene estimate")
    g.add_argument("--max-ram-mb", type=int, default=1500, help="memory budget for the scene estimate")

    g = p.add_argument_group("output")
    g.add_argument("--preview", action="store_true", help="watch the exposure build live (q = stop early)")
    g.add_argument("--build-video", default="", help="also save the build-up as an mp4")
    g.add_argument("--16bit", dest="bit16", action="store_true", help="write 16-bit PNG/TIFF")

    a = p.parse_args()
    if a.step < 1:
        p.error("--step must be >= 1")
    if not 0.0 < a.scale <= 1.0:
        p.error("--scale must be in (0, 1]")
    return a


def main():
    args = parse_args()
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


if __name__ == "__main__":
    main()