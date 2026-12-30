#!/usr/bin/env python3
"""Video upscaler: blurry low-res video in, sharper high-res video out.

AI mode (default) runs Real-ESRGAN (realesr-general-x4v3 / animevideov3) on the
CPU with PyTorch, frame by frame, streamed through ffmpeg pipes, so no frames
are written to disk. Classic mode uses ffmpeg only (denoise + lanczos + sharpen)
and is near real-time. The original audio is copied unchanged.

Usage:
  python3 upscale.py input.mp4                      # 1080p, AI, auto output name
  python3 upscale.py input.mp4 -o out.mp4 --target 1440
  python3 upscale.py input.mp4 --mode classic       # fast, no AI
  python3 upscale.py input.mp4 --model anime        # cartoons / anime
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(HERE, "weights")
RELEASE = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
WEIGHTS = {
    "realesr-general-x4v3.pth": "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
    "realesr-general-wdn-x4v3.pth": "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca",
    "realesr-animevideov3.pth": "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
}
TARGETS = {"720": 720, "1080": 1080, "1440": 1440, "4k": 2160, "2160": 2160}


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path],
        check=True, capture_output=True, text=True).stdout
    info = json.loads(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(float(sd["rotation"]))
    rot = int(v.get("tags", {}).get("rotate", rot) or rot)
    if abs(rot) % 180 == 90:  # ffmpeg auto-rotates on decode
        w, h = h, w
    num, den = v.get("avg_frame_rate", "0/1").split("/")
    fps_str = v.get("r_frame_rate") if v.get("avg_frame_rate") in (None, "0/0") else v["avg_frame_rate"]
    fps = float(num) / float(den) if float(den) else 30.0
    dur = float(info["format"].get("duration", 0) or 0)
    nframes = int(v.get("nb_frames", 0) or 0) or int(round(dur * fps))
    return dict(w=w, h=h, fps=fps, fps_str=fps_str, duration=dur, frames=nframes, audio=has_audio)


def target_size(w, h, short_side):
    """Scale so the short side equals short_side, keep aspect, even numbers."""
    s = short_side / min(w, h)
    tw, th = int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)
    return tw, th


def encoder_args(crf, preset):
    return ["-c:v", "libx264", "-crf", str(crf), "-preset", preset,
            "-pix_fmt", "yuv420p", "-movflags", "+faststart"]


def audio_args(info):
    return ["-map", "1:a:0", "-c:a", "copy"] if info["audio"] else []


# ---------------------------------------------------------------- classic mode
def run_classic(args, info, tw, th):
    vf = (f"hqdn3d=1.5:1.5:4:4,scale={tw}:{th}:flags=lanczos,"
          f"cas=0.6,unsharp=5:5:0.4:5:5:0.0")
    cmd = ["ffmpeg", "-v", "error", "-stats", "-y", "-i", args.input, "-i", args.input,
           "-map", "0:v:0", "-vf", vf, *encoder_args(args.crf, args.preset), *audio_args(info),
           args.output]
    subprocess.run(cmd, check=True)


# --------------------------------------------------------------------- AI mode
def ensure_weights(names):
    import hashlib
    import urllib.request
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    for n in names:
        p = os.path.join(WEIGHTS_DIR, n)
        if not os.path.exists(p):
            log(f"Downloading {n} ...")
            urllib.request.urlretrieve(RELEASE + n, p + ".part")
            os.replace(p + ".part", p)
        digest = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if digest != WEIGHTS[n]:
            raise SystemExit(f"Checksum mismatch for {p}; delete it and retry.")
    return [os.path.join(WEIGHTS_DIR, n) for n in names]


def build_model(kind, denoise):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SRVGGNetCompact(nn.Module):
        """Real-ESRGAN compact video model (xinntao/Real-ESRGAN, BSD-3)."""

        def __init__(self, num_feat=64, num_conv=32, upscale=4):
            super().__init__()
            self.upscale = upscale
            body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            for _ in range(num_conv):
                body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
            self.body = nn.ModuleList(body)
            self.upsampler = nn.PixelShuffle(upscale)

        def forward(self, x):
            out = x
            for layer in self.body:
                out = layer(out)
            out = self.upsampler(out)
            return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")

    def load(p):
        sd = torch.load(p, map_location="cpu", weights_only=True)
        return sd.get("params_ema", sd.get("params", sd))

    if kind == "anime":
        (p,) = ensure_weights(["realesr-animevideov3.pth"])
        net = SRVGGNetCompact(num_conv=16)
        net.load_state_dict(load(p))
    else:
        pd, pw = ensure_weights(["realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth"])
        a, b = load(pd), load(pw)
        # Deep network interpolation: denoise=1 -> strong denoise, 0 -> keep grain.
        sd = {k: denoise * a[k] + (1 - denoise) * b[k] for k in a}
        net = SRVGGNetCompact(num_conv=32)
        net.load_state_dict(sd)
    net.eval()
    return net


def run_ai(args, info, tw, th):
    import numpy as np
    import torch

    torch.set_num_threads(args.threads or os.cpu_count() or 4)
    net = build_model(args.model, args.denoise).to(memory_format=torch.channels_last)
    w, h = info["w"], info["h"]
    frame_bytes = w * h * 3
    tile = args.tile

    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", args.input, "-map", "0:v:0",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=frame_bytes * 4)
    ow, oh = w * 4, h * 4
    post = f"scale={tw}:{th}:flags=lanczos"
    enc_cmd = ["ffmpeg", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{oh}", "-r", info["fps_str"], "-i", "-",
               "-i", args.input, "-map", "0:v:0", "-vf", post,
               *encoder_args(args.crf, args.preset), *audio_args(info), "-shortest", args.output]
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    def sr(x):
        if not tile or (x.shape[2] <= tile and x.shape[3] <= tile):
            return net(x)
        pad = 12
        _, c, H, W = x.shape
        out = torch.empty((1, c, H * 4, W * 4))
        for y0 in range(0, H, tile):
            for x0 in range(0, W, tile):
                y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
                ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
                yb, xb = min(y1 + pad, H), min(x1 + pad, W)
                o = net(x[:, :, ya:yb, xa:xb].contiguous(memory_format=torch.channels_last))
                out[:, :, y0 * 4:y1 * 4, x0 * 4:x1 * 4] = o[:, :, (y0 - ya) * 4:(y0 - ya + y1 - y0) * 4,
                                                             (x0 - xa) * 4:(x0 - xa + x1 - x0) * 4]
        return out

    n, t0 = 0, time.time()
    total = info["frames"] or 0
    with torch.inference_mode():
        while True:
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            x = x.contiguous(memory_format=torch.channels_last)
            y = sr(x).clamp_(0, 1)
            if args.blend > 0:
                base = torch.nn.functional.interpolate(x, scale_factor=4, mode="bicubic",
                                                       align_corners=False).clamp_(0, 1)
                y = y * (1 - args.blend) + base * args.blend
            out = y.mul_(255.0).round_().byte().squeeze(0).permute(1, 2, 0).contiguous().numpy()
            enc.stdin.write(out.tobytes())
            n += 1
            if n == 1 or n % 10 == 0:
                el = time.time() - t0
                per = el / n
                eta = (total - n) * per if total else 0
                log(f"frame {n}/{total or '?'}  {per:.2f}s/frame  eta {eta/60:.1f} min")
    enc.stdin.close()
    enc.wait()
    dec.wait()
    if enc.returncode != 0:
        raise SystemExit("ffmpeg encoder failed")
    el = time.time() - t0
    log(f"Done: {n} frames in {el/60:.1f} min ({el/max(n,1):.2f}s/frame)")


def main():
    ap = argparse.ArgumentParser(description="Upscale a blurry video (AI on CPU, or classic ffmpeg).")
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--target", default="1080", choices=list(TARGETS),
                    help="short side of the output: 720, 1080 (default), 1440, 4k")
    ap.add_argument("--mode", default="ai", choices=["ai", "classic"])
    ap.add_argument("--model", default="general", choices=["general", "anime"],
                    help="general = real footage (default), anime = cartoons/animation")
    ap.add_argument("--denoise", type=float, default=0.5,
                    help="general model only: 0 keeps grain/texture, 1 removes most noise (default 0.5)")
    ap.add_argument("--blend", type=float, default=0.0,
                    help="0-1: mix back some of the plain upscale for a more natural look (default 0)")
    ap.add_argument("--tile", type=int, default=400, help="tile size for large inputs (0 = off)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--crf", type=int, default=16, help="x264 quality, lower = better/bigger")
    ap.add_argument("--preset", default="slow")
    args = ap.parse_args()

    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is required")
    info = probe(args.input)
    tw, th = target_size(info["w"], info["h"], TARGETS[args.target])
    if not args.output:
        root, _ = os.path.splitext(args.input)
        args.output = f"{root}_{args.target}p.mp4" if args.target != "4k" else f"{root}_4k.mp4"
    log(f"Input {info['w']}x{info['h']} @ {info['fps']:.2f} fps, {info['duration']:.1f}s, "
        f"{info['frames']} frames -> {tw}x{th} ({args.mode})")

    if args.mode == "ai":
        try:
            import torch  # noqa: F401
        except ImportError:
            log("PyTorch not installed; falling back to classic mode (see README to enable AI).")
            args.mode = "classic"
    if args.mode == "ai":
        run_ai(args, info, tw, th)
    else:
        run_classic(args, info, tw, th)
    log(f"Saved {args.output} ({os.path.getsize(args.output)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
