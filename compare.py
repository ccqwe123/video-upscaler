#!/usr/bin/env python3
"""Make a before/after still: original (plain enlarged) vs upscaled, plus a zoomed crop.

Usage:
  python3 compare.py original.mp4 upscaled.mp4 -o compare.png [--time 2.5] [--crop 0.5,0.4,0.5]
--crop is centre-x, centre-y and width of the zoom box, as fractions of the frame.
"""
import argparse
import json
import subprocess

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def size(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "json", path],
                         check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("original")
    ap.add_argument("upscaled")
    ap.add_argument("-o", "--output", default="compare.png")
    ap.add_argument("--time", type=float, default=2.0)
    ap.add_argument("--crop", default="0.5,0.4,0.5")
    ap.add_argument("--panel", type=int, default=720, help="width of each panel in the still")
    a = ap.parse_args()

    W, H = size(a.upscaled)
    ow, oh = size(a.original)
    cx, cy, cw = (float(v) for v in a.crop.split(","))
    box = int(W * cw) // 2 * 2
    x0 = max(0, min(W - box, int(W * cx - box / 2)))
    y0 = max(0, min(H - box, int(H * cy - box / 2)))
    P = a.panel
    ph = int(round(P * H / W / 2) * 2)

    def label(txt):
        return (f"drawtext=fontfile={FONT}:text='{txt}':x=16:y=16:fontsize={P//22}:"
                f"fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10")

    fc = (
        f"[0:v]scale={W}:{H}:flags=bicubic,split[o1][o2];"
        f"[1:v]split[u1][u2];"
        f"[o1]scale={P}:{ph}:flags=area,{label(f'BEFORE  {ow}x{oh}')}[ot];"
        f"[u1]scale={P}:{ph}:flags=area,{label(f'AFTER  {W}x{H}')}[ut];"
        f"[o2]crop={box}:{box}:{x0}:{y0},scale={P}:{P}:flags=lanczos,{label('BEFORE zoom')}[oz];"
        f"[u2]crop={box}:{box}:{x0}:{y0},scale={P}:{P}:flags=lanczos,{label('AFTER zoom')}[uz];"
        f"[ot][ut]hstack[top];[oz][uz]hstack[bot];[top][bot]vstack"
    )
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a.time), "-i", a.original,
                    "-ss", str(a.time), "-i", a.upscaled, "-filter_complex", fc,
                    "-frames:v", "1", a.output], check=True)
    print(a.output)


if __name__ == "__main__":
    main()
