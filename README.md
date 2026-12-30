# Video upscaler

Turns a blurry low-res video (360p, 480p) into a sharper 720p / 1080p / 1440p / 4K video
and keeps the original audio.

- **AI mode (default):** Real-ESRGAN compact video model (`realesr-general-x4v3`, or
  `realesr-animevideov3` for cartoons) running on the CPU with PyTorch. Frames are streamed
  through ffmpeg pipes, so long clips never fill the disk.
- **Classic mode:** ffmpeg only (denoise + lanczos + contrast-adaptive sharpen). No AI,
  near real-time, softer result. Used automatically if PyTorch isn't installed.

## Setup (once per machine)

```bash
bash setup.sh          # makes ./venv with torch + numpy, downloads the model weights
```

Needs `ffmpeg`/`ffprobe` on PATH. Weights live in `weights/` and are checked by SHA-256.

## Use

```bash
venv/bin/python upscale.py my_video.mp4                    # -> my_video_1080p.mp4
venv/bin/python upscale.py my_video.mp4 --target 1440 -o out.mp4
venv/bin/python upscale.py cartoon.mp4 --model anime        # animation / anime
venv/bin/python upscale.py my_video.mp4 --mode classic      # fast, no AI
venv/bin/python compare.py my_video.mp4 my_video_1080p.mp4 -o compare.png --time 3
```

`--target` is the short side, so a vertical 360x640 phone clip becomes 1080x1920.

Useful knobs:

| option | default | what it does |
|---|---|---|
| `--denoise` | 0.5 | 0 keeps grain and skin texture, 1 smooths noise away |
| `--blend` | 0 | 0-1, mixes back some plain upscale for a more natural look |
| `--crf` | 16 | x264 quality; lower is better and bigger |
| `--tile` | 400 | tiles large inputs (720p+) to save memory |

## Slow motion (AI frame interpolation)

`slowmo.py` makes smooth slow motion with RIFE v4.6: it creates real in-between frames
instead of repeating or blending them. Audio is slowed to match with its pitch kept
(ffmpeg `atempo`), or dropped with `--no-audio`.

```bash
venv/bin/python slowmo.py my_video_1080p.mp4                 # 0.5x speed, 60 fps
venv/bin/python slowmo.py my_video_1080p.mp4 --speed 0.25 --fps 30
```

Run it on the upscaled file so the model works on the sharp frames. `--flow-scale` sets
the resolution used for motion estimation: 1.0 for 720p or smaller, 0.5 for 1080p
(default), 0.25 for 4K. Speed at 1080x1920: about 0.4 s per new frame, so a 10-second clip
at 0.5x / 60 fps takes about 7 minutes. Very fast motion or things crossing in front of
each other can show slight warping in the new frames.

## Speed (4-core CPU, no GPU)

| input | AI mode | classic mode |
|---|---|---|
| 360p (640x360) | ~1.6 s/frame, about 40 min per minute of 24 fps video (~48 min at 30 fps) | faster than real time |
| 480p | ~3 s/frame | faster than real time |

The model works at 4x and the result is then resized to the target, so the AI cost depends
on the input size, not on the target.

Models: Real-ESRGAN by Xintao Wang et al. (BSD-3-Clause), weights from the official
GitHub release v0.2.5.0. RIFE by hzwer (MIT), network code and v4.6 weights from
HolyWu/vs-rife (MIT), see `rife_ifnet.py`.
