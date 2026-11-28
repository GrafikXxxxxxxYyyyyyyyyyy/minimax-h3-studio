r"""Manual paid GPU smoke test for the Studio /generate API (Gradio 6.28).

    python scripts/smoke_gpu.py --run-paid --url http://127.0.0.1:17868 \
        --checkpoint H3 --edge 544 --steps 3 --output-dir smoke

Defaults to text then reference; use --mode all for five paid jobs, or select
individual modes. --preset draft|standard|max runs the Studio's own speed
presets (4, 8 or 49 denoiser steps) and ignores --steps/--lora. With the default
--preset manual, --lora FILE.safetensors --scale 0.0625 selects a server-side
full-size lightx2v FL2VA adapter for non-reference jobs only. Reference always
uses image + audio, plus the text MP4 if rendered earlier in this invocation.
Low step counts check the integration. For quality, render separately at the
intended sampling settings and inspect motion, conditioning and sound by hand.
"""

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import wave
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

MODES = ("text", "reference", "first", "last", "frames")
PRESET_STEPS = {"draft": 4, "standard": 8, "max": 49}
STAGES = ("Загрузка чекпойнта", "Модель уже в памяти", "Подключение LoRA",
          "Кодирование условий и подготовка латентов", "Декодирование видео и звука",
          "Запись MP4 со стереозвуком")
FPS = 24
SECONDS = 5
FRAME_COUNT = SECONDS * FPS + (5 - SECONDS * FPS) % 17


class SmokeError(Exception):
    pass


def samples(folder):
    from PIL import Image, ImageDraw

    anchors = []
    for name, x in (("first", 144), ("last", 400)):
        path = folder / f"{name}.png"
        image = Image.new("RGB", (544, 544), "#193354")
        draw = ImageDraw.Draw(image)
        draw.ellipse((x - 52, 220, x + 52, 324), fill="#f9a63d")
        image.save(path)
        anchors.append(path)

    sound = folder / "tone.wav"
    rate = 16000
    with wave.open(str(sound), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(b"".join(
            struct.pack("<h", round(4096 * math.sin(2 * math.pi * 440 * i / rate)))
            for i in range(5 * rate // 2)
        ))
    return *anchors, sound


def verify_mp4(path, edge):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", "mov",
         "-count_frames", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode or result.stderr.strip():
        raise SmokeError("ffprobe could not read the downloaded MP4")
    info = json.loads(result.stdout)
    streams = {s["codec_type"]: s for s in info["streams"]}
    video, audio = streams.get("video", {}), streams.get("audio", {})
    if (info["format"].get("tags", {}).get("major_brand", "").strip() in ("", "qt")
            or video.get("codec_name") != "h264" or audio.get("codec_name") != "aac"):
        raise SmokeError("Expected an MP4 with H.264 video and AAC audio")
    if (video["width"] != edge or video["height"] != edge
            or Fraction(video["avg_frame_rate"]) != FPS or int(video["nb_read_frames"]) != FRAME_COUNT):
        raise SmokeError(f"Expected {edge}x{edge}, {FRAME_COUNT} decoded frames at {FPS} fps")
    if (audio.get("channels") != 2 or audio.get("sample_rate") != "32000"
            or not math.isclose(float(audio.get("duration", 0)), FRAME_COUNT / FPS, abs_tol=0.15)):
        raise SmokeError("Expected a full-length 32 kHz stereo soundtrack")


def run_mode(client, args, mode, media, text_video, cache):
    from gradio_client import handle_file

    first, last, sound = media
    prompt = "An orange ball moves from left to right against a blue wall. A steady high tone plays."
    refs, rows = [], []
    if mode == "reference":
        refs = [handle_file(first), handle_file(sound)]
        prompt = "Animate the ball in <Picture 1> moving right. Use the tone from <Audio 1>."
        if text_video:
            refs.append(handle_file(text_video))
            prompt += " Match the motion and soundtrack of <Video 1>."
    elif args.lora and args.preset == "manual":
        rows = [[args.lora, args.scale]]
    total = PRESET_STEPS.get(args.preset, args.steps - 1)

    job = client.submit(
        mode, prompt, handle_file(first) if mode in ("first", "frames") else None,
        handle_file(last) if mode in ("last", "frames") else None, refs, SECONDS,
        "1:1", args.edge, 43, args.steps - 1, 12, 3, args.checkpoint,
        {"headers": ["Файл", "Сила"], "data": rows}, args.preset, api_name="/generate",
    )
    print(f"[{mode}] queued; expecting {total} denoiser steps", flush=True)
    started = time.monotonic()
    seen, steps = 0, []
    while True:
        done = job.done()
        for _, _, status in job.outputs()[seen:]:
            seen += 1
            if not isinstance(status, str):
                continue  # the Studio's keep-alive between long steps
            # Do not echo free-form server text (it may contain paths or credentials).
            step = re.fullmatch(r"Генерация · шаг (\d+)/(\d+)", status)
            if step:
                steps.append(tuple(map(int, step.groups())))
                print(f"[{mode}] {time.monotonic() - started:6.1f}s step {step[1]}/{step[2]}", flush=True)
            elif status in STAGES:
                print(f"[{mode}] {time.monotonic() - started:6.1f}s {status}", flush=True)
        if done:
            break
        time.sleep(0.2)
    preview, download, _ = job.result()
    if steps != [(i, total) for i in range(1, total + 1)]:
        raise SmokeError(f"{mode}: incomplete or incorrect denoising progress; observed {steps}")
    if not preview or not isinstance(download, str):
        raise SmokeError(f"{mode}: missing preview or downloadable original")
    source = Path(download).resolve()
    if not source.is_relative_to(cache) or not source.is_file() or source.suffix.lower() != ".mp4":
        raise SmokeError(f"{mode}: expected the original MP4 in the client download directory")
    verify_mp4(source, args.edge)
    destination = args.output_dir / f"{mode}-{uuid4().hex[:12]}.mp4"
    # Cache and destination are on the same filesystem. Publish only verified files.
    source.replace(destination)
    print(f"[{mode}] PASS in {time.monotonic() - started:.1f}s: {FRAME_COUNT} frames, 24 fps, "
          f"stereo 32 kHz → {destination}", flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-paid", action="store_true", help="Explicitly authorize GPU job submission")
    parser.add_argument("--url", default=f"http://127.0.0.1:{os.environ.get('H3_LOCAL_PORT', '17868')}",
                        help="Studio URL through the workstation SSH tunnel")
    parser.add_argument("--mode", nargs="+", choices=(*MODES, "all"), default=["text", "reference"])
    parser.add_argument("--checkpoint", default="H3")
    parser.add_argument("--edge", choices=(544, 768, 1024), default=544, type=int)
    parser.add_argument("--steps", type=int, default=3, help="Sigma points including zero (2–100)")
    parser.add_argument("--preset", choices=("manual", *PRESET_STEPS), default="manual",
                        help="Studio speed preset; manual uses --steps and --lora")
    parser.add_argument("--lora", help="FL2VA .safetensors filename in the Studio catalog")
    parser.add_argument("--scale", type=float, default=0.0625)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.run_paid:
        parser.error("No jobs submitted: manual GPU runs require --run-paid")
    url = urlsplit(args.url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username is not None or url.query or url.fragment:
        parser.error("--url must be a Studio HTTP(S) URL without credentials, query or fragment")
    if not 2 <= args.steps <= 100 or not -16 <= args.scale <= 16:
        parser.error("--steps must be 2–100 and --scale must be finite within ±16")
    if args.lora and (not args.lora.endswith(".safetensors") or Path(args.lora).is_absolute()
                      or ".." in Path(args.lora).parts):
        parser.error("--lora must be a catalog-relative .safetensors filename")
    if not shutil.which("ffprobe"):
        parser.error("ffprobe is required on PATH")
    modes = MODES if "all" in args.mode else tuple(dict.fromkeys(args.mode))
    if args.lora and modes == ("reference",):
        parser.error("--lora targets FL2VA; omit it for a reference-only run")

    os.environ.update(GRADIO_ANALYTICS_ENABLED="False", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    from gradio_client import Client

    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir) as tmp:
        cache = Path(tmp) / "downloads"
        media = samples(Path(tmp))
        with closing(Client(args.url, token=False, verbose=False, analytics_enabled=False,
                            download_files=cache, httpx_kwargs={"trust_env": False})) as client:
            text_video = None
            for mode in modes:
                video = run_mode(client, args, mode, media, text_video, cache)
                if mode == "text":
                    text_video = video


if __name__ == "__main__":
    try:
        main()
    except SmokeError as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        # HTTP errors and server exceptions can contain URLs, headers or local paths.
        raise SystemExit(f"Smoke failed ({type(exc).__name__}); check the local Studio console.") from None
