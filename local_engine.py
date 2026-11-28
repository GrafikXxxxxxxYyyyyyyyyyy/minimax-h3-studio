"""Local MiniMax-H3 implementation for diffusers v0.43.0 (423ab905).

The caller selects files from its configured roots. Nothing is discovered by
name, downloaded, or shared between requests. ``steps`` counts sigma grid
points (terminal zero included); there are ``steps - 1`` denoiser calls.
Optional ``lora_schedule[step][adapter]`` multiplies the adapter's base scale.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path


FPS = 24
WORKFLOWS = {"text": "t2va", "first": "fl2va", "last": "fl2va",
             "frames": "fl2va", "reference": "ref2va"}
COMPONENTS = {
    "transformer": ("diffusers", "MiniMaxH3Transformer3DModel"),
    "transformer_ref": ("diffusers", "MiniMaxH3Transformer3DModel"),
    "scheduler": ("diffusers", "MiniMaxH3Scheduler"),
    "audio_scheduler": ("diffusers", "MiniMaxH3Scheduler"),
    "vae": ("diffusers", "AutoencoderKLMiniMaxH3"),
    "audio_vae": ("diffusers", "AutoencoderKLMiniMaxH3Audio"),
    "processor": ("transformers", "Qwen3VLProcessor"),
    "text_encoder": ("transformers", "Qwen3VLForConditionalGeneration"),
    "tokenizer": ("transformers", "Qwen2TokenizerFast"),
}


def _file(value: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a local file path")
    # Keep the logical filename: HF snapshots often symlink to extensionless blobs.
    path = Path(value).absolute()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _references(request):
    entries = {}
    seen = set()
    for kind, files, limit in (
        ("image", request.images, 9), ("video", request.videos, 3), ("audio", request.audios, 3)
    ):
        if len(files) > limit:
            raise ValueError(f"At most {limit} {kind} references are supported")
        for name in files:
            path = _file(name)
            key = path.resolve()
            if key in seen:
                raise ValueError(f"Duplicate reference: {path}")
            seen.add(key)
            entries[path] = (kind, path)
    if request.mode == "reference":
        if not (request.images or request.videos) or len(entries) > 12:
            raise ValueError("Ref2VA needs an image or video; maximum 12 references in total")
    elif entries:
        raise ValueError("References are only accepted in reference mode")
    order = getattr(request, "reference_order", ())
    if not order:
        return list(entries.values())
    keys = [Path(name).absolute() for name in order]
    if len(keys) != len(entries) or set(keys) != set(entries):
        raise ValueError("reference_order must contain every reference exactly once")
    return [entries[key] for key in keys]


def _validate(request):
    if request.mode not in WORKFLOWS:
        raise ValueError(f"Unknown mode: {request.mode!r}")
    if not isinstance(request.prompt, str) or not request.prompt.strip():
        raise ValueError("A non-empty prompt is required")
    if type(request.duration) is not int or not 5 <= request.duration <= 14:
        raise ValueError("Duration must be 5–14 whole seconds (15 rounds up past 360 frames)")
    frames = request.duration * FPS
    frames += (5 - frames) % 17
    if type(request.steps) is not int or request.steps < 2:
        raise ValueError("steps must include at least two sigma grid points")
    if type(request.seed) is not int or not -(2**63) <= request.seed < 2**64:
        raise ValueError("seed is outside torch.Generator.manual_seed's range")
    if any(not _number(s) or s <= 0 for s in (request.video_shift, request.audio_shift)):
        raise ValueError("Scheduler shifts must be finite and positive")
    if any(type(n) is not int or n < 32 or n % 32 for n in (request.width, request.height)):
        raise ValueError("width and height must be positive multiples of 32")
    match = re.fullmatch(r"([1-9]\d*):([1-9]\d*)", request.aspect)
    if not match:
        raise ValueError("aspect must be written as width:height")
    a, b = map(int, match.groups())
    if not 0.25 <= a / b <= 4 or abs(request.width * b - request.height * a) > 16 * (a + b):
        raise ValueError("aspect does not match the canvas rounded to 32 pixels, or is outside 1:4–4:1")
    anchors = {}
    for name, value, modes in (
        ("image", request.first, ("first", "frames")), ("last_image", request.last, ("last", "frames"))
    ):
        if (value is not None) != (request.mode in modes):
            raise ValueError(f"{name} is inconsistent with mode {request.mode}")
        if value is not None:
            anchors[name] = _file(value)
    adapters = []
    seen = set()
    for filename, scale in request.loras:
        path = _file(filename)
        if path.suffix != ".safetensors" or not _number(scale):
            raise ValueError("Each LoRA needs a .safetensors file and a finite scale")
        if path.resolve() in seen:
            raise ValueError(f"Duplicate LoRA: {path}")
        seen.add(path.resolve())
        # Published lightx2v adapters for the two partitions have identical target shapes.
        if ("_fl2v_" in path.name.lower() and request.mode == "reference") or (
            "_ref2v_" in path.name.lower() and request.mode != "reference"
        ):
            raise ValueError(f"{path.name} targets the other MiniMax-H3 partition")
        adapters.append((path, float(scale)))
    schedule = getattr(request, "lora_schedule", ())
    if schedule:
        if not adapters or len(schedule) != request.steps - 1:
            raise ValueError("lora_schedule requires adapters and one row per denoiser step")
        for row in schedule:
            if len(row) != len(adapters) or any(
                not _number(v) or not math.isfinite(v * scale) for v, (_, scale) in zip(row, adapters)
            ):
                raise ValueError("Each schedule row needs a finite multiplier per adapter")
    return frames, anchors, _references(request), adapters


def _snapshot(value, partition):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A local Diffusers checkpoint directory is required")
    root = Path(value).resolve(strict=True)
    index = json.loads((root / "modular_model_index.json").read_text(encoding="utf-8"))
    if (index.get("_class_name"), index.get("_blocks_class_name")) != (
        "MiniMaxH3ModularPipeline", "MiniMaxH3Blocks"
    ):
        raise ValueError("Expected a built-in MiniMax-H3 modular snapshot")
    names = [k for k in COMPONENTS if not k.startswith("transformer") or k == partition]
    for name, entry in index.items():
        if isinstance(entry, list) and name not in COMPONENTS:
            raise ValueError(f"Unexpected component in MiniMax-H3 index: {name}")
    for name in names:
        entry = index.get(name)
        expected = list(COMPONENTS[name])
        if not (isinstance(entry, list) and len(entry) == 3 and entry[:2] == expected
                and isinstance(entry[2], dict) and entry[2].get("type_hint") == expected
                and entry[2].get("subfolder") == name):
            raise ValueError(f"Wrong or missing loading specification for {name}")
        if not (root / name).is_dir():
            raise FileNotFoundError(root / name)
    return root, names


def _load_pipeline(root, workflow, names, manager, dtype):
    from diffusers import ModularPipeline

    source = str(root)
    pipe = ModularPipeline.from_pretrained(
        source, workflow=workflow, components_manager=manager, local_files_only=True, trust_remote_code=False
    )
    # The official modular index points BACK to MiniMaxAI/MiniMax-H3 even in a
    # local copy. Override the source of every load, not just that of the index.
    pipe.load_components(
        names=names, dtype=dtype, pretrained_model_name_or_path=source, local_files_only=True,
        subfolder={name: name for name in names}, revision=None,
        use_safetensors={n: True for n in names if n in ("vae", "audio_vae", "text_encoder",
                                                        "transformer", "transformer_ref")},
    )
    for name in names:
        spec = pipe.get_component_spec(name)
        component = getattr(pipe, name, None)
        if (component is None or spec.pretrained_model_name_or_path != source or spec.subfolder != name
                or getattr(component, "_diffusers_load_id", None) != spec.load_id):
            raise RuntimeError(f"Component {name} did not load from {root / name}; see Diffusers load errors")
    return pipe


def _load_adapter(pipe, transformer, partition, path, name):
    # Use the pinned H3 converter, including safetensors alpha metadata, fused
    # QKV de-interleaving, and PEFT key conversion. Check what PEFT installed:
    # several upstream incompatibilities only log a warning.
    state, metadata = pipe.lora_state_dict(
        str(path), weight_name=path.name, use_safetensors=True, local_files_only=True, return_lora_metadata=True
    )
    prefixes = {key.partition(".")[0] for key in state}
    if prefixes not in ({"transformer"}, {partition}):
        raise ValueError(f"{path.name}: empty, mixed, or incorrect LoRA partition {prefixes}")
    prefix = prefixes.pop()
    expected = {}
    for key, tensor in state.items():
        module, marker, factor = key[len(prefix) + 1:].rpartition(".lora_")
        if not marker or factor not in ("A.weight", "B.weight") or tensor.ndim != 2:
            raise ValueError(f"Unsupported LoRA tensor in {path.name}: {key}")
        expected[f"{module}.lora_{factor[0]}.{name}.weight"] = tuple(tensor.shape)
    transformer.load_lora_adapter(state, prefix=prefix, metadata=metadata, adapter_name=name)
    installed = {
        key: tuple(param.shape) for key, param in transformer.named_parameters()
        if key.endswith((f".lora_A.{name}.weight", f".lora_B.{name}.weight"))
    }
    if name not in getattr(transformer, "peft_config", {}) or installed != expected:
        raise RuntimeError(f"{path.name}: adapter parameters were not fully installed on {partition}")


@contextmanager
def _denoiser_steps(transformer, names, scales, schedule, evaluations, report):
    if names:
        transformer.set_adapters(names, weights=scales)
        if list(transformer.active_adapters()) != names:
            raise RuntimeError("The active LoRA stack differs from the requested stack")
    # H3 v0.43.0 has no pipeline callback; its denoiser invokes this exact
    # module once per NFE. PyTorch hooks avoid changing the upstream signature.
    step = 0

    def before_forward(module, args):
        nonlocal step
        if step >= evaluations:
            raise RuntimeError("Unexpected extra H3 denoiser evaluation")
        if schedule:
            module.set_adapters(names, weights=[a * b for a, b in zip(scales, schedule[step])])
        step += 1
        report(f"Denoising {step}/{evaluations}")

    def after_forward(_module, _args, _output):
        if step == evaluations:
            report("Decoding video and audio")

    hook = transformer.register_forward_pre_hook(before_forward)
    after = transformer.register_forward_hook(after_forward)
    try:
        yield
        if step != evaluations:
            raise RuntimeError(f"Expected {evaluations} denoiser evaluations; observed {step}")
    finally:
        hook.remove()
        after.remove()


def _local_av_reference(path, kind):
    import av
    import numpy as np
    from diffusers.modular_pipelines.minimax_h3.references import (
        MiniMaxH3AudioReference, MiniMaxH3VideoReference, _decode_reference_soundtrack,
    )

    # The upstream from_file() permits remote media and nested URLs. Decode a
    # single caller-provided file instead, with the same rate/rotation/PCM rules.
    def reject_external_file(url, flags, options):
        raise ValueError("References must be self-contained local media files")

    options = {"protocol_whitelist": "file",
               "format_whitelist": "mov,matroska,webm,avi,mpeg,mpegts,mp3,wav,flac,ogg,aac,aiff,asf"}
    with path.open("rb") as file, av.open(file, options=options, io_open=reject_external_file) as container:
        if kind == "audio":
            if not container.streams.audio:
                raise ValueError(f"No audio stream: {path}")
            audio, rate = _decode_reference_soundtrack(av, container, container.streams.audio[0])
            return MiniMaxH3AudioReference(audio=audio, sample_rate=rate)
        if not container.streams.video:
            raise ValueError(f"No video stream: {path}")
        stream = container.streams.video[0]
        frames = []
        for frame in container.decode(stream):
            turns = round(frame.rotation / 90) % 4
            pixels = frame.to_ndarray(format="rgb24")
            frames.append(np.rot90(pixels, -turns) if turns else pixels)
        fps = stream.average_rate or stream.guessed_rate
        if not frames or not fps or fps <= 0:
            raise ValueError(f"No frames or invalid frame rate: {path}")
        audio, rate = None, None
        if container.streams.audio:
            container.seek(0)
            audio, rate = _decode_reference_soundtrack(av, container, container.streams.audio[0])
        return MiniMaxH3VideoReference(frames=np.stack(frames), fps=float(fps), audio=audio, sample_rate=rate)


def _media(anchors, references):
    from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference
    from diffusers.utils import load_image

    if references:
        return {"references": [
            MiniMaxH3ImageReference.from_file(str(path)) if kind == "image" else _local_av_reference(path, kind)
            for kind, path in references
        ]}
    return {key: load_image(str(path)) for key, path in anchors.items()}


def _mux(frames, width, height, wav, destination):
    args = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{width}x{height}", "-r", str(FPS),
        "-i", "pipe:0", "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(destination),
    ]
    # Write a frame at a time: no additional full-resolution video buffer.
    with tempfile.TemporaryFile() as errors, subprocess.Popen(args, stdin=subprocess.PIPE, stderr=errors) as proc:
        try:
            with proc.stdin as stream:
                for frame in frames:
                    if frame.size != (width, height) or frame.mode != "RGB":
                        raise RuntimeError("Unexpected MiniMax-H3 video frame shape or format")
                    stream.write(frame.tobytes())
        except BrokenPipeError:
            pass
        if proc.wait():
            errors.seek(0)
            raise RuntimeError("ffmpeg: " + errors.read().decode(errors="replace").strip())


def _save(result, output, width, height, count):
    import numpy as np

    frames = result["videos"][0]
    audio = result["audio"]
    rate = result["sampling_rate"]
    if len(frames) != count or audio.ndim != 3 or tuple(audio.shape[:2]) != (1, 2) or rate != 32000:
        raise RuntimeError("Expected one H3 video and its generated 32 kHz stereo waveform")
    samples = audio[0].detach().float().cpu().numpy()
    if abs(samples.shape[1] / rate - count / FPS) > 0.1 or not np.isfinite(samples).all():
        raise RuntimeError("H3 returned invalid or incomplete audio")
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        wav = Path(directory) / "audio.wav"
        video = Path(directory) / "result.mp4"
        with wave.open(str(wav), "wb") as stream:
            stream.setparams((2, 2, rate, 0, "NONE", "not compressed"))
            stream.writeframes((np.clip(samples.T, -1, 1) * 32767).round().astype("<i2").tobytes())
        _mux(frames, width, height, wav, video)
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)],
            check=True, capture_output=True, text=True,
        )
        tracks = {s["codec_type"]: s for s in json.loads(probe.stdout)["streams"]}
        sound = tracks.get("audio", {})
        picture = tracks.get("video", {})
        if (sound.get("channels") != 2 or int(sound.get("sample_rate", 0)) != rate
                or picture.get("width") != width or picture.get("height") != height
                or int(picture.get("nb_frames", 0)) != count):
            raise RuntimeError("ffprobe did not confirm the requested video and stereo soundtrack")
        video.replace(output)


def run(request, output: Path, report: Callable[[str], None]) -> None:
    """Generate one MP4; only publish it after its stereo and video tracks pass ffprobe."""
    count, anchors, refs, adapters = _validate(request)
    workflow = WORKFLOWS[request.mode]
    partition = "transformer_ref" if workflow == "ref2va" else "transformer"
    root, components = _snapshot(request.checkpoint, partition)
    output = Path(output).absolute()
    if output.suffix.lower() != ".mp4":
        raise ValueError("Expected an .mp4 output path")
    inputs = [*anchors.values(), *(p for _, p in refs), *(p for p, _ in adapters)]
    if output.resolve().is_relative_to(root) or any(output.resolve() == p.resolve() for p in inputs):
        raise ValueError("Output would overwrite a checkpoint or input file")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not all(shutil.which(binary) for binary in ("ffmpeg", "ffprobe")):
        raise RuntimeError("Both ffmpeg (libx264 and AAC) and ffprobe must be on PATH")
    # Set before importing the Hub, including when the worker starts without
    # these flags. All individual loaders below additionally require local files.
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch
    from diffusers import ComponentsManager

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("MiniMax-H3 requires a CUDA GPU with native bfloat16 support")
    kwargs = _media(anchors, refs)
    report(f"Loading {root} [{workflow}: {partition}]")
    manager = ComponentsManager()
    pipe = _load_pipeline(root, workflow, components, manager, torch.bfloat16)
    transformer = getattr(pipe, partition)
    names = []
    scales = []
    for i, (path, scale) in enumerate(adapters):
        name = f"studio_{i}"
        _load_adapter(pipe, transformer, partition, path, name)
        names.append(name)
        scales.append(scale)
        report(f"Loaded {path} on {partition}, scale={scale:g}")
    pipe.scheduler.set_shift(request.video_shift)
    pipe.audio_scheduler.set_shift(request.audio_shift)
    manager.enable_auto_cpu_offload(device="cuda", memory_reserve_margin="12GB")
    try:
        evaluations = request.steps - 1
        with torch.inference_mode(), _denoiser_steps(
            transformer, names, scales, getattr(request, "lora_schedule", ()), evaluations, report
        ):
            report(f"Generating {count} frames at {FPS} fps, {evaluations} evaluations, seed={request.seed}")
            result = pipe(
                prompt=request.prompt, width=request.width, height=request.height, num_frames=count,
                num_inference_steps=request.steps, generator=torch.Generator(device="cpu").manual_seed(request.seed),
                output_type="pil", output=["videos", "audio", "sampling_rate"], **kwargs,
            )
        report("Encoding MP4 with generated stereo audio")
        _save(result, output, request.width, request.height, count)
    finally:
        manager.disable_auto_cpu_offload()
