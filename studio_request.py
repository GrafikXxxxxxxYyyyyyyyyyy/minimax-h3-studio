"""Normalize local Gradio inputs before handing a request to the H3 engine."""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
import re
import secrets
import subprocess


@dataclass(frozen=True)
class Request:
    mode: str
    prompt: str
    first: str | None
    last: str | None
    images: tuple[str, ...]
    videos: tuple[str, ...]
    audios: tuple[str, ...]
    duration: int
    aspect: str
    seed: int
    width: int
    height: int
    steps: int
    video_shift: float
    audio_shift: float
    checkpoint: str
    loras: tuple[tuple[str, float], ...]
    reference_order: tuple[str, ...] = ()


_PROJECT = Path(__file__).resolve().parent
_INDEX = "modular_model_index.json"
_COMPONENTS = {
    "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration"],
    "tokenizer": ["transformers", "Qwen2TokenizerFast"],
    "processor": ["transformers", "Qwen3VLProcessor"],
    "vae": ["diffusers", "AutoencoderKLMiniMaxH3"],
    "audio_vae": ["diffusers", "AutoencoderKLMiniMaxH3Audio"],
    "transformer": ["diffusers", "MiniMaxH3Transformer3DModel"],
    "transformer_ref": ["diffusers", "MiniMaxH3Transformer3DModel"],
    "scheduler": ["diffusers", "MiniMaxH3Scheduler"],
    "audio_scheduler": ["diffusers", "MiniMaxH3Scheduler"],
}
_ASPECTS = ("21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".avif"}


def _root(kind):
    setting = os.environ.get(f"H3_{kind.upper()}_DIR") or f"models/{kind}"
    return (_PROJECT / Path(setting).expanduser()).resolve()


def _local_path(value, label):
    if isinstance(value, Path):
        value = str(value)
    if (not isinstance(value, str) or not value.strip() or "\0" in value
            or value.startswith("//") or "\\" in value or re.match(r"^[\w+.-]+:", value)):
        raise ValueError(f"{label}: ожидается путь к локальному файлу или каталогу")
    path = Path(value)
    if ".." in path.parts:
        raise ValueError(f"{label}: переход через .. запрещён")
    return path


def _inside(path, root):
    try:
        resolved = path.resolve(strict=True)
    except (RuntimeError, OSError) as exc:
        raise ValueError(f"Путь недоступен: {path}") from exc
    if not resolved.is_relative_to(root):
        raise ValueError(f"Путь выходит за пределы {root}: {path}")
    return resolved


def _asset(root, name):
    path = _local_path(name, "Имя модели")
    if not path.parts or path.is_absolute():
        raise ValueError("Выберите относительное имя модели из каталога")
    return _inside(root / path, root)


def _json(path):
    try:
        with path.open(encoding="utf-8") as f:
            obj = json.load(f)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"Не удалось прочитать {path}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"Ожидается JSON-объект: {path}")
    return obj


def _check_index(index, snapshot):
    if (index.get("_class_name") != "MiniMaxH3ModularPipeline"
            or index.get("_blocks_class_name") != "MiniMaxH3Blocks"):
        raise ValueError("Требуется snapshot встроенного MiniMaxH3ModularPipeline / MiniMaxH3Blocks")
    for name, entry in index.items():
        if name in ("_class_name", "_blocks_class_name", "_diffusers_version", "_name_or_path"):
            continue
        expected = _COMPONENTS.get(name)
        if not expected or not isinstance(entry, list) or entry[:2] != expected or len(entry) not in (2, 3):
            raise ValueError(f"Неподдерживаемый компонент MiniMax-H3: {name}")
        if len(entry) == 3:
            spec = entry[2]
            if (not isinstance(spec, dict)
                    or spec.keys() - {"type_hint", "pretrained_model_name_or_path", "subfolder", "variant", "revision"}
                    or spec.get("type_hint", expected) != expected or spec.get("subfolder", name) != name
                    or spec.get("pretrained_model_name_or_path") not in (None, str(snapshot), "MiniMaxAI/MiniMax-H3")):
                raise ValueError(f"Неподдерживаемый источник компонента: {name}")
            for key in ("variant", "revision"):
                val = spec.get(key)
                if val is not None and (not isinstance(val, str) or not re.fullmatch(r"[\w-]+", val)):
                    raise ValueError(f"Недопустимый {key} компонента {name}")


def _check_snapshot_files(snapshot, root):
    # Original FL2VA/Ref2VA releases can coexist with the converted components.
    # Only the latter are loaded; all symlink targets must still be local.
    pending = [(snapshot, True)]
    visited = set()
    while pending:
        directory, active = pending.pop()
        if (directory, active) in visited:
            continue
        visited.add((directory, active))
        for path in directory.iterdir():
            target = _inside(path, root) if path.is_symlink() else path
            if target.is_dir():
                loadable = active and not (directory == snapshot and path.name in ("FL2VA", "Ref2VA"))
                pending.append((target, loadable))
            elif active:
                if not target.is_file() or path.suffix.lower() in (".py", ".pyc", ".pyd", ".so", ".dll"):
                    raise ValueError(f"Snapshot содержит пользовательский код или специальный файл: {path}")
                if path.name.endswith("config.json"):
                    config = _json(target)
                    if "auto_map" in config or config.get("trust_remote_code"):
                        raise ValueError(f"Конфигурация запрашивает пользовательский код: {path}")
                if path.name.endswith(".safetensors.index.json"):
                    shards = _json(target).get("weight_map")
                    if not isinstance(shards, dict) or not all(isinstance(v, str) for v in shards.values()):
                        raise ValueError(f"Некорректный индекс весов: {path}")
                    for shard in set(shards.values()):
                        part = _local_path(shard, "Файл весов")
                        if part.is_absolute() or part.suffix != ".safetensors":
                            raise ValueError(f"Некорректный путь к весам: {shard}")


def _checkpoint(root, name):
    path = root if name == "." else _asset(root, name)
    index = _inside(path / _INDEX, root)
    if not index.is_file():
        raise ValueError(f"Требуется файл {_INDEX} в {path}")
    _check_index(_json(index), path)
    _check_snapshot_files(path, root)
    return str(path)


def _lora(root, name):
    path = _asset(root, name)
    if Path(name).suffix != ".safetensors" or not path.is_file():
        raise ValueError("LoRA должна быть локальным файлом .safetensors")
    # A .safetensors link in a local HF cache can target an extensionless blob.
    return str(root / name)


def catalog() -> tuple[list[str], list[str]]:
    checkpoints, loras = [], []
    cp_root, lora_root = _root("checkpoints"), _root("loras")
    for index in cp_root.rglob(_INDEX):
        name = index.parent.relative_to(cp_root).as_posix()
        try:
            _checkpoint(cp_root, name)
        except (OSError, ValueError):
            continue
        checkpoints.append(name)
    for path in lora_root.rglob("*"):
        if path.suffix != ".safetensors":
            continue
        name = path.relative_to(lora_root).as_posix()
        try:
            _lora(lora_root, name)
        except (OSError, ValueError):
            continue
        loras.append(name)
    return sorted(checkpoints), sorted(loras)


def _integer(value, name, minimum, maximum):
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str) and re.fullmatch(r"-?\d{1,20}", value.strip()):
        value = int(value)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name}: ожидается целое число от {minimum} до {maximum}")
    return value


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name}: ожидается число")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: ожидается число") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name}: ожидается конечное число")
    return value


def canvas_size(aspect, short_edge) -> tuple[int, int]:
    """Return (width, height); scale Diffusers v0.43.0's pixel budget with the preset."""
    short_edge = _integer(short_edge, "Размер", 544, 1024)
    if short_edge not in (544, 768, 1024) or aspect not in _ASPECTS:
        raise ValueError("Неизвестное соотношение сторон или размер")
    w, h = map(int, aspect.split(":"))
    scale = min(short_edge / min(w, h), math.sqrt(short_edge**2 * (1344 / 768) / (w * h)))
    return round(w * scale / 32) * 32, round(h * scale / 32) * 32


def _media(value, kind):
    try:
        path = _local_path(value, kind).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"{kind}: файл недоступен: {value}") from exc
    if not path.is_file() or (kind == "image" and path.suffix.lower() not in _IMAGE_EXT):
        raise ValueError(f"{kind}: требуется локальный медиафайл нужного типа: {path}")
    return str(path)


def _clip_duration(path, kind):
    stream = "V:0" if kind == "video" else "a:0"
    command = [
        "ffprobe", "-v", "error", "-protocol_whitelist", "file",
        "-format_whitelist", "mov,matroska,webm,avi,mpeg,mpegts,mp3,wav,flac,ogg,aac,aiff,asf",
        "-select_streams", stream, "-show_entries", "stream=duration:format=duration",
        "-of", "json", path,
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=15)
        metadata = json.loads(result.stdout)
        duration = metadata["streams"][0].get("duration")
        if duration in (None, "N/A"):
            duration = metadata["format"]["duration"]
        duration = float(duration)
    except FileNotFoundError as exc:
        raise ValueError("Для проверки длительности требуется ffprobe в PATH") from exc
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"ffprobe не смог прочитать {kind}: {path}") from exc
    if not 2 <= duration <= 15:
        raise ValueError(f"{kind}: длительность каждого файла должна быть от 2 до 15 с: {path}")
    return duration


def _files(values, kind, limit):
    if values is None:
        return ()
    if not isinstance(values, (tuple, list)) or len(values) > limit:
        raise ValueError(f"{kind}: ожидается список (максимум {limit} файлов)")
    return tuple(_media(path, kind) for path in values)


def _loras(rows):
    if rows is None:
        return ()
    if not isinstance(rows, (list, tuple)):
        raise ValueError("LoRA: ожидается таблица имён и весов")
    selected = []
    seen = set()
    root = _root("loras")
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("LoRA: ожидаются имя и вес")
        name, weight = row
        if name is None or isinstance(name, str) and not name.strip():
            continue  # Unused Dataframe row.
        path = _lora(root, name)
        weight = _number(weight, "Вес LoRA")
        target = Path(path).resolve()
        if target in seen or len(selected) >= 16 or abs(weight) > 16:
            raise ValueError("LoRA: максимум 16 разных адаптеров, абсолютный вес не более 16")
        seen.add(target)
        selected.append((path, weight))
    return tuple(selected)


def make_request(mode, prompt, first, last, images, videos, audios, duration, aspect,
                 short_edge, seed, steps, video_shift, audio_shift, checkpoint, lora_rows) -> Request:
    if mode not in ("text", "first", "last", "frames", "reference"):
        raise ValueError("Неизвестный режим MiniMax-H3")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 32768:
        raise ValueError("Введите непустой prompt длиной до 32768 символов")
    width, height = canvas_size(aspect, short_edge)
    duration = _integer(duration, "Длительность", 5, 14)
    steps = _integer(steps, "Количество точек sigma", 2, 100)
    seed = _integer(seed, "Seed", -1, 2**64 - 1)
    if seed == -1:
        seed = secrets.randbits(32)
    video_shift = _number(video_shift, "Video shift")
    audio_shift = _number(audio_shift, "Audio shift")
    if not (0 < video_shift <= 100 and 0 < audio_shift <= 100):
        raise ValueError("Video shift и audio shift должны быть больше 0 и не более 100")

    first = _media(first, "image") if mode in ("first", "frames") else None
    last = _media(last, "image") if mode in ("last", "frames") else None
    if mode == "reference":
        images = _files(images, "image", 9)
        videos = _files(videos, "video", 3)
        audios = _files(audios, "audio", 3)
        if not images and not videos:
            raise ValueError("Нужен минимум один референс изображения или видео")
        if len(images) + len(videos) + len(audios) > 12:
            raise ValueError("Максимум 12 референсов суммарно")
        references = images + videos + audios
        if len(set(references)) != len(references):
            raise ValueError("Один референс можно добавить только один раз")
        for kind, paths in (("video", videos), ("audio", audios)):
            if math.fsum(_clip_duration(path, kind) for path in paths) > 15:
                raise ValueError(f"{kind}: суммарная длительность не должна превышать 15 с")
    else:
        images = videos = audios = ()

    return Request(mode=mode, prompt=prompt.strip(), first=first, last=last, images=images,
                   videos=videos, audios=audios, duration=duration, aspect=aspect, seed=seed,
                   width=width, height=height, steps=steps, video_shift=video_shift, audio_shift=audio_shift,
                   checkpoint=_checkpoint(_root("checkpoints"), checkpoint), loras=_loras(lora_rows))
