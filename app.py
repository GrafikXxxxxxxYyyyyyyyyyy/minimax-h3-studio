import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from argparse import ArgumentParser
from dataclasses import replace
import json
import math
from pathlib import Path
from queue import Empty, Queue
import re
import statistics
import subprocess
from threading import Lock, Thread
import time
from time import monotonic
from uuid import uuid4

import gradio as gr
from gradio_client import utils as client_utils

from studio_request import canvas_size, catalog, make_request


ROOT = Path(__file__).resolve().parent
MODES = [("Только текст", "text"), ("Старт с картинки", "first"), ("Финал на картинке", "last"),
         ("Старт и финал", "frames"), ("По референсам", "reference")]
HINTS = {
    "text": "Опишите сцену, движение камеры и звук. Видеоряд и стереодорожка создаются вместе.",
    "first": "Загрузите кадр, с которого начинается сцена. В сценарии опишите, что происходит дальше.",
    "last": "Загрузите финальный кадр. Опишите движение, которое приводит сцену к нему.",
    "frames": "Задайте начало и конец сцены. Опишите переход, движение объектов и звук.",
    "reference": "Добавьте картинки, видео и звук в том порядке, в котором модель должна их читать. "
                 "Под файлами появятся теги — вставляйте их в сценарий.",
}
EXTENSIONS = {
    "image": (".png", ".jpg", ".jpeg", ".webp"),
    "video": (".mp4", ".mov", ".webm", ".mkv"),
    "audio": (".wav", ".mp3", ".flac", ".m4a", ".ogg"),
}
# Each Turbo adapter runs at the step count and shifts its authors document
# (ModelTC/Minimax-H3-Turbo, LightX2V configs). The scale is 1 where the file
# records its own alpha; FL2VA v0.1 records none and was trained with 8/128.
# The 8-step Ref2VA file has no published shift; 12/3 is the Ref2VA default.
TURBO = "lightx2v/minimax_h3_"
PRESETS = {
    "draft": {"label": "Черновик", "points": 5, "edge": 544, "turbo": {
        "transformer": (TURBO + "fl2v_turbo_4step_v0.1.safetensors", 0.0625),
        "transformer_ref": (TURBO + "ref2v_turbo_4step_v0.1_bf16.safetensors", 1.0)}},
    "standard": {"label": "Стандарт", "points": 9, "edge": 768, "turbo": {
        "transformer": (TURBO + "fl2v_turbo_8step_v1.2_768p_bf16.safetensors", 1.0),
        "transformer_ref": (TURBO + "ref2v_turbo_8step_v1.1_768p_bf16.safetensors", 1.0)}},
    "max": {"label": "Максимум", "points": 50, "edge": None, "turbo": None},
}
PRESET_CHOICES = [("Черновик · 4 шага", "draft"), ("Стандарт · 8 шагов", "standard"),
                  ("Максимум · 49 шагов", "max"), ("Вручную", "manual")]
STAGES = (("Loading ", "Загрузка чекпойнта"), ("Reusing ", "Модель уже в памяти"),
          ("Loaded ", "Подключение LoRA"), ("Generating ", "Кодирование условий и подготовка латентов"),
          ("Decoding ", "Декодирование видео и звука"), ("Encoding ", "Запись MP4 со стереозвуком"))

_gpu_lock = Lock()
_gpu = {"stage": "GPU свободна", "done": None, "total": None, "started": None, "ended": None,
        "marks": (), "stopping": False}
_history_lock = Lock()
_render_lock = Lock()


def human(seconds):
    seconds = max(0, round(seconds))
    if seconds < 90:
        return f"{seconds} с"
    minutes = round(seconds / 60)
    return f"{minutes} мин" if minutes < 60 else f"{minutes // 60} ч {minutes % 60} мин"


def passes(count):
    if count % 10 == 1 and count % 100 != 11:
        word = "проход"
    elif count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        word = "прохода"
    else:
        word = "проходов"
    return f"{count} {word} модели"


def frame_count(seconds):
    return 5 + ((int(seconds) * 24 - 5 + 16) // 17) * 17


def partition_of(mode):
    return "transformer_ref" if mode == "reference" else "transformer"


def gpu_panel():
    with _gpu_lock:
        state = dict(_gpu)
    parts = [state["stage"]]
    running = state["started"] is not None and state["ended"] is None
    if state["started"] is not None:
        parts.append(f"прошло {human((state['ended'] or monotonic()) - state['started'])}")
    marks = state["marks"]
    # The first step also moves the model onto the GPU, so it is not typical.
    if running and state["done"] is not None and len(marks) >= 3:
        typical = statistics.median(b - a for a, b in zip(marks[1:], marks[2:]))
        left = (state["total"] - state["done"]) * typical - (monotonic() - marks[-1])
        parts.append(f"осталось около {human(left)}")
    if running and state["stopping"]:
        parts.append("останавливается после текущего шага")
    if state["done"] is not None:
        bar = f'<progress aria-label="Завершённые шаги" value="{state["done"]}" max="{state["total"]}"></progress>'
    elif running:
        bar = '<progress aria-label="Выполняется"></progress>'
    else:
        bar = ""
    return (f'<section class="gpu-meter"><small>GPU · ОБЩИЙ ПРОГРЕСС</small>'
            f'<strong>{" · ".join(parts)}</strong>{bar}</section>')


def render_on_gpu(run, request, output, messages, cancelled=()):
    started = monotonic()
    marks = []

    def state(stage, done=None, total=None, ended=None):
        with _gpu_lock:
            _gpu.update(stage=stage, done=done, total=total, started=started, ended=ended, marks=tuple(marks))
            if ended is not None:
                _gpu["stopping"] = False

    def report(message):
        # Only stage names and numeric counters are shared between browser sessions.
        stage = None
        if match := re.fullmatch(r"Denoising (\d+)/(\d+)", message):
            step, total = map(int, match.groups())
            marks.append(monotonic())
            stage = f"Генерация · шаг {step}/{total}"
            state(stage, step - 1, total)
        else:
            for prefix, text in STAGES:
                if message.startswith(prefix):
                    if prefix == "Decoding ":
                        marks.append(monotonic())
                    stage = text
                    state(stage)
                    break
        messages.put(stage or message)

    with _gpu_lock:
        _gpu["stopping"] = False
    state("Подготовка входных данных")
    try:
        run(request, output, report)
    except cancelled:
        state("Остановлено · GPU свободна", ended=monotonic())
        raise
    except Exception:
        state("Генерация завершилась ошибкой", ended=monotonic())
        raise
    ended = monotonic()
    state("Готово · GPU свободна", ended=ended)
    steps = [b - a for a, b in zip(marks, marks[1:])]
    return {"seconds": ended - started, "first_step_seconds": steps[0] if steps else None,
            "step_seconds": statistics.median(steps[1:]) if len(steps) > 1 else None}


def render_job(engine, request, output, messages, record):
    """Render in a thread of its own: a closed tab or a dropped tunnel neither stalls nor loses it."""
    try:
        with _render_lock:
            timing = render_on_gpu(engine.run, request, output, messages, engine.Cancelled)
            item = {**record, "created": time.time(), **timing}
            with _history_lock, (output.parent / "history.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(item, ensure_ascii=False) + "\n")
        messages.put(("done", timing))
    except engine.Cancelled:
        messages.put(("stopped", None))
    except Exception as exc:
        messages.put(("failed", str(exc)))


def stop_render():
    with _gpu_lock:
        running = _gpu["started"] is not None and _gpu["ended"] is None
        if running:
            _gpu["stopping"] = True
    if not running:
        return "Сейчас ничего не генерируется."
    import local_engine as engine

    engine.cancel()
    return "Останавливаю: модель закончит текущий шаг и освободит GPU."


def history(limit=60):
    try:
        lines = (ROOT / "outputs" / "history.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    items = []
    for line in reversed(lines):
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            items.append(item)
            if len(items) >= limit:
                break
    return items


def estimate(partition, width, height, frames, evaluations):
    """(seconds, exact) from the closest render measured on this machine, or None."""
    work = width * height * frames
    best = None
    for item in history(400):
        try:
            measured = item["width"] * item["height"] * item["frames"]
            if item["partition"] != partition or not item["step_seconds"] or measured <= 0:
                continue
            distance = abs(math.log(work / measured))
            overhead = max(0.0, item["seconds"] - item["step_seconds"] * (item["points"] - 1))
        except (KeyError, TypeError, ValueError):
            continue
        if best is None or distance < best[0]:
            best = (distance, overhead + item["step_seconds"] * work / measured * evaluations, measured == work)
    return best and best[1:]


def manual_steps(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value) or not 1 <= value <= 99:
        raise ValueError("Шаги модели: ожидается целое число от 1 до 99")
    return int(value)


def plan_text(mode, preset, steps, aspect, edge, duration):
    try:
        width, height = canvas_size(aspect, edge)
        frames = frame_count(duration)
        evaluations = manual_steps(steps) if preset == "manual" else PRESETS[preset]["points"] - 1
    except (KeyError, TypeError, ValueError):
        return ""
    text = f"{passes(evaluations)} · {width}×{height} · {frames / 24:.1f} с видео"
    guess = estimate(partition_of(mode), width, height, frames, evaluations)
    if guess is None:
        return text + " · время появится после первого ролика на этой GPU"
    seconds, exact = guess
    return text + (f" · около {human(seconds)}" if exact else f" · грубо {human(seconds)}, по ролику другого размера")


def history_update():
    choices = []
    for item in history():
        try:
            name = item["file"]
            if Path(name).name != name or not (ROOT / "outputs" / name).is_file():
                continue
            label = PRESETS.get(item["preset"], {"label": "Вручную"})["label"]
            choices.append((f"{time.strftime('%d.%m %H:%M', time.localtime(item['created']))} · {label} · "
                            f"{item['width']}×{item['height']} · {human(item['seconds'])} — {item['prompt'][:60]}", name))
        except (KeyError, TypeError, ValueError):
            continue
    return gr.update(choices=choices, value=None)


def recall(name):
    if not name:  # the list was closed without a choice
        return (gr.skip(),) * 14
    item = next((i for i in history() if i.get("file") == name), None)
    path = ROOT / "outputs" / str(name)
    if item is None or Path(str(name)).name != name or not path.is_file():
        raise gr.Error("Этого ролика больше нет на диске.")
    preset = item.get("preset") if item.get("preset") in PRESETS else "manual"
    # A preset adds its own accelerator again; only the user's rows return to the stack.
    rows = [list(row) for row in item["loras"]
            if preset == "manual" or "turbo" not in Path(str(row[0])).name.lower()]
    return (str(path), str(path), item["mode"], item["prompt"], preset, item["aspect"], item["edge"],
            item["duration"], item["seed"], item["points"] - 1, *item["shifts"], rows,
            "Настройки ролика возвращены в форму. Картинки и референсы загрузите заново.")


def lora_choices(mode, preset):
    other = "_fl2v_" if mode == "reference" else "_ref2v_"
    return [name for name in catalog()[1]
            if other not in Path(name).name.lower() and (preset == "manual" or "turbo" not in Path(name).name.lower())]


def resolve_preset(preset, mode, steps, video_shift, audio_shift, rows):
    rows = [list(row) for row in (rows or []) if row and row[0]]
    if preset != "manual" and preset not in PRESETS:
        raise ValueError("Неизвестный режим скорости")
    if preset != "manual":
        rows = [row for row in rows if "turbo" not in Path(str(row[0])).name.lower()]
    other = "_fl2v_" if mode == "reference" else "_ref2v_"
    for row in rows:
        if other in Path(str(row[0])).name.lower():
            raise ValueError(f"LoRA {Path(str(row[0])).name} обучена для другого режима сцены. "
                             "Уберите её из стека в «Модель и стили LoRA».")
    if preset == "manual":
        # The engine counts sigma grid points: one more than the model passes.
        return manual_steps(steps) + 1, video_shift, audio_shift, rows
    if PRESETS[preset]["turbo"]:
        name, scale = PRESETS[preset]["turbo"][partition_of(mode)]
        if name not in catalog()[1]:
            raise ValueError(f"Ускоритель {Path(name).name} не найден в models/loras. "
                             "Запустите install.sh ещё раз или выберите «Максимум».")
        rows.insert(0, [name, scale])
    return PRESETS[preset]["points"], 12.0, 3.0, rows


class LocalStudio(gr.Blocks):
    def get_block_name(self):
        return "blocks"

    def validate_inputs(self, block_fn, inputs):
        super().validate_inputs(block_fn, inputs)

        def local_upload(file):
            if not Path(file["path"]).is_absolute() or file["path"].startswith("//"):
                raise ValueError("Загрузите медиафайл с диска: внешние URL не поддерживаются.")
            return file

        # Gradio processes FileData before invoking the generation callback.
        client_utils.traverse(inputs, local_upload, client_utils.is_file_obj_with_meta)


def split_refs(paths):
    groups = {k: [] for k in EXTENSIONS}
    for path in paths:
        for kind, extensions in EXTENSIONS.items():
            if Path(path).suffix.lower() in extensions:
                groups[kind].append(path)
                break
        else:
            raise ValueError(f"Неизвестный формат: {Path(path).name}")
    return tuple(groups.values())


def has_sound(path):
    try:
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                "stream=index", "-of", "csv=p=0", str(path)],
                               capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(probe.stdout.strip())


def reference_tags(paths):
    """Labels exactly as MiniMax-H3 numbers them: per modality, in upload order."""
    counts = {"Picture": 0, "Audio": 0, "Video": 0}
    tags = []

    def add(kind, note):
        counts[kind] += 1
        tag = f"<{kind} {counts[kind]}>"
        tags.append((f"{tag} — {note}", tag))

    for path in paths or ():
        name, suffix = Path(path).name, Path(path).suffix.lower()
        if suffix in EXTENSIONS["image"]:
            add("Picture", name)
        elif suffix in EXTENSIONS["audio"]:
            add("Audio", name)
        elif suffix in EXTENSIONS["video"]:
            # A video's own soundtrack is presented to the model before its frames.
            if has_sound(path):
                add("Audio", f"звук из {name}")
            add("Video", name)
    return tags


def tags_update(mode, paths):
    tags = reference_tags(paths) if mode == "reference" else []
    return gr.update(choices=tags, value=None, visible=bool(tags))


def insert_tag(tag, prompt):
    if not tag:
        return gr.skip(), gr.skip()
    prompt = prompt or ""
    return prompt + ("" if not prompt or prompt.endswith((" ", "\n")) else " ") + tag, None


def run_scene(mode, prompt, first, last, refs, duration, aspect, edge, seed, steps,
              video_shift, audio_shift, checkpoint, adapters, preset="manual"):
    try:
        points, video_shift, audio_shift, rows = resolve_preset(preset, mode, steps, video_shift, audio_shift, adapters)
        paths = tuple(refs or ()) if mode == "reference" else ()
        request = make_request(mode, prompt, first, last, *split_refs(paths), duration, aspect, edge,
                               seed, points, video_shift, audio_shift, checkpoint, rows)
        request = replace(request, reference_order=tuple(str(Path(p).resolve()) for p in paths))
    except (ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc
    import local_engine as engine

    output = ROOT / "outputs" / f"h3-{request.seed}-{uuid4().hex[:10]}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    record = {"file": output.name, "mode": mode, "preset": preset, "prompt": request.prompt,
              "aspect": aspect, "edge": edge, "duration": duration, "seed": request.seed, "points": points,
              "width": request.width, "height": request.height, "frames": frame_count(duration),
              "partition": partition_of(mode), "shifts": [request.video_shift, request.audio_shift],
              "loras": [[str(name), scale] for name, scale in rows]}
    messages = Queue()
    busy = _render_lock.locked()
    Thread(target=render_job, args=(engine, request, output, messages, record), daemon=True).start()
    yield None, None, ("GPU занята предыдущим роликом. Этот начнётся сразу после него." if busy else
                       f"Запуск · seed {request.seed} · {request.width} × {request.height}")
    while True:
        try:
            message = messages.get(timeout=2)
        except Empty:
            # Returning to Gradio between steps lets it drop a closed tab at once;
            # the render itself continues and lands in the history.
            yield gr.skip(), gr.skip(), gr.skip()
            continue
        if isinstance(message, tuple):
            break
        yield gr.skip(), gr.skip(), str(message)
    outcome, detail = message
    if outcome == "failed":
        raise gr.Error(detail)
    if outcome == "stopped":
        yield None, None, "Остановлено. GPU свободна."
        return
    yield str(output), str(output), f"Готово за {human(detail['seconds'])} · seed {request.seed}"


def mode_fields(mode, refs=None, preset="draft"):
    return (HINTS[mode], gr.update(visible=mode in ("first", "frames")),
            gr.update(visible=mode in ("last", "frames")), gr.update(visible=mode == "reference"),
            tags_update(mode, refs), gr.update(choices=lora_choices(mode, preset), value=None))


def preset_fields(preset, mode):
    return gr.update(visible=preset == "manual"), gr.update(choices=lora_choices(mode, preset), value=None)


def preset_edge(preset):
    edge = PRESETS.get(preset, {}).get("edge")
    return gr.update(value=edge) if edge else gr.update()


def clip_length(seconds):
    frames = frame_count(seconds)
    return f"{frames} кадров · {frames / 24:.2f} с после выравнивания VAE"


def suggested_scale(name):
    """The documented scale of a known accelerator; 1 for everything else."""
    known = {file: scale for preset in PRESETS.values() if preset["turbo"] for file, scale in preset["turbo"].values()}
    return known.get(name, 1.0)


def add_adapter(name, scale, rows):
    if not name:
        raise gr.Error("Сначала выберите файл LoRA.")
    rows = [list(row) for row in (rows or []) if row and row[0]]
    if any(row[0] == name for row in rows):
        raise gr.Error("Этот адаптер уже в списке. Его силу можно изменить прямо в таблице.")
    return rows + [[name, scale]]


def refresh(checkpoint, adapter, mode="text", preset="manual"):
    checkpoints = catalog()[0]
    adapters = lora_choices(mode, preset)
    return (gr.update(choices=checkpoints, value=checkpoint if checkpoint in checkpoints else next(iter(checkpoints), None)),
            gr.update(choices=adapters, value=adapter if adapter in adapters else None))


def build():
    checkpoints = catalog()[0]
    with LocalStudio(title="H3 / Монтажная") as ui:
        gr.HTML('<header class="mast"><b>H3 <i>/</i> МОНТАЖНАЯ</b><span>SELF-HOSTED &nbsp; / &nbsp; MINIMAX H3</span></header>'
                '<section class="cover"><small>VIDEO + AUDIO &nbsp; / &nbsp; 24 FPS</small>'
                '<h1>Новая сцена</h1><p>От сценария и ключевых кадров до видео со стереозвуком.</p></section>')
        progress = gr.HTML(gpu_panel(), elem_id="gpu-live-panel")
        timer = gr.Timer(1.0)
        ui.load(gpu_panel, outputs=progress, queue=False, show_progress="hidden", api_visibility="private")
        timer.tick(gpu_panel, outputs=progress, queue=False, show_progress="hidden", api_visibility="private")
        with gr.Row():
            with gr.Column(scale=6, min_width=320):
                gr.Markdown("### 1 &nbsp; Что есть на входе")
                mode = gr.Radio(MODES, value="text", label="Режим сцены")
                hint = gr.Textbox(value=HINTS["text"], show_label=False, interactive=False, container=False)
                with gr.Row():
                    first = gr.Image(label="Первый кадр", type="filepath", sources=["upload"], visible=False)
                    last = gr.Image(label="Последний кадр", type="filepath", sources=["upload"], visible=False)
                refs = gr.File(label="Референсы по порядку · до 9 изображений, 3 видео, 3 аудио, всего до 12",
                               file_count="multiple", file_types=sum((list(v) for v in EXTENSIONS.values()), []),
                               type="filepath", visible=False)
                tags = gr.Radio([], label="Теги референсов · нажмите, чтобы вставить в сценарий", visible=False)
                gr.Markdown("### 2 &nbsp; Сценарий")
                prompt = gr.Textbox(label="Сценарий и звук", lines=6,
                                    placeholder="Опишите действие, ракурс, движение камеры, речь и звуки сцены…")
                gr.Markdown("### 3 &nbsp; Кадр")
                with gr.Row():
                    aspect = gr.Dropdown(["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"], value="16:9", label="Формат")
                    edge = gr.Radio([544, 768, 1024], value=PRESETS["draft"]["edge"], label="Короткая сторона, px")
                duration = gr.Slider(5, 14, value=5, step=1, label="Целевая длина, с")
                length = gr.Textbox(value=clip_length(5), interactive=False, show_label=False, container=False)
            with gr.Column(scale=5, min_width=300):
                gr.Markdown("### 4 &nbsp; Скорость и качество")
                preset = gr.Radio(PRESET_CHOICES, value="draft", label="Режим",
                                  info="Черновик — быстро проверить идею. Стандарт — рабочее качество. "
                                       "Максимум — без ускорителя, проходов модели в 6–12 раз больше.")
                plan = gr.Textbox(value=plan_text("text", "draft", 8, "16:9", PRESETS["draft"]["edge"], 5),
                                  label="Что будет посчитано", interactive=False, elem_id="plan")
                with gr.Group(visible=False) as manual:
                    steps = gr.Slider(1, 99, value=8, step=1, label="Шаги модели",
                                      info="Сколько раз модель проходит по ролику. Ускоритель здесь не подключается сам: "
                                           "добавьте его в «Модель и стили LoRA», сила подставится.")
                    with gr.Row():
                        vshift = gr.Number(value=12, label="Video shift")
                        ashift = gr.Number(value=3, label="Audio shift")
                with gr.Row():
                    generate = gr.Button("Сгенерировать сцену", variant="primary", elem_id="render", scale=3)
                    stop = gr.Button("Остановить", variant="stop", elem_id="stop", scale=1)
                status = gr.Textbox(value="Здесь появятся события вашего запроса.", label="Ваш запрос в этой вкладке",
                                    interactive=False)
                with gr.Accordion("Модель и стили LoRA", open=False):
                    checkpoint = gr.Dropdown(checkpoints, value=next(iter(checkpoints), None), label="Локальный чекпойнт",
                                             info="Diffusers snapshot из models/checkpoints. Для референсов нужен transformer_ref.")
                    adapter = gr.Dropdown(lora_choices("text", "draft"), label="Локальная LoRA",
                                          info="Показаны файлы, совместимые с выбранным режимом сцены. "
                                               "Ускоритель подключается режимом скорости сам.")
                    with gr.Row():
                        scale = gr.Number(value=1.0, label="Сила LoRA")
                        add = gr.Button("Добавить в стек")
                    stack = gr.Dataframe(headers=["Файл", "Сила"], datatype=["str", "number"], type="array",
                                         value=[], interactive=True, label="Активные адаптеры")
                    with gr.Row():
                        clear = gr.Button("Очистить стек", size="sm")
                        rescan = gr.Button("Обновить список локальных весов", size="sm")
                with gr.Accordion("Дополнительно", open=False):
                    seed = gr.Number(value=-1, precision=0, label="Seed · −1 для случайного")
        gr.Markdown("### 5 &nbsp; Просмотр")
        video = gr.Video(label="Готовая сцена · видео + звук", interactive=False)
        download = gr.File(label="Скачать исходный MP4", interactive=False)
        with gr.Accordion("История роликов", open=False) as archive:
            past = gr.Dropdown([], label="Готовые ролики",
                               info="Выберите ролик: он откроется в плеере, а его настройки вернутся в форму.")

        planned = [mode, preset, steps, aspect, edge, duration]
        mode.change(mode_fields, [mode, refs, preset], [hint, first, last, refs, tags, adapter], queue=False)
        refs.change(tags_update, [mode, refs], tags, queue=False)
        tags.input(insert_tag, [tags, prompt], [prompt, tags], queue=False)
        preset.change(preset_fields, [preset, mode], [manual, adapter], queue=False)
        # Only a click suggests the preset's size; a recalled render keeps its own.
        # The plan is recomputed after the suggested size has reached the form.
        preset.input(preset_edge, preset, edge, queue=False).then(
            plan_text, planned, plan, queue=False, show_progress="hidden")
        gr.on([ui.load, *(part.change for part in planned)], plan_text, planned, plan,
              queue=False, show_progress="hidden", trigger_mode="always_last")
        duration.change(clip_length, duration, length, queue=False)
        rescan.click(refresh, [checkpoint, adapter, mode, preset], [checkpoint, adapter], queue=False)
        adapter.change(suggested_scale, adapter, scale, queue=False, show_progress="hidden")
        add.click(add_adapter, [adapter, scale, stack], stack, queue=False)
        clear.click(lambda: [], outputs=stack, queue=False)
        # A render started from a tab that was closed since is found here as well.
        gr.on([ui.load, archive.expand], history_update, outputs=past, queue=False, show_progress="hidden")
        past.input(recall, past, [video, download, mode, prompt, preset, aspect, edge, duration, seed,
                                  steps, vshift, ashift, stack, status], queue=False,
                   trigger_mode="always_last")  # a choice made while an empty event is in flight still applies
        stop.click(stop_render, outputs=status, queue=False)
        generate.click(run_scene, [mode, prompt, first, last, refs, duration, aspect, edge, seed, steps,
                                   vshift, ashift, checkpoint, stack, preset], [video, download, status],
                       concurrency_limit=1, concurrency_id="gpu", api_name="generate"
                       ).then(history_update, outputs=past, queue=False, show_progress="hidden"
                              ).then(plan_text, planned, plan, queue=False, show_progress="hidden")
    return ui.queue(default_concurrency_limit=1)


if __name__ == "__main__":
    parser = ArgumentParser(description="MiniMax H3 Studio · локальный инференс")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build().launch(server_name="127.0.0.1", server_port=args.port, share=False, footer_links=[],
                   allowed_paths=[ROOT / "outputs"],
                   css_paths=[ROOT / "studio.css"], theme=gr.themes.Base(font=["system-ui", "sans-serif"]))
