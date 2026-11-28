import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from queue import Queue
import re
from threading import Lock
from time import monotonic
from uuid import uuid4

import gradio as gr
from gradio_client import utils as client_utils

from studio_request import catalog, make_request


ROOT = Path(__file__).resolve().parent
MODES = [("Сценарий", "text"), ("Первый кадр", "first"), ("Последний кадр", "last"),
         ("Два кадра", "frames"), ("Референсы", "reference")]
HINTS = {
    "text": "Опишите сцену, движение камеры и звук. Видеоряд и стереодорожка создаются вместе.",
    "first": "Загрузите кадр, с которого начинается сцена. Промптом задайте, что происходит дальше.",
    "last": "Загрузите финальный кадр. Опишите движение, которое приводит сцену к нему.",
    "frames": "Задайте начало и конец сцены. Опишите переход, движение объектов и звук.",
    "reference": "Добавьте референсы в порядке сценария. Ссылайтесь на них как <Picture 1>, <Video 1>, <Audio 1>.",
}
EXTENSIONS = {
    "image": (".png", ".jpg", ".jpeg", ".webp"),
    "video": (".mp4", ".mov", ".webm", ".mkv"),
    "audio": (".wav", ".mp3", ".flac", ".m4a", ".ogg"),
}

_gpu_lock = Lock()
_gpu_state = ("GPU свободна", None, None, None, None)


def gpu_panel():
    with _gpu_lock:
        stage, done, total, started, ended = _gpu_state
    elapsed = "" if started is None else f" · {int((ended or monotonic()) - started)} с"
    if done is not None:
        bar = f'<progress aria-label="Завершённые шаги" value="{done}" max="{total}"></progress>'
    elif started is not None and ended is None:
        bar = '<progress aria-label="Выполняется"></progress>'
    else:
        bar = ""
    return (f'<section class="gpu-meter"><small>GPU · ОБЩИЙ ПРОГРЕСС</small>'
            f'<strong>{stage}{elapsed}</strong>{bar}</section>')


def render_on_gpu(run, request, output, messages):
    started = monotonic()

    def state(stage, done=None, total=None, ended=None):
        global _gpu_state
        with _gpu_lock:
            _gpu_state = (stage, done, total, started, ended)

    def report(message):
        # Only stage names and numeric counters are shared between browser sessions.
        if match := re.fullmatch(r"Denoising (\d+)/(\d+)", message):
            step, total = map(int, match.groups())
            state(f"Генерация · шаг {step}/{total}", step - 1, total)
        elif message.startswith("Loading "):
            state("Загрузка чекпойнта")
        elif message.startswith("Loaded "):
            state("Подключение LoRA")
        elif message.startswith("Generating "):
            state("Кодирование условий и подготовка латентов")
        elif message.startswith("Decoding "):
            state("Декодирование видео и звука")
        elif message.startswith("Encoding "):
            state("Запись MP4 со стереозвуком")
        messages.put(message)

    state("Подготовка входных данных")
    try:
        run(request, output, report)
    except Exception:
        state("Генерация завершилась ошибкой", ended=monotonic())
        raise
    state("Готово · GPU свободна", ended=monotonic())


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


def run_scene(mode, prompt, first, last, refs, duration, aspect, edge, seed, steps,
              video_shift, audio_shift, checkpoint, adapters):
    try:
        paths = tuple(refs or ()) if mode == "reference" else ()
        request = make_request(mode, prompt, first, last, *split_refs(paths), duration, aspect, edge,
                               seed, steps, video_shift, audio_shift, checkpoint, adapters)
        request = replace(request, reference_order=tuple(str(Path(p).resolve()) for p in paths))
    except (ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc
    from local_engine import run

    output = ROOT / "outputs" / f"h3-{request.seed}-{uuid4().hex[:10]}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    yield None, None, f"Подготовка · seed {request.seed} · {request.width} × {request.height}"
    messages = Queue()
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(render_on_gpu, run, request, output, messages)
        job.add_done_callback(lambda _: messages.put(None))
        while (message := messages.get()) is not None:
            yield gr.skip(), gr.skip(), str(message)
        try:
            job.result()
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
    yield str(output), str(output), f"Готово за {monotonic()-started:.1f} с · seed {request.seed}"


def mode_fields(mode):
    return (HINTS[mode], gr.update(visible=mode in ("first", "frames")),
            gr.update(visible=mode in ("last", "frames")), gr.update(visible=mode == "reference"))


def clip_length(seconds):
    frames = 5 + ((int(seconds) * 24 - 5 + 16) // 17) * 17
    return f"{frames} кадров · {frames / 24:.2f} с после выравнивания VAE"


def add_adapter(name, scale, rows):
    if not name:
        raise gr.Error("Сначала выберите файл LoRA.")
    rows = [list(row) for row in (rows or []) if row and row[0]]
    if any(row[0] == name for row in rows):
        raise gr.Error("Этот адаптер уже в списке. Его силу можно изменить прямо в таблице.")
    return rows + [[name, scale]]


def refresh(checkpoint, adapter):
    checkpoints, adapters = catalog()
    return (gr.update(choices=checkpoints, value=checkpoint if checkpoint in checkpoints else next(iter(checkpoints), None)),
            gr.update(choices=adapters, value=adapter if adapter in adapters else None))


def build():
    checkpoints, adapters = catalog()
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
                gr.Markdown("### 01 &nbsp; Материал")
                mode = gr.Radio(MODES, value="text", label="Режим сцены")
                hint = gr.Textbox(value=HINTS["text"], show_label=False, interactive=False, container=False)
                with gr.Row():
                    first = gr.Image(label="Первый кадр", type="filepath", sources=["upload"], visible=False)
                    last = gr.Image(label="Последний кадр", type="filepath", sources=["upload"], visible=False)
                refs = gr.File(label="Референсы по порядку · до 9 изображений, 3 видео, 3 аудио, всего до 12",
                               file_count="multiple", file_types=sum((list(v) for v in EXTENSIONS.values()), []),
                               type="filepath", visible=False)
                prompt = gr.Textbox(label="Сценарий и звук", lines=5,
                                    placeholder="Опишите действие, ракурс, движение камеры, речь и звуки сцены…")
                gr.Markdown("### 02 &nbsp; Кадр")
                with gr.Row():
                    aspect = gr.Dropdown(["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"], value="16:9", label="Формат")
                    edge = gr.Radio([544, 768, 1024], value=768, label="Короткая сторона, px")
                duration = gr.Slider(5, 14, value=5, step=1, label="Целевая длина, с")
                length = gr.Textbox(value=clip_length(5), interactive=False, show_label=False, container=False)
            with gr.Column(scale=5, min_width=300):
                gr.Markdown("### 03 &nbsp; Машинное отделение")
                checkpoint = gr.Dropdown(checkpoints, value=next(iter(checkpoints), None), label="Локальный чекпойнт",
                                         info="Diffusers snapshot из models/checkpoints. Для референсов нужен transformer_ref.")
                with gr.Accordion("LoRA · стек адаптеров", open=True):
                    adapter = gr.Dropdown(adapters, label="Локальная LoRA", info="Файлы .safetensors из models/loras")
                    with gr.Row():
                        scale = gr.Number(value=1.0, label="Сила LoRA")
                        add = gr.Button("Добавить в стек")
                    stack = gr.Dataframe(headers=["Файл", "Сила"], datatype=["str", "number"], type="array",
                                         value=[], interactive=True, label="Активные адаптеры")
                    clear = gr.Button("Очистить стек", size="sm")
                rescan = gr.Button("Обновить список локальных весов", size="sm")
                with gr.Accordion("Сэмплирование", open=False):
                    seed = gr.Number(value=-1, precision=0, label="Seed · −1 для случайного")
                    steps = gr.Slider(2, 100, value=50, step=1, label="Точки расписания (включая конечный 0)")
                    with gr.Row():
                        vshift = gr.Number(value=12, label="Video shift")
                        ashift = gr.Number(value=3, label="Audio shift")
                generate = gr.Button("Сгенерировать сцену", variant="primary", elem_id="render")
                status = gr.Textbox(value="Здесь появятся события вашего запроса.", label="Ваш запрос в этой вкладке", interactive=False)
        gr.Markdown("### 04 &nbsp; Просмотр")
        video = gr.Video(label="Готовая сцена · видео + звук", interactive=False)
        download = gr.File(label="Скачать исходный MP4", interactive=False)
        mode.change(mode_fields, mode, [hint, first, last, refs], queue=False)
        duration.change(clip_length, duration, length, queue=False)
        rescan.click(refresh, [checkpoint, adapter], [checkpoint, adapter], queue=False)
        add.click(add_adapter, [adapter, scale, stack], stack, queue=False)
        clear.click(lambda: [], outputs=stack, queue=False)
        generate.click(run_scene, [mode, prompt, first, last, refs, duration, aspect, edge, seed, steps,
                                   vshift, ashift, checkpoint, stack], [video, download, status],
                       concurrency_limit=1, concurrency_id="gpu", api_name="generate")
    return ui.queue(default_concurrency_limit=1)


if __name__ == "__main__":
    parser = ArgumentParser(description="MiniMax H3 Studio · локальный инференс")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build().launch(server_name="127.0.0.1", server_port=args.port, share=False, footer_links=[],
                   allowed_paths=[ROOT / "outputs"],
                   css_paths=[ROOT / "studio.css"], theme=gr.themes.Base(font=["system-ui", "sans-serif"]))
