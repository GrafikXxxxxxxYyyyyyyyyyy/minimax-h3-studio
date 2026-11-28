import sys
import tempfile
import threading
import types
import unittest
from queue import Queue
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import gradio as gr

import app


@dataclass(frozen=True)
class Scene:
    seed: int = 43
    width: int = 1344
    height: int = 768
    reference_order: tuple = ()


class StudioUITests(unittest.TestCase):
    def test_shared_progress_exposes_only_stages_and_finished_steps(self):
        def worker(req, output, report):
            report("Loading /private/checkpoints/secret")
            self.assertIn("Загрузка чекпойнта", app.gpu_panel())
            self.assertNotIn("secret", app.gpu_panel())
            report("Denoising 2/4")
            self.assertIn("шаг 2/4", app.gpu_panel())
            self.assertIn('value="1" max="4"', app.gpu_panel())
            report("Decoding video and audio")
            self.assertIn("Декодирование", app.gpu_panel())

        app.render_on_gpu(worker, Scene(), None, Queue())
        self.assertIn("Готово · GPU свободна", app.gpu_panel())
        with self.assertRaises(ValueError):
            app.render_on_gpu(unittest.mock.Mock(side_effect=ValueError("private")), Scene(), None, Queue())
        self.assertIn("ошибкой", app.gpu_panel())
        self.assertNotIn("private", app.gpu_panel())

    def test_adapter_stack(self):
        rows = app.add_adapter("a.safetensors", 0.75, [])
        self.assertEqual(app.add_adapter("b.safetensors", 0.1, rows),
                         [["a.safetensors", 0.75], ["b.safetensors", 0.1]])
        with self.assertRaises(gr.Error):
            app.add_adapter("a.safetensors", 2, rows)

    def test_scene_progress_and_mixed_order(self):
        paths = ["sample.mov", "subject.webp", "voice.wav"]
        release = threading.Event()

        def worker(req, output, report):
            self.assertEqual(req.reference_order, tuple(str(Path(p).resolve()) for p in paths))
            report("Шаг 1/2")
            self.assertTrue(release.wait(5))
            report("Шаг 2/2")
            output.write_bytes(b"test-only")

        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(app, "ROOT", Path(tmp)),
              patch.object(app, "make_request", return_value=Scene()) as make,
              patch.dict(sys.modules, local_engine=types.SimpleNamespace(run=worker))):
            stream = app.run_scene("reference", "test", None, None, paths, 5, "16:9", 768,
                                   43, 3, 12, 3, "H3", [])
            self.assertIn("seed 43", next(stream)[2])
            self.assertEqual(next(stream)[2], "Шаг 1/2")
            release.set()
            self.assertEqual(next(stream)[2], "Шаг 2/2")
            video, download, _ = next(stream)
            self.assertEqual(video, download)
            self.assertTrue(Path(video).is_file())
            self.assertEqual(make.call_args.args[4:7], (["subject.webp"], ["sample.mov"], ["voice.wav"]))
            self.assertEqual(list(stream), [])

    def test_modes_and_timing(self):
        self.assertEqual(len(app.MODES), 5)
        self.assertEqual(app.clip_length(5), "124 кадров · 5.17 с после выравнивания VAE")
        self.assertEqual(app.clip_length(14), "345 кадров · 14.38 с после выравнивания VAE")
        self.assertTrue(app.mode_fields("last")[2]["visible"])
        self.assertFalse(app.mode_fields("text")[3]["visible"])

    def test_only_local_media_before_gradio_cache(self):
        ui = app.build()
        fn = types.SimpleNamespace(inputs=[None])
        data = {"path": "/local/upload.png", "meta": {"_type": "gradio.FileData"}}
        ui.validate_inputs(fn, [[data]])
        with self.assertRaisesRegex(ValueError, "URL"):
            ui.validate_inputs(fn, [[dict(data, path="https://example.invalid/remote.png")]])
