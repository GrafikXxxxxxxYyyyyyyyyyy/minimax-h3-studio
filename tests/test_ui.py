import sys
import tempfile
import threading
import time
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from unittest.mock import Mock, patch

import gradio as gr

import app


FL2V_DRAFT = "lightx2v/minimax_h3_fl2v_turbo_4step_v0.1.safetensors"
FL2V_STANDARD = "lightx2v/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors"
REF2V_DRAFT = "lightx2v/minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors"
REF2V_STANDARD = "lightx2v/minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors"
ADAPTERS = [FL2V_DRAFT, FL2V_STANDARD, REF2V_DRAFT, REF2V_STANDARD, "styles/noir.safetensors",
            "styles/anime_ref2v_v1.safetensors"]


class Cancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class Scene:
    seed: int = 43
    width: int = 1344
    height: int = 768
    prompt: str = "test"
    video_shift: float = 12.0
    audio_shift: float = 3.0
    reference_order: tuple = ()


def engine(run, cancel=None):
    return types.SimpleNamespace(run=run, Cancelled=Cancelled, cancel=cancel or Mock())


class StudioUITests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for target in (patch.object(app, "ROOT", self.root),
                       patch.object(app, "catalog", return_value=(["H3"], list(ADAPTERS)))):
            target.start()
            self.addCleanup(target.stop)

    def scene(self, worker, *, mode="text", preset="draft", refs=(), cancel=None, request=Scene()):
        with (patch.object(app, "make_request", return_value=request) as make,
              patch.dict(sys.modules, local_engine=engine(worker, cancel))):
            stream = app.run_scene(mode, "test", None, None, list(refs), 5, "16:9", 544,
                                   43, 50, 7, 2, "H3", [], preset)
            return list(stream), make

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
            app.render_on_gpu(Mock(side_effect=ValueError("private")), Scene(), None, Queue())
        self.assertIn("ошибкой", app.gpu_panel())
        self.assertNotIn("private", app.gpu_panel())

    def test_remaining_time_ignores_the_slow_first_step(self):
        now = [0.0]

        def worker(req, output, report):
            for step, at in ((1, 10), (2, 110), (3, 130)):
                now[0] = at
                report(f"Denoising {step}/5")
                if step < 3:
                    self.assertNotIn("осталось", app.gpu_panel())
            now[0] = 140
            # Three steps remain at the typical 20 s; ten seconds of the current one are spent.
            self.assertIn("осталось около 50 с", app.gpu_panel())
            self.assertIn("прошло 2 мин", app.gpu_panel())
            now[0] = 190
            report("Decoding video and audio")
            now[0] = 200

        with patch.object(app, "monotonic", lambda: now[0]):
            timing = app.render_on_gpu(worker, Scene(), None, Queue())
        self.assertEqual(timing, {"seconds": 200, "first_step_seconds": 100, "step_seconds": 40})
        self.assertNotIn("осталось", app.gpu_panel())

    def test_presets_choose_the_matching_accelerator(self):
        user = [["styles/noir.safetensors", 0.7], [FL2V_STANDARD, 1], ["", None]]
        self.assertEqual(app.resolve_preset("draft", "text", 50, 7, 2, user),
                         (5, 12.0, 3.0, [[FL2V_DRAFT, 0.0625], ["styles/noir.safetensors", 0.7]]))
        self.assertEqual(app.resolve_preset("draft", "reference", 50, 7, 2, [])[3], [[REF2V_DRAFT, 1.0]])
        self.assertEqual(app.resolve_preset("standard", "frames", 50, 7, 2, []), (9, 12.0, 3.0, [[FL2V_STANDARD, 1.0]]))
        self.assertEqual(app.resolve_preset("standard", "reference", 50, 7, 2, [])[3], [[REF2V_STANDARD, 1.0]])
        for mode, stale in (("reference", FL2V_STANDARD), ("text", REF2V_DRAFT), ("first", "styles/anime_ref2v_v1.safetensors")):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "другого режима сцены"):
                app.resolve_preset("manual", mode, 8, 12, 3, [[stale, 1]])
        with self.assertRaisesRegex(ValueError, "другого режима сцены"):
            app.resolve_preset("draft", "text", 8, 12, 3, [["styles/anime_ref2v_v1.safetensors", 1]])
        self.assertEqual(app.resolve_preset("draft", "reference", 8, 12, 3, [[FL2V_STANDARD, 1]])[3], [[REF2V_DRAFT, 1.0]])
        self.assertEqual(app.resolve_preset("max", "text", 9, 7, 2, user),
                         (50, 12.0, 3.0, [["styles/noir.safetensors", 0.7]]))
        self.assertEqual(app.resolve_preset("manual", "text", 8, 7, 2, user), (9, 7, 2, user[:2]))
        for steps in (0, 100, 2.5, True, None, "8"):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, "Шаги модели"):
                app.resolve_preset("manual", "text", steps, 7, 2, [])
        with self.assertRaises(ValueError):
            app.resolve_preset("fastest", "text", 9, 7, 2, [])
        app.catalog.return_value = (["H3"], ["styles/noir.safetensors"])
        with self.assertRaisesRegex(ValueError, "install.sh"):
            app.resolve_preset("draft", "text", 50, 12, 3, [])
        with self.assertRaises(gr.Error):
            self.scene(Mock())

    def test_preset_reaches_the_engine_request(self):
        outputs, make = self.scene(lambda req, output, report: output.write_bytes(b"x"), mode="reference",
                                   preset="standard", refs=["a.png"])
        args = make.call_args.args
        self.assertEqual((args[0], args[10], args[11], args[12], args[13]), ("reference", 43, 9, 12.0, 3.0))
        self.assertEqual(args[15], [[REF2V_STANDARD, 1.0]])
        self.assertIn("Готово", outputs[-1][2])

    def test_lora_list_matches_mode_and_hides_accelerators(self):
        self.assertEqual(app.lora_choices("text", "draft"), ["styles/noir.safetensors"])
        self.assertEqual(app.lora_choices("reference", "max"),
                         ["styles/noir.safetensors", "styles/anime_ref2v_v1.safetensors"])
        self.assertEqual(app.lora_choices("first", "manual"), [FL2V_DRAFT, FL2V_STANDARD, "styles/noir.safetensors"])
        self.assertEqual(app.mode_fields("reference", preset="manual")[5]["choices"],
                         [REF2V_DRAFT, REF2V_STANDARD, "styles/noir.safetensors", "styles/anime_ref2v_v1.safetensors"])
        self.assertEqual(app.preset_edge("standard")["value"], 768)
        self.assertNotIn("value", app.preset_edge("max"))
        self.assertTrue(app.preset_fields("manual", "text")[0]["visible"])

    def test_reference_tags_follow_model_numbering(self):
        paths = ["/u/hero.png", "/u/walk.mp4", "/u/voice.wav", "/u/mute.mov", "/u/bg.webp", "/u/notes.txt"]
        with patch.object(app, "has_sound", side_effect=lambda path: path.endswith("walk.mp4")):
            tags = app.reference_tags(paths)
            self.assertEqual([tag for _, tag in tags], ["<Picture 1>", "<Audio 1>", "<Video 1>", "<Audio 2>",
                                                        "<Video 2>", "<Picture 2>"])
            self.assertEqual(tags[1][0], "<Audio 1> — звук из walk.mp4")
            self.assertTrue(app.tags_update("reference", paths)["visible"])
            self.assertFalse(app.tags_update("text", paths)["visible"])
        self.assertEqual(app.insert_tag("<Picture 1>", "The hero"), ("The hero <Picture 1>", None))
        self.assertEqual(app.insert_tag("<Audio 1>", ""), ("<Audio 1>", None))

    def test_stop_cancels_only_a_running_render(self):
        cancel = Mock()
        self.assertEqual(app.stop_render(), "Сейчас ничего не генерируется.")

        def worker(req, output, report):
            report("Denoising 1/4")
            with patch.dict(sys.modules, local_engine=engine(worker, cancel)):
                self.assertIn("Останавливаю", app.stop_render())
            self.assertIn("останавливается после текущего шага", app.gpu_panel())
            raise Cancelled()

        outputs, _ = self.scene(worker, cancel=cancel)
        cancel.assert_called_once_with()
        self.assertEqual(outputs[-1], (None, None, "Остановлено. GPU свободна."))
        self.assertIn("Остановлено · GPU свободна", app.gpu_panel())
        self.assertNotIn("останавливается", app.gpu_panel())
        self.assertEqual(app.history(), [])
        self.assertEqual(app.stop_render(), "Сейчас ничего не генерируется.")
        cancel.assert_called_once_with()

    def test_history_restores_settings_and_feeds_the_estimate(self):
        self.assertIn("время появится после первого ролика", app.plan_text("text", "draft", 50, "16:9", 544, 5))
        now = [0.0]

        def worker(req, output, report):
            for step, at in enumerate((20, 50, 60, 70, 80), 1):
                now[0] = at
                report("Decoding video and audio" if step == 5 else f"Denoising {step}/4")
            now[0] = 100
            output.write_bytes(b"mp4")

        with patch.object(app, "monotonic", lambda: now[0]):
            outputs, _ = self.scene(worker, request=Scene(width=960, height=544))
        video = Path(outputs[-1][0])
        self.assertEqual(outputs[-1][2], "Готово за 2 мин · seed 43")
        (item,) = app.history()
        self.assertEqual((item["file"], item["preset"], item["points"], item["partition"], item["loras"]),
                         (video.name, "draft", 5, "transformer", [[FL2V_DRAFT, 0.0625]]))
        self.assertEqual((item["seconds"], item["first_step_seconds"], item["step_seconds"]), (100, 30, 10))
        # 60 s of overhead plus the measured 10 s per pass.
        self.assertTrue(app.plan_text("text", "draft", 50, "16:9", 544, 5).endswith("· около 2 мин"))
        self.assertTrue(app.plan_text("first", "max", 50, "16:9", 544, 5).endswith("· около 9 мин"))
        self.assertIn("грубо", app.plan_text("text", "draft", 50, "16:9", 768, 5))
        self.assertIn("время появится", app.plan_text("reference", "draft", 50, "16:9", 544, 5))
        self.assertEqual(app.plan_text("text", "manual", 8, "1:1", 1024, 5).split(" · ")[:2],
                         ["8 проходов модели", "1024×1024"])
        self.assertEqual(app.plan_text("text", "manual", 0, "16:9", 544, 5), "")
        self.assertEqual(app.plan_text("text", "draft", 50, "32:9", 544, 5), "")

        (label, name), = app.history_update()["choices"]
        self.assertIn("Черновик · 960×544 · 2 мин — test", label)
        recalled = app.recall(name)
        self.assertEqual(recalled[:13], (str(video), str(video), "text", "test", "draft", "16:9", 544, 5, 43,
                                         4, 12.0, 3.0, []))
        video.unlink()
        self.assertEqual(app.history_update()["choices"], [])
        for missing in (name, "../app.py"):
            with self.assertRaises(gr.Error):
                app.recall(missing)
        self.assertEqual(len(app.recall(None)), 14)

    def test_manual_render_is_restored_with_its_accelerator(self):
        rows = [[FL2V_STANDARD, 1.0], ["styles/noir.safetensors", 0.6]]
        request = Scene(width=1792, height=1024, video_shift=6.0, audio_shift=3.0)
        with (patch.object(app, "make_request", return_value=request) as make,
              patch.dict(sys.modules, local_engine=engine(lambda req, output, report: output.write_bytes(b"x")))):
            outputs = list(app.run_scene("text", "test", None, None, [], 5, "16:9", 1024, 43, 8, 6, 3, "H3",
                                         rows, "manual"))
        self.assertEqual((make.call_args.args[9], make.call_args.args[11], make.call_args.args[15]), (1024, 9, rows))
        recalled = app.recall(Path(outputs[-1][0]).name)
        self.assertEqual(recalled[4:13], ("manual", "16:9", 1024, 5, 43, 8, 6.0, 3.0, rows))
        self.assertEqual([app.suggested_scale(name) for name in (FL2V_DRAFT, FL2V_STANDARD, REF2V_DRAFT, "styles/noir.safetensors", None)],
                         [0.0625, 1.0, 1.0, 1.0, 1.0])

    def test_closed_tab_does_not_stall_or_lose_the_render(self):
        started, release, finished = threading.Event(), threading.Event(), threading.Event()

        def worker(req, output, report):
            report("Denoising 1/2")
            started.set()
            self.assertTrue(release.wait(5))
            report("Denoising 2/2")
            output.write_bytes(b"mp4")

        def second(req, output, report):
            output.write_bytes(b"mp4")
            finished.set()

        with patch.object(app, "make_request", return_value=Scene()):
            with patch.dict(sys.modules, local_engine=engine(worker)):
                stream = app.run_scene("text", "test", None, None, [], 5, "16:9", 544, 43, 8, 12, 3, "H3", [], "draft")
                self.assertIn("Запуск", next(stream)[2])
                self.assertEqual(next(stream)[2], "Генерация · шаг 1/2")
                self.assertTrue(started.wait(5))
                before = time.monotonic()
                stream.close()  # what Gradio does when the tab goes away
                self.assertLess(time.monotonic() - before, 1)
                self.assertIn("шаг 1/2", app.gpu_panel())
            with patch.dict(sys.modules, local_engine=engine(second)):
                queued = app.run_scene("text", "test", None, None, [], 5, "16:9", 544, 43, 8, 12, 3, "H3", [], "draft")
                self.assertIn("GPU занята предыдущим роликом", next(queued)[2])
                self.assertIn("шаг 1/2", app.gpu_panel())
                self.assertFalse(finished.is_set())
                release.set()
                self.assertIn("Готово", list(queued)[-1][2])
        self.assertEqual(len(app.history()), 2)
        self.assertEqual(len(app.history_update()["choices"]), 2)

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

        with (patch.object(app, "make_request", return_value=Scene()) as make,
              patch.dict(sys.modules, local_engine=engine(worker))):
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
            self.assertEqual(make.call_args.args[11:14], (4, 12, 3))
            self.assertEqual(list(stream), [])

    def test_modes_and_timing(self):
        self.assertEqual(len(app.MODES), 5)
        self.assertEqual(app.clip_length(5), "124 кадров · 5.17 с после выравнивания VAE")
        self.assertEqual(app.clip_length(14), "345 кадров · 14.38 с после выравнивания VAE")
        self.assertTrue(app.mode_fields("last")[2]["visible"])
        self.assertFalse(app.mode_fields("text")[3]["visible"])
        self.assertEqual([app.passes(n).split()[1] for n in (1, 4, 8, 11, 21, 49)],
                         ["проход", "прохода", "проходов", "проходов", "проход", "проходов"])
        self.assertEqual([app.human(s) for s in (0, 89, 90, 3540, 3600, 5400)],
                         ["0 с", "89 с", "2 мин", "59 мин", "1 ч 0 мин", "1 ч 30 мин"])

    def test_only_local_media_before_gradio_cache(self):
        ui = app.build()
        fn = types.SimpleNamespace(inputs=[None])
        data = {"path": "/local/upload.png", "meta": {"_type": "gradio.FileData"}}
        ui.validate_inputs(fn, [[data]])
        with self.assertRaisesRegex(ValueError, "URL"):
            ui.validate_inputs(fn, [[dict(data, path="https://example.invalid/remote.png")]])
