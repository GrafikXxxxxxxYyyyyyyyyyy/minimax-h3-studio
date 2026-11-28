import json
import os
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

from studio_request import catalog, make_request


class RequestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.checkpoints = self.base / "checkpoints"
        self.loras = self.base / "loras"
        self.model = self.checkpoints / "H3"
        self.model.mkdir(parents=True)
        self.index = self.model / "modular_model_index.json"
        self.manifest = {
            "_class_name": "MiniMaxH3ModularPipeline",
            "_blocks_class_name": "MiniMaxH3Blocks",
            "transformer": [
                "diffusers", "MiniMaxH3Transformer3DModel",
                {"type_hint": ["diffusers", "MiniMaxH3Transformer3DModel"],
                 "pretrained_model_name_or_path": "MiniMaxAI/MiniMax-H3", "subfolder": "transformer"},
            ],
        }
        self.index.write_text(json.dumps(self.manifest))
        self.adapter = self.loras / "styles" / "rain.safetensors"
        self.adapter.parent.mkdir(parents=True)
        self.adapter.touch()
        self.image = self.base / "scene.png"
        self.image.touch()
        env = patch.dict(os.environ, H3_CHECKPOINTS_DIR=str(self.checkpoints), H3_LORAS_DIR=str(self.loras))
        env.start()
        self.addCleanup(env.stop)

    def request(self, **changes):
        args = dict(mode="text", prompt="  scene  ", first=None, last=None, images=None, videos=None,
                    audios=None, duration=5, aspect="16:9", short_edge=768, seed=0, steps=50,
                    video_shift=12, audio_shift=3, checkpoint="H3", lora_rows=[])
        args.update(changes)
        return make_request(*args.values())

    def test_catalog_request_and_immutable_types(self):
        (self.checkpoints / "not-a-snapshot").mkdir()
        (self.loras / "not-lora.ckpt").touch()
        self.assertEqual(catalog(), (["H3"], ["styles/rain.safetensors"]))
        req = self.request(lora_rows=[["", None], ["styles/rain.safetensors", "0.75"]])
        self.assertEqual(req.checkpoint, str(self.model))
        self.assertEqual(req.loras, ((str(self.adapter), 0.75),))
        self.assertEqual((req.width, req.height, req.steps, req.video_shift, req.audio_shift),
                         (1344, 768, 50, 12., 3.))
        self.assertEqual(req.prompt, "scene")
        self.assertEqual((req.images, req.videos, req.audios, req.reference_order), ((), (), (), ()))
        with self.assertRaises(FrozenInstanceError):
            req.mode = "frames"
        self.assertEqual(replace(req, reference_order=("a", "b")).reference_order, ("a", "b"))

    def test_root_can_be_a_snapshot(self):
        with patch.dict(os.environ, H3_CHECKPOINTS_DIR=str(self.model)):
            self.assertEqual(catalog()[0], ["."])
            self.assertEqual(self.request(checkpoint=".").checkpoint, str(self.model))

    def test_root_defaults_and_relative_overrides_resolve_from_project(self):
        with patch("studio_request._PROJECT", self.base), patch.dict(os.environ, H3_CHECKPOINTS_DIR="checkpoints",
                                                                     H3_LORAS_DIR="loras"):
            self.assertEqual(catalog(), (["H3"], ["styles/rain.safetensors"]))
            del os.environ["H3_CHECKPOINTS_DIR"], os.environ["H3_LORAS_DIR"]
            self.assertEqual(catalog(), ([], []))
            models = self.base / "models"
            models.mkdir()
            self.checkpoints.rename(models / "checkpoints")
            self.loras.rename(models / "loras")
            self.assertEqual(catalog(), (["H3"], ["styles/rain.safetensors"]))

    def test_hidden_inputs_are_discarded_even_if_invalid(self):
        for mode in ("text", "first", "last", "frames", "reference"):
            first = str(self.image) if mode in ("first", "frames") else None
            last = str(self.image) if mode in ("last", "frames") else None
            refs = [str(self.image)] if mode == "reference" else ["https://invalid.example/x"]
            hidden = None if mode == "reference" else ["missing"]
            req = self.request(mode=mode, first=first or "stale", last=last or "stale",
                               images=refs, videos=hidden, audios=hidden)
            self.assertEqual((req.first, req.last), (first, last))
            self.assertEqual(req.images, tuple(refs) if mode == "reference" else ())
            self.assertEqual((req.videos, req.audios), ((), ()))

    def test_missing_required_inputs_and_nonlocal_references(self):
        for changes in (dict(mode="first"), dict(mode="last"), dict(mode="frames", first=self.image),
                        dict(mode="reference"), dict(mode="reference", audios=[self.image]),
                        dict(mode="reference", images=[self.base]), dict(mode="reference", images=["no.jpg"]),
                        dict(mode="reference", images=["https://example.org/scene.png"]),
                        dict(mode="first", first="file:///scene.png")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.request(**changes)

    def test_reference_count_limits_before_ffprobe(self):
        for ni, nv, na in [(10, 0, 0), (1, 4, 0), (1, 0, 4), (9, 3, 1)]:
            with self.subTest(counts=(ni, nv, na)), self.assertRaises(ValueError), patch("subprocess.run") as probe:
                self.request(mode="reference", images=[self.image] * ni,
                             videos=[self.image] * nv, audios=[self.image] * na)
            probe.assert_not_called()

    def test_durations_and_independent_totals(self):
        def probe(command, **kwargs):
            seconds = durations[command[-1]]
            self.assertIn("file", command)
            self.assertIn("-select_streams", command)
            return subprocess.CompletedProcess(command, 0, json.dumps({
                "streams": [{"duration": seconds}], "format": {"duration": 999}
            }))

        durations = {}
        for name, seconds in (("a.mp4", 7), ("b.mp4", 8), ("c.wav", 15), ("d.wav", 2)):
            path = self.base / name
            path.touch()
            durations[str(path)] = seconds
        a, b, c, d = durations
        with patch("studio_request.subprocess.run", side_effect=probe):
            req = self.request(mode="reference", videos=[a, b], audios=[c])
            self.assertEqual((req.videos, req.audios), ((a, b), (c,)))
            with self.assertRaisesRegex(ValueError, "audio: суммарная"):
                self.request(mode="reference", videos=[a], audios=[c, d])
            durations[a] = 7.01
            with self.assertRaisesRegex(ValueError, "video: суммарная"):
                self.request(mode="reference", videos=[a, b])
            for invalid in (1.99, 15.01, "nan", "inf"):
                durations[a] = invalid
                with self.assertRaises(ValueError):
                    self.request(mode="reference", videos=[a])

    @unittest.skipUnless(shutil.which("ffprobe") and shutil.which("ffmpeg"), "Нужны ffprobe и ffmpeg")
    def test_real_local_audio_and_video_probe(self):
        audio = self.base / "audio.wav"
        with wave.open(str(audio), "wb") as f:
            f.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            f.writeframes(b"\0\0" * 16000)
        video = self.base / "video.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=32x32:r=1:d=2",
                        "-c:v", "mpeg4", str(video)], check=True, timeout=15)
        req = self.request(mode="reference", videos=[video], audios=[audio])
        self.assertEqual((req.videos, req.audios), ((str(video),), (str(audio),)))
        with self.assertRaises(ValueError):
            self.request(mode="reference", videos=[audio])

    def test_ffprobe_errors(self):
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("ffprobe", 15)):
            with patch("studio_request.subprocess.run", side_effect=error), self.assertRaisesRegex(ValueError, "ffprobe"):
                self.request(mode="reference", videos=[self.image])

    def test_canvas_buckets_and_seed(self):
        cases = {
            "21:9": ((1088, 480), (1536, 672), (2080, 896)), "16:9": ((960, 544), (1344, 768), (1792, 1024)),
            "4:3": ((736, 544), (1024, 768), (1376, 1024)), "1:1": ((544, 544), (768, 768), (1024, 1024)),
            "3:4": ((544, 736), (768, 1024), (1024, 1376)), "9:16": ((544, 960), (768, 1344), (1024, 1792)),
        }
        for aspect, sizes in cases.items():
            for edge, size in zip((544, 768, 1024), sizes):
                with self.subTest(aspect=aspect, edge=edge):
                    req = self.request(aspect=aspect, short_edge=edge)
                    self.assertEqual((req.width, req.height), size)
        with patch("studio_request.secrets.randbits", return_value=123) as rand:
            self.assertEqual(self.request(seed=-1).seed, 123)
            rand.assert_called_once()
        self.assertEqual(self.request(seed="9007199254740993").seed, 9007199254740993)
        self.assertEqual(self.request(duration=14., steps=2).steps, 2)

    def test_invalid_scalar_inputs(self):
        for key, value in (("duration", 4), ("duration", 15), ("duration", 5.5), ("seed", -2),
                           ("seed", True), ("seed", 2**64), ("seed", float("nan")), ("steps", 1),
                           ("short_edge", 720), ("aspect", "32:9"), ("video_shift", 0),
                           ("audio_shift", float("inf")), ("mode", "custom"), ("prompt", "  ")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.request(**{key: value})

    def test_non_catalog_paths_and_invalid_adapter_weights(self):
        for name in (str(self.model), "../checkpoints/H3", "H3/../H3", "https://host/H3", "C:\\models\\H3"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.request(checkpoint=name)
        adapter = "styles/rain.safetensors"
        for rows in ([[str(self.adapter), 1]], [["../other.safetensors", 1]], [[adapter, "nan"]],
                     [[adapter, 1], [adapter, 2]], [[adapter]], [["styles", 1]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.request(lora_rows=rows)

    def test_revalidate_symlinks_on_submission(self):
        (self.loras / "outside.safetensors").symlink_to(self.image)
        with self.assertRaises(ValueError):
            self.request(lora_rows=[["outside.safetensors", 1]])
        self.assertEqual(catalog(), (["H3"], ["styles/rain.safetensors"]))
        component = self.model / "transformer"
        component.mkdir()
        (component / "weights.safetensors").symlink_to(self.image)
        with self.assertRaises(ValueError):
            self.request()
        self.assertEqual(catalog()[0], [])

    def test_local_lora_links_keep_the_loader_filename(self):
        blob = self.loras / "blob123"
        blob.touch()
        link = self.loras / "rain.safetensors"
        link.symlink_to(blob)
        self.assertIn(link.name, catalog()[1])
        self.assertEqual(self.request(lora_rows=[[link.name, 1]]).loras, ((str(link), 1.),))
        alias = self.loras / "alias.safetensors"
        alias.symlink_to(blob)
        with self.assertRaises(ValueError):
            self.request(lora_rows=[[link.name, 1], [alias.name, 2]])

    def test_custom_code_and_component_path_overrides_are_rejected(self):
        for changes in ({"_class_name": ["custom", "Pipeline"]}, {"auto_map": {}},
                        {"vae": ["untrusted", "CustomVAE"]},
                        {"vae": ["diffusers", "AutoencoderKLMiniMaxH3", {"subfolder": "../other"}]},
                        {"processor": ["transformers", "Qwen3VLProcessor",
                                       {"pretrained_model_name_or_path": "https://host/repo"}]}):
            self.index.write_text(json.dumps({**self.manifest, **changes}))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.request()
            self.assertEqual(catalog()[0], [])
        self.index.write_text(json.dumps(self.manifest))
        component = self.model / "text_encoder"
        component.mkdir()
        for filename, data in (("config.json", '{"auto_map":{"AutoModel":"m.X"}}'),
                               ("model.safetensors.index.json", '{"weight_map":{"weight":"../outside"}}'),
                               ("custom.py", "raise RuntimeError")):
            path = component / filename
            path.write_text(data)
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                self.request()
            path.unlink()


if __name__ == "__main__":
    unittest.main()
