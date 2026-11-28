"""Offline contracts; optional CPU integration tests use no pretrained weights."""

from contextlib import nullcontext
from dataclasses import replace
from importlib import metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import local_engine as engine
from studio_request import Request


def has_version(package, version=None):
    try:
        installed = metadata.version(package)
        return version is None or installed == version
    except metadata.PackageNotFoundError:
        return False


def snapshot(root):
    index = {"_class_name": "MiniMaxH3ModularPipeline", "_blocks_class_name": "MiniMaxH3Blocks"}
    root.mkdir()
    for name, spec in engine.COMPONENTS.items():
        index[name] = [*spec, dict(type_hint=spec, subfolder=name, pretrained_model_name_or_path="MiniMaxAI/MiniMax-H3")]
        (root / name).mkdir()
    (root / "modular_model_index.json").write_text(json.dumps(index))


class LocalEngineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / "selected"
        snapshot(self.model)
        self.request = Request(
            mode="text", prompt="A fox", first=None, last=None, images=(), videos=(), audios=(),
            duration=5, aspect="16:9", seed=7, width=960, height=544, steps=5,
            video_shift=12.0, audio_shift=3.0, checkpoint=str(self.model), loras=(),
        )

    def file(self, name):
        path = self.root / name
        path.touch()
        return str(path)

    def test_public_entry_point_all_workflows(self):
        picture = self.file("p.png")
        for mode, (first, last, refs, workflow) in {
            "text": (None, None, (), "t2va"),
            "first": (picture, None, (), "fl2va"),
            "last": (None, picture, (), "fl2va"),
            "frames": (picture, picture, (), "fl2va"),
            "reference": (None, None, (picture,), "ref2va"),
        }.items():
            with self.subTest(mode=mode):
                request = replace(self.request, mode=mode, first=first, last=last, images=refs)
                torch = Mock()
                torch.inference_mode.return_value = nullcontext()
                manager = Mock()
                pipe = Mock()
                denoiser = pipe.transformer_ref if mode == "reference" else pipe.transformer
                progress = []
                call_progress = []

                def generate(**kwargs):
                    hook = denoiser.register_forward_pre_hook.call_args.args[0]
                    for i in range(kwargs["num_inference_steps"] - 1):
                        hook(denoiser, ())
                        call_progress.append(progress[-1])
                    return {"generated": True}

                pipe.side_effect = generate
                image_ref = Mock()
                fake_classes = SimpleNamespace(
                    MiniMaxH3ImageReference=image_ref, MiniMaxH3VideoReference=Mock(), MiniMaxH3AudioReference=Mock()
                )
                with (
                    patch.dict("os.environ"),
                    patch.dict(sys.modules, {
                        "torch": torch, "diffusers": SimpleNamespace(ComponentsManager=lambda: manager),
                        "diffusers.utils": SimpleNamespace(load_image=lambda name: f"rgb:{name}"),
                        "diffusers.modular_pipelines.minimax_h3": fake_classes,
                    }),
                    patch.object(engine.shutil, "which", return_value="/bin/tool"),
                    patch.object(engine, "_load_pipeline", return_value=pipe) as load,
                    patch.object(engine, "_save") as save,
                ):
                    destination = self.root / "generated.mp4"
                    engine.run(request, destination, progress.append)
                root, used_workflow, names, _, _ = load.call_args.args
                self.assertEqual(root, self.model.resolve())
                self.assertEqual(used_workflow, workflow)
                self.assertEqual([n for n in names if n.startswith("transformer")],
                                 ["transformer_ref" if mode == "reference" else "transformer"])
                expected = dict(prompt=request.prompt, width=960, height=544, num_frames=124, num_inference_steps=5,
                                generator=torch.Generator.return_value.manual_seed.return_value, output_type="pil",
                                output=["videos", "audio", "sampling_rate"])
                if first:
                    expected["image"] = f"rgb:{first}"
                if last:
                    expected["last_image"] = f"rgb:{last}"
                if refs:
                    expected["references"] = [image_ref.from_file.return_value]
                    image_ref.from_file.assert_called_once_with(picture)
                pipe.assert_called_once_with(**expected)
                torch.Generator.return_value.manual_seed.assert_called_once_with(7)
                pipe.scheduler.set_shift.assert_called_once_with(12.0)
                pipe.audio_scheduler.set_shift.assert_called_once_with(3.0)
                self.assertEqual(call_progress, [f"Denoising {i}/4" for i in range(1, 5)])
                denoiser.register_forward_pre_hook.return_value.remove.assert_called_once()
                manager.disable_auto_cpu_offload.assert_called_once()
                save.assert_called_once_with({"generated": True}, destination, 960, 544, 124)

    def test_reference_order_and_membership(self):
        image, video, audio = (self.file(n) for n in ("pic.jpg", "motion.mp4", "voice.wav"))
        req = replace(self.request, mode="reference", images=(image,), videos=(video,), audios=(audio,))
        self.assertEqual([k for k, _ in engine._references(req)], ["image", "video", "audio"])
        order = (audio, image, video)
        self.assertEqual([str(p) for _, p in engine._references(replace(req, reference_order=order))], list(order))
        alias = self.root / "other-name"
        alias.symlink_to(image)
        for invalid in [dict(reference_order=(image, image, video)), dict(reference_order=(image,)),
                        dict(reference_order=(audio, image, "unknown")), dict(audios=(str(alias),)),
                        dict(images=(), videos=()), dict(images=(image,) * 10)]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                engine._references(replace(req, **invalid))

    def test_reject_invalid_inputs_before_importing_gpu(self):
        lora = self.file("style.safetensors")
        for changes in [
            dict(prompt=" "), dict(mode="last"), dict(last=lora), dict(mode="other"),
            dict(duration=15), dict(duration=4), dict(width=962), dict(aspect="9:16"),
            dict(seed=2**64), dict(steps=1), dict(audio_shift=0), dict(video_shift=float("inf")),
            dict(loras=((lora, float("nan")),)), dict(loras=((lora, 1), (lora, 2))),
            dict(loras=((self.file("style.bin"), 1),)), dict(loras=((self.file("h3_ref2v_turbo.safetensors"), 1),)),
            dict(videos=(self.file("unused.mp4"),)),
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                engine.run(replace(self.request, **changes), self.root / "out.mp4", self.fail)
        self.assertEqual(engine._validate(replace(self.request, duration=14))[0], 345)
        with self.assertRaises(FileNotFoundError):
            engine._validate(replace(self.request, mode="last", last=str(self.root / "missing")))

    def test_validate_schedule_and_hook_cleanup_on_failure(self):
        req = SimpleNamespace(**vars(replace(self.request, loras=((self.file("a.safetensors"), 0.5),))))
        for grid in [((1,),), ((1, 1),) * 4, ((float("nan"),),) * 4]:
            req.lora_schedule = grid
            with self.assertRaises(ValueError):
                engine._validate(req)
        req.lora_schedule = ((1,), (0.5,), (0,), (1.5,))
        engine._validate(req)
        transformer = Mock()
        transformer.active_adapters.return_value = ["style"]
        with self.assertRaisesRegex(RuntimeError, "observed 2"):
            with engine._denoiser_steps(transformer, ["style"], [0.5], req.lora_schedule, 4, lambda _: None):
                hook = transformer.register_forward_pre_hook.call_args.args[0]
                hook(transformer, ())
                hook(transformer, ())
        self.assertEqual(transformer.set_adapters.call_args.kwargs["weights"], [0.25])
        transformer.register_forward_pre_hook.return_value.remove.assert_called_once()

    def test_checkpoint_must_be_local_and_partition_cannot_be_redirected(self):
        with self.assertRaises(FileNotFoundError):
            engine._snapshot("nonexistent-org/nonexistent-model", "transformer")
        index = self.model / "modular_model_index.json"
        data = json.loads(index.read_text())
        data["transformer_ref"][2]["subfolder"] = "transformer"
        index.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "transformer_ref"):
            engine._snapshot(str(self.model), "transformer_ref")

    def test_component_load_provenance_and_silent_failure(self):
        pipe = Mock()
        source = str(self.model)
        spec = SimpleNamespace(pretrained_model_name_or_path=source, subfolder="transformer", load_id="selected-load")
        pipe.get_component_spec.return_value = spec
        pipe.transformer = SimpleNamespace(_diffusers_load_id="selected-load")
        modular = Mock()
        modular.from_pretrained.return_value = pipe
        with patch.dict(sys.modules, {"diffusers": SimpleNamespace(ModularPipeline=modular)}):
            engine._load_pipeline(self.model, "t2va", ["transformer"], None, "bf16")
            self.assertEqual(pipe.load_components.call_args.kwargs["pretrained_model_name_or_path"], source)
            self.assertTrue(pipe.load_components.call_args.kwargs["local_files_only"])
            self.assertTrue(modular.from_pretrained.call_args.kwargs["local_files_only"])
            self.assertFalse(modular.from_pretrained.call_args.kwargs["trust_remote_code"])
            for component in [None, SimpleNamespace(_diffusers_load_id="other-load")]:
                pipe.transformer = component
                with self.assertRaisesRegex(RuntimeError, "did not load"):
                    engine._load_pipeline(self.model, "t2va", ["transformer"], None, "bf16")

    def test_lora_noop_or_incomplete_load_fails(self):
        pipe = Mock()
        path = self.root / "selected.safetensors"
        transformer = Mock()
        transformer.named_parameters.return_value = []
        transformer.peft_config = {"selected": object()}
        for state in ({}, {"transformer_ref.attn.lora_A.weight": Mock(ndim=2, shape=(2, 8))},
                      {"transformer.attn.lora_A.weight": Mock(ndim=2, shape=(2, 8))}):
            pipe.lora_state_dict.return_value = state, None
            with self.assertRaises((ValueError, RuntimeError)):
                engine._load_adapter(pipe, transformer, "transformer", path, "selected")

    @unittest.skipUnless(has_version("diffusers", "0.43.0") and has_version("peft"), "optional pinned GPU packages")
    def test_real_h3_peft_stack_on_cpu(self):
        import torch
        from diffusers import MiniMaxH3ModularPipeline, MiniMaxH3Transformer3DModel
        from safetensors.torch import save_file

        transformer = MiniMaxH3Transformer3DModel(
            num_attention_heads=1, attention_head_dim=16, hidden_size=16, num_layers=1, num_refiner_layers=1,
            ffn_dim=16, in_channels=4, audio_in_channels=8, text_dim=16, freq_dim=16,
            time_embed_hidden_dim=16, time_embed_dim=8, rope_freq_dim=2,
        )
        target = "transformer_blocks.0.attn.to_q"
        x = torch.ones(1, 16)
        baseline = transformer.get_submodule(target)(x).detach()
        names = ["first", "second"]
        for i, name in enumerate(names):
            path = self.root / (name + ".safetensors")
            save_file({target + ".lora_A.default.weight": torch.ones(2, 16),
                       target + ".lora_B.default.weight": (i + 1) * torch.ones(16, 2)}, path, metadata={"alpha": "1"})
            engine._load_adapter(MiniMaxH3ModularPipeline, transformer, "transformer_ref", path, name)
        transformer.set_adapters(names, weights=[0.5, 0.25])
        self.assertEqual(transformer.active_adapters(), names)
        delta = transformer.get_submodule(target)(x) - baseline
        torch.testing.assert_close(delta, torch.full_like(delta, 16.0))

    @unittest.skipUnless(has_version("numpy") and has_version("Pillow") and shutil.which("ffmpeg")
                         and shutil.which("ffprobe"), "optional offline media tools")
    def test_real_mp4_preserves_generated_stereo_and_atomic_output(self):
        import numpy as np
        from PIL import Image

        rate, count = 32000, 24
        samples = np.arange(rate) / rate
        stereo = np.array([np.sin(2 * np.pi * f * samples) * 0.3 for f in (220, 660)])
        tensor = Mock(ndim=3, shape=(1, 2, rate))
        tensor.__getitem__ = Mock()
        tensor[0].detach().float().cpu().numpy.return_value = stereo
        frames = [Image.new("RGB", (32, 32), "#103080")] * count
        result = {"videos": [frames], "audio": tensor, "sampling_rate": rate}
        output = self.root / "clip.mp4"
        engine._save(result, output, 32, 32, count)
        decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output), "-map", "0:a:0",
                                           "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"])
        channels = np.frombuffer(decoded, dtype="<f4").reshape(-1, 2)[:rate].T
        for original, mp4_channel in zip(stereo, channels):
            self.assertGreater(np.corrcoef(original, mp4_channel)[0, 1], 0.95)
        original_file = output.read_bytes()
        frames[-1] = Image.new("RGB", (64, 32))
        with self.assertRaisesRegex(RuntimeError, "frame shape"):
            engine._save(result, output, 32, 32, count)
        self.assertEqual(output.read_bytes(), original_file)
        tensor.shape = (1, 1, rate)
        with self.assertRaisesRegex(RuntimeError, "stereo waveform"):
            engine._save(result, output, 32, 32, count)

    @unittest.skipUnless(has_version("diffusers", "0.43.0") and has_version("av") and shutil.which("ffmpeg"),
                         "optional pinned reference decoders")
    def test_real_mixed_references_keep_rates_and_video_sound(self):
        from PIL import Image

        image = self.root / "picture.png"
        movie = self.root / "movie.mp4"
        Image.new("RGB", (32, 32)).save(image)
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=48x32:rate=25",
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
                        "-t", "1", "-c:v", "libx264", "-c:a", "aac", str(movie)], check=True)
        audio, picture, video = engine._media({}, [("audio", movie), ("image", image), ("video", movie)])["references"]
        self.assertEqual([entry.kind for entry in (audio, picture, video)], ["audio", "image", "video"])
        self.assertEqual((audio.sample_rate, video.sample_rate, video.fps), (44100, 44100, 25.0))
        self.assertEqual(video.frames.shape, (25, 32, 48, 3))
        self.assertTrue(video.has_audio)
        self.assertGreaterEqual(video.audio.shape[-1], 44100)
        manifest = self.root / "playlist.m3u8"
        manifest.write_text("#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nmovie.mp4\n#EXT-X-ENDLIST\n")
        with self.assertRaises((OSError, ValueError)):
            engine._local_av_reference(manifest, "video")


if __name__ == "__main__":
    unittest.main()
