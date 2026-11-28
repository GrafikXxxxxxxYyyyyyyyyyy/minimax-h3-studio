"""Offline contracts; optional CPU integration tests use no pretrained weights."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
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

    @contextmanager
    def mock_runtime(self):
        torch, manager, pipe = Mock(), Mock(), Mock()
        torch.inference_mode.return_value = nullcontext()

        def generate(**kwargs):
            transformer = pipe.transformer_ref if "references" in kwargs else pipe.transformer
            for _ in range(kwargs["num_inference_steps"] - 1):
                transformer.register_forward_pre_hook.call_args.args[0](transformer, ())
                transformer.register_forward_hook.call_args.args[0](transformer, (), None)
            return {"generated": True}

        pipe.side_effect = generate
        with (
            patch.dict("os.environ"),
            patch.dict(sys.modules, {"torch": torch, "diffusers": SimpleNamespace(ComponentsManager=lambda: manager)}),
            patch.object(engine.shutil, "which", return_value="/bin/tool"),
            patch.object(engine, "_media", side_effect=lambda anchors, refs: {"references": refs} if refs else anchors),
            patch.object(engine, "_load_pipeline", return_value=pipe) as load,
            patch.object(engine, "_save") as save,
        ):
            try:
                yield load, manager, pipe, save
            finally:
                engine.unload()

    def test_public_entry_point_all_workflows(self):
        picture = self.file("p.png")
        for mode, (first, last, refs) in {
            "text": (None, None, ()),
            "first": (picture, None, ()),
            "last": (None, picture, ()),
            "frames": (picture, picture, ()),
            "reference": (None, None, (picture,)),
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
                    manager.disable_auto_cpu_offload.assert_not_called()
                    engine.unload()
                root, names, _, _ = load.call_args.args
                self.assertEqual(root, self.model.resolve())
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

    def test_warm_key_and_error_eviction(self):
        output = self.root / "out.mp4"
        messages = []
        other = self.root / "second"
        snapshot(other)
        with self.mock_runtime() as (load, manager, pipe, save), patch.dict("os.environ", H3_ATTENTION_BACKEND="native"):
            engine.run(self.request, output, messages.append)
            engine.run(replace(self.request, seed=11, video_shift=6), output, messages.append)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(messages.count("Reusing loaded model"), 1)
            pipe.transformer.set_attention_backend.assert_called_once_with("native")
            manager.enable_auto_cpu_offload.assert_called_once()
            manager.disable_auto_cpu_offload.assert_not_called()
            engine.run(replace(self.request, mode="first", first=self.file("img")), output, messages.append)
            req = replace(self.request, checkpoint=str(other))
            engine.run(req, output, messages.append)
            self.assertEqual(load.call_count, 2)
            self.assertEqual(manager.disable_auto_cpu_offload.call_count, 1)
            save.side_effect = ValueError("broken export")
            with self.assertRaisesRegex(ValueError, "broken export"):
                engine.run(req, output, messages.append)
            self.assertIsNone(engine._loaded)
            save.side_effect = None
            engine.run(req, output, messages.append)
            self.assertEqual(load.call_count, 3)
            engine.unload()
            self.assertEqual(manager.disable_auto_cpu_offload.call_count, 3)

    def test_preparation_errors_preserve_warm_model_and_adapters(self):
        output = self.root / "out.mp4"
        valid = replace(self.request, loras=((self.file("h3_fl2v_style.safetensors"), 0.5),))
        reference = replace(self.request, mode="reference", images=(self.file("broken.png"),))
        cases = [
            (replace(reference, loras=valid.loras), ValueError, "other MiniMax-H3 partition"),
            (replace(valid, mode="first", first=str(self.root / "missing.png")), FileNotFoundError, "missing.png"),
            (replace(valid, aspect="9:16"), ValueError, "aspect does not match"),
            (reference, OSError, "reference decode failed"),
        ]
        with self.mock_runtime() as (load, manager, pipe, save), patch.object(engine, "_load_adapter") as adapter:
            pipe.transformer.active_adapters.return_value = ["studio_0"]
            engine.run(valid, output, lambda _: None)
            warm = engine._loaded
            self.assertIsNotNone(warm)
            for rejected, error, message in cases:
                with self.subTest(reason=message):
                    calls = pipe.call_count
                    # The last case passes validation and fails at media decoding, still inside _prepare.
                    with patch.object(engine, "_media", side_effect=OSError("reference decode failed")):
                        with self.assertRaisesRegex(error, message):
                            engine.run(rejected, output, lambda _: None)
                    self.assertIs(engine._loaded, warm)
                    self.assertEqual(pipe.call_count, calls)
                    self.assertEqual(save.call_count, calls)
                    engine.run(valid, output, lambda _: None)
                    self.assertIs(engine._loaded, warm)
                    self.assertEqual(save.call_count, calls + 1)
                    load.assert_called_once()
                    adapter.assert_called_once()
                    manager.disable_auto_cpu_offload.assert_not_called()

    def test_pipeline_error_evicts_warm_model_before_retry(self):
        output = self.root / "out.mp4"
        with self.mock_runtime() as (load, manager, pipe, save):
            engine.run(self.request, output, lambda _: None)
            generate = pipe.side_effect
            pipe.side_effect = RuntimeError("denoiser failed")
            with self.assertRaisesRegex(RuntimeError, "denoiser failed"):
                engine.run(self.request, output, lambda _: None)
            self.assertIsNone(engine._loaded)
            load.assert_called_once()
            manager.disable_auto_cpu_offload.assert_called_once()
            save.assert_called_once()
            pipe.side_effect = generate
            engine.run(self.request, output, lambda _: None)
            self.assertEqual(load.call_count, 2)
            self.assertEqual(save.call_count, 2)

    def test_only_partition_switches_reload_components_and_adapters(self):
        picture = self.file("frame.png")
        req = replace(self.request, loras=((self.file("style.safetensors"), 0.5),))
        first = replace(req, mode="first", first=picture)
        frames = replace(req, mode="frames", first=picture, last=picture)
        reference = replace(self.request, mode="reference", images=(picture,))
        requests = [req, first, frames, reference, req, first, req]
        with self.mock_runtime() as (load, manager, pipe, _), patch.object(engine, "_load_adapter") as adapter:
            pipe.transformer.active_adapters.return_value = ["studio_0"]
            for request, models, loras in zip(requests, [1, 1, 1, 2, 3, 3, 3], [1, 1, 1, 1, 2, 2, 2]):
                with self.subTest(mode=request.mode):
                    engine.run(request, self.root / "out.mp4", lambda _: None)
                    self.assertEqual((load.call_count, adapter.call_count), (models, loras))
            self.assertEqual([call.args[1][0] for call in load.call_args_list],
                             ["transformer", "transformer_ref", "transformer"])
            self.assertEqual(manager.enable_auto_cpu_offload.call_count, 3)
            self.assertEqual(manager.disable_auto_cpu_offload.call_count, 2)

    @unittest.skipUnless(os.environ.get("H3_TEST_TINY_SNAPSHOT") and has_version("diffusers", "0.43.0"),
                         "set H3_TEST_TINY_SNAPSHOT to a local synthetic H3 checkpoint for CPU comparison")
    def test_auto_routing_bitwise_matches_workflow_pipelines_on_cpu(self):
        import torch
        from diffusers import ComponentsManager, ModularPipeline
        from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference
        from PIL import Image

        root = Path(os.environ["H3_TEST_TINY_SNAPSHOT"]).resolve(strict=True)
        first = Image.new("RGB", (48, 32), "#173759")
        last = Image.new("RGB", (32, 64), "#999966")
        cases = [
            ("text", "t2va", {}), ("first", "fl2va", {"image": first}),
            ("frames", "fl2va", {"image": first, "last_image": last}),
            ("reference", "ref2va", {"references": [MiniMaxH3ImageReference(first)]}),
            ("text", "t2va", {}), ("last", "fl2va", {"last_image": last}),
        ]

        def generate(pipe, media):
            if "references" in media:
                pipe.register_to_config(reference_image_short_edge=32, canvas_short_edge=32, canvas_max_pixels=1024)
            with torch.inference_mode():
                return pipe(prompt="A fox", width=32, height=32, num_frames=124, num_inference_steps=3,
                            generator=torch.Generator(device="cpu").manual_seed(93), output_type="pt",
                            output=["videos", "audio", "sampling_rate"], **media)

        load_components = ModularPipeline.load_components
        self.addCleanup(engine.unload)
        with patch.object(ComponentsManager, "enable_auto_cpu_offload"), patch.dict(os.environ, H3_ATTENTION_BACKEND=""):
            for (mode, workflow, media), expected_loads in zip(cases, (1, 0, 0, 1, 1, 0)):
                with self.subTest(mode=mode):
                    partition = engine.PARTITIONS[mode]
                    _, names = engine._snapshot(str(root), partition)
                    baseline = ModularPipeline.from_pretrained(str(root), workflow=workflow, local_files_only=True)
                    baseline.load_components(names=names, dtype=torch.bfloat16, pretrained_model_name_or_path=str(root),
                                             local_files_only=True)
                    expected = generate(baseline, media)
                    with patch.object(ModularPipeline, "load_components", autospec=True, side_effect=load_components) as loads:
                        model = engine._get_model(root, partition, names, torch.bfloat16, lambda _: None)
                        actual = generate(model.pipe, media)
                        self.assertEqual(loads.call_count, expected_loads)
                        if expected_loads:
                            self.assertEqual(loads.call_args.kwargs["names"], names)
                    other = "transformer" if partition == "transformer_ref" else "transformer_ref"
                    self.assertIsNone(getattr(model.pipe, other, None))
                    self.assertEqual(expected["sampling_rate"], actual["sampling_rate"])
                    for key in ("videos", "audio"):
                        a, b = expected[key], actual[key]
                        self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
                        self.assertTrue(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), key)

    def test_cancel_from_other_thread_is_scoped_to_current_run(self):
        output = self.root / "out.mp4"
        output.write_bytes(b"previous result")
        with self.mock_runtime() as (load, manager, pipe, save), ThreadPoolExecutor(max_workers=1) as executor:
            engine.cancel()  # idle, does not cancel the next run
            engine.run(self.request, output, lambda _: None)
            for stage in ("Reusing loaded model", "Denoising 2/4", "Decoding video and audio", "Encoding MP4 with generated stereo audio"):
                reached, resume = threading.Event(), threading.Event()

                def report(message):
                    if message == stage:
                        reached.set()
                        self.assertTrue(resume.wait(5))

                future = executor.submit(engine.run, self.request, output, report)
                try:
                    self.assertTrue(reached.wait(5), stage)
                    engine.cancel()
                finally:
                    resume.set()
                with self.assertRaises(engine.Cancelled):
                    future.result(timeout=5)
                self.assertEqual(output.read_bytes(), b"previous result")
                save.assert_called_once()
                manager.disable_auto_cpu_offload.assert_not_called()
            engine.run(self.request, output, lambda _: None)
            self.assertEqual(save.call_count, 2)
            load.assert_called_once()
            self.assertEqual(pipe.transformer.register_forward_hook.call_count,
                             pipe.transformer.register_forward_hook.return_value.remove.call_count)

    def test_cancel_before_atomic_publication(self):
        if not has_version("numpy"):
            self.skipTest("optional numpy")
        import numpy as np

        output = self.root / "previous.mp4"
        output.write_bytes(b"old")
        audio = Mock(ndim=3, shape=(1, 2, 32000))
        audio.__getitem__ = Mock()
        audio[0].detach().float().cpu().numpy.return_value = np.zeros((2, 32000))
        tracks = [{"codec_type": "video", "width": 32, "height": 32, "nb_frames": 24},
                  {"codec_type": "audio", "channels": 2, "sample_rate": 32000}]

        def probe(*args, **kwargs):
            engine.cancel()
            return SimpleNamespace(stdout=json.dumps({"streams": tracks}))

        with patch.object(engine, "_active", threading.Event()), patch.object(engine, "_mux"), patch.object(
            subprocess, "run", side_effect=probe
        ), self.assertRaises(engine.Cancelled):
            engine._save({"audio": audio, "videos": [[None] * 24], "sampling_rate": 32000}, output, 32, 32, 24)
        self.assertEqual(output.read_bytes(), b"old")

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
            engine._load_pipeline(self.model, ["transformer"], None, "bf16")
            self.assertNotIn("workflow", modular.from_pretrained.call_args.kwargs)
            self.assertEqual(pipe.load_components.call_args.kwargs["names"], ["transformer"])
            self.assertEqual(pipe.load_components.call_args.kwargs["pretrained_model_name_or_path"], source)
            self.assertTrue(pipe.load_components.call_args.kwargs["local_files_only"])
            self.assertTrue(modular.from_pretrained.call_args.kwargs["local_files_only"])
            self.assertFalse(modular.from_pretrained.call_args.kwargs["trust_remote_code"])
            for component in [None, SimpleNamespace(_diffusers_load_id="other-load")]:
                pipe.transformer = component
                with self.assertRaisesRegex(RuntimeError, "did not load"):
                    engine._load_pipeline(self.model, ["transformer"], None, "bf16")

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

    @unittest.skipUnless(has_version("diffusers", "0.43.0") and has_version("peft"), "optional pinned GPU packages")
    def test_real_cached_stacks_and_base_roundtrip_on_cpu(self):
        import torch
        from diffusers import MiniMaxH3ModularPipeline, MiniMaxH3Transformer3DModel
        from peft.tuners.tuners_utils import BaseTunerLayer
        from safetensors.torch import save_file

        checkpoint = self.root / "tiny-transformer"
        MiniMaxH3Transformer3DModel(
            num_attention_heads=1, attention_head_dim=16, hidden_size=16, num_layers=1, num_refiner_layers=1,
            ffn_dim=16, in_channels=4, audio_in_channels=8, text_dim=16, freq_dim=16,
            time_embed_hidden_dim=16, time_embed_dim=8, rope_freq_dim=2,
        ).save_pretrained(checkpoint)
        transformer = MiniMaxH3Transformer3DModel.from_pretrained(checkpoint, local_files_only=True)
        pipe = SimpleNamespace(transformer=transformer, lora_state_dict=MiniMaxH3ModularPipeline.lora_state_dict)
        model = engine._LoadedModel(checkpoint, "transformer", pipe, None)
        first, second = (self.root / n for n in ("first.safetensors", "second.safetensors"))
        gen = torch.Generator().manual_seed(42)
        state = {}
        for target, rank in [("proj_out", 2), ("audio_proj_out", 1)]:
            size = transformer.get_submodule(target).weight.shape
            state[target + ".lora_A.default.weight"] = torch.randn(rank, size[1], generator=gen)
            state[target + ".lora_B.default.weight"] = torch.randn(size[0], rank, generator=gen)
        state["proj_out.alpha"] = torch.tensor(1.0)
        save_file(state, first, metadata={"alpha": "4"})
        # No metadata: uncovered modules must get alpha==rank.
        save_file(state, second)
        stack = [(first, 0.5), (second, 0.25)]
        inputs = dict(
            hidden_states=torch.randn(1, 1, 16, generator=gen), audio_hidden_states=torch.randn(1, 1, 8, generator=gen),
            encoder_hidden_states=torch.randn(1, 1, 16, generator=gen), timestep=torch.tensor([0.4]),
            timestep_indices=torch.zeros(3, dtype=torch.long), token_tags=torch.tensor([0, 1, 2]),
            position_ids=torch.zeros((3, 3)), video_indices=torch.tensor([0]), text_indices=torch.tensor([1]),
            audio_indices=torch.tensor([2]), return_dict=False,
        )
        messages = []

        def forward(adapters):
            names, scales = engine._sync_adapters(model, adapters, messages.append)
            with torch.no_grad(), engine._denoiser_steps(transformer, names, scales, (), 1, messages.append):
                return transformer(**inputs)

        def effective_b(module, adapter_name):
            layer = transformer.get_submodule(module)
            return layer.lora_B[adapter_name].weight * layer.scaling[adapter_name]

        with patch.object(engine, "_load_adapter", wraps=engine._load_adapter) as load:
            base = forward([])
            output_a = forward(stack)
            self.assertTrue(all(not torch.equal(a, b) for a, b in zip(base, output_a)))
            torch.testing.assert_close(effective_b("proj_out", "studio_0"), state["proj_out.lora_B.default.weight"] * 0.25)
            torch.testing.assert_close(effective_b("audio_proj_out", "studio_0"), state["audio_proj_out.lora_B.default.weight"] * 2)
            torch.testing.assert_close(effective_b("audio_proj_out", "studio_1"), state["audio_proj_out.lora_B.default.weight"] * 0.25)
            changed = forward([(first, 0.2), (second, 0.1)])
            self.assertTrue(all(not torch.equal(a, b) for a, b in zip(changed, output_a)))
            self.assertEqual(load.call_count, 2)
            forward([(second, 1.0)])
            self.assertEqual(load.call_count, 3)
            restored = forward([])
            self.assertFalse(any(isinstance(m, BaseTunerLayer) for m in transformer.modules()))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(base, restored)))
            again = forward(stack)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(output_a, again)))
            self.assertEqual(load.call_count, 5)
            forward(list(reversed(stack)))
            self.assertEqual(load.call_count, 7)
            old = second.stat()
            os.utime(second, ns=(old.st_atime_ns, old.st_mtime_ns + 1_000_000_000))
            forward(list(reversed(stack)))
            self.assertEqual(load.call_count, 9)
            self.assertEqual(sum(s.startswith("Loaded ") for s in messages), 9)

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
