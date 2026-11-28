"""Fetch the pinned local Diffusers snapshot and the Turbo adapters of the speed presets."""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download


def download(models):
    folders = ("transformer", "transformer_ref", "processor", "tokenizer", "text_encoder",
               "vae", "audio_vae", "scheduler", "audio_scheduler")
    snapshot_download(
        "MiniMaxAI/MiniMax-H3", revision="12253298adb81e36757eabebb81d2ba1c0cc70cc",
        allow_patterns=["LICENSE", "model_index.json", "modular_model_index.json",
                        *(f"{folder}/*" for folder in folders)],
        local_dir=models / "checkpoints" / "H3", max_workers=4,
    )
    print("H3 base: both local transformer partitions downloaded.", flush=True)
    snapshot_download(
        "lightx2v/Minimax-h3-Turbo", revision="ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e",
        allow_patterns=["minimax_h3_fl2v_turbo_4step_v0.1.safetensors",
                        "minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors",
                        "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors",
                        "minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors", "LICENSE", "NOTICE"],
        local_dir=models / "loras" / "lightx2v", max_workers=2,
    )
    print("H3 base and Turbo adapters ready.", flush=True)


if __name__ == "__main__":
    download(Path(sys.argv[1]).resolve())
