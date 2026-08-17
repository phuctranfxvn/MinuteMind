"""
Convert vinai/PhoWhisper-large to MLX format (float16) so it can run on the
M1 Pro's Metal GPU via mlx-whisper.

This is a self-contained port of the conversion logic from Apple's
ml-explore/mlx-examples repo (whisper/convert.py), using the same
mlx_whisper.torch_whisper / mlx_whisper.whisper internals that ship with the
mlx-whisper pip package. Source reference:
https://github.com/ml-explore/mlx-examples/blob/main/whisper/convert.py

Usage:
    python convert_model.py \
        --torch-name-or-path vinai/PhoWhisper-large \
        --mlx-path models/phowhisper-large-mlx \
        --dtype float16
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

_VALID_DTYPES = {"float16", "float32"}


def load_torch_weights_and_config(name_or_path: str):
    import torch

    if not Path(name_or_path).exists():
        from huggingface_hub import snapshot_download

        name_or_path = snapshot_download(
            repo_id=name_or_path,
            allow_patterns=["*.json", "pytorch_model.bin", "model.safetensors", "*.txt"],
        )

    name_or_path = Path(name_or_path)
    pt_path = name_or_path / "pytorch_model.bin"
    if pt_path.is_file():
        weights = torch.load(pt_path, map_location="cpu")
    else:
        weights = mx.load(str(name_or_path / "model.safetensors"))
    with open(name_or_path / "config.json", "r") as fp:
        hf_config = json.load(fp)

    config = {
        "n_mels": hf_config["num_mel_bins"],
        "n_audio_ctx": hf_config["max_source_positions"],
        "n_audio_state": hf_config["d_model"],
        "n_audio_head": hf_config["encoder_attention_heads"],
        "n_audio_layer": hf_config["encoder_layers"],
        "n_vocab": hf_config["vocab_size"],
        "n_text_ctx": hf_config["max_target_positions"],
        "n_text_state": hf_config["d_model"],
        "n_text_head": hf_config["decoder_attention_heads"],
        "n_text_layer": hf_config["decoder_layers"],
    }

    def remap_key(k):
        k = k.replace("model.", "")
        k = k.replace(".layers", ".blocks")
        k = k.replace(".self_attn", ".attn")
        k = k.replace(".attn_layer_norm", ".attn_ln")
        k = k.replace(".encoder_attn.", ".cross_attn.")
        k = k.replace(".encoder_attn_layer_norm", ".cross_attn_ln")
        k = k.replace(".final_layer_norm", ".mlp_ln")
        k = k.replace(".q_proj", ".query")
        k = k.replace(".k_proj", ".key")
        k = k.replace(".v_proj", ".value")
        k = k.replace(".out_proj", ".out")
        k = k.replace(".fc1", ".mlp1")
        k = k.replace(".fc2", ".mlp2")
        k = k.replace("embed_positions.weight", "positional_embedding")
        k = k.replace("decoder.embed_tokens", "decoder.token_embedding")
        k = k.replace("encoder.layer_norm", "encoder.ln_post")
        k = k.replace("decoder.layer_norm", "decoder.ln")
        return k

    weights.pop("proj_out.weight", None)
    weights = {remap_key(k): v for k, v in weights.items()}
    return weights, config


def convert(name_or_path: str, dtype: mx.Dtype):
    import torch

    from mlx_whisper.whisper import ModelDimensions, Whisper

    def remap_value(key, value):
        key = key.replace("mlp.0", "mlp1")
        key = key.replace("mlp.2", "mlp2")
        if "conv" in key and value.ndim == 3:
            value = value.swapaxes(1, 2)
        if isinstance(value, torch.Tensor):
            value = mx.array(value.detach())
        return key, value.astype(dtype)

    weights, config = load_torch_weights_and_config(name_or_path)
    weights.pop("encoder.positional_embedding", None)
    weights = dict(remap_value(k, v) for k, v in weights.items())

    model_dims = ModelDimensions(**config)
    model = Whisper(model_dims, dtype)
    model.load_weights(list(weights.items()), strict=False)
    return model


def main():
    parser = argparse.ArgumentParser(description="Convert a HF Whisper model to MLX.")
    parser.add_argument("--torch-name-or-path", type=str, default="vinai/PhoWhisper-large")
    parser.add_argument("--mlx-path", type=str, default="models/phowhisper-large-mlx")
    parser.add_argument("--dtype", type=str, default="float16", choices=sorted(_VALID_DTYPES))
    args = parser.parse_args()

    dtype = getattr(mx, args.dtype)

    print(f"[INFO] Loading and converting {args.torch_name_or_path} ({args.dtype})...")
    model = convert(args.torch_name_or_path, dtype)
    config = asdict(model.dims)
    weights = dict(tree_flatten(model.parameters()))

    mlx_path = Path(args.mlx_path)
    mlx_path.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Saving to {mlx_path}...")
    mx.save_safetensors(str(mlx_path / "model.safetensors"), weights)
    config["model_type"] = "whisper"
    with open(mlx_path / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    print(f"[INFO] Done. Point path_or_hf_repo at '{mlx_path}' to use this model.")


if __name__ == "__main__":
    main()
