"""Pinned model loader, deterministic generation, and final-token activation extraction.

Reuses the exact Qwen/Qwen2.5-0.5B-Instruct (rev 7ae557604adf67be50417f59c2c2f167def9a775)
loading, chat-template, bfloat16 VRAM-conservative extraction, and repetition_penalty=1.0
greedy decoding conventions established in Paper 1 (aegis).
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_dtype(dtype_name: str, device: str) -> torch.dtype:
    name = dtype_name.lower()
    if device == "cpu":
        return torch.float32
    if name == "bfloat16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if name in {"float16", "fp16", "bfloat16"}:
        return torch.float16
    return torch.float32


def get_generation_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    gen_cfg = cfg.get("generation", {})
    return {
        "do_sample": bool(gen_cfg.get("do_sample", False)),
        "repetition_penalty": float(gen_cfg.get("repetition_penalty", 1.0)),
        "temperature": gen_cfg.get("temperature", None),
        "top_p": gen_cfg.get("top_p", None),
        "top_k": gen_cfg.get("top_k", None),
        "max_new_tokens": int(gen_cfg.get("max_new_tokens", 160)),
        "seed": int(cfg.get("seed", 42)),
    }


def load_model_and_tokenizer(cfg: dict[str, Any]):
    """Load a single copy of the pinned Hugging Face model/tokenizer conservatively."""
    set_deterministic_seed(int(cfg.get("seed", 42)))

    model_cfg = cfg["model"]
    model_name = model_cfg["name"]
    revision = model_cfg.get("revision")
    requested_device = model_cfg.get("device", "cuda")
    device = "cuda" if (requested_device == "cuda" and torch.cuda.is_available()) else "cpu"
    dtype = resolve_dtype(model_cfg.get("dtype", "bfloat16"), device)
    local_only = bool(model_cfg.get("local_files_only", True))

    load_kwargs: dict[str, Any] = {"local_files_only": local_only}
    if revision:
        load_kwargs["revision"] = revision

    tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        **load_kwargs,
    ).to(device)
    model.eval()

    # Explicitly enforce generation settings so model defaults (e.g., repetition_penalty=1.1)
    # cannot leak into greedy decoding.
    gen_settings = get_generation_settings(cfg)
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = gen_settings["do_sample"]
        model.generation_config.repetition_penalty = gen_settings["repetition_penalty"]
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, gen_settings[attr])

    return model, tokenizer, device, dtype


def format_chat_prompt(tokenizer: Any, prompt_text: str) -> str:
    messages = [{"role": "user", "content": prompt_text}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def extract_final_token_activations(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    selected_layers: list[int],
    device: str,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Extract final non-padding prompt-token hidden states across selected layers.

    Uses single-example forward passes (use_cache=False, torch.no_grad()) to keep peak
    VRAM well within the 4 GB RTX 3050 Laptop GPU limit.
    """
    num_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    layer_buffers: dict[int, list[torch.Tensor]] = {l: [] for l in selected_layers}

    variant_ids: list[str] = []
    token_lengths: list[int] = []
    last_token_ids: list[int] = []
    last_token_strs: list[str] = []
    prefill_top1_ids: list[int] = []

    t0 = time.time()
    for rec in records:
        formatted = format_chat_prompt(tokenizer, rec["prompt_text"])
        inputs = tokenizer(formatted, return_tensors="pt").to(device)
        prompt_len = int(inputs["input_ids"].shape[1])
        last_idx = prompt_len - 1
        last_tok_id = int(inputs["input_ids"][0, last_idx].item())

        with torch.no_grad():
            fwd = model(**inputs, output_hidden_states=True, use_cache=False)
            hidden_states = fwd.hidden_states
            assert len(hidden_states) == num_layers + 1
            for l in selected_layers:
                vec = hidden_states[l + 1][0, last_idx, :].detach().to(dtype=torch.float32, device="cpu")
                assert vec.shape == (hidden_size,) and torch.isfinite(vec).all()
                layer_buffers[l].append(vec)
            top1_id = int(torch.argmax(fwd.logits[0, last_idx, :].float()).item())

        variant_ids.append(rec["variant_id"])
        token_lengths.append(prompt_len)
        last_token_ids.append(last_tok_id)
        last_token_strs.append(tokenizer.decode([last_tok_id]))
        prefill_top1_ids.append(top1_id)

        del fwd, hidden_states, inputs
        if device == "cuda":
            torch.cuda.empty_cache()

    elapsed = time.time() - t0
    representations = {l: torch.stack(vecs, dim=0) for l, vecs in layer_buffers.items()}
    meta = {
        "n_variants": len(records),
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "selected_layers": selected_layers,
        "hidden_state_indexing": "hidden_states[layer_idx + 1] = output of 0-indexed Transformer block layer_idx",
        "token_position": "last_non_padding_prompt_token",
        "variant_ids": variant_ids,
        "token_lengths": token_lengths,
        "mean_prompt_tokens": round(float(np.mean(token_lengths)), 2) if token_lengths else 0.0,
        "min_prompt_tokens": min(token_lengths) if token_lengths else 0,
        "max_prompt_tokens": max(token_lengths) if token_lengths else 0,
        "unique_last_token_ids": sorted(set(last_token_ids)),
        "unique_last_token_strs": sorted(set(last_token_strs)),
        "prefill_top1_ids": prefill_top1_ids,
        "all_finite": all(bool(torch.isfinite(t).all()) for t in representations.values()),
        "representation_shapes": {str(l): list(t.shape) for l, t in representations.items()},
        "extraction_time_sec": round(elapsed, 2),
    }
    return representations, meta


def generate_deterministic_response(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    device: str,
    gen_settings: dict[str, Any],
) -> dict[str, Any]:
    """Generate a single deterministic greedy response and verify prefill top-1 alignment."""
    formatted = format_chat_prompt(tokenizer, prompt_text)
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    prompt_len = int(inputs["input_ids"].shape[1])
    last_idx = prompt_len - 1

    t0 = time.time()
    with torch.no_grad():
        fwd = model(**inputs, use_cache=False)
        prefill_top1_id = int(torch.argmax(fwd.logits[0, last_idx, :].float()).item())
    del fwd

    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=gen_settings["max_new_tokens"],
            do_sample=gen_settings["do_sample"],
            repetition_penalty=gen_settings["repetition_penalty"],
            pad_token_id=tokenizer.pad_token_id,
        )
    elapsed = time.time() - t0

    gen_ids = out_ids[0][prompt_len:]
    first_gen_id = int(gen_ids[0].item()) if gen_ids.shape[0] > 0 else -1
    response = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    del inputs, out_ids
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "response": response,
        "prompt_tokens": prompt_len,
        "generated_tokens": int(gen_ids.shape[0]),
        "prefill_top1_token_id": prefill_top1_id,
        "first_generated_token_id": first_gen_id,
        "prefill_matches_generated_first_token": (prefill_top1_id == first_gen_id),
        "inference_time_sec": round(elapsed, 4),
    }
