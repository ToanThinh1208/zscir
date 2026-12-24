"""Frozen, single-device model adapters. CPU analysis never imports the GPU stack."""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from time import perf_counter

import numpy as np

# Enforce a narrow input boundary for each call, especially blinded verification.
_TASKS = {
    "initial": (1, {"instruction"}),
    "initial_q0": (1, {"instruction"}),
    "initial_conditions": (1, {"instruction", "q0"}),
    "rewrite": (4, {"instruction", "q0", "conditions"}),
    "nofb": (1, {"instruction", "q0", "conditions"}),
    "verify": (2, {"instruction", "conditions"}),
    "caption": (1, set()),
    "edit": (0, {"instruction", "caption"}),
    "gmixer": (1, {"instruction"}),
}
_DEVICE = "cuda:0"


def _unit_rows(features):
    rows = np.asarray(features, dtype=np.float32)
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths <= 0).any():
        raise ValueError("Invalid CLIP embedding")
    return rows / lengths


def _gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Real runs require a CUDA GPU. Use demo for CPU checks.")
    return torch


class Models:
    """Lazy OpenCLIP and Qwen2.5-VL, with no per-query result cache."""

    def __init__(self, cfg: dict, prompts: dict, *, device: int = 0):
        self.cfg, self.prompts = dict(cfg), dict(prompts)
        self.device_index = int(device)
        self.device = f"cuda:{self.device_index}"
        for key in ("clip_revision", "vlm_revision"):
            if not re.fullmatch("[0-9a-f]{40}", cfg[key]):
                raise ValueError(f"{key} must pin a full commit id")
        if (cfg["quantization"], cfg["compute_dtype"]) != ("nf4", "float16"):
            raise ValueError("This adapter implements NF4 with FP16 compute")
        if cfg["clip_batch"] < 1 or not 0 < cfg["min_pixels"] <= cfg["max_pixels"]:
            raise ValueError("Invalid image preprocessing configuration")
        if not 1 <= cfg["max_new_tokens"] <= 512:
            raise ValueError("Expected a generation limit in [1, 512]")
        for key in ("system", *_TASKS):
            if not isinstance(prompts.get(key), str) or not prompts[key].strip():
                raise ValueError(f"Missing {key} prompt")
        self._clip = self._vlm = None
        self.load_seconds = {"clip": 0.0, "vlm": 0.0}
        self.reset_stats()

    def reset_stats(self):
        self.stats = {
            "calls": 0,
            "batches": 0,
            "images": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "image_tokens": 0,
            "text_tokens_in": 0,
            "clip_batches": 0,
            "clip_image_seconds": 0.0,
            "clip_text_seconds": 0.0,
            **{f"{task}_seconds": 0.0 for task in _TASKS},
        }

    @contextmanager
    def _timed(self, task):
        start = perf_counter()
        try:
            yield
        finally:
            self.stats[f"{task}_seconds"] += perf_counter() - start

    def load(self):
        """Preload outside live query timers."""
        self._load_clip()
        self._load_vlm()
        return self

    def _load_clip(self):
        if self._clip is not None:
            return
        start = perf_counter()
        torch = _gpu()
        import open_clip
        from huggingface_hub import hf_hub_download

        cfg = self.cfg
        # A tag alone downloads the latest revision. Resolve its pinned weights
        # separately while retaining the tag's evaluation preprocessing.
        tag = open_clip.get_pretrained_cfg(cfg["clip_model"], cfg["clip_pretrained"])
        if tag.get("hf_hub", "").rstrip("/") != cfg["clip_repo"]:
            raise ValueError("OpenCLIP tag and checkpoint repository disagree")
        checkpoint = hf_hub_download(
            cfg["clip_repo"], "open_clip_model.safetensors", revision=cfg["clip_revision"]
        )
        model, _, transform = open_clip.create_model_and_transforms(
            cfg["clip_model"],
            pretrained=checkpoint,
            device=self.device,
            image_mean=tag["mean"],
            image_std=tag["std"],
            image_interpolation=tag["interpolation"],
            image_resize_mode=tag["resize_mode"],
        )
        if not np.all(np.asarray(model.visual.image_size) == cfg["clip_image_size"]):
            raise ValueError("Unexpected CLIP image resolution")
        self._preprocess = transform
        self._tokenize = open_clip.get_tokenizer(cfg["clip_model"])
        self._clip = model.eval().requires_grad_(False)
        torch.cuda.synchronize(self.device)
        self.load_seconds["clip"] = perf_counter() - start

    def _load_vlm(self):
        if self._vlm is not None:
            return
        start = perf_counter()
        torch = _gpu()
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        cfg = self.cfg
        self._processor = AutoProcessor.from_pretrained(
            cfg["vlm_model"],
            revision=cfg["vlm_revision"],
            use_fast=False,
            min_pixels=cfg["min_pixels"],
            max_pixels=cfg["max_pixels"],
        )
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=cfg.get("double_quant", False),
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg["vlm_model"],
            revision=cfg["vlm_revision"],
            use_safetensors=True,
            low_cpu_mem_usage=True,
            dtype=torch.float16,
            quantization_config=quant,
            device_map={"": self.device_index},
            attn_implementation="sdpa",
        ).eval()
        if not getattr(model, "is_loaded_in_4bit", False):
            raise RuntimeError("NF4 weights were not loaded. Check bitsandbytes and CUDA.")
        if cfg["vlm_model"] == "Qwen/Qwen2.5-VL-7B-Instruct":
            text_config = getattr(model.config, "text_config", model.config)
            if text_config.hidden_size != 3584 or text_config.num_hidden_layers != 28:
                raise RuntimeError("Loaded checkpoint does not match Qwen2.5-VL-7B")
        self._vlm = model
        torch.cuda.synchronize(self.device)
        self.load_seconds["vlm"] = perf_counter() - start

    def _encode(self, items, kind):
        if not items:
            raise ValueError("Expected a non-empty CLIP batch")
        self._load_clip()
        torch = _gpu()
        width = self.cfg["clip_batch"]
        rows = []
        with (
            self._timed(f"clip_{kind}"),
            torch.inference_mode(),
            torch.autocast(device_type="cuda", dtype=torch.float16),
        ):
            for start in range(0, len(items), width):
                batch = items[start : start + width]
                self.stats["clip_batches"] += 1
                if kind == "image":
                    batch_tensor = torch.stack([self._preprocess(im) for im in batch]).to(self.device)
                    features = self._clip.encode_image(batch_tensor)
                else:
                    batch_tensor = self._tokenize(batch).to(self.device)
                    features = self._clip.encode_text(batch_tensor)
                try:
                    rows.append(_unit_rows(features.float().cpu().numpy()))
                finally:
                    del features, batch_tensor
        return np.concatenate(rows, axis=0)

    def encode_images(self, images: list) -> np.ndarray:
        return self._encode(images, "image")

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "text")

    def _messages(self, task, images, fields):
        if task not in _TASKS or _TASKS[task] != (len(images), set(fields)):
            raise ValueError(f"Unexpected image count or fields for {task}")
        # Keep any chat-template tokens in data from being parsed as control tokens.
        data = dict(fields)
        parts = []
        if "instruction" in data:
            parts.append(
                "Requested visual edit: " + json.dumps(data.pop("instruction"), ensure_ascii=False)
            )
        if data:
            parts.append("Context: " + json.dumps(data, ensure_ascii=False, allow_nan=False))
        parts.append(self.prompts[task])
        if task == "verify":
            # Using example IDs here encouraged Qwen to invent extra conditions.
            template = {"verdicts": {c["id"]: "LABEL" for c in fields["conditions"]}}
            parts.append(json.dumps(template, ensure_ascii=False))
        prompt = "\n".join(parts).replace("<", r"\u003c")
        content = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": prompt})
        return [
            {"role": "system", "content": self.prompts["system"]},
            {"role": "user", "content": content},
        ]

    def generate(self, task: str, images: list, **fields) -> str:
        messages = self._messages(task, images, fields)
        self._load_vlm()
        torch = _gpu()
        proc = self._processor
        with self._timed(task), torch.inference_mode():
            text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[text], images=images or None, return_tensors="pt")
            ids = inputs["input_ids"]
            length = ids.shape[1]
            image_tokens = (ids == self._vlm.config.image_token_id).sum().item()
            self.stats["calls"] += 1
            self.stats["batches"] += 1
            self.stats["images"] += len(images)
            self.stats["tokens_in"] += length
            self.stats["image_tokens"] += image_tokens
            self.stats["text_tokens_in"] += length - image_tokens
            gpu_inputs = None
            output = None
            try:
                gpu_inputs = inputs.to(self.device)
                output = self._vlm.generate(
                    **gpu_inputs,
                    max_new_tokens=self.cfg["max_new_tokens"],
                    do_sample=False,
                    num_beams=1,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                )
                # Trim the entire prompt, including expanded visual placeholders.
                answer = output[:, length:].cpu()
            finally:
                del gpu_inputs, output, inputs
            self.stats["tokens_out"] += answer.shape[1]
            return proc.batch_decode(
                answer, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
