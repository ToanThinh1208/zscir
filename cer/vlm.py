"""CER-CIR Qwen2.5-VL-7B adapter: fast log-odds batching, safe KV-cache, reflection & critic.

CPU helpers (`build_critic_grid`, `resize_to_pixel_budget`) never import torch/transformers.
"""

from __future__ import annotations

import copy
import math
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .config import PROMPTS
from .schema import parse_critic_ranking

_YES_VARIANTS = ("Yes", "yes", " Yes", "YES")
_NO_VARIANTS = ("No", "no", " No", "NO")


def resize_to_pixel_budget(image: Image.Image, max_pixels: int, *, patch_align: int = 28) -> Image.Image:
    """Downscale an image preserving aspect ratio so `w * h <= max_pixels` (without mutating processor)."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    if w <= 0 or h <= 0 or w * h <= max_pixels:
        return rgb
    scale = math.sqrt(float(max_pixels) / float(w * h))
    new_w = max(patch_align, int(round((w * scale) / patch_align)) * patch_align)
    new_h = max(patch_align, int(round((h * scale) / patch_align)) * patch_align)
    while new_w * new_h > max_pixels and max(new_w, new_h) > patch_align:
        if new_w >= new_h:
            new_w = max(patch_align, new_w - patch_align)
        else:
            new_h = max(patch_align, new_h - patch_align)
    return rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)


def build_critic_grid(
    images: list[Image.Image],
    order: list[int] | None = None,
    *,
    cell_size: int = 336,
    cols: int = 3,
    padding: int = 6,
) -> Image.Image:
    """Build a crisp numbered contact sheet (e.g. 2x3 for k=6) for the Listwise Visual Critic.

    `order[pos]` gives the index inside `images` placed at badge `#(pos + 1)`.
    """
    if not images:
        raise ValueError("build_critic_grid requires at least one image")
    indices = list(range(len(images))) if order is None else list(order)
    k = len(indices)
    cols = max(1, min(int(cols), k))
    rows = (k + cols - 1) // cols
    canvas_w = cols * cell_size + (cols + 1) * padding
    canvas_h = rows * cell_size + (rows + 1) * padding
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)

    try:
        font: Any = ImageFont.load_default(size=max(18, cell_size // 12))
    except TypeError:
        font = ImageFont.load_default()

    for pos, img_idx in enumerate(indices):
        r, c = divmod(pos, cols)
        x0 = padding + c * (cell_size + padding)
        y0 = padding + r * (cell_size + padding)

        tile = images[img_idx].convert("RGB")
        tw, th = tile.size
        scale = min(cell_size / max(1, tw), cell_size / max(1, th))
        nw, nh = max(1, int(round(tw * scale))), max(1, int(round(th * scale)))
        resized = tile.resize((nw, nh), Image.Resampling.BICUBIC)
        ox = x0 + (cell_size - nw) // 2
        oy = y0 + (cell_size - nh) // 2
        canvas.paste(resized, (ox, oy))

        label = f"#{pos + 1}"
        bbox = draw.textbbox((0, 0), label, font=font)
        lw, lh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad = 6
        draw.rectangle([x0 + 4, y0 + 4, x0 + 4 + lw + 2 * pad, y0 + 4 + lh + 2 * pad], fill=(0, 0, 0))
        draw.text((x0 + 4 + pad, y0 + 4 + pad - bbox[1]), label, fill=(255, 230, 64), font=font)

    return canvas


def compute_binary_log_odds(logits_last, yes_ids: list[int], no_ids: list[int]) -> list[float]:
    """Compute `logsumexp(Yes variants) - logsumexp(No variants)` from last-token logits."""
    import torch

    logits_f = logits_last.float()
    l_yes = torch.logsumexp(logits_f[:, yes_ids], dim=-1)
    l_no = torch.logsumexp(logits_f[:, no_ids], dim=-1)
    return (l_yes - l_no).detach().cpu().tolist()


def _resolve_token_ids(tokenizer, variants: tuple[str, ...]) -> list[int]:
    ids: list[int] = []
    for text in variants:
        toks = tokenizer.encode(text, add_special_tokens=False)
        if len(toks) == 1 and toks[0] not in ids:
            ids.append(int(toks[0]))
    if not ids:
        # Fallback: take first subword token of the primary variant
        toks = tokenizer.encode(variants[0], add_special_tokens=False)
        if toks:
            ids.append(int(toks[0]))
    if not ids:
        raise ValueError(f"Could not resolve token IDs for {variants}")
    return ids


def _clone_kv_cache(past_key_values):
    """Deep-clone a transformers DynamicCache or legacy tuple KV cache without recomputing."""
    import torch

    if past_key_values is None:
        return None
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        from transformers.cache_utils import DynamicCache

        cloned = DynamicCache()
        for layer_idx, (k, v) in enumerate(zip(past_key_values.key_cache, past_key_values.value_cache)):
            cloned.update(k.clone(), v.clone(), layer_idx)
        return cloned
    if hasattr(past_key_values, "layers"):
        cloned = copy.deepcopy(past_key_values)
        return cloned
    if isinstance(past_key_values, (tuple, list)):
        return tuple(
            tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in layer)
            for layer in past_key_values
        )
    return copy.deepcopy(past_key_values)


class QwenCERAdapter:
    """Lazy-loading Qwen2.5-VL-7B-Instruct NF4 adapter tailored for CER-CIR."""

    def __init__(self, cfg: dict, prompts: dict[str, str] | None = None, *, device_index: int = 0):
        self.cfg = dict(cfg)
        self.prompts = dict(prompts or PROMPTS)
        self.device_index = int(device_index)
        self.device = f"cuda:{self.device_index}"
        self._vlm = None
        self._processor = None
        self.yes_ids: list[int] = []
        self.no_ids: list[int] = []
        # Enabled by V7 workers only. Counts successful verification forwards.
        self.verify_gpu_seconds: float | None = None
        self._kv_cache_ok: bool | None = None  # None = untested, True/False after self-test

    def load(self) -> "QwenCERAdapter":
        if self._vlm is not None:
            return self
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("QwenCERAdapter requires a CUDA GPU")

        self._processor = AutoProcessor.from_pretrained(
            self.cfg["vlm_model"],
            revision=self.cfg["vlm_revision"],
            use_fast=False,
            min_pixels=int(self.cfg.get("init_min_pixels", 50176)),
            max_pixels=int(self.cfg.get("init_max_pixels", 401408)),
        )
        self._processor.tokenizer.padding_side = "left"
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=bool(self.cfg.get("double_quant", True)),
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.cfg["vlm_model"],
            revision=self.cfg["vlm_revision"],
            use_safetensors=True,
            low_cpu_mem_usage=True,
            dtype=torch.float16,
            quantization_config=quant,
            device_map={"": self.device_index},
            attn_implementation="sdpa",
        ).eval()
        self._vlm = model
        self.yes_ids = _resolve_token_ids(self._processor.tokenizer, _YES_VARIANTS)
        self.no_ids = _resolve_token_ids(self._processor.tokenizer, _NO_VARIANTS)
        torch.cuda.synchronize(self.device)
        return self

    def _messages(self, images: list[Image.Image], prompt_text: str) -> list[dict]:
        safe_prompt = prompt_text.replace("<", r"\u003c")
        content: list[dict[str, Any]] = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": safe_prompt})
        return [
            {"role": "system", "content": self.prompts["system"]},
            {"role": "user", "content": content},
        ]

    def generate_json(
        self,
        prompt_text: str,
        images: list[Image.Image],
        *,
        max_new_tokens: int | None = None,
        max_pixels: int | None = None,
    ) -> str:
        self.load()
        import torch

        budget = int(max_pixels or self.cfg.get("init_max_pixels", 401408))
        imgs = [resize_to_pixel_budget(im, budget) for im in images]
        msgs = self._messages(imgs, prompt_text)
        proc = self._processor
        max_tok = int(max_new_tokens or self.cfg.get("max_new_tokens", 512))
        with torch.inference_mode():
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[text], images=imgs or None, return_tensors="pt")
            length = inputs["input_ids"].shape[1]
            gpu_inputs = None
            output = None
            try:
                gpu_inputs = inputs.to(self.device)
                output = self._vlm.generate(
                    **gpu_inputs,
                    max_new_tokens=max_tok,
                    do_sample=False,
                    num_beams=1,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                )
                answer = output[:, length:].cpu()
            finally:
                del gpu_inputs, output, inputs
            return proc.batch_decode(
                answer, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

    def score_yesno_batch(
        self,
        items: list[tuple[list[Image.Image], str]],
        *,
        max_pixels: int = 150528,
        batch_size: int = 4,
    ) -> list[float]:
        """Score a batch of (images, prompt_text) items with a single forward pass and auto-OOM backoff."""
        if not items:
            return []
        self.load()
        import torch

        proc = self._processor
        proc.tokenizer.padding_side = "left"
        results: list[float] = []
        bs = max(1, int(batch_size))
        pos = 0

        while pos < len(items):
            chunk = items[pos : pos + bs]
            texts: list[str] = []
            flat_images: list[Image.Image] = []
            for imgs, prompt_text in chunk:
                resized = [resize_to_pixel_budget(im, max_pixels) for im in imgs]
                texts.append(
                    proc.apply_chat_template(
                        self._messages(resized, prompt_text),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
                flat_images.extend(resized)
            gpu_inputs = None
            outputs = None
            inputs = None
            try:
                with torch.inference_mode():
                    inputs = proc(
                        text=texts,
                        images=flat_images or None,
                        padding=True,
                        return_tensors="pt",
                    )
                    gpu_inputs = inputs.to(self.device)
                    if self.verify_gpu_seconds is not None:
                        stream = torch.cuda.current_stream(self.device)
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record(stream)
                    outputs = self._vlm(**gpu_inputs, use_cache=False)
                    if self.verify_gpu_seconds is not None:
                        end.record(stream)
                        end.synchronize()
                        self.verify_gpu_seconds += start.elapsed_time(end) / 1000.0
                    scores = compute_binary_log_odds(outputs.logits[:, -1, :], self.yes_ids, self.no_ids)
                results.extend(scores)
                pos += len(chunk)
            except torch.cuda.OutOfMemoryError:
                del gpu_inputs, outputs, inputs
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                print(f"[cer:vlm] CUDA OOM in score_yesno_batch -> retrying with batch_size={bs}", flush=True)
            finally:
                if "gpu_inputs" in locals() and gpu_inputs is not None:
                    del gpu_inputs
                if "outputs" in locals() and outputs is not None:
                    del outputs
                if "inputs" in locals() and inputs is not None:
                    del inputs
        return results

    def _score_cf_kv_once(
        self,
        ref_img: Image.Image,
        cand_img: Image.Image,
        prompts_list: list[str],
        *,
        max_pixels: int,
    ) -> list[float]:
        """Compute image-pair KV-cache once, then score each text-only hypothesis suffix."""
        import torch

        proc = self._processor
        tokenizer = proc.tokenizer
        imgs = [resize_to_pixel_budget(ref_img, max_pixels), resize_to_pixel_budget(cand_img, max_pixels)]

        # Build a clean boundary strictly after both image tokens.
        sentinel = "__CER_SUFFIX_SPLIT__"
        prefix_msgs = [
            {"role": "system", "content": self.prompts["system"]},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "text", "text": sentinel},
                ],
            },
        ]
        template_full = proc.apply_chat_template(prefix_msgs, tokenize=False, add_generation_prompt=True)
        prefix_text, suffix_tail = template_full.split(sentinel, 1)

        with torch.inference_mode():
            pref_inputs = proc(text=[prefix_text], images=imgs, return_tensors="pt").to(self.device)
            pref_len = int(pref_inputs["input_ids"].shape[1])
            pref_out = self._vlm(**pref_inputs, use_cache=True)
            base_kv = pref_out.past_key_values
            del pref_out, pref_inputs

            scores: list[float] = []
            for p_text in prompts_list:
                safe_p = p_text.replace("<", r"\u003c")
                full_suffix = safe_p + suffix_tail
                suf_ids = tokenizer(full_suffix, add_special_tokens=False, return_tensors="pt")["input_ids"].to(
                    self.device
                )
                suf_len = int(suf_ids.shape[1])
                attn_mask = torch.ones((1, pref_len + suf_len), dtype=torch.long, device=self.device)
                cache_position = torch.arange(pref_len, pref_len + suf_len, dtype=torch.long, device=self.device)
                kv_copy = _clone_kv_cache(base_kv)
                out = self._vlm(
                    input_ids=suf_ids,
                    attention_mask=attn_mask,
                    cache_position=cache_position,
                    past_key_values=kv_copy,
                    use_cache=True,
                )
                scores.extend(compute_binary_log_odds(out.logits[:, -1, :], self.yes_ids, self.no_ids))
                del out, kv_copy, suf_ids, attn_mask, cache_position
            del base_kv
            return scores

    def score_counterfactual_kv(
        self,
        ref_img: Image.Image,
        cand_img: Image.Image,
        hypotheses: list[str],
        *,
        max_pixels: int = 301056,
        use_kv_cache: bool = True,
        tol: float = 0.05,
        batch_size: int = 2,
    ) -> list[float]:
        """Score q_core + counterfactual hypotheses for one (ref, cand) pair.

        Automatically self-tests KV-cache equivalence on the very first call; if M-RoPE
        or DynamicCache differs across transformers versions, seamlessly falls back to
        batched full forward passes for all remaining pairs.
        """
        if not hypotheses:
            return []
        self.load()
        prompts_list = [
            self.prompts["verify_cf_suffix"].format(hypothesis=h) for h in hypotheses
        ]

        if use_kv_cache and self._kv_cache_ok is not False:
            try:
                kv_scores = self._score_cf_kv_once(ref_img, cand_img, prompts_list, max_pixels=max_pixels)
                if self._kv_cache_ok is None:
                    full_score = self.score_yesno_batch(
                        [([ref_img, cand_img], prompts_list[0])],
                        max_pixels=max_pixels,
                        batch_size=1,
                    )[0]
                    diff = abs(kv_scores[0] - full_score)
                    if diff <= tol:
                        self._kv_cache_ok = True
                        print(f"[cer:kv] Self-test PASSED (|diff|={diff:.4f} <= {tol})", flush=True)
                    else:
                        self._kv_cache_ok = False
                        print(
                            f"[cer:kv] Self-test FAILED (|diff|={diff:.4f} > {tol}); falling back to batched forward",
                            flush=True,
                        )
                        return self.score_yesno_batch(
                            [([ref_img, cand_img], p) for p in prompts_list],
                            max_pixels=max_pixels,
                            batch_size=batch_size,
                        )
                return kv_scores
            except Exception as exc:
                self._kv_cache_ok = False
                print(
                    f"[cer:kv] KV-cache unavailable ({type(exc).__name__}: {exc}); falling back to batched forward",
                    flush=True,
                )

        return self.score_yesno_batch(
            [([ref_img, cand_img], p) for p in prompts_list],
            max_pixels=max_pixels,
            batch_size=batch_size,
        )

    def run_listwise_critic(
        self,
        ref_img: Image.Image,
        cand_images: list[Image.Image],
        instruction: str,
        q_core: str,
        *,
        dual_order: bool = True,
        cell_size: int = 336,
        max_pixels: int | None = None,
    ) -> dict:
        """Lever 3B: Dual-order contact-sheet Listwise Visual Critic over Top-K candidates."""
        k = len(cand_images)
        if k < 2:
            return {
                "fwd_order": list(range(k)),
                "rev_order": list(range(k)),
                "fwd_valid": True,
                "rev_valid": True,
                "raw_fwd": "",
                "raw_rev": "",
            }
        prompt = self.prompts["critic"].format(k=k, instruction=instruction, q_core=q_core)
        grid_budget = int(max_pixels or max(self.cfg.get("cf_max_pixels", 301056), 600_000))

        fwd_map = list(range(k))
        fwd_grid = build_critic_grid(cand_images, fwd_map, cell_size=cell_size)
        raw_fwd = self.generate_json(prompt, [ref_img, fwd_grid], max_new_tokens=96, max_pixels=grid_budget)
        fwd_pos, fwd_valid = parse_critic_ranking(raw_fwd, k)
        fwd_order = [fwd_map[p] for p in fwd_pos]

        if not dual_order:
            return {
                "fwd_order": fwd_order,
                "rev_order": fwd_order,
                "fwd_valid": fwd_valid,
                "rev_valid": False,
                "raw_fwd": raw_fwd,
                "raw_rev": "",
            }

        rev_map = list(reversed(range(k)))
        rev_grid = build_critic_grid(cand_images, rev_map, cell_size=cell_size)
        raw_rev = self.generate_json(prompt, [ref_img, rev_grid], max_new_tokens=96, max_pixels=grid_budget)
        rev_pos, rev_valid = parse_critic_ranking(raw_rev, k)
        rev_order = [rev_map[p] for p in rev_pos]

        return {
            "fwd_order": fwd_order,
            "rev_order": rev_order,
            "fwd_valid": fwd_valid,
            "rev_valid": rev_valid,
            "raw_fwd": raw_fwd,
            "raw_rev": raw_rev,
        }
