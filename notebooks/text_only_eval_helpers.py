"""
Helpers for Cond-T (no-video) PHLOP ablation.

Used by notebooks/no_video_ablation.ipynb (blank the video at *test* time on a
checkpoint that was trained with real video) and by
notebooks/text_only_train_ablation.ipynb (blank the video at *train* time, then
test that checkpoint).

Wrappers inject blank frames / a blank mp4 and rewrite the prompt so the model
is told no video is available. The train-time patch lives in this module, not
in the notebook, so DataLoader workers can import it.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from text_only_leak_protocol import (
    VIDEO_OPTIONAL_HIGH,
    filter_video_required,
    summarize_ablation,
    accuracy,
    accuracy_by,
)

TEXT_ONLY_PREAMBLE = (
    "You are a physics reasoning system.\n"
    "No video is provided. Answer using ONLY the question text"
    " (and object properties if listed below).\n"
    "Do not assume visual evidence.\n"
)


def build_text_only_prompt(
    question_block: str, props_section: str = "", video_marker: str = ""
) -> str:
    """question_block should already include Options: if applicable.

    ``video_marker`` (e.g. ``"<video>"`` for SmolVLM) is inserted so the
    processor's video-token count matches the blank frames we still pass in.
    Leave empty for families that add their own image/video tokens
    (InternVL3 prepends ``<image>`` per frame; Qwen builds a video message).
    """
    props = f"\n{props_section}\n" if props_section else "\n"
    marker = f"{video_marker}\n\n" if video_marker else ""
    return (
        f"{TEXT_ONLY_PREAMBLE}"
        f"{props}"
        f"{marker}"
        f"Question:\n{question_block}\n\n"
        "Respond with ONLY the final answer:\n"
        "- yes/no questions: answer \"yes\" or \"no\"\n"
        "- counting questions: answer with a number\n"
        "- time questions: answer like \"0.5s\"\n"
        "- multiple choice: pick exactly one option\n\n"
        "Answer:\n"
    )


def props_section_from_physical(physical_props: Optional[dict]) -> str:
    if not physical_props:
        return ""
    lines = []
    for v in physical_props.values():
        fr = v.get("friction", [0])
        fr0 = fr[0] if isinstance(fr, (list, tuple)) else fr
        lines.append(
            f"- {v.get('color', '?')} {v.get('shape', '?')}: "
            f"mass={v.get('mass')}, friction={float(fr0):.2f}"
        )
    return "Object properties:\n" + "\n".join(lines)


def format_question_block(qa_entry: dict) -> str:
    q = qa_entry.get("question", "")
    if qa_entry.get("options"):
        opts = "\n".join(f"- {o}" for o in qa_entry["options"])
        q = f"{q}\nOptions:\n{opts}"
    return q


def ensure_blank_mp4(
    path: str | Path,
    num_frames: int = 8,
    size: int = 224,
    fps: int = 25,
) -> str:
    """Create a black mp4 once (for Qwen2-VL file:// video input)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 0:
        return str(path.resolve())

    frames = [
        np.zeros((size, size, 3), dtype=np.uint8) for _ in range(num_frames)
    ]
    try:
        import imageio.v2 as imageio

        imageio.mimwrite(path, frames, fps=fps, codec="libx264", quality=5)
    except Exception:
        try:
            import imageio

            writer = imageio.get_writer(str(path), fps=fps)
            for f in frames:
                writer.append_data(f)
            writer.close()
        except Exception as e:
            # Last resort: write a tiny uncompressed .avi via OpenCV if present
            try:
                import cv2

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                w = cv2.VideoWriter(str(path), fourcc, fps, (size, size))
                for f in frames:
                    w.write(f)
                w.release()
            except Exception as e2:
                raise RuntimeError(
                    f"Could not write blank video to {path}: {e} / {e2}"
                ) from e2
    return str(path.resolve())


def blank_pil_frames(num_frames: int = 8, size: int = 224) -> list:
    return [Image.new("RGB", (size, size), (0, 0, 0)) for _ in range(num_frames)]


def blank_pixel_values(num_frames: int, input_size: int = 448):
    import torch

    return torch.zeros((num_frames, 3, input_size, input_size))


class TextOnlySmolWrapper(Dataset):
    """Wrap smol_eval.PHLOPValDataset: blank PIL frames + text-only prompt."""

    def __init__(self, base: Dataset, num_frames: int = 8):
        self.base = base
        self.num_frames = num_frames

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        qa = item.get("qa_entry") or {}
        # Rebuild prompt without relying on video-oriented wording
        # Physics lines may already be in item["prompt"]; re-extract from metadata if needed
        props = ""
        meta = item.get("metadata") or {}
        if meta:
            try:
                from phlop_eval_common import get_physical_props

                # use_physics was applied when base dataset built prompt; detect via "Object properties"
                if "Object properties:" in (item.get("prompt") or ""):
                    props = props_section_from_physical(get_physical_props(meta))
            except Exception:
                pass
        if not props and "Object properties:" in (item.get("prompt") or ""):
            # keep the properties block from the original prompt
            p = item["prompt"]
            start = p.find("Object properties:")
            end = p.find("\n\n", start)
            if start >= 0:
                props = p[start:end] if end > start else p[start:]

        item = dict(item)
        item["video"] = blank_pil_frames(self.num_frames)
        item["video_info"] = {
            "total_num_frames": self.num_frames,
            "fps": 25.0,
            "duration": 0.0,
            "frames_indices": list(range(self.num_frames)),
        }
        # SmolVLM's collector feeds item["prompt"] verbatim to the processor,
        # which counts <video> markers against the (blank) frames we pass.
        item["prompt"] = build_text_only_prompt(
            format_question_block(qa), props, video_marker="<video>"
        )
        item["text_only"] = True
        return item


class TextOnlyInternVLWrapper(Dataset):
    """Wrap internvl3_eval.PHLOPValDataset: zero pixel_values + text-only prompt."""

    def __init__(self, base: Dataset, num_frames: int = 8, input_size: int = 448):
        self.base = base
        self.num_frames = num_frames
        self.input_size = input_size

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        qa = item.get("qa_entry") or {}
        props = ""
        if "Object properties:" in (item.get("prompt") or ""):
            p = item["prompt"]
            start = p.find("Object properties:")
            end = p.find("\n\n", start)
            props = p[start:end] if end > start else p[start:]
        item = dict(item)
        item["pixel_values"] = blank_pixel_values(self.num_frames, self.input_size)
        item["prompt"] = build_text_only_prompt(format_question_block(qa), props)
        item["text_only"] = True
        return item


class TextOnlyQwenWrapper(Dataset):
    """Wrap qwen2vl_eval.PHLOPValDataset: point every sample at a blank mp4."""

    def __init__(self, base: Dataset, blank_video_path: str):
        self.base = base
        self.blank_video_path = blank_video_path

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        qa = item.get("qa_entry") or {}
        props = ""
        if "Object properties:" in (item.get("prompt") or ""):
            p = item["prompt"]
            start = p.find("Object properties:")
            end = p.find("\n\n", start)
            props = p[start:end] if end > start else p[start:]
        item = dict(item)
        item["video_path"] = self.blank_video_path
        item["prompt"] = build_text_only_prompt(format_question_block(qa), props)
        item["text_only"] = True
        return item


def make_text_only_view(
    base: Dataset,
    *,
    family: str,
    num_frames: int = 8,
    blank_video_path: Optional[str] = None,
    input_size: int = 448,
) -> Dataset:
    """Blank-video view of a PHLOP train or val dataset."""
    n = getattr(base, "num_frames", num_frames)
    if family == "smolvlm":
        return TextOnlySmolWrapper(base, num_frames=n)
    if family == "internvl3":
        return TextOnlyInternVLWrapper(base, num_frames=n, input_size=input_size)
    if family == "qwen2vl":
        if not blank_video_path:
            raise ValueError("qwen2vl text-only training needs blank_video_path")
        return TextOnlyQwenWrapper(base, blank_video_path)
    raise ValueError(f"unknown model family: {family}")


class TextOnlyMappedTrain(Dataset):
    """Drop-in replacement for a module's PHLOPTrainDataset.

    The original class still builds the index and the question text. Each
    sample's pixels are then replaced with blank frames and the prompt is
    rewritten to the text-only template. Defined here (not in the notebook)
    so training DataLoader workers can unpickle it.
    """

    orig_cls = None
    family = "smolvlm"
    num_frames = 8
    blank_video_path = None
    input_size = 448

    def __init__(self, *args, **kwargs):
        if self.orig_cls is None:
            raise RuntimeError(
                "install_text_only_datasets() must run before constructing "
                "TextOnlyMappedTrain"
            )
        base = self.orig_cls(*args, **kwargs)
        object.__setattr__(self, "_base", base)
        object.__setattr__(
            self,
            "_view",
            make_text_only_view(
                base,
                family=self.family,
                num_frames=getattr(base, "num_frames", self.num_frames),
                blank_video_path=self.blank_video_path,
                input_size=self.input_size,
            ),
        )
        if len(self._view):
            sample = self._view[0]
            prompt = sample.get("prompt") or ""
            if not sample.get("text_only") or "No video is provided" not in prompt:
                raise RuntimeError(
                    "text-only wrapper did not rewrite the sample. "
                    "Refusing to train on real video."
                )
            if self.family == "smolvlm":
                if prompt.count("<video>") != 1:
                    raise RuntimeError(
                        "SmolVLM text-only prompt needs exactly one <video> marker"
                    )
                if sample["video"][0].getpixel((0, 0)) != (0, 0, 0):
                    raise RuntimeError("SmolVLM sample is not a blank frame")
            elif self.family == "internvl3":
                pv = sample.get("pixel_values")
                if pv is None or float(pv.abs().sum()) != 0.0:
                    raise RuntimeError("InternVL3 sample is not blank frames")
            elif sample.get("video_path") != self.blank_video_path:
                raise RuntimeError("Qwen sample is not pointing at the blank video")
        print(
            f"  [text-only] {type(base).__name__}: {len(base)} samples, "
            f"video replaced with blank frames ({self.family})"
        )

    def __len__(self):
        return len(self._view)

    def __getitem__(self, idx):
        return self._view[idx]

    def __getattr__(self, name):
        # Leading-underscore names stay on this instance so pickle uses
        # __dict__ instead of the wrapped dataset's state.
        if name.startswith("_"):
            raise AttributeError(name)
        base = self.__dict__.get("_base")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)


class TextOnlyMappedVal(TextOnlyMappedTrain):
    """Same blank-video view for PHLOPValDataset (early-stopping split)."""

    orig_cls = None


def install_text_only_datasets(
    module,
    family: str,
    *,
    num_frames: int = 8,
    blank_video_path: Optional[str] = None,
    input_size: int = 448,
):
    """Point ``module.PHLOPTrainDataset`` and ``PHLOPValDataset`` at blank video.

    Call the returned ``restore()`` when training finishes so later test-time
    code sees real videos again. Safe to call ``restore()`` more than once.
    """
    if family not in ("smolvlm", "internvl3", "qwen2vl"):
        raise ValueError(f"unknown model family: {family}")
    if getattr(module, "_phlop_text_only_patched", False):
        raise RuntimeError(f"{module.__name__} is already in text-only mode")

    for cls in (TextOnlyMappedTrain, TextOnlyMappedVal):
        cls.family = family
        cls.num_frames = num_frames
        cls.blank_video_path = blank_video_path
        cls.input_size = input_size
    TextOnlyMappedTrain.orig_cls = module.PHLOPTrainDataset
    TextOnlyMappedVal.orig_cls = module.PHLOPValDataset

    module._phlop_text_only_orig = (
        module.PHLOPTrainDataset,
        module.PHLOPValDataset,
    )
    module.PHLOPTrainDataset = TextOnlyMappedTrain
    module.PHLOPValDataset = TextOnlyMappedVal
    module._phlop_text_only_patched = True

    def restore():
        if not getattr(module, "_phlop_text_only_patched", False):
            return
        train_cls, val_cls = module._phlop_text_only_orig
        module.PHLOPTrainDataset = train_cls
        module.PHLOPValDataset = val_cls
        module._phlop_text_only_patched = False
        TextOnlyMappedTrain.orig_cls = None
        TextOnlyMappedVal.orig_cls = None

    return restore


def attach_correct_flags(results: List[Dict]) -> List[Dict]:
    from phlop_eval_common import answer_accuracy

    for r in results:
        pred = r.get("prediction", "")
        tgt = r.get("target") or r.get("true_answer", "")
        r["correct"] = bool(answer_accuracy(pred, tgt))
    return results


def score_and_summarize(results: List[Dict]) -> Dict[str, Any]:
    results = attach_correct_flags(results)
    from phlop_eval_common import compute_metrics, print_metrics

    metrics = compute_metrics(results)
    print_metrics(metrics, "Text-only (Cond-T) metrics")

    high = [r for r in results if (r.get("question_type") or "") in VIDEO_OPTIONAL_HIGH]
    vreq = filter_video_required(results, strict=True)

    summary = {
        "cond_T_full": {
            "acc": accuracy(results),
            "n": len(results),
            "by_difficulty": accuracy_by(results, "difficulty"),
            "by_question_type": accuracy_by(results, "question_type"),
            "answer_accuracy_official": metrics["answer_accuracy"],
            "per_question_type_official": metrics["per_question_type"],
        },
        "cond_T_high_leak_types_only": {
            "acc": accuracy(high),
            "n": len(high),
            "types": sorted(VIDEO_OPTIONAL_HIGH),
        },
        "cond_T_on_video_required_templates": {
            "acc": accuracy(vreq),
            "n": len(vreq),
            "by_difficulty": accuracy_by(vreq, "difficulty"),
        },
        "note": (
            "Cond-T on video-required templates should be near chance if those "
            "templates truly need vision. High-leak types should be >> chance."
        ),
    }
    return summary


def save_run(
    results: List[Dict],
    summary: Dict[str, Any],
    out_dir: str | Path,
    tag: str,
) -> Dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"text_only_predictions_{tag}.json"
    sum_path = out_dir / f"text_only_summary_{tag}.json"
    with open(pred_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Saved predictions → {pred_path}")
    print(f"Saved summary     → {sum_path}")
    return {"predictions": str(pred_path), "summary": str(sum_path)}


def _peft_default_key(raw_key: str) -> str:
    """Turn an adapter-file key (no adapter name) into a model state_dict key
    (with the ``.default`` adapter name inserted), for existence checks."""
    import re

    return re.sub(r"\.(lora_[AB]|lora_embedding_[AB])\.(weight|bias)$",
                  r".\1.default.\2", raw_key)


def load_lora_verified(base_model, ckpt_dir, family: str = "", merge: bool = False):
    """Attach a LoRA adapter and VERIFY it actually applied.

    Guards against a silent failure mode: across transformers versions the
    Qwen2-VL language stack moved from ``model.model.layers.*`` to
    ``model.model.language_model.layers.*``. PEFT then can't match the saved
    adapter keys, loads nothing, and leaves ``lora_B`` at its zero-init -> the
    model silently behaves like the BASE model (delta = B @ A = 0).

    This remaps the language-model path when needed and raises if the adapter
    still isn't applied, so we never report base-model numbers as fine-tuned.
    """
    import torch
    from peft import PeftModel, set_peft_model_state_dict

    try:
        from peft import load_peft_weights
    except Exception:  # older/newer layout
        from peft.utils import load_peft_weights

    model = PeftModel.from_pretrained(base_model, ckpt_dir)
    model_keys = set(model.state_dict().keys())

    raw = load_peft_weights(ckpt_dir)

    def _remap(k: str) -> str:
        if _peft_default_key(k) in model_keys:
            return k  # already matches current module layout
        alt = k.replace(".model.layers.", ".model.language_model.layers.")
        if _peft_default_key(alt) in model_keys:
            return alt
        return k  # leave as-is; verification below will catch a real mismatch

    remapped = {_remap(k): v for k, v in raw.items()}
    n_matched = sum(1 for k in remapped if _peft_default_key(k) in model_keys)
    set_peft_model_state_dict(model, remapped, adapter_name="default")

    n_lora_B = 0
    n_nonzero_B = 0
    for name, p in model.named_parameters():
        if "lora_B" in name:
            n_lora_B += 1
            if torch.count_nonzero(p).item() > 0:
                n_nonzero_B += 1

    print(
        f"  LoRA[{family}] adapter tensors={len(raw)}, key-matched={n_matched}, "
        f"lora_B nonzero={n_nonzero_B}/{n_lora_B}"
    )
    if n_lora_B == 0:
        raise RuntimeError(
            f"No LoRA parameters present after loading {ckpt_dir}; "
            "adapter structure did not attach."
        )
    if n_nonzero_B == 0:
        raise RuntimeError(
            f"LoRA adapter at {ckpt_dir} did NOT apply (all lora_B are zero -> "
            "silent base-model behaviour). Key mismatch between the saved adapter "
            f"and the current model module layout (matched {n_matched}/{len(raw)} "
            "tensors). Fix key remapping or align the transformers version."
        )

    if merge:
        # Fold LoRA into the base weights: numerically identical for inference
        # but removes per-layer adapter matmul overhead (faster generation).
        try:
            model = model.merge_and_unload()
            print("  merged LoRA into base weights (faster inference)")
        except Exception as e:  # noqa: BLE001
            print(f"  merge_and_unload failed ({e}); using adapter as-is")
    return model
