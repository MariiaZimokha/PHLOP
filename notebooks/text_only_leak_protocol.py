"""
No-video + leak-filtered evaluation protocol for PHLOP (workshop / resubmit).

Does NOT regenerate the dataset. Reuses existing test QA and (optionally) saved
checkpoints. Wire this into your existing eval loops (smol_eval / qwen2vl_eval /
internvl3_eval) by:
  1. Setting frames=[] or blank images when TEXT_ONLY=True
  2. Filtering results with video_required_mask() before aggregating

Primary metrics to report in the paper (once run):
  A. Text-only accuracy (full test + per difficulty + per question_type)
  B. Leak-filtered (video-required) accuracy under the usual video condition
  C. Existing full-set numbers → appendix / secondary

See QUESTION_LIST.md "Validity Flags" for the typology rationale.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set

# ---------------------------------------------------------------------------
# Template partition (author coding; document in paper as such)
# ---------------------------------------------------------------------------

# High severity: answer largely in stem or video-independent textbook.
VIDEO_OPTIONAL_HIGH: Set[str] = {
    "momentum_conservation",  # ratio embedded in stem
    "newtons_second_law",  # textbook; no video dependence
    "property_competition",  # mass/friction pasted into stem
}

# Medium: verbal what-ifs / label-meta; not engine counterfactuals.
VIDEO_OPTIONAL_MEDIUM: Set[str] = {
    "velocity_scaling",
    "friction_scaling",
    "energy_analysis_taxonomy",
    "label_observation_mismatch",
    "temporal_consistency",
}

VIDEO_OPTIONAL: Set[str] = VIDEO_OPTIONAL_HIGH | VIDEO_OPTIONAL_MEDIUM


def is_video_required(question_type: Optional[str], *, strict: bool = True) -> bool:
    """Return True if the template is treated as needing the video.

    strict=True  → only HIGH leaks excluded (recommended primary filter)
    strict=False → HIGH+MEDIUM excluded (stricter / appendix)
    """
    qt = (question_type or "unknown").strip()
    banned = VIDEO_OPTIONAL_HIGH if strict else VIDEO_OPTIONAL
    return qt not in banned


def video_required_mask(
    records: Iterable[Dict],
    *,
    type_key: str = "question_type",
    strict: bool = True,
) -> List[bool]:
    return [is_video_required(r.get(type_key), strict=strict) for r in records]


def filter_video_required(
    records: List[Dict],
    *,
    type_key: str = "question_type",
    strict: bool = True,
) -> List[Dict]:
    return [r for r in records if is_video_required(r.get(type_key), strict=strict)]


def accuracy(records: List[Dict], *, correct_key: str = "correct") -> float:
    if not records:
        return 0.0
    return sum(1 for r in records if r.get(correct_key)) / len(records)


def accuracy_by(
    records: List[Dict],
    key: str,
    *,
    correct_key: str = "correct",
) -> Dict[str, Dict[str, float]]:
    """Per-bucket accuracy: {bucket: {acc, n}}."""
    buckets: Dict[str, List[Dict]] = {}
    for r in records:
        buckets.setdefault(str(r.get(key, "unknown")), []).append(r)
    return {
        k: {"acc": accuracy(v, correct_key=correct_key), "n": float(len(v))}
        for k, v in sorted(buckets.items())
    }


# ---------------------------------------------------------------------------
# Experimental conditions (checklist)
# ---------------------------------------------------------------------------
#
# For each model × curriculum × {no_physics, with_physics}:
#
#   Cond-V   : standard eval (32 frames) — already have numbers
#   Cond-T   : TEXT ONLY — same prompt/options/hints, no video frames
#              (blank image, empty frame list, or drop vision tokens)
#   Cond-V*  : Cond-V restricted to video-required templates (strict)
#   Cond-T*  : Cond-T restricted to video-required templates (strict)
#
# Workshop minimum (single seed, one strong curriculum e.g. full or easy_medium):
#   Report Cond-T and Cond-V* for InternVL3 + SmolVLM; keep Cond-V as secondary.
#
# Headline story once numbers exist:
#   "X% of Hard/Very-hard items are text-solvable (Cond-T on VIDEO_OPTIONAL_HIGH);
#    on video-required items, fine-tuned accuracy is Y% (Cond-V*)."
#
# Optional third hint condition (reviewer suggestion; not required for workshop):
#   physics hint with ONLY the objects mentioned in the question (no distractors)
#   vs current all-object distractor hint — separates "uses text" from "binds text."
#
# Static-camera unanswerable (~11%): if your evaluator can flag them, also report
#   Cond-V* ∩ answerable as the cleanest primary metric.


def summarize_ablation(
    video_records: List[Dict],
    text_only_records: List[Dict],
    *,
    correct_key: str = "correct",
    type_key: str = "question_type",
    difficulty_key: str = "difficulty",
) -> Dict:
    """Build the two tables a workshop paper needs from parallel result lists."""
    assert len(video_records) == len(text_only_records), "paired evals required"

    v_req = filter_video_required(video_records, type_key=type_key, strict=True)
    t_all = text_only_records
    t_high = [
        r
        for r in text_only_records
        if (r.get(type_key) or "") in VIDEO_OPTIONAL_HIGH
    ]

    return {
        "cond_V_full": {
            "acc": accuracy(video_records, correct_key=correct_key),
            "n": len(video_records),
            "by_difficulty": accuracy_by(
                video_records, difficulty_key, correct_key=correct_key
            ),
        },
        "cond_T_full": {
            "acc": accuracy(t_all, correct_key=correct_key),
            "n": len(t_all),
            "by_difficulty": accuracy_by(t_all, difficulty_key, correct_key=correct_key),
            "by_question_type": accuracy_by(t_all, type_key, correct_key=correct_key),
        },
        "cond_V_video_required": {
            "acc": accuracy(v_req, correct_key=correct_key),
            "n": len(v_req),
            "by_difficulty": accuracy_by(v_req, difficulty_key, correct_key=correct_key),
        },
        "text_solvable_high_leak_types": {
            "acc": accuracy(t_high, correct_key=correct_key),
            "n": len(t_high),
            "types": sorted(VIDEO_OPTIONAL_HIGH),
        },
    }


if __name__ == "__main__":
    print("VIDEO_OPTIONAL_HIGH:", sorted(VIDEO_OPTIONAL_HIGH))
    print("VIDEO_OPTIONAL_MEDIUM:", sorted(VIDEO_OPTIONAL_MEDIUM))
    print(
        "Wire TEXT_ONLY into eval loaders; aggregate with summarize_ablation()."
    )
