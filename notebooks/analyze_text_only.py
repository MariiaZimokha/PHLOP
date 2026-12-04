#!/usr/bin/env python3
"""Analyse the PHLOP Cond-T (no-video) ablation against the published
with-video (Cond-V) metrics.

For each model x curriculum x physics setting it computes:
  * Cond-V : with-video test accuracy (from *_finetuned_metrics_static.json)
  * Cond-T : no-video  test accuracy (from results_text_only/ summaries)
  * Delta  : V - T  (how much the video actually contributes)
all reported BOTH raw and excluding the degenerate ``unknown`` bucket.

It also reports a per-question-type leak table for the fine-tuned ("full")
models: templates with high Cond-T are answerable from the text/hints alone.

Outputs
  - console tables
  - results_text_only/cond_t_analysis.md   (human-readable report)
  - comparison_output/cond_t_table.tex      (LaTeX table for the paper)

Run:  python notebooks/analyze_text_only.py   (from repo root or notebooks/)
"""
from __future__ import annotations

import json
from pathlib import Path

MODELS = ["smolvlm", "internvl3", "qwen2vl"]
MODEL_LABEL = {"smolvlm": "SmolVLM2", "internvl3": "InternVL3", "qwen2vl": "Qwen2-VL"}
CONFIGS = ["base", "full"]
UNKNOWN = "unknown"
LEAK_THRESHOLD = 0.50  # Cond-T (full) >= this on the fine-tuned model => text-solvable

# The degenerate `unknown` bucket == the ~11% statically-unanswerable items
# (scored correct in every condition). Excluding it == answerable-only.
# The 14 templates below are text-solvable on average (mean Cond-T >= 0.50 across
# the fine-tuned +physics models); excluding them too gives a "video-required"
# score. NOTE: this fixed set is a conservative FLOOR -- per-model leakage (esp.
# InternVL3) extends beyond it, so the video-required score still retains some
# residual leak (reported as its Cond-T).
LEAK_TEMPLATES = {
    "direction_reversal", "four_hop_causation", "stationary_duration",
    "collision_presence", "friction_scaling", "indirect_causation",
    "newtons_second_law", "velocity_scaling", "apparent_contradiction",
    "energy_analysis_taxonomy", "property_competition", "mass_ratio",
    "temporal_consistency", "friction_coefficient_comparison",
}


# --------------------------------------------------------------------------- paths
def _repo_paths():
    here = Path(__file__).resolve().parent
    repo = here.parent if here.name == "notebooks" else here
    nb = repo / "notebooks"
    results_dir = (nb / "results_text_only")
    if not results_dir.is_dir():
        results_dir = repo / "results_text_only"
    return repo, nb, results_dir


REPO, NB, RESULTS_DIR = _repo_paths()


# --------------------------------------------------------------------------- loading
def load_cond_t(model: str, cfg: str, use_physics: bool):
    """Return per-type dict {qt: (acc, n)} for a Cond-T summary, or None."""
    ptag = "with_physics" if use_physics else "no_physics"
    path = RESULTS_DIR / f"text_only_summary_{model}_{cfg}_{ptag}_static_text_only.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    by_qt = data["cond_T_full"]["by_question_type"]
    return {qt: (v["acc"], v["n"]) for qt, v in by_qt.items()}


def load_cond_v(model: str, cfg: str, use_physics: bool):
    """Return per-type dict {qt: (acc, count)} for the published with-video run."""
    path = REPO / f"{model}_finetuned_metrics_static.json"
    if not path.is_file():
        return None
    pub = json.loads(path.read_text())["static"]

    phys_nodes = (["with_physics", "physics"] if use_physics else ["no_physics"])
    for pn in phys_nodes:
        node = pub.get(pn)
        if node is None:
            continue
        if cfg == "base":
            entry = node.get("base")
        else:
            entry = None
            for ptag in phys_nodes:
                entry = node.get(f"{model}_{cfg}_{ptag}")
                if entry is not None:
                    break
        if entry is not None:
            pqt = entry["test"]["per_question_type"]
            return {qt: (v["accuracy"], v["count"]) for qt, v in pqt.items()}
    return None


# --------------------------------------------------------------------------- math
def weighted_overall(per_type: dict, exclude=()):
    num = den = 0.0
    for qt, (acc, n) in per_type.items():
        if qt in exclude:
            continue
        num += acc * n
        den += n
    return (num / den) if den else float("nan"), den


def suspect_zero_adapter(model: str, use_physics: bool, thresh: float = 0.80) -> bool:
    """A ``full`` Cond-T run whose per-type accuracies are ~identical to the
    ``base`` run almost certainly failed to load the LoRA adapter (silent
    zero-adapter). Returns True when >= ``thresh`` of types match base exactly.
    """
    full = load_cond_t(model, "full", use_physics)
    base = load_cond_t(model, "base", use_physics)
    if not (full and base):
        return False
    same = sum(1 for qt in base if abs(base[qt][0] - full.get(qt, (-9,))[0]) < 1e-9)
    return (same / len(base)) >= thresh


def fmt(x):
    return "  -  " if x is None or (isinstance(x, float) and x != x) else f"{x:5.3f}"


# --------------------------------------------------------------------------- report
def main():
    # detect full runs where the adapter silently failed to load
    suspect = {
        (model, phys): suspect_zero_adapter(model, phys)
        for model in MODELS
        for phys in (False, True)
    }

    rows = []  # (model, cfg, physics, V, T, V_ex, T_ex)
    for model in MODELS:
        for cfg in CONFIGS:
            for phys in (False, True):
                if cfg == "full" and suspect.get((model, phys)):
                    continue  # skip: adapter did not apply -> numbers == base
                t = load_cond_t(model, cfg, phys)
                v = load_cond_v(model, cfg, phys)
                if t is None:
                    continue
                T, _ = weighted_overall(t)
                T_ex, _ = weighted_overall(t, exclude={UNKNOWN})
                if v is not None:
                    V, _ = weighted_overall(v)
                    V_ex, _ = weighted_overall(v, exclude={UNKNOWN})
                else:
                    V = V_ex = None
                rows.append((model, cfg, phys, V, T, V_ex, T_ex))

    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    suspect_list = [(m, p) for (m, p), s in suspect.items() if s]
    if suspect_list:
        out("!" * 96)
        out("WARNING: the following FINE-TUNED (full) Cond-T runs look like the LoRA")
        out("adapter did NOT apply (per-type accuracies ~identical to base). They are")
        out("EXCLUDED below and must be re-run with the verified loader:")
        for m, p in suspect_list:
            out(f"   - {MODEL_LABEL[m]:10} full  ({'with_physics' if p else 'no_physics'})")
        out("!" * 96)
        out("")

    out("=" * 96)
    out("PHLOP no-video (Cond-T) vs with-video (Cond-V) — test split, excl. `unknown` bucket")
    out("=" * 96)
    hdr = f"{'model':10} {'cfg':5} {'phys':4} | {'V(all)':>7} {'T(all)':>7} | {'V*':>6} {'T*':>6} {'Δ=V*-T*':>8} {'T*/V*':>6}"
    out(hdr)
    out("-" * len(hdr))
    for (model, cfg, phys, V, T, V_ex, T_ex) in rows:
        ratio = (T_ex / V_ex) if (V_ex and V_ex == V_ex and T_ex == T_ex) else None
        delta = (V_ex - T_ex) if (V_ex is not None and T_ex == T_ex) else None
        out(
            f"{model:10} {cfg:5} {('phys' if phys else 'none'):4} | "
            f"{fmt(V):>7} {fmt(T):>7} | {fmt(V_ex):>6} {fmt(T_ex):>6} "
            f"{fmt(delta):>8} {fmt(ratio):>6}"
        )
    out("")
    out("V* / T* = accuracy excluding the degenerate `unknown` bucket.")
    out("Δ = V* - T* is the marginal contribution of the video. T*/V* is the fraction")
    out("of with-video accuracy that is recoverable with NO video (text/hints only).")
    out("")

    # ---- per-type leak table for the FULL fine-tuned models -----------------
    out("=" * 96)
    out(f"Per-type text-solvability of FINE-TUNED (full) models — Cond-T accuracy (no video)")
    out(f"Flagged [LEAK] when Cond-T (with-physics, full) >= {LEAK_THRESHOLD:.2f}")
    out("=" * 96)

    # union of question types
    any_t = None
    for model in MODELS:
        any_t = load_cond_t(model, "full", True) or load_cond_t(model, "full", False)
        if any_t:
            break
    qtypes = [q for q in (any_t or {}) if q != UNKNOWN]

    def _full_ct(model):
        """Cond-T for a full model, preferring +physics, skipping suspect runs."""
        if not suspect.get((model, True)):
            t = load_cond_t(model, "full", True)
            if t:
                return t
        if not suspect.get((model, False)):
            return load_cond_t(model, "full", False)
        return None

    # order by mean Cond-T across models (with physics, full), descending
    def mean_ct(qt):
        vals = []
        for model in MODELS:
            if suspect.get((model, True)):
                continue
            t = load_cond_t(model, "full", True)
            if t and qt in t:
                vals.append(t[qt][0])
        return sum(vals) / len(vals) if vals else -1.0

    qtypes.sort(key=mean_ct, reverse=True)

    hdr2 = f"{'question_type':32} {'n':>5} | " + " ".join(
        f"{MODEL_LABEL[m][:8]:>8}" for m in MODELS
    ) + f" {'mean':>6}  flag"
    out(hdr2)
    out("-" * len(hdr2))
    leak_types = []
    for qt in qtypes:
        cells, n_any = [], 0
        for model in MODELS:
            t = _full_ct(model)
            if t and qt in t:
                cells.append(t[qt][0])
                n_any = int(t[qt][1])
            else:
                cells.append(None)
        m = mean_ct(qt)
        flag = ""
        # leak if the with-physics full model is >= threshold on average
        if m >= LEAK_THRESHOLD:
            flag = "[LEAK]"
            leak_types.append((qt, m))
        out(
            f"{qt:32} {n_any:>5} | "
            + " ".join(f"{fmt(c):>8}" for c in cells)
            + f" {fmt(m):>6}  {flag}"
        )

    out("")
    out("Empirically text-solvable templates (mean Cond-T of full+physics models "
        f">= {LEAK_THRESHOLD:.2f}):")
    for qt, m in leak_types:
        out(f"   {qt:32}  mean Cond-T = {m:5.3f}")
    out("")

    # ---- physics-hint effect (T with physics - T without), full models ------
    out("=" * 96)
    out("Physics-hint leakage: Cond-T(full, +physics) - Cond-T(full, no physics), excl unknown")
    out("=" * 96)
    for model in MODELS:
        if suspect.get((model, False)) or suspect.get((model, True)):
            continue
        t_no = load_cond_t(model, "full", False)
        t_ph = load_cond_t(model, "full", True)
        if not (t_no and t_ph):
            continue
        Tn, _ = weighted_overall(t_no, exclude={UNKNOWN})
        Tp, _ = weighted_overall(t_ph, exclude={UNKNOWN})
        out(f"  {MODEL_LABEL[model]:10}  no-phys T*={Tn:5.3f}  +phys T*={Tp:5.3f}  "
            f"Δ(hint)={Tp - Tn:+5.3f}")
    out("")

    # ---- leak-filtered / answerable headline (metric hygiene) ---------------
    out("=" * 96)
    out("Metric hygiene: raw vs answerable (excl unknown) vs video-required")
    out("(video-required also drops the 14 text-solvable templates). CondT on the")
    out("video-required set is the RESIDUAL leak that a fixed filter cannot remove.")
    out("=" * 96)
    hdrH = (f"{'model':10} {'cfg':5} {'phys':4} | {'V_raw':>6} {'V_answ':>7} "
            f"{'V_vreq':>7} {'T_vreq':>7}")
    out(hdrH)
    out("-" * len(hdrH))
    for model in MODELS:
        for cfg in CONFIGS:
            for phys in (False, True):
                if cfg == "full" and suspect.get((model, phys)):
                    continue
                v = load_cond_v(model, cfg, phys)
                t = load_cond_t(model, cfg, phys)
                if v is None:
                    continue
                v_raw, _ = weighted_overall(v)
                v_answ, _ = weighted_overall(v, exclude={UNKNOWN})
                v_vreq, _ = weighted_overall(v, exclude={UNKNOWN} | LEAK_TEMPLATES)
                t_vreq = (weighted_overall(t, exclude={UNKNOWN} | LEAK_TEMPLATES)[0]
                          if t else float("nan"))
                out(f"{model:10} {cfg:5} {('phys' if phys else 'none'):4} | "
                    f"{100*v_raw:6.1f} {100*v_answ:7.1f} {100*v_vreq:7.1f} "
                    f"{100*t_vreq:7.1f}")
    out("")

    # ---- write markdown -----------------------------------------------------
    report_path = RESULTS_DIR / "cond_t_analysis.md"
    report_path.write_text("```\n" + "\n".join(lines) + "\n```\n")
    print(f"\nWrote report -> {report_path}")

    # ---- write LaTeX overall table ------------------------------------------
    _write_latex_table(rows)


def _write_latex_table(rows):
    tex_dir = NB / "comparison_output"
    if not tex_dir.is_dir():
        tex_dir = REPO / "notebooks" / "comparison_output"
    tex_path = tex_dir / "cond_t_table.tex"

    # index rows for lookup -- use INCLUDING-unknown (official evaluator) so the
    # Cond-V column reconciles exactly with the paper's headline Table.
    idx = {(m, c, p): (V, T) for (m, c, p, V, T, V_ex, T_ex) in rows}

    def cell(model, cfg, phys):
        vt = idx.get((model, cfg, phys))
        if not vt:
            return "-- & -- & --"
        V, T = vt
        if V is None or V != V:
            return f"-- & {100 * T:.1f} & --"
        return f"{100 * V:.1f} & {100 * T:.1f} & {100 * (V - T):.1f}"

    body = []
    for model in MODELS:
        label = MODEL_LABEL[model]
        body.append(
            f"    {label} & base "
            f"& {cell(model, 'base', False)} & {cell(model, 'base', True)} \\\\"
        )
        body.append(
            f"    {label} & full "
            f"& {cell(model, 'full', False)} & {cell(model, 'full', True)} \\\\"
        )
    body_str = "\n".join(body)

    tex = r"""% Auto-generated by notebooks/analyze_text_only.py
% Cond-V = with-video test accuracy (published). Cond-T = no-video (blank frames).
% Values (%) INCLUDE the `unknown` bucket, matching the official evaluator / the
% paper's headline accuracy table. Delta = Cond-V - Cond-T (unknown cancels).
\begin{table*}[t]
\centering
\caption{Video-optional solvability on the \textsc{test} split. \textbf{Cond-V}
is standard with-video accuracy; \textbf{Cond-T} replaces the video with blank
frames and a text-only prompt (same questions, same checkpoints). $\Delta$ is the
marginal contribution of the video. Values (\%) use the official evaluator
(including the degenerate \texttt{unknown} bucket), so Cond-V matches the headline
accuracy table; the bucket cancels in $\Delta$. High Cond-T---especially for
fine-tuned models with physics hints---indicates answers recoverable from the
question text and cues rather than visual dynamics.}
\label{tab:cond_t}
\begin{tabular}{llccccccc}
\toprule
& & \multicolumn{3}{c}{No physics hint} & \multicolumn{3}{c}{With physics hint} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Model & Tuning & Cond-V & Cond-T & $\Delta$ & Cond-V & Cond-T & $\Delta$ \\
\midrule
""" + body_str + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    tex_path.write_text(tex)
    print(f"Wrote LaTeX table -> {tex_path}")
    _write_appendix_pertype_table()


def _write_appendix_pertype_table():
    """Full per-template Cond-T breakdown for the fine-tuned (full, +physics)
    models. Per-type accuracy is independent of the `unknown` bucket, so this
    table is basis-agnostic. Skips suspect (adapter-not-applied) runs."""
    tex_dir = NB / "comparison_output"
    if not tex_dir.is_dir():
        tex_dir = REPO / "notebooks" / "comparison_output"
    tex_path = tex_dir / "cond_t_per_type_table.tex"

    suspect = {m: suspect_zero_adapter(m, True) for m in MODELS}

    def full_ct(model):
        if not suspect.get(model):
            t = load_cond_t(model, "full", True)
            if t:
                return t
        return load_cond_t(model, "full", False)

    tables = {m: full_ct(m) for m in MODELS}
    ref = next((t for t in tables.values() if t), {}) or {}
    qtypes = [q for q in ref if q != UNKNOWN]

    def mean_ct(qt):
        vals = [tables[m][qt][0] for m in MODELS if tables[m] and qt in tables[m]]
        return sum(vals) / len(vals) if vals else -1.0

    qtypes.sort(key=mean_ct, reverse=True)

    rows = []
    for qt in qtypes:
        n = 0
        cells = []
        for m in MODELS:
            t = tables[m]
            if t and qt in t:
                cells.append(f"{t[qt][0]:.2f}")
                n = int(t[qt][1])
            else:
                cells.append("--")
        mean = mean_ct(qt)
        flag = r"\checkmark" if mean >= LEAK_THRESHOLD else ""
        name = qt.replace("_", r"\_")
        rows.append(f"    \\texttt{{{name}}} & {n} & "
                    + " & ".join(cells) + f" & {mean:.2f} & {flag} \\\\")
    body = "\n".join(rows)

    tex = r"""% Auto-generated by notebooks/analyze_text_only.py
\begin{table}[t]
\centering
\caption{\textbf{Per-template no-video (Cond-T) accuracy} for the fine-tuned
(\textit{full}) models with physics hints, on the \textsc{test} split (per-type
accuracy is independent of the \texttt{unknown} bucket). Templates are sorted by
the cross-model mean; \checkmark marks templates that are text-solvable on
average (mean $\ge 0.50$). Perceptual templates (bottom rows) correctly collapse
without the video for the models that use it.}
\label{tab:cond_t_pertype}
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrcccc c}
\toprule
Template & $n$ & SmolVLM & InternVL3 & Qwen2-VL & Mean & Leak \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    tex_path.write_text(tex)
    print(f"Wrote per-type appendix table -> {tex_path}")


if __name__ == "__main__":
    main()
