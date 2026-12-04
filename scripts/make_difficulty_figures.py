"""Regenerate the per-difficulty accuracy figures (heatmap + radars) for PHLOP.

Rebuilds the figures from the authoritative evaluator snapshot
``radar_metrics_summary_{no,with}_physics.json`` so that the *Overall*
column/axis is reconcilable with the per-difficulty buckets.

Key fix vs. the original figures
--------------------------------
The official evaluator's overall accuracy *includes* a degenerate ``unknown``
(statically-unanswerable) bucket that is scored correct in every condition
(verified: 100% in all 30 model x curriculum x hint cells). The four difficulty
tiers (easy/medium/hard/very_hard) are computed over the 22,635 answerable items
only. As a result the old figures showed an ``Overall`` that could not be
reconciled with the visible tiers (it sat ~1 pt higher).

Here we make the bucket explicit with an ``Unknown`` column/axis (=100%), so

    Overall = count-weighted mean over {Easy, Medium, Hard, Very hard, Unknown}

which both reconciles with the visible buckets *and* still equals the official
number reported in Table II of the paper.

Outputs (written to ``scripts/`` and copied to ``notebooks/comparison_output/``):
  * heatmap_absolute_accuracy.{pdf,png}
  * radar_finetuning_comparison_{no,with}_physics.{pdf,png}
  * radar_all_models_combined_{no,with}_physics.{pdf,png}

Run:  python make_difficulty_figures.py
"""

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-phlop")

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
COMPARISON = HERE.parent / "notebooks" / "comparison_output"

# Per-tier item counts on the held-out TEST split (identical for every condition).
TIER_N = {"easy": 9276, "medium": 9636, "hard": 3564, "very_hard": 159}
UNKNOWN_N = 2801
UNKNOWN_ACC = 1.0  # verified correct in every condition

# Display order / labels. The labels are those used for the curricula in
# Table II of the paper, so a reader can move between table and figure.
CURRICULA = [
    ("base", "Zero-shot"),
    ("easy", "E"),
    ("easy_medium", "EM"),
    ("hard", "H"),
    ("full", "All"),
]
CURR_COLOR = {
    "base": "#7f7f7f",         # gray
    "easy": "#4e9bd6",         # blue
    "easy_medium": "#8e6fc7",  # purple
    "hard": "#e0a52e",         # gold
    "full": "#17a67f",         # teal-green
}
AXES = [
    ("overall", "Overall"),
    ("easy", "Easy"),
    ("medium", "Medium"),
    ("hard", "Hard"),
    ("very_hard", "Very hard"),
    ("unknown", "Unknown"),
]
# The heatmap shows only the four answerable tiers. Overall and Unknown are
# dropped together on purpose: Overall reconciles with the tiers only once the
# always-correct Unknown bucket is counted, so showing one without the other is
# what made the old figure impossible to add up. Overall lives in Table II.
HEAT_AXES = [a for a in AXES if a[0] in {"easy", "medium", "hard", "very_hard"}]
# Top-to-bottom order of model blocks in the heatmap, and the names used for
# them in the paper's tables.
MODELS = [
    ("SmolVLM", "SmolVLM2"),
    ("Qwen2-VL-2B", "Qwen2-VL"),
    ("InternVL3-2B", "InternVL3"),
]
HINT_FILES = {"with": "radar_metrics_summary_with_physics.json",
              "no": "radar_metrics_summary_no_physics.json"}


def _load(tag):
    d = json.load(open(HERE / HINT_FILES[tag]))
    for model in d:                      # inject the explicit unknown bucket
        for curr in d[model]:
            d[model][curr]["unknown"] = UNKNOWN_ACC
    return d


def _values(cell):
    """Return the 6 axis values (fractions) for one (model, curriculum) cell."""
    return [cell[k] for k, _ in AXES]


def _check_reconciliation(d):
    """Assert Overall == count-weighted mean over the five real buckets."""
    tot = sum(TIER_N.values()) + UNKNOWN_N
    for model in d:
        for curr in d[model]:
            c = d[model][curr]
            wm = (sum(c[t] * TIER_N[t] for t in TIER_N)
                  + UNKNOWN_ACC * UNKNOWN_N) / tot
            assert abs(wm - c["overall"]) < 3e-4, (model, curr, wm, c["overall"])


# --------------------------------------------------------------------------- #
# Heatmap (Fig. 3): per-model blocks, curricula x {Overall,tiers,Unknown}
# --------------------------------------------------------------------------- #
def _heat_block(ax, matrix, row_labels, col_labels, *, show_rows, show_cols):
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_yticks(range(len(row_labels)))
    ax.set_xticklabels(col_labels if show_cols else [], fontsize=9)
    ax.set_yticklabels(row_labels if show_rows else [], fontsize=9)
    ax.tick_params(length=0)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if v >= 55 else "black")
    return im


def make_heatmap(dw, dn):
    """Accuracy on the four answerable tiers, drawn at the size it is printed.

    The figure is included at the full 169mm text width, so it is built at that
    width and its text set in real points; the old version was drawn at 12.5in
    and shrunk, which halved every label. No physics sits on the left and
    physics-augmented on the right, so the gain from the hint reads rightwards.
    """
    col_labels = [lbl for _, lbl in HEAT_AXES]
    row_labels = [lbl for _, lbl in CURRICULA]
    width_in = 178 / 25.4  # ICASSP text width, both columns
    height_in = 0.185 * len(CURRICULA) * len(MODELS) + 0.70

    fig, axes = plt.subplots(
        len(MODELS), 2, figsize=(width_in, height_in),
        gridspec_kw={"left": 0.125, "right": 0.905, "top": 0.90, "bottom": 0.12,
                     "wspace": 0.05, "hspace": 0.45},
    )
    im = None
    for r, (mk, mlbl) in enumerate(MODELS):
        for c, d in enumerate((dn, dw)):
            mat = np.array([[d[mk][ck][k] * 100 for k, _ in HEAT_AXES]
                            for ck, _ in CURRICULA])
            im = _heat_block(axes[r, c], mat, row_labels, col_labels,
                             show_rows=(c == 0), show_cols=(r == len(MODELS) - 1))
        axes[r, 0].text(-0.35, 0.5, mlbl, transform=axes[r, 0].transAxes,
                        rotation=90, va="center", ha="center",
                        fontweight="bold", fontsize=9.5)
    axes[0, 0].set_title("Mass & friction withheld", fontweight="bold", fontsize=9.5)
    axes[0, 1].set_title("Mass & friction given", fontweight="bold", fontsize=9.5)
    for ax in axes[-1]:
        ax.set_xlabel("test-question difficulty", fontsize=9)

    cax = fig.add_axes([0.918, 0.115, 0.011, 0.77])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("% correct", fontsize=9)
    cbar.ax.tick_params(labelsize=9)
    _save(fig, "heatmap_absolute_accuracy")


# --------------------------------------------------------------------------- #
# Radar charts
# --------------------------------------------------------------------------- #
def _angles(n):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    return a + a[:1]


def _radar_panel(ax, series, title):
    labels = [lbl for _, lbl in AXES]
    ang = _angles(len(labels))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["20", "40", "60", "80", "100%"], fontsize=6, color="gray")
    ax.set_rlabel_position(15)
    for label, color, vals, lw in series:
        v = list(vals) + vals[:1]
        ax.plot(ang, v, linewidth=lw, label=label, color=color,
                marker="o", markersize=2.5)
        ax.fill(ang, v, alpha=0.07, color=color)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=14)


def make_radar_permodel(d, tag):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8),
                             subplot_kw={"polar": True})
    for ax, (mk, mlbl) in zip(axes, MODELS):
        series = [(clbl, CURR_COLOR[ck], _values(d[mk][ck]),
                   2.6 if ck == "full" else 1.5) for ck, clbl in CURRICULA]
        _radar_panel(ax, series, mlbl)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.08))
    setting = "physics-augmented setting" if tag == "with" else "no-physics setting"
    fig.suptitle("Training on all task difficulties yields the broadest gains",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.text(0.5, 0.96,
             f"Test accuracy by difficulty \u00b7 {setting} \u00b7 "
             "radius is absolute accuracy (Unknown = always-correct bucket)",
             ha="center", fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    _save(fig, f"radar_finetuning_comparison_{tag}_physics")


def make_radar_macro(d, tag):
    fig, ax = plt.subplots(figsize=(6.4, 6.6), subplot_kw={"polar": True})
    series = []
    for ck, clbl in CURRICULA:
        vals = [float(np.mean([d[m][ck][k] for m, _ in MODELS])) for k, _ in AXES]
        series.append((clbl, CURR_COLOR[ck], vals, 2.6 if ck == "full" else 1.5))
    _radar_panel(ax, series, "")
    ax.legend(loc="lower center", ncol=3, fontsize=8.5, frameon=False,
              bbox_to_anchor=(0.5, -0.18))
    setting = "physics-augmented setting" if tag == "with" else "no-physics setting"
    fig.suptitle("All-model fine-tuning comparison", fontsize=15,
                 fontweight="bold", y=1.0)
    fig.text(0.5, 0.945,
             f"Macro-average across three VLMs \u00b7 {setting} \u00b7 "
             "absolute test accuracy (Unknown = always-correct bucket)",
             ha="center", fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    _save(fig, f"radar_all_models_combined_{tag}_physics")


# --------------------------------------------------------------------------- #
def _save(fig, name):
    for ext in ("pdf", "png"):
        out = HERE / f"{name}.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=200)
        if COMPARISON.exists():
            shutil.copyfile(out, COMPARISON / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {name}.pdf/.png")


def main():
    dw, dn = _load("with"), _load("no")
    _check_reconciliation(dw)
    _check_reconciliation(dn)
    make_heatmap(dw, dn)
    for tag, d in (("with", dw), ("no", dn)):
        make_radar_permodel(d, tag)
        make_radar_macro(d, tag)
    print("done")


if __name__ == "__main__":
    main()
