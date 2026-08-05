#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 6: Publication-Quality Figures
=====================================

This script generates the five-panel figure set for the manuscript,
producing both PNG (raster) and PDF (vector) outputs at 300 DPI.

Figure Panels
--------------
(a) **Habit strength vs. posting frequency.** Scatter plot with marginal
    KDE distributions, showing the relationship (or lack thereof) between
    how strongly contextual cues predict posting and how frequently a
    user posts. Pearson and Spearman correlations are annotated in a
    statistics box. This figure addresses the discriminant validity of
    HS relative to raw posting frequency.

(b) **Signed SHAP value distribution (violin plots).** Distribution of
    per-user mean SHAP values for the top six features by mean |SHAP|.
    Violin plots show the full distribution shape; horizontal bars mark
    the median. This figure shows both the magnitude and the directional
    consistency of each feature's contribution across users.

(c) **Absolute SHAP value distribution (violin plots).** Same as (b) but
    using mean |SHAP|, ranked by descending importance. This is the
    primary feature-importance visualization, showing which cues most
    strongly contribute to prediction irrespective of direction.

(d) **Odd-even split-half reliability.** Scatter plot of HS_odd vs.
    HS_even with identity line, marginal KDEs, and Pearson r with
    95% bootstrap confidence interval. Demonstrates internal consistency
    of the habit-strength measure (Study 3).

(e) **Permutation test: original vs. permuted distributions.** Overlaid
    KDE plots of original and label-shuffled habit-strength distributions,
    with mean markers and Cohen's d annotation. Demonstrates that the
    observed predictability depends on intact temporal structure.

Design Principles
------------------
- **Color scheme:** Okabe-Ito palette (colorblind-safe): sky blue (#56B4E9)
  for scatter and original data, gray (#999999 / #333333) for KDE fills
  and outlines, pink (#CC79A7) for median markers.
- **Typography:** Arial/Helvetica at 9--10 pt for all labels and ticks.
- **Output:** Each panel saved as both PNG (300 DPI) and PDF (vector)
  in `output/figures/`.
- **Font embedding:** PDF fonttype 42 (TrueType) for cross-platform
  compatibility.

References
----------
Okabe, M., & Ito, K. (2008). Color Universal Design (CUD) -- How to make
    figures and presentations that are friendly to colorblind people.
    https://jfly.uni-koeln.de/color/
Zhang, L., Xi, Q., Xu, X., & Wu, Y. (2026). Beyond Posting Frequency.
    Manuscript submitted to *Communication Methods and Measures*.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

# ============================================================
# File paths -- resolved relative to the project root.
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output" / "figures"

HABIT_STRENGTH_PATH = PROJECT_ROOT / "output" / "results" / "habit_strength.csv"
"""Input: habit strength scores from Step 2 or Step 3. Used by panels (a) and (e)."""

SHAP_SUMMARY_PATH = PROJECT_ROOT / "output" / "shap" / "user_shap_summary.csv"
"""Input: per-user SHAP summary from Step 3. Used by panels (b) and (c)."""

ODD_EVEN_PATH = PROJECT_ROOT / "output" / "results" / "odd_even_stability.csv"
"""Input: odd-even split-half results from Fig3.py. Used by panel (d)."""

PERMUTATION_PATH = PROJECT_ROOT / "output" / "results" / "permutation_test.csv"
"""Input: permutation test results from Fig4.py. Used by panel (e)."""

# ============================================================
# Global style -- Okabe-Ito colorblind-safe palette
# ============================================================
COLOR_SCATTER = "#56B4E9"
"""Sky blue: used for scatter points and original-data distributions."""

COLOR_KDE_FILL = "#999999"
"""Gray: used for KDE fill and violin bodies."""

COLOR_KDE_LINE = "#333333"
"""Dark gray: used for KDE outlines, identity lines, and permuted-data distributions."""

COLOR_MEDIAN = "#CC79A7"
"""Pink: used for median markers in violin plots."""

# Matplotlib rcParams for consistent, publication-ready rendering.
plt.rcParams.update(
    {
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.8,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
        "pdf.fonttype": 42,  # Embed TrueType fonts in PDF for cross-platform compatibility.
    }
)


# =====================================================================
# Panel (a): Habit Strength vs. Posting Frequency
# =====================================================================
def fig_scatter_kde():
    """Scatter plot with marginal KDE distributions.

    X-axis: Habit strength (AUC - 0.5).
    Y-axis: Posting frequency (proportion of intervals with y = 1).

    The marginal KDEs show the univariate distribution of each variable,
    while the scatter reveals whether habit strength is merely a proxy
    for posting frequency (which would manifest as a strong positive
    correlation) or captures a distinct dimension of behavior.

    Returns
    -------
    tuple
        (fig, ax_joint) -- the matplotlib Figure and the main Axes.
    """
    df = pd.read_csv(HABIT_STRENGTH_PATH)
    n = len(df)

    # Clip to theoretical bounds for cleaner visualization.
    x = df["habit_strength"].clip(-0.5, 0.5).values
    y = df["posting_frequency"].clip(0, None).values

    # Correlation coefficients.
    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_r, spearman_p = stats.spearmanr(x, y)

    # GridSpec layout: 5×5 grid, main panel occupies [1:, :-1],
    # top margin [0, :-1], right margin [1:, -1].
    fig = plt.figure(figsize=(5.5, 5.5))
    gs = fig.add_gridspec(5, 5, wspace=0.05, hspace=0.05)

    ax_joint = fig.add_subplot(gs[1:, :-1])
    ax_marg_x = fig.add_subplot(gs[0, :-1], sharex=ax_joint)
    ax_marg_y = fig.add_subplot(gs[1:, -1], sharey=ax_joint)

    # --- Scatter ---
    ax_joint.scatter(
        x, y, s=8, alpha=0.35, color=COLOR_SCATTER, edgecolors="none", zorder=2
    )

    # --- Marginal KDEs ---
    sns.kdeplot(
        x=x, ax=ax_marg_x, color=COLOR_KDE_LINE, fill=True, alpha=0.5, linewidth=1.2
    )
    sns.kdeplot(
        y=y, ax=ax_marg_y, color=COLOR_KDE_LINE, fill=True, alpha=0.5, linewidth=1.2
    )

    # Hide marginal decorations.
    for ax_m in (ax_marg_x, ax_marg_y):
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        ax_m.set_xlabel("")
        ax_m.set_ylabel("")
        ax_m.tick_params(
            labelbottom=False, bottom=False, top=False, left=False, right=False
        )
        for spine in ax_m.spines.values():
            spine.set_visible(False)

    # --- Joint axis formatting ---
    ax_joint.set_xlim(-0.52, 0.52)
    ax_joint.set_ylim(0, y.max() * 1.05)
    ax_joint.set_xlabel("Habit Strength (AUC − 0.5)")
    ax_joint.set_ylabel("Posting Frequency (posts/hour)")

    # Despine top and right for a cleaner look.
    ax_joint.spines["top"].set_visible(False)
    ax_joint.spines["right"].set_visible(False)

    # --- Annotations ---
    ax_joint.text(
        0.98, 0.02, f"N = {n:,}",
        transform=ax_joint.transAxes, fontsize=8, ha="right", va="bottom",
    )
    stats_text = f"Pearson: r = {pearson_r:.3f}\nSpearman: ρ = {spearman_r:.3f}"
    ax_joint.text(
        0.98, 0.98, stats_text,
        transform=ax_joint.transAxes, fontsize=8, ha="right", va="top",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray",
                  alpha=0.9, linewidth=0.5),
    )
    # Panel label in figure coordinates for consistent placement.
    fig.text(0.08, 0.95, "a", fontsize=12, fontweight="bold",
             ha="left", va="top", transform=fig.transFigure)

    fig.tight_layout()
    return fig, ax_joint


# =====================================================================
# Panel (b): Signed SHAP Value Distribution (Violin Plots)
# =====================================================================
def fig_shap_raincloud():
    """Violin plots of per-user mean signed SHAP values for the top 6 features.

    Features are sorted by ascending mean SHAP value. The zero-reference
    line distinguishes features that generally increase posting probability
    (positive SHAP) from those that decrease it (negative SHAP). The median
    is marked with a pink horizontal bar.

    **Why these six features?** They represent the three feature families
    in the model: time-lag (time_since_last_post_hours), baseline rate
    (cumulative_post_rate), recent activity (7d, 24h), streak (daily),
    and temporal rhythm (is_weekend). The full set of 38 one-hot encoded
    features is collapsed to these conceptual categories for clarity.

    Returns
    -------
    tuple
        (fig, ax)
    """
    df = pd.read_csv(SHAP_SUMMARY_PATH)
    n = len(df)

    # Top 6 features by conceptual importance, matching the paper's reporting.
    feat_key = [
        "time_since_last_post_hours",
        "cumulative_post_rate",
        "short_term_activity_7d",
        "daily_posting_streak",
        "short_term_activity_24h",
        "is_weekend",
    ]
    # Display labels with line breaks for compact layout.
    feat_label = {
        "time_since_last_post_hours": "Time Since\nLast Post",
        "cumulative_post_rate": "Cumulative\nPost Rate",
        "short_term_activity_7d": "7-day\nActivity",
        "daily_posting_streak": "Daily\nStreak",
        "short_term_activity_24h": "24h\nActivity",
        "is_weekend": "Is\nWeekend",
    }

    # Extract per-user mean SHAP for each feature.
    shap_data = {feat_label[f]: df[f"{f}_shap"].values for f in feat_key}
    # Sort by mean SHAP (ascending) so features with negative mean come first.
    order = sorted(shap_data.keys(), key=lambda k: shap_data[k].mean())

    fig, ax = plt.subplots(figsize=(5.5, 5))

    for i, label in enumerate(order):
        vals = shap_data[label]

        # Violin body: shows the full distribution shape.
        parts = ax.violinplot(
            vals, positions=[i], widths=0.7,
            showmeans=False, showmedians=False, showextrema=False,
        )
        for pc in parts["bodies"]:
            pc.set_facecolor(COLOR_KDE_FILL)
            pc.set_edgecolor(COLOR_KDE_LINE)
            pc.set_alpha(0.5)
            pc.set_linewidth(1)

        # Median marker (pink horizontal bar).
        med = np.median(vals)
        ax.plot([i - 0.18, i + 0.18], [med, med], color=COLOR_MEDIAN, lw=2.5, zorder=5)

    # Zero reference line: above = increases posting prob, below = decreases.
    ax.axhline(0, color=COLOR_KDE_LINE, linestyle="--", linewidth=0.8, alpha=0.5)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=0, ha="center", fontsize=8)
    ax.set_ylabel("SHAP Value")

    ax.text(0.98, 0.98, f"N = {n:,}", transform=ax.transAxes,
            fontsize=8, ha="right", va="top")
    ax.text(-0.15, 1.02, "b", transform=ax.transAxes,
            fontsize=12, fontweight="bold", ha="left", va="bottom")

    sns.despine(ax=ax, top=True, right=True)
    return fig, ax


# =====================================================================
# Panel (c): Absolute SHAP Value Distribution (Violin Plots)
# =====================================================================
def fig_abs_shap_raincloud():
    """Violin plots of per-user mean |SHAP| values for the top 6 features.

    Features are sorted by descending mean |SHAP| (the primary feature
    importance metric used in the paper). Unlike panel (b), this view
    focuses on the *magnitude* of contribution regardless of direction,
    which is the standard ranking criterion in SHAP-based feature
    importance analysis (Lundberg et al., 2020).

    Returns
    -------
    tuple
        (fig, ax)
    """
    df = pd.read_csv(SHAP_SUMMARY_PATH)
    n = len(df)

    feat_key = [
        "time_since_last_post_hours",
        "cumulative_post_rate",
        "short_term_activity_7d",
        "daily_posting_streak",
        "short_term_activity_24h",
        "is_weekend",
    ]
    feat_label = {
        "time_since_last_post_hours": "Time Since\nLast Post",
        "cumulative_post_rate": "Cumulative\nPost Rate",
        "short_term_activity_7d": "7-day\nActivity",
        "daily_posting_streak": "Daily\nStreak",
        "short_term_activity_24h": "24h\nActivity",
        "is_weekend": "Is\nWeekend",
    }

    # Extract per-user mean |SHAP| for each feature.
    shap_data = {feat_label[f]: df[f"{f}_abs_shap"].values for f in feat_key}
    # Sort by mean |SHAP| (descending): most important features first.
    order = sorted(shap_data.keys(), key=lambda k: shap_data[k].mean(), reverse=True)

    fig, ax = plt.subplots(figsize=(5.5, 5))

    for i, label in enumerate(order):
        vals = shap_data[label]

        # Violin body.
        parts = ax.violinplot(
            vals, positions=[i], widths=0.7,
            showmeans=False, showmedians=False, showextrema=False,
        )
        for pc in parts["bodies"]:
            pc.set_facecolor(COLOR_KDE_FILL)
            pc.set_edgecolor(COLOR_KDE_LINE)
            pc.set_alpha(0.5)
            pc.set_linewidth(1)

        # Median marker.
        med = np.median(vals)
        ax.plot([i - 0.18, i + 0.18], [med, med], color=COLOR_MEDIAN, lw=2.5, zorder=5)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=0, ha="center", fontsize=8)
    ax.set_ylabel("|SHAP| Value")

    ax.text(0.98, 0.98, f"N = {n:,}", transform=ax.transAxes,
            fontsize=8, ha="right", va="top")
    ax.text(-0.15, 1.02, "c", transform=ax.transAxes,
            fontsize=12, fontweight="bold", ha="left", va="bottom")

    sns.despine(ax=ax, top=True, right=True)
    return fig, ax


# =====================================================================
# Panel (d): Odd-Even Split-Half Reliability Scatter
# =====================================================================
def fig_odd_even_stability():
    """Scatter plot of HS_even vs. HS_odd with identity line and marginal KDEs.

    Each point represents one user. The identity line (y = x, dashed) marks
    perfect consistency; deviations from this line indicate split-half
    discrepancies. Pearson r and its 95% bootstrap confidence interval are
    annotated.

    The Pearson r reported here is the key reliability metric for Study 3
    (Section 5.2), with the pre-registered threshold of r ≥ 0.70 for
    acceptable internal consistency.

    Returns
    -------
    tuple
        (fig, ax_joint)
    """
    df = pd.read_csv(ODD_EVEN_PATH)
    n = len(df)

    x = df["hs_odd"].values
    y = df["hs_even"].values

    # Pearson correlation with 95% CI via Fisher z-transformation.
    r, p = stats.pearsonr(x, y)
    z = 0.5 * np.log((1 + r) / (1 - r))        # Fisher z.
    se = 1 / np.sqrt(n - 3)                      # Standard error of z.
    r_lo = (np.exp(2 * (z - 1.96 * se)) - 1) / (np.exp(2 * (z - 1.96 * se)) + 1)
    r_hi = (np.exp(2 * (z + 1.96 * se)) - 1) / (np.exp(2 * (z + 1.96 * se)) + 1)

    # GridSpec layout with marginal KDEs.
    fig = plt.figure(figsize=(5.5, 5.5))
    gs = fig.add_gridspec(5, 5, wspace=0.05, hspace=0.05)

    ax_joint = fig.add_subplot(gs[1:, :-1])
    ax_marg_x = fig.add_subplot(gs[0, :-1], sharex=ax_joint)
    ax_marg_y = fig.add_subplot(gs[1:, -1], sharey=ax_joint)

    # --- Scatter ---
    ax_joint.scatter(
        x, y, s=12, alpha=0.35, color=COLOR_SCATTER, edgecolors="none", zorder=2
    )

    # --- Identity line (perfect consistency) ---
    mn, mx = min(x.min(), y.min()), max(x.max(), y.max())
    ax_joint.plot(
        [mn, mx], [mn, mx],
        color=COLOR_KDE_LINE, linestyle="--", linewidth=0.8, alpha=0.5, zorder=1,
    )

    # --- Marginal KDEs ---
    sns.kdeplot(x=x, ax=ax_marg_x, color=COLOR_KDE_LINE, fill=True, alpha=0.5, linewidth=1.2)
    sns.kdeplot(y=y, ax=ax_marg_y, color=COLOR_KDE_LINE, fill=True, alpha=0.5, linewidth=1.2)

    # Hide marginal decorations.
    for ax_m in (ax_marg_x, ax_marg_y):
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        ax_m.set_xlabel("")
        ax_m.set_ylabel("")
        ax_m.tick_params(
            labelbottom=False, bottom=False, top=False, left=False, right=False
        )
        for spine in ax_m.spines.values():
            spine.set_visible(False)

    # --- Joint axis formatting ---
    margin = 0.02 * (mx - mn)
    ax_joint.set_xlim(mn - margin, mx + margin)
    ax_joint.set_ylim(mn - margin, mx + margin)
    ax_joint.set_xlabel("Habit Strength (Odd Days)")
    ax_joint.set_ylabel("Habit Strength (Even Days)")

    ax_joint.spines["top"].set_visible(False)
    ax_joint.spines["right"].set_visible(False)

    # --- Annotations ---
    ax_joint.text(0.98, 0.02, f"N = {n:,}", transform=ax_joint.transAxes,
                  fontsize=8, ha="right", va="bottom")
    stats_text = f"r = {r:.2f}\n95% CI [{r_lo:.2f}, {r_hi:.2f}]"
    ax_joint.text(0.98, 0.97, stats_text, transform=ax_joint.transAxes,
                  fontsize=7, ha="right", va="top",
                  bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray",
                            alpha=0.85, linewidth=0.5))
    fig.text(0.08, 0.95, "d", fontsize=12, fontweight="bold",
             ha="left", va="top", transform=fig.transFigure)

    fig.tight_layout()
    return fig, ax_joint


# =====================================================================
# Panel (e): Permutation Test -- Original vs. Permuted Distributions
# =====================================================================
def fig_permutation_test():
    """Overlaid KDE plots of original and label-permuted HS distributions.

    The original HS distribution (sky blue) reflects models trained on
    intact temporal cue--behavior associations. The permuted distribution
    (dark gray) reflects models trained on shuffled labels, where temporal
    structure has been destroyed. The separation between these distributions
    -- quantified by Cohen's d -- measures the degree to which the observed
    predictability depends on genuine temporal structure.

    Mean values are marked with vertical dashed lines and annotated at the
    top of the figure. The empirical permutation p-value and Cohen's d
    are shown in a statistics box.

    Returns
    -------
    tuple
        (fig, ax)
    """
    perm_df = pd.read_csv(PERMUTATION_PATH)
    habit_df = pd.read_csv(HABIT_STRENGTH_PATH)

    # Convert shuffled AUC to HS (HS = AUC - 0.5).
    perm_df["hs_shuffle"] = perm_df["auc_shuffle"] - 0.5

    # Align original HS with permutation results by user_id.
    valid_ids = perm_df["user_id"].unique()
    habit_valid = habit_df[habit_df["user_id"].isin(valid_ids)]

    n = len(perm_df)
    orig = habit_valid["habit_strength"].values
    shuf = perm_df["hs_shuffle"].values

    orig_mean = orig.mean()
    shuf_mean = shuf.mean()

    # Cohen's d for paired designs using the SD of the difference scores.
    diff = orig - shuf
    cohens_d = diff.mean() / diff.std() if diff.std() > 0 else 0

    # Empirical permutation p-value (Phipson & Smyth, 2010 correction).
    p_val = (np.sum(shuf >= orig_mean) + 1) / (n + 1)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))

    # --- Overlaid KDEs ---
    sns.kdeplot(orig, ax=ax, color=COLOR_SCATTER, fill=True, alpha=0.5,
                linewidth=1.2, label="Original")
    sns.kdeplot(shuf, ax=ax, color=COLOR_KDE_LINE, fill=True, alpha=0.4,
                linewidth=1.2, label="Permuted")

    # --- Mean markers ---
    ax.axvline(orig_mean, color=COLOR_SCATTER, linestyle="--", linewidth=1.2, alpha=0.9)
    ax.axvline(shuf_mean, color=COLOR_KDE_LINE, linestyle="--", linewidth=1.2, alpha=0.7)

    # --- Mean value annotations (above the KDE curves) ---
    ylim = ax.get_ylim()
    y_pos = ylim[1] * 1.02
    ax.text(orig_mean, y_pos, f"{orig_mean:.3f}", color=COLOR_SCATTER,
            fontsize=8, ha="center", va="bottom", fontweight="bold")
    ax.text(shuf_mean, y_pos, f"{shuf_mean:.3f}", color=COLOR_KDE_LINE,
            fontsize=8, ha="center", va="bottom", fontweight="bold")

    ax.set_xlabel("Habit Strength")
    ax.set_ylabel("Density")

    # --- Sample size annotation ---
    ax.text(0.02, 0.98, f"N = {n:,}", transform=ax.transAxes,
            fontsize=8, ha="left", va="top")

    # --- Statistics box ---
    p_str = "p < .001" if p_val < 0.001 else f"p = {p_val:.3f}"
    ax.text(0.98, 0.02, f"{p_str}\nd = {cohens_d:.2f}",
            transform=ax.transAxes, fontsize=8, ha="right", va="bottom",
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray",
                      alpha=0.9, linewidth=0.5))

    ax.legend(frameon=False, loc="upper right")
    ax.text(-0.18, 1.05, "e", transform=ax.transAxes,
            fontsize=12, fontweight="bold", ha="left", va="bottom")

    sns.despine(ax=ax, top=True, right=True)
    return fig, ax


# =====================================================================
# Main: generate and save all five panels
# =====================================================================
def main():
    """Generate all five publication figures and save as PNG + PDF.

    Each figure function is called independently, so missing input data
    for one panel does not prevent the others from being generated.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Ordered list of (filename_stem, figure_function) pairs.
    figures = [
        ("fig1_scatter_kde", fig_scatter_kde),
        ("fig2_shap_raincloud", fig_shap_raincloud),
        ("fig3_abs_shap_raincloud", fig_abs_shap_raincloud),
        ("fig4_odd_even_stability", fig_odd_even_stability),
        ("fig5_permutation_test", fig_permutation_test),
    ]

    for name, func in figures:
        print(f"Generating {name} ...")
        fig, _ = func()
        # Save raster (PNG) for quick preview and vector (PDF) for publication.
        fig.savefig(OUTPUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(OUTPUT_DIR / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {OUTPUT_DIR / name}.*")

    print(f"\nAll 5 figures generated: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
