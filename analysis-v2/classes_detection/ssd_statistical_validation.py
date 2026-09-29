#!/usr/bin/env python3
"""
Statistical validation for the SSD recommendation replication package.

Expected location:
    steady-state/analysis-v2/classes_detection/
        ssd_statistical_validation.py

The script automatically discovers the current result CSV files in:
    ./tsfresh_targeted_clustering_results_aligned/
        HYBRID_CLUSTER_SIGNATURE_SSD_RECOMMENDATION/

Files are matched by analysis regime and stable filename suffix, so the
PCA/UMAP/HDBSCAN configuration embedded in the middle of the filename does
not need to be specified manually.

Analyses:
  1. Exact one-sided binomial test vs 50/50 random choice.
  2. Exact one-sided binomial test vs prevalence-matched random choice.
  3. Exact two-sided McNemar test vs always-KB-KSSD.
  4. Continuity-corrected and uncorrected McNemar chi-square statistics.
  5. Matched-pairs odds ratio with exact 95% CI.
  6. Stratified paired bootstrap for accuracy, balanced accuracy,
     CP precision, CP recall, CP F1, and gain over always-KB-KSSD.
  7. Project-cluster bootstrap sensitivity analysis.
  8. Paired comparison of steady-JAGT-only vs all-timeseries regimes.
  9. Descriptive summary of the repeated holdout splits.

Fixed replication settings:
    N_BOOTSTRAP = 50000
    RANDOM_SEED = 42

Run:
    python3 ssd_statistical_validation_replication.py
"""

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BEST_MODEL = "hybrid_random_forest"
BEST_FEATURE_SELECTION = "mutual_info"
BEST_BASE_TOP_N = 100
BEST_SIGNATURE_TOP_K = 20


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def fmt_p(p):
    if not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.3e}"
    return f"{p:.6f}"


def ensure_prediction_columns(df, name):
    required = {
        "key", "true_cp_win", "true_winner",
        "pred_cp_win", "pred_winner", "correct_prediction"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing required columns: {sorted(missing)}")


def ensure_metrics_columns(df, name):
    required = {
        "accuracy", "balanced_accuracy", "macro_f1",
        "cp_precision", "cp_recall", "cp_f1",
        "split_id", "model", "feature_selection",
        "base_top_n", "signature_top_k"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing required columns: {sorted(missing)}")


def confusion_counts(y, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    return tp, tn, fp, fn


def metrics_from_counts(tp, tn, fp, fn):
    n = tp + tn + fp + fn
    acc = (tp + tn) / n
    recall = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if np.isfinite(precision) and np.isfinite(recall) and (precision + recall) > 0
        else np.nan
    )
    balanced = (recall + specificity) / 2.0
    return {
        "accuracy": acc,
        "balanced_accuracy": balanced,
        "cp_precision": precision,
        "cp_recall": recall,
        "cp_f1": f1,
        "specificity_kb": specificity,
    }


def vectorized_metrics(tp, tn, fp, fn):
    tp = np.asarray(tp, dtype=float)
    tn = np.asarray(tn, dtype=float)
    fp = np.asarray(fp, dtype=float)
    fn = np.asarray(fn, dtype=float)

    n = tp + tn + fp + fn
    acc = (tp + tn) / n
    recall = np.divide(tp, tp + fn, out=np.full_like(tp, np.nan), where=(tp + fn) != 0)
    specificity = np.divide(tn, tn + fp, out=np.full_like(tp, np.nan), where=(tn + fp) != 0)
    precision = np.divide(tp, tp + fp, out=np.full_like(tp, np.nan), where=(tp + fp) != 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.full_like(tp, np.nan),
        where=(precision + recall) != 0,
    )
    balanced = (recall + specificity) / 2.0
    kb_acc = np.divide(tn + fp, n, out=np.full_like(tp, np.nan), where=n != 0)
    gain = acc - kb_acc

    return {
        "accuracy": acc,
        "balanced_accuracy": balanced,
        "cp_precision": precision,
        "cp_recall": recall,
        "cp_f1": f1,
        "accuracy_gain_vs_always_kb": gain,
    }


def exact_accuracy_ci(k, n, confidence=0.95):
    ci = binomtest(int(k), int(n)).proportion_ci(
        confidence_level=confidence,
        method="exact",
    )
    return float(ci.low), float(ci.high)


def matched_odds_ratio_and_ci(b, c, confidence=0.95):
    """
    b = hybrid correct, baseline wrong
    c = hybrid wrong, baseline correct

    Conditional matched-pairs OR = b/c.
    Exact CI obtained from the exact CI for theta=b/(b+c) and transform
    OR=theta/(1-theta).
    """
    if b + c == 0:
        return np.nan, np.nan, np.nan

    if c == 0:
        odds_ratio = np.inf
    else:
        odds_ratio = b / c

    ci = binomtest(int(b), int(b + c)).proportion_ci(
        confidence_level=confidence,
        method="exact",
    )

    def transform(x):
        if x <= 0:
            return 0.0
        if x >= 1:
            return np.inf
        return x / (1.0 - x)

    return float(odds_ratio), float(transform(ci.low)), float(transform(ci.high))


def project_id_from_key(key):
    # Keys look like:
    # project__repo#fully.qualified.Benchmark.method#parameters.json_0
    # The first component identifies the software project/repository.
    return str(key).split("#", 1)[0]


# ---------------------------------------------------------------------------
# Exact tests
# ---------------------------------------------------------------------------

def analyze_regime(df, regime_name):
    ensure_prediction_columns(df, regime_name)

    y = df["true_cp_win"].astype(int).to_numpy()
    pred = df["pred_cp_win"].astype(int).to_numpy()
    always_kb = np.zeros_like(y)

    n = len(y)
    correct = (pred == y)
    baseline_correct = (always_kb == y)

    tp, tn, fp, fn = confusion_counts(y, pred)
    m = metrics_from_counts(tp, tn, fp, fn)

    n_cp = int(np.sum(y == 1))
    n_kb = int(np.sum(y == 0))
    acc = float(np.mean(correct))
    always_kb_acc = float(np.mean(baseline_correct))
    gain = acc - always_kb_acc

    p_cp = n_cp / n
    p_kb = n_kb / n
    prevalence_random_expected = p_cp * p_cp + p_kb * p_kb

    # Exact one-sided tests: does the recommender exceed the null baseline?
    binom_50 = binomtest(
        int(np.sum(correct)), n, p=0.5, alternative="greater"
    )
    binom_prev = binomtest(
        int(np.sum(correct)), n, p=prevalence_random_expected, alternative="greater"
    )

    # Paired comparison with always-KB.
    # b = hybrid correct / always-KB wrong
    # c = hybrid wrong / always-KB correct
    b = int(np.sum(correct & ~baseline_correct))
    c = int(np.sum(~correct & baseline_correct))
    discordant = b + c

    if discordant:
        mcnemar_exact_two = binomtest(
            b, discordant, p=0.5, alternative="two-sided"
        ).pvalue
        mcnemar_exact_one = binomtest(
            b, discordant, p=0.5, alternative="greater"
        ).pvalue

        chi2_uncorrected = (b - c) ** 2 / discordant
        chi2_corrected = (abs(b - c) - 1) ** 2 / discordant
        chi2_p_uncorrected = float(chi2.sf(chi2_uncorrected, 1))
        chi2_p_corrected = float(chi2.sf(chi2_corrected, 1))
    else:
        mcnemar_exact_two = 1.0
        mcnemar_exact_one = 1.0
        chi2_uncorrected = 0.0
        chi2_corrected = 0.0
        chi2_p_uncorrected = 1.0
        chi2_p_corrected = 1.0

    matched_or, matched_or_lo, matched_or_hi = matched_odds_ratio_and_ci(b, c)

    acc_lo, acc_hi = exact_accuracy_ci(int(np.sum(correct)), n)
    kb_lo, kb_hi = exact_accuracy_ci(n_kb, n)

    both_correct = int(np.sum(correct & baseline_correct))
    hybrid_only = b
    kb_only = c
    both_wrong = int(np.sum(~correct & ~baseline_correct))

    return {
        "regime": regime_name,
        "n": n,
        "n_cp": n_cp,
        "n_kb": n_kb,
        "correct": int(np.sum(correct)),
        "accuracy": acc,
        "accuracy_exact_ci_low": acc_lo,
        "accuracy_exact_ci_high": acc_hi,
        "balanced_accuracy": m["balanced_accuracy"],
        "cp_precision": m["cp_precision"],
        "cp_recall": m["cp_recall"],
        "cp_f1": m["cp_f1"],
        "always_kb_accuracy": always_kb_acc,
        "always_kb_exact_ci_low": kb_lo,
        "always_kb_exact_ci_high": kb_hi,
        "accuracy_gain_vs_always_kb": gain,
        "random_50_50_expected_accuracy": 0.5,
        "prevalence_random_expected_accuracy": prevalence_random_expected,
        "binomial_vs_50_50_statistic": acc,
        "binomial_vs_50_50_p_one_sided": float(binom_50.pvalue),
        "binomial_vs_prevalence_random_statistic": acc,
        "binomial_vs_prevalence_random_p_one_sided": float(binom_prev.pvalue),
        "mcnemar_hybrid_only_correct_b": b,
        "mcnemar_always_kb_only_correct_c": c,
        "mcnemar_discordant_total": discordant,
        "mcnemar_exact_p_two_sided": float(mcnemar_exact_two),
        "mcnemar_exact_p_one_sided": float(mcnemar_exact_one),
        "mcnemar_chi2_uncorrected": float(chi2_uncorrected),
        "mcnemar_chi2_uncorrected_p": chi2_p_uncorrected,
        "mcnemar_chi2_corrected": float(chi2_corrected),
        "mcnemar_chi2_corrected_p": chi2_p_corrected,
        "matched_pairs_odds_ratio": matched_or,
        "matched_pairs_odds_ratio_ci_low": matched_or_lo,
        "matched_pairs_odds_ratio_ci_high": matched_or_hi,
        "both_correct": both_correct,
        "hybrid_only_correct": hybrid_only,
        "always_kb_only_correct": kb_only,
        "both_wrong": both_wrong,
        "tp_cp": tp,
        "tn_kb": tn,
        "fp_cp": fp,
        "fn_cp": fn,
    }


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def summarize_bootstrap_samples(samples, observed, regime, level):
    rows = []
    for metric, values in samples.items():
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        lo, hi = np.quantile(values, [0.025, 0.975])
        rows.append({
            "regime": regime,
            "bootstrap_level": level,
            "metric": metric,
            "estimate": float(observed[metric]),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "bootstrap_mean": float(np.mean(values)),
            "bootstrap_sd": float(np.std(values, ddof=1)),
            "n_resamples": int(len(values)),
        })
    return rows


def stratified_series_bootstrap(df, n_resamples, seed, batch_size=5000):
    """
    Paired, stratified nonparametric bootstrap.

    We resample CP-winning and KB-winning observations separately, preserving the
    observed class counts (152/255 in the current dataset). All quantities,
    including the gain vs always-KB, are recomputed on the same resampled rows.
    """
    y = df["true_cp_win"].astype(int).to_numpy()
    pred = df["pred_cp_win"].astype(int).to_numpy()

    idx_cp = np.flatnonzero(y == 1)
    idx_kb = np.flatnonzero(y == 0)

    pred_cp_class = pred[idx_cp]
    pred_kb_class = pred[idx_kb]

    n_cp = len(idx_cp)
    n_kb = len(idx_kb)

    rng = np.random.default_rng(seed)
    collected = {k: [] for k in [
        "accuracy",
        "balanced_accuracy",
        "cp_precision",
        "cp_recall",
        "cp_f1",
        "accuracy_gain_vs_always_kb",
    ]}

    remaining = n_resamples
    while remaining > 0:
        b = min(batch_size, remaining)

        cp_draw = rng.integers(0, n_cp, size=(b, n_cp))
        kb_draw = rng.integers(0, n_kb, size=(b, n_kb))

        # For true CP observations: predicted CP -> TP.
        tp = np.sum(pred_cp_class[cp_draw] == 1, axis=1)
        fn = n_cp - tp

        # For true KB observations: predicted KB -> TN.
        tn = np.sum(pred_kb_class[kb_draw] == 0, axis=1)
        fp = n_kb - tn

        vals = vectorized_metrics(tp, tn, fp, fn)
        for key in collected:
            collected[key].append(vals[key])

        remaining -= b

    return {k: np.concatenate(v) for k, v in collected.items()}


def project_cluster_bootstrap(df, n_resamples, seed, batch_size=5000):
    """
    Cluster bootstrap at the software-project level.

    Every bootstrap replicate samples the observed projects with replacement and
    carries all series from a selected project together. This is a sensitivity
    analysis for within-project dependence; it targets a more conservative
    uncertainty estimate than treating all 407 series as independent.
    """
    work = df.copy()
    work["project_id"] = work["key"].map(project_id_from_key)

    group_counts = []
    group_names = []

    for project, g in work.groupby("project_id", sort=False):
        y = g["true_cp_win"].astype(int).to_numpy()
        pred = g["pred_cp_win"].astype(int).to_numpy()
        tp, tn, fp, fn = confusion_counts(y, pred)
        group_counts.append((tp, tn, fp, fn))
        group_names.append(project)

    counts = np.asarray(group_counts, dtype=int)
    g = len(counts)

    rng = np.random.default_rng(seed)
    collected = {k: [] for k in [
        "accuracy",
        "balanced_accuracy",
        "cp_precision",
        "cp_recall",
        "cp_f1",
        "accuracy_gain_vs_always_kb",
    ]}

    remaining = n_resamples
    while remaining > 0:
        b = min(batch_size, remaining)
        draw = rng.integers(0, g, size=(b, g))

        # counts[draw] => batch x number_of_projects x 4
        summed = counts[draw].sum(axis=1)
        tp = summed[:, 0]
        tn = summed[:, 1]
        fp = summed[:, 2]
        fn = summed[:, 3]

        vals = vectorized_metrics(tp, tn, fp, fn)
        for key in collected:
            collected[key].append(vals[key])

        remaining -= b

    samples = {k: np.concatenate(v) for k, v in collected.items()}
    return samples, group_names


def observed_metric_dict(df):
    y = df["true_cp_win"].astype(int).to_numpy()
    pred = df["pred_cp_win"].astype(int).to_numpy()
    tp, tn, fp, fn = confusion_counts(y, pred)
    m = metrics_from_counts(tp, tn, fp, fn)
    always_kb_acc = float(np.mean(y == 0))
    return {
        "accuracy": m["accuracy"],
        "balanced_accuracy": m["balanced_accuracy"],
        "cp_precision": m["cp_precision"],
        "cp_recall": m["cp_recall"],
        "cp_f1": m["cp_f1"],
        "accuracy_gain_vs_always_kb": m["accuracy"] - always_kb_acc,
    }


# ---------------------------------------------------------------------------
# Regime comparison
# ---------------------------------------------------------------------------

def compare_regimes(jagt_df, all_df):
    left = jagt_df[["key", "true_cp_win", "pred_cp_win"]].copy()
    right = all_df[["key", "true_cp_win", "pred_cp_win"]].copy()

    merged = left.merge(
        right,
        on="key",
        suffixes=("_jagt", "_all"),
        validate="one_to_one",
    )

    if not np.array_equal(
        merged["true_cp_win_jagt"].to_numpy(),
        merged["true_cp_win_all"].to_numpy()
    ):
        raise ValueError("True labels differ between the two regimes after key alignment.")

    y = merged["true_cp_win_jagt"].to_numpy(dtype=int)
    pj = merged["pred_cp_win_jagt"].to_numpy(dtype=int)
    pa = merged["pred_cp_win_all"].to_numpy(dtype=int)

    cj = pj == y
    ca = pa == y

    jagt_only_correct = int(np.sum(cj & ~ca))
    all_only_correct = int(np.sum(~cj & ca))
    discordant_correctness = jagt_only_correct + all_only_correct

    if discordant_correctness:
        p_mcnemar = float(
            binomtest(
                jagt_only_correct,
                discordant_correctness,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
    else:
        p_mcnemar = 1.0

    prediction_disagreements = int(np.sum(pj != pa))
    same_predictions = int(np.sum(pj == pa))

    # Cohen's kappa for agreement between the two recommendation regimes.
    n = len(merged)
    po = same_predictions / n
    p_j_cp = np.mean(pj == 1)
    p_j_kb = 1.0 - p_j_cp
    p_a_cp = np.mean(pa == 1)
    p_a_kb = 1.0 - p_a_cp
    pe = p_j_cp * p_a_cp + p_j_kb * p_a_kb
    kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else np.nan

    return {
        "n": n,
        "same_predictions": same_predictions,
        "prediction_disagreements": prediction_disagreements,
        "agreement_rate": po,
        "cohens_kappa": kappa,
        "jagt_only_correct_all_wrong": jagt_only_correct,
        "all_timeseries_correct_jagt_wrong": all_only_correct,
        "mcnemar_exact_p_two_sided": p_mcnemar,
    }


# ---------------------------------------------------------------------------
# Repeated holdout summary
# ---------------------------------------------------------------------------

def select_best_hybrid_rows(metrics_df):
    mask = (
        (metrics_df["model"] == BEST_MODEL)
        & (metrics_df["feature_selection"] == BEST_FEATURE_SELECTION)
        & (metrics_df["base_top_n"].astype(int) == BEST_BASE_TOP_N)
        & (metrics_df["signature_top_k"].astype(int) == BEST_SIGNATURE_TOP_K)
    )
    out = metrics_df.loc[mask].copy()
    if len(out) != 20:
        raise ValueError(
            f"Expected 20 rows for best hybrid configuration, found {len(out)}."
        )
    return out


def holdout_summary(metrics_df, regime):
    ensure_metrics_columns(metrics_df, regime)
    rows = []

    method_specs = [
        ("Random 50/50", metrics_df["model"] == "random_50_50_baseline"),
        ("Random prevalence", metrics_df["model"] == "random_prevalence_baseline"),
        ("Always KB-KSSD", metrics_df["model"] == "majority_baseline"),
    ]

    best = select_best_hybrid_rows(metrics_df)
    method_specs.append(("Hybrid recommender", metrics_df.index.isin(best.index)))

    for label, mask in method_specs:
        g = metrics_df.loc[mask]
        if len(g) != 20:
            raise ValueError(
                f"{regime}: expected 20 split rows for {label}, found {len(g)}."
            )
        for metric in [
            "accuracy", "balanced_accuracy", "cp_precision", "cp_recall", "cp_f1"
        ]:
            vals = g[metric].to_numpy(dtype=float)
            rows.append({
                "regime": regime,
                "method": label,
                "metric": metric,
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)),
                "median": float(np.median(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "n_splits": int(len(vals)),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def save_figure(fig, outdir, stem):
    for ext in ("pdf", "svg", "eps", "png"):
        path = outdir / f"{stem}.{ext}"
        if ext == "png":
            fig.savefig(path, dpi=300, bbox_inches="tight")
        else:
            fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_overview(test_df, bootstrap_df, outdir):
    jagt = test_df.loc[test_df["regime"] == "steady_jagt_only"].iloc[0]
    allr = test_df.loc[test_df["regime"] == "all_timeseries"].iloc[0]

    labels = [
        "Random\n50/50",
        "Random\nprevalence",
        "Always\nKB-KSSD",
        "Hybrid\nJAGT-only",
        "Hybrid\nall-series",
    ]
    values = np.array([
        jagt["random_50_50_expected_accuracy"],
        jagt["prevalence_random_expected_accuracy"],
        jagt["always_kb_accuracy"],
        jagt["accuracy"],
        allr["accuracy"],
    ])

    # Exact CIs for the empirical deterministic strategies. Random references
    # are expectations rather than empirical proportions and therefore have no CI.
    lows = np.array([
        values[0],
        values[1],
        jagt["always_kb_exact_ci_low"],
        jagt["accuracy_exact_ci_low"],
        allr["accuracy_exact_ci_low"],
    ])
    highs = np.array([
        values[0],
        values[1],
        jagt["always_kb_exact_ci_high"],
        jagt["accuracy_exact_ci_high"],
        allr["accuracy_exact_ci_high"],
    ])
    yerr = np.vstack([values - lows, highs - values]) * 100.0

    # Publication-style palette: references are neutral, the deterministic
    # majority strategy is muted red, and the two hybrid regimes share blue.
    colors = ["#D9D9D9", "#BFBFBF", "#C98585", "#4C78A8", "#8FB3D9"]
    edges = ["#9B9B9B", "#868686", "#9E5555", "#2F5E8E", "#4C78A8"]
    hatches = [None, None, None, None, "//"]

    # Small visual gaps separate stochastic references, the deterministic
    # baseline, and the two hybrid regimes without adding extra annotations.
    x = np.array([0.0, 0.9, 2.0, 3.2, 4.1])
    fig, ax = plt.subplots(figsize=(8.4, 5.0))

    bars = []
    for i, (xi, value) in enumerate(zip(x, values * 100.0)):
        bar = ax.bar(
            xi,
            value,
            width=0.66,
            color=colors[i],
            edgecolor=edges[i],
            linewidth=0.9,
            hatch=hatches[i],
            zorder=3,
        )[0]
        bars.append(bar)

        # Draw confidence intervals only where they are statistically defined.
        if i >= 2:
            ax.errorbar(
                xi,
                value,
                yerr=np.array([[yerr[0, i]], [yerr[1, i]]]),
                fmt="none",
                ecolor="#303030",
                elinewidth=1.35,
                capsize=5,
                capthick=1.35,
                zorder=5,
            )

        ax.text(
            xi,
            value + (2.3 if i >= 2 else 1.5),
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold" if i >= 2 else "normal",
            color="#202020",
            zorder=6,
        )

    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 86)
    ax.set_xlim(-0.55, 4.65)
    ax.tick_params(axis="y", labelsize=10, width=0.8)
    ax.tick_params(axis="x", length=0)

    ax.grid(
        axis="y",
        linestyle=(0, (4, 3)),
        linewidth=0.7,
        color="#B8B8B8",
        alpha=0.45,
        zorder=0,
    )
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    fig.tight_layout()
    save_figure(fig, outdir, "fig_accuracy_overview")

def plot_bootstrap_gain(bootstrap_samples, observed_gain, outdir, regime_label):
    vals = np.asarray(bootstrap_samples, dtype=float) * 100.0
    lo, hi = np.quantile(vals, [0.025, 0.975])
    obs = observed_gain * 100.0

    fig, ax = plt.subplots(figsize=(8.4, 4.9))

    # The interval shading visualises the same 95% percentile interval already
    # reported numerically; it does not introduce an additional statistic.
    ax.axvspan(lo, hi, color="#DCE8F4", alpha=0.70, zorder=0)

    ax.hist(
        vals,
        bins=55,
        color="#6F9BC8",
        edgecolor="white",
        linewidth=0.55,
        alpha=0.92,
        zorder=2,
    )

    no_gain = ax.axvline(
        0.0,
        color="#777777",
        linestyle=(0, (5, 3)),
        linewidth=1.4,
        zorder=4,
    )
    observed = ax.axvline(
        obs,
        color="#2F5E8E",
        linewidth=2.1,
        zorder=5,
    )
    ax.axvline(lo, color="#4C78A8", linestyle=":", linewidth=1.25, zorder=4)
    ax.axvline(hi, color="#4C78A8", linestyle=":", linewidth=1.25, zorder=4)

    # Direct labels are cleaner than a conventional legend for just three
    # pieces of information.
    ymax = ax.get_ylim()[1]
    ax.text(
        0.0,
        ymax * 0.94,
        "No improvement",
        ha="left",
        va="top",
        fontsize=9.5,
        color="#666666",
        rotation=90,
    )
    ax.text(
        obs,
        ymax * 0.94,
        f"Observed: {obs:.2f} pp",
        ha="right",
        va="top",
        fontsize=10,
        fontweight="bold",
        color="#2F5E8E",
        rotation=90,
    )
    ax.text(
        0.98,
        0.97,
        f"95% CI: {lo:.2f} to {hi:.2f} pp",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        color="#365F86",
        bbox=dict(
            boxstyle="round,pad=0.22",
            facecolor="white",
            edgecolor="#B8CBE0",
            linewidth=0.8,
            alpha=0.95,
        ),
        zorder=6,
    )

    ax.set_xlabel(
        "Accuracy gain over always-KB-KSSD (percentage points)",
        fontsize=11,
    )
    ax.set_ylabel("Bootstrap replicates", fontsize=11)
    ax.tick_params(axis="both", labelsize=10, width=0.8)

    ax.grid(
        axis="y",
        linestyle=(0, (4, 3)),
        linewidth=0.7,
        color="#B8B8B8",
        alpha=0.40,
        zorder=0,
    )
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    fig.tight_layout()
    save_figure(fig, outdir, "fig_bootstrap_gain_vs_always_kb")

def plot_paired_outcomes(test_row, outdir):
    labels = [
        "Both correct",
        "Hybrid only\ncorrect",
        "Always-KB only\ncorrect",
        "Both wrong",
    ]
    counts = [
        int(test_row["both_correct"]),
        int(test_row["hybrid_only_correct"]),
        int(test_row["always_kb_only_correct"]),
        int(test_row["both_wrong"]),
    ]

    # Neutral colours for concordant outcomes; method colours for the two
    # discordant categories that determine the McNemar comparison.
    colors = ["#D2D2D2", "#4C78A8", "#C98585", "#B8B8B8"]
    edges = ["#969696", "#2F5E8E", "#9E5555", "#888888"]

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    x = np.arange(len(labels))
    bars = ax.bar(
        x,
        counts,
        width=0.68,
        color=colors,
        edgecolor=edges,
        linewidth=0.9,
        zorder=3,
    )

    for i, (bar, count) in enumerate(zip(bars, counts)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            count + max(counts) * 0.025,
            str(count),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold" if i in (1, 2) else "normal",
            color="#202020",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Number of unique JAGT series", fontsize=11)
    ax.set_ylim(0, max(counts) * 1.16)
    ax.tick_params(axis="y", labelsize=10, width=0.8)
    ax.tick_params(axis="x", length=0)

    ax.grid(
        axis="y",
        linestyle=(0, (4, 3)),
        linewidth=0.7,
        color="#B8B8B8",
        alpha=0.45,
        zorder=0,
    )
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    fig.tight_layout()
    save_figure(fig, outdir, "fig_paired_outcomes_vs_always_kb")

def plot_confusion_matrix(pred_df, outdir):
    y = pred_df["true_cp_win"].astype(int).to_numpy()
    pred = pred_df["pred_cp_win"].astype(int).to_numpy()
    tp, tn, fp, fn = confusion_counts(y, pred)

    cm = np.array([
        [tn, fp],
        [fn, tp],
    ])
    row_totals = cm.sum(axis=1, keepdims=True)
    row_pct = cm / row_totals * 100.0

    fig, ax = plt.subplots(figsize=(6.2, 5.3))
    im = ax.imshow(cm, aspect="auto")
    fig.colorbar(im, ax=ax, label="Number of series")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i,
                f"{cm[i, j]}\n({row_pct[i, j]:.1f}%)",
                ha="center", va="center",
                fontsize=11,
            )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Predicted KB-KSSD", "Predicted CP-SSD"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Actual KB-KSSD", "Actual CP-SSD"])
    ax.set_title("Hybrid recommender confusion matrix")
    fig.tight_layout()
    save_figure(fig, outdir, "fig_confusion_matrix_unique_series")


def plot_bootstrap_metrics(bootstrap_summary, outdir):
    g = bootstrap_summary[
        (bootstrap_summary["regime"] == "steady_jagt_only")
        & (bootstrap_summary["bootstrap_level"] == "stratified_series")
        & (bootstrap_summary["metric"] != "accuracy_gain_vs_always_kb")
    ].copy()

    order = [
        "accuracy",
        "balanced_accuracy",
        "cp_precision",
        "cp_recall",
        "cp_f1",
    ]
    labels = {
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced accuracy",
        "cp_precision": "CP precision",
        "cp_recall": "CP recall",
        "cp_f1": "CP F1",
    }
    g = g.set_index("metric").loc[order].reset_index()

    y = np.arange(len(g))
    estimates = g["estimate"].to_numpy() * 100.0
    lo = g["ci_low"].to_numpy() * 100.0
    hi = g["ci_high"].to_numpy() * 100.0
    xerr = np.vstack([estimates - lo, hi - estimates])

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.errorbar(
        estimates,
        y,
        xerr=xerr,
        fmt="o",
        capsize=4,
        linewidth=1.6,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([labels[x] for x in order])
    ax.invert_yaxis()
    ax.set_xlabel("Performance (%)")

    # Leave additional horizontal room for the percentage annotations.
    # Matplotlib does not include text annotations when autoscaling the axes,
    # so the label beside the CP-precision interval can otherwise reach or
    # extend beyond the right-hand border.
    x_left = max(0.0, float(np.min(lo)) - 5.0)
    x_right = min(100.0, float(np.max(hi)) + 10.0)
    ax.set_xlim(x_left, x_right)

    ax.grid(axis="x", alpha=0.25)

    for yi, est, h in zip(y, estimates, hi):
        ax.text(h + 0.8, yi, f"{est:.1f}%", va="center", fontsize=9)

    fig.tight_layout()
    save_figure(fig, outdir, "fig_bootstrap_metric_intervals")


def plot_holdout_accuracy(metrics_df, outdir):
    best = select_best_hybrid_rows(metrics_df)

    methods = [
        ("Random 50/50", metrics_df.loc[metrics_df["model"] == "random_50_50_baseline", "accuracy"].to_numpy()),
        ("Random prevalence", metrics_df.loc[metrics_df["model"] == "random_prevalence_baseline", "accuracy"].to_numpy()),
        ("Always KB-KSSD", metrics_df.loc[metrics_df["model"] == "majority_baseline", "accuracy"].to_numpy()),
        ("Hybrid", best["accuracy"].to_numpy()),
    ]

    labels = [
        "Random\n50/50",
        "Random\nprevalence",
        "Always\nKB-KSSD",
        "Hybrid\nrecommender",
    ]
    data = [m[1] * 100.0 for m in methods]

    fig, ax = plt.subplots(figsize=(8.4, 5.1))

    # Keep Matplotlib's original/default boxplot colours.  The presentation
    # changes below affect only line weight, spacing, and typography.
    ax.boxplot(
        data,
        labels=labels,
        showmeans=True,
        widths=0.52,
        boxprops=dict(linewidth=1.15),
        whiskerprops=dict(linewidth=1.05),
        capprops=dict(linewidth=1.05),
        medianprops=dict(linewidth=1.8),
    )

    # Overlay the individual repeated-holdout values.  No explicit colour is
    # supplied, so the points retain Matplotlib's original colour cycle.
    rng = np.random.default_rng(12345)
    for i, vals in enumerate(data, start=1):
        jitter = rng.normal(0.0, 0.035, size=len(vals))
        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            s=24,
            alpha=0.72,
            edgecolor="white",
            linewidth=0.55,
            zorder=3,
        )

    ax.set_ylabel("Holdout accuracy (%)", fontsize=11)
    ax.tick_params(axis="both", labelsize=10, width=0.8)

    # Caption supplies the figure title in the manuscript.
    ax.grid(
        axis="y",
        linestyle=(0, (4, 3)),
        linewidth=0.7,
        color="#B8B8B8",
        alpha=0.45,
        zorder=0,
    )
    ax.grid(axis="x", visible=False)

    # Cleaner, more open manuscript style.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    fig.tight_layout()
    save_figure(fig, outdir, "fig_holdout_accuracy_distribution")


def plot_regime_robustness(test_df, bootstrap_df, outdir):
    metrics = [
        "accuracy",
        "balanced_accuracy",
        "cp_f1",
    ]
    metric_labels = [
        "Accuracy",
        "Balanced accuracy",
        "CP F1",
    ]

    rows = []

    for regime, display in [
        ("steady_jagt_only", "JAGT-only"),
        ("all_timeseries", "All-series"),
    ]:
        for metric, metric_label in zip(
            metrics,
            metric_labels,
        ):
            b = bootstrap_df[
                (bootstrap_df["regime"] == regime)
                & (
                    bootstrap_df["bootstrap_level"]
                    == "stratified_series"
                )
                & (bootstrap_df["metric"] == metric)
            ].iloc[0]

            rows.append(
                {
                    "regime": display,
                    "metric": metric_label,
                    "estimate": b["estimate"] * 100.0,
                    "lo": b["ci_low"] * 100.0,
                    "hi": b["ci_high"] * 100.0,
                }
            )

    r = pd.DataFrame(rows)

    fig, ax = plt.subplots(
        figsize=(7.6, 4.6)
    )

    x = np.arange(len(metrics))
    offset = 0.09

    # Publication-style colours.
    jagt_color = "#4C78A8"
    all_color = "#8E5EA2"
    connector_color = "#C7C7C7"

    jagt = (
        r[r["regime"] == "JAGT-only"]
        .set_index("metric")
        .loc[metric_labels]
    )

    all_series = (
        r[r["regime"] == "All-series"]
        .set_index("metric")
        .loc[metric_labels]
    )

    jagt_est = jagt["estimate"].to_numpy()
    jagt_lo = jagt["lo"].to_numpy()
    jagt_hi = jagt["hi"].to_numpy()

    all_est = all_series["estimate"].to_numpy()
    all_lo = all_series["lo"].to_numpy()
    all_hi = all_series["hi"].to_numpy()

    # Subtle connectors emphasise how similar the two regimes are.
    for xi, y1, y2 in zip(
        x,
        jagt_est,
        all_est,
    ):
        ax.plot(
            [xi - offset, xi + offset],
            [y1, y2],
            color=connector_color,
            linewidth=1.4,
            zorder=1,
        )

    # JAGT-only: filled blue circles.
    ax.errorbar(
        x - offset,
        jagt_est,
        yerr=np.vstack(
            [
                jagt_est - jagt_lo,
                jagt_hi - jagt_est,
            ]
        ),
        fmt="o",
        markersize=7.5,
        markerfacecolor=jagt_color,
        markeredgecolor="white",
        markeredgewidth=0.8,
        color=jagt_color,
        ecolor=jagt_color,
        elinewidth=1.5,
        capsize=4,
        capthick=1.3,
        label="JAGT-only clustering",
        zorder=3,
    )

    # All-series: hollow violet circles.
    ax.errorbar(
        x + offset,
        all_est,
        yerr=np.vstack(
            [
                all_est - all_lo,
                all_hi - all_est,
            ]
        ),
        fmt="o",
        markersize=9.0,
        markerfacecolor="white",
        markeredgecolor=all_color,
        markeredgewidth=1.8,
        color=all_color,
        ecolor=all_color,
        elinewidth=1.5,
        capsize=4,
        capthick=1.3,
        label="All-series clustering",
        zorder=4,
    )

    # Place labels beyond the confidence-interval whiskers.
    label_pad = 1.6

    # JAGT-only labels: above the upper whisker.
    for xi, val, hi in zip(
        x - offset,
        jagt_est,
        jagt_hi,
    ):
        ax.text(
            xi,
            hi + label_pad,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            color=jagt_color,
            fontweight="medium",
        )

    # All-series labels: below the lower whisker.
    for xi, val, lo in zip(
        x + offset,
        all_est,
        all_lo,
    ):
        ax.text(
            xi,
            lo - label_pad,
            f"{val:.1f}",
            ha="center",
            va="top",
            fontsize=8.4,
            color=all_color,
            fontweight="medium",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        metric_labels,
        fontsize=10,
    )

    ax.set_ylabel(
        "Performance (%)",
        fontsize=10,
    )

    # Point/interval plot does not need a zero baseline.
    # Determine a clean range from both CIs and label positions.
    lowest = min(
        jagt_lo.min(),
        all_lo.min(),
    )
    highest = max(
        jagt_hi.max(),
        all_hi.max(),
    )

    ymin = max(
        0,
        5 * np.floor(
            (lowest - label_pad - 3) / 5
        ),
    )
    ymax = min(
        100,
        5 * np.ceil(
            (highest + label_pad + 3) / 5
        ),
    )

    ax.set_ylim(
        ymin,
        ymax,
    )

    # Light horizontal guide lines only.
    ax.grid(
        axis="y",
        color="#D9D9D9",
        linewidth=0.7,
        alpha=0.55,
    )
    ax.grid(
        False,
        axis="x",
    )

    # Cleaner publication-style frame.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    ax.tick_params(
        axis="both",
        labelsize=9.5,
        width=0.8,
    )

    # No plot title; manuscript caption provides it.
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=8.8,
        handletextpad=0.5,
        columnspacing=1.5,
    )

    fig.tight_layout()

    save_figure(
        fig,
        outdir,
        "fig_regime_robustness",
    )


# ---------------------------------------------------------------------------
# LaTeX output
# ---------------------------------------------------------------------------

def write_latex_results(test_df, bootstrap_df, regime_cmp, outpath):
    jagt = test_df[test_df["regime"] == "steady_jagt_only"].iloc[0]

    boot_series = bootstrap_df[
        (bootstrap_df["regime"] == "steady_jagt_only")
        & (bootstrap_df["bootstrap_level"] == "stratified_series")
    ].set_index("metric")

    boot_project = bootstrap_df[
        (bootstrap_df["regime"] == "steady_jagt_only")
        & (bootstrap_df["bootstrap_level"] == "project_cluster")
    ].set_index("metric")

    gain = boot_series.loc["accuracy_gain_vs_always_kb"]
    gain_proj = boot_project.loc["accuracy_gain_vs_always_kb"]

    lines = []
    lines.append("% Auto-generated by ssd_statistical_validation.py")
    lines.append("% Primary inferential unit: unique JAGT time series.")
    lines.append("")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Statistical validation of the steady-JAGT-only hybrid recommender.}")
    lines.append(r"\label{tab:statistical_validation}")
    lines.append(r"\begin{tabular}{lrr}")
    lines.append(r"\toprule")
    lines.append(r"Quantity & Estimate & 95\% CI / $p$-value \\")
    lines.append(r"\midrule")
    lines.append(
        f"Unique-series accuracy & {100*jagt['accuracy']:.2f}\\% & "
        f"[{100*jagt['accuracy_exact_ci_low']:.2f}, {100*jagt['accuracy_exact_ci_high']:.2f}]\\% \\\\"
    )
    lines.append(
        f"Always-KB accuracy & {100*jagt['always_kb_accuracy']:.2f}\\% & "
        f"[{100*jagt['always_kb_exact_ci_low']:.2f}, {100*jagt['always_kb_exact_ci_high']:.2f}]\\% \\\\"
    )
    lines.append(
        f"Gain over always-KB & {100*jagt['accuracy_gain_vs_always_kb']:.2f} pp & "
        f"[{100*gain['ci_low']:.2f}, {100*gain['ci_high']:.2f}] pp \\\\"
    )
    lines.append(
        f"Project-bootstrap gain & {100*jagt['accuracy_gain_vs_always_kb']:.2f} pp & "
        f"[{100*gain_proj['ci_low']:.2f}, {100*gain_proj['ci_high']:.2f}] pp \\\\"
    )
    lines.append(
        f"McNemar exact test & $b={int(jagt['mcnemar_hybrid_only_correct_b'])}$, "
        f"$c={int(jagt['mcnemar_always_kb_only_correct_c'])}$ & "
        f"$p={jagt['mcnemar_exact_p_two_sided']:.3e}$ \\\\"
    )
    lines.append(
        f"Matched-pairs odds ratio & {jagt['matched_pairs_odds_ratio']:.2f} & "
        f"[{jagt['matched_pairs_odds_ratio_ci_low']:.2f}, "
        f"{jagt['matched_pairs_odds_ratio_ci_high']:.2f}] \\\\"
    )
    lines.append(
        f"Exact binomial vs 50/50 & {100*jagt['accuracy']:.2f}\\% & "
        f"$p={jagt['binomial_vs_50_50_p_one_sided']:.3e}$ \\\\"
    )
    lines.append(
        f"Exact binomial vs prevalence-random & "
        f"{100*jagt['prevalence_random_expected_accuracy']:.2f}\\% null & "
        f"$p={jagt['binomial_vs_prevalence_random_p_one_sided']:.3e}$ \\\\"
    )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")
    lines.append(
        "% Regime agreement: "
        f"{100*regime_cmp['agreement_rate']:.2f}% identical predictions; "
        f"Cohen's kappa={regime_cmp['cohens_kappa']:.4f}; "
        f"McNemar p={regime_cmp['mcnemar_exact_p_two_sided']:.6g}."
    )

    outpath.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Replication-package configuration and automatic input discovery
# ---------------------------------------------------------------------------
#
# This script is intended to live in:
#
#   steady-state/analysis-v2/classes_detection/
#
# It takes NO command-line parameters.
#
# The recommender outputs are discovered automatically in:
#
#   ./tsfresh_targeted_clustering_results_aligned/
#       HYBRID_CLUSTER_SIGNATURE_SSD_RECOMMENDATION/
#
# The clustering-configuration portion of each filename is intentionally not
# hard-coded. Files are identified from:
#
#   regime token:
#       steady_jagt_only
#       all_timeseries
#
#   stable suffix:
#       hybrid_best_unique_series_predictions.csv
#       hybrid_metrics_all_splits.csv
#
# If more than one file matches a required category, the script stops rather
# than silently selecting one, because that would make the replication
# analysis ambiguous.
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = (
    BASE_DIR
    / "tsfresh_targeted_clustering_results_aligned"
    / "HYBRID_CLUSTER_SIGNATURE_SSD_RECOMMENDATION"
)

OUTPUT_DIR = BASE_DIR / "statistical_validation"

N_BOOTSTRAP = 50000
RANDOM_SEED = 42


def find_result_file(regime, suffix):
    """Return the unique CSV matching a regime token and stable suffix."""
    if not RESULTS_DIR.is_dir():
        raise FileNotFoundError(
            "\nExpected recommender result directory does not exist:\n"
            f"  {RESULTS_DIR}\n"
        )

    matches = sorted(
        p for p in RESULTS_DIR.glob("*.csv")
        if regime in p.name and p.name.endswith(suffix)
    )

    if not matches:
        raise FileNotFoundError(
            "\nCould not find a required recommender output.\n"
            f"  regime : {regime}\n"
            f"  suffix : {suffix}\n"
            f"  folder : {RESULTS_DIR}\n"
        )

    if len(matches) > 1:
        match_list = "\n".join(f"  - {p.name}" for p in matches)
        raise RuntimeError(
            "\nAmbiguous recommender outputs: more than one file matches.\n"
            f"  regime : {regime}\n"
            f"  suffix : {suffix}\n"
            f"{match_list}\n\n"
            "Keep only the intended result file for this category, or adjust "
            "find_result_file() to make the rule more specific.\n"
        )

    return matches[0]


def discover_input_files():
    """Discover the four required CSV inputs automatically."""
    files = {
        "jagt_pred": find_result_file(
            "steady_jagt_only",
            "hybrid_best_unique_series_predictions.csv",
        ),
        "jagt_metrics": find_result_file(
            "steady_jagt_only",
            "hybrid_metrics_all_splits.csv",
        ),
        "all_pred": find_result_file(
            "all_timeseries",
            "hybrid_best_unique_series_predictions.csv",
        ),
        "all_metrics": find_result_file(
            "all_timeseries",
            "hybrid_metrics_all_splits.csv",
        ),
    }

    print("\nAutomatically detected input files:")
    print("-" * 80)
    for label, path in files.items():
        print(f"{label:14s}: {path.name}")
    print("-" * 80)

    return files


def main():
    detected = discover_input_files()

    outdir = OUTPUT_DIR
    outdir.mkdir(parents=True, exist_ok=True)

    jagt_pred = pd.read_csv(detected["jagt_pred"])
    all_pred = pd.read_csv(detected["all_pred"])
    jagt_metrics = pd.read_csv(detected["jagt_metrics"])
    all_metrics = pd.read_csv(detected["all_metrics"])

    ensure_prediction_columns(jagt_pred, "steady_jagt_only")
    ensure_prediction_columns(all_pred, "all_timeseries")
    ensure_metrics_columns(jagt_metrics, "steady_jagt_only metrics")
    ensure_metrics_columns(all_metrics, "all_timeseries metrics")

    if set(jagt_pred["key"]) != set(all_pred["key"]):
        raise ValueError(
            "The two unique-series prediction files do not contain the same "
            "series keys."
        )

    print("\nSSD STATISTICAL VALIDATION")
    print("=" * 80)
    print(f"Bootstrap replicates : {N_BOOTSTRAP:,}")
    print(f"Random seed          : {RANDOM_SEED}")
    print(f"Output directory     : {outdir}")
    print("=" * 80)

    # -----------------------------------------------------------------------
    # Exact tests and effect sizes for both regimes
    # -----------------------------------------------------------------------
    test_rows = [
        analyze_regime(jagt_pred, "steady_jagt_only"),
        analyze_regime(all_pred, "all_timeseries"),
    ]
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(outdir / "statistical_test_summary.csv", index=False)

    # -----------------------------------------------------------------------
    # Bootstrap uncertainty for both regimes
    # -----------------------------------------------------------------------
    bootstrap_rows = []
    raw_bootstrap = {}

    for i, (regime, df) in enumerate([
        ("steady_jagt_only", jagt_pred),
        ("all_timeseries", all_pred),
    ]):
        observed = observed_metric_dict(df)

        strat = stratified_series_bootstrap(
            df,
            n_resamples=N_BOOTSTRAP,
            seed=RANDOM_SEED + i * 1000,
        )
        raw_bootstrap[(regime, "stratified_series")] = strat
        bootstrap_rows.extend(
            summarize_bootstrap_samples(
                strat,
                observed,
                regime,
                "stratified_series",
            )
        )

        proj, project_names = project_cluster_bootstrap(
            df,
            n_resamples=N_BOOTSTRAP,
            seed=RANDOM_SEED + i * 1000 + 101,
        )
        raw_bootstrap[(regime, "project_cluster")] = proj
        bootstrap_rows.extend(
            summarize_bootstrap_samples(
                proj,
                observed,
                regime,
                "project_cluster",
            )
        )

        print(
            f"{regime}: project-cluster bootstrap uses "
            f"{len(project_names)} project clusters."
        )

    bootstrap_df = pd.DataFrame(bootstrap_rows)
    bootstrap_df.to_csv(outdir / "bootstrap_metric_summary.csv", index=False)

    # -----------------------------------------------------------------------
    # Direct comparison of clustering regimes
    # -----------------------------------------------------------------------
    regime_cmp = compare_regimes(jagt_pred, all_pred)
    pd.DataFrame([regime_cmp]).to_csv(
        outdir / "regime_comparison_summary.csv",
        index=False,
    )

    # -----------------------------------------------------------------------
    # Repeated-holdout descriptive summaries
    # -----------------------------------------------------------------------
    holdout_df = pd.concat(
        [
            holdout_summary(jagt_metrics, "steady_jagt_only"),
            holdout_summary(all_metrics, "all_timeseries"),
        ],
        ignore_index=True,
    )
    holdout_df.to_csv(outdir / "holdout_summary.csv", index=False)

    # -----------------------------------------------------------------------
    # Manuscript-ready LaTeX table
    # -----------------------------------------------------------------------
    write_latex_results(
        test_df,
        bootstrap_df,
        regime_cmp,
        outdir / "statistical_results.tex",
    )

    # -----------------------------------------------------------------------
    # Publication figures
    # -----------------------------------------------------------------------
    jagt_test = test_df[test_df["regime"] == "steady_jagt_only"].iloc[0]

    plot_accuracy_overview(test_df, bootstrap_df, outdir)

    plot_bootstrap_gain(
        raw_bootstrap[
            ("steady_jagt_only", "stratified_series")
        ]["accuracy_gain_vs_always_kb"],
        jagt_test["accuracy_gain_vs_always_kb"],
        outdir,
        "steady-JAGT-only",
    )

    plot_paired_outcomes(jagt_test, outdir)
    plot_confusion_matrix(jagt_pred, outdir)
    plot_bootstrap_metrics(bootstrap_df, outdir)
    plot_holdout_accuracy(jagt_metrics, outdir)
    plot_regime_robustness(test_df, bootstrap_df, outdir)

    # -----------------------------------------------------------------------
    # Comprehensive text report
    # -----------------------------------------------------------------------
    report = []
    report.append("SSD STATISTICAL VALIDATION -- COMPLETE RESULTS")
    report.append("=" * 80)
    report.append("")

    for regime in ["steady_jagt_only", "all_timeseries"]:
        row = test_df[test_df["regime"] == regime].iloc[0]

        boot_series = bootstrap_df[
            (bootstrap_df["regime"] == regime)
            & (bootstrap_df["bootstrap_level"] == "stratified_series")
        ].set_index("metric")

        boot_project = bootstrap_df[
            (bootstrap_df["regime"] == regime)
            & (bootstrap_df["bootstrap_level"] == "project_cluster")
        ].set_index("metric")

        report.append(regime.upper())
        report.append("-" * 80)
        report.append(
            f"N = {int(row['n'])} "
            f"(CP wins={int(row['n_cp'])}, KB wins={int(row['n_kb'])})"
        )
        report.append(
            f"Correct recommendations = "
            f"{int(row['correct'])}/{int(row['n'])}"
        )
        report.append(
            f"Accuracy = {100*row['accuracy']:.2f}% "
            f"(exact 95% CI "
            f"[{100*row['accuracy_exact_ci_low']:.2f}%, "
            f"{100*row['accuracy_exact_ci_high']:.2f}%])"
        )
        report.append(
            f"Balanced accuracy = {100*row['balanced_accuracy']:.2f}%"
        )
        report.append(
            f"CP precision = {100*row['cp_precision']:.2f}%"
        )
        report.append(
            f"CP recall = {100*row['cp_recall']:.2f}%"
        )
        report.append(
            f"CP F1 = {100*row['cp_f1']:.2f}%"
        )
        report.append(
            f"Always-KB accuracy = {100*row['always_kb_accuracy']:.2f}%"
        )
        report.append(
            f"Absolute gain over always-KB = "
            f"{100*row['accuracy_gain_vs_always_kb']:.2f} percentage points"
        )
        report.append(
            f"Expected accuracy of 50/50 random choice = "
            f"{100*row['random_50_50_expected_accuracy']:.2f}%"
        )
        report.append(
            f"Expected accuracy of prevalence-matched random choice = "
            f"{100*row['prevalence_random_expected_accuracy']:.2f}%"
        )
        report.append("")

        report.append("Exact hypothesis tests")
        report.append(
            f"  Binomial vs 50/50 random: "
            f"statistic={row['binomial_vs_50_50_statistic']:.6f}, "
            f"one-sided p={fmt_p(row['binomial_vs_50_50_p_one_sided'])}"
        )
        report.append(
            f"  Binomial vs prevalence-random: "
            f"statistic={row['binomial_vs_prevalence_random_statistic']:.6f}, "
            f"one-sided p="
            f"{fmt_p(row['binomial_vs_prevalence_random_p_one_sided'])}"
        )
        report.append(
            f"  McNemar exact vs always-KB: "
            f"b={int(row['mcnemar_hybrid_only_correct_b'])}, "
            f"c={int(row['mcnemar_always_kb_only_correct_c'])}, "
            f"discordant={int(row['mcnemar_discordant_total'])}, "
            f"two-sided p={fmt_p(row['mcnemar_exact_p_two_sided'])}, "
            f"one-sided p={fmt_p(row['mcnemar_exact_p_one_sided'])}"
        )
        report.append(
            f"  McNemar chi-square uncorrected: "
            f"chi2={row['mcnemar_chi2_uncorrected']:.6f}, "
            f"df=1, p={fmt_p(row['mcnemar_chi2_uncorrected_p'])}"
        )
        report.append(
            f"  McNemar chi-square continuity-corrected: "
            f"chi2={row['mcnemar_chi2_corrected']:.6f}, "
            f"df=1, p={fmt_p(row['mcnemar_chi2_corrected_p'])}"
        )
        report.append(
            f"  Matched-pairs odds ratio = "
            f"{row['matched_pairs_odds_ratio']:.4f} "
            f"(exact 95% CI "
            f"[{row['matched_pairs_odds_ratio_ci_low']:.4f}, "
            f"{row['matched_pairs_odds_ratio_ci_high']:.4f}])"
        )
        report.append("")

        report.append(
            f"Stratified paired bootstrap ({N_BOOTSTRAP:,} resamples)"
        )
        for metric in [
            "accuracy",
            "balanced_accuracy",
            "cp_precision",
            "cp_recall",
            "cp_f1",
            "accuracy_gain_vs_always_kb",
        ]:
            b = boot_series.loc[metric]
            if metric == "accuracy_gain_vs_always_kb":
                report.append(
                    f"  {metric}: {100*b['estimate']:.2f} pp; "
                    f"95% CI [{100*b['ci_low']:.2f}, "
                    f"{100*b['ci_high']:.2f}] pp; "
                    f"bootstrap SD={100*b['bootstrap_sd']:.2f} pp"
                )
            else:
                report.append(
                    f"  {metric}: {100*b['estimate']:.2f}%; "
                    f"95% CI [{100*b['ci_low']:.2f}%, "
                    f"{100*b['ci_high']:.2f}%]; "
                    f"bootstrap SD={100*b['bootstrap_sd']:.2f} pp"
                )
        report.append("")

        report.append(
            f"Project-cluster bootstrap ({N_BOOTSTRAP:,} resamples)"
        )
        for metric in [
            "accuracy",
            "balanced_accuracy",
            "cp_precision",
            "cp_recall",
            "cp_f1",
            "accuracy_gain_vs_always_kb",
        ]:
            b = boot_project.loc[metric]
            if metric == "accuracy_gain_vs_always_kb":
                report.append(
                    f"  {metric}: {100*b['estimate']:.2f} pp; "
                    f"95% CI [{100*b['ci_low']:.2f}, "
                    f"{100*b['ci_high']:.2f}] pp; "
                    f"bootstrap SD={100*b['bootstrap_sd']:.2f} pp"
                )
            else:
                report.append(
                    f"  {metric}: {100*b['estimate']:.2f}%; "
                    f"95% CI [{100*b['ci_low']:.2f}%, "
                    f"{100*b['ci_high']:.2f}%]; "
                    f"bootstrap SD={100*b['bootstrap_sd']:.2f} pp"
                )

        report.append("")
        report.append("")

    report.append("DIRECT COMPARISON OF CLUSTERING REGIMES")
    report.append("-" * 80)
    report.append(
        f"Identical final predictions = "
        f"{int(regime_cmp['same_predictions'])}/{int(regime_cmp['n'])} "
        f"({100*regime_cmp['agreement_rate']:.2f}%)"
    )
    report.append(
        f"Prediction disagreements = "
        f"{int(regime_cmp['prediction_disagreements'])}"
    )
    report.append(
        f"Cohen's kappa = {regime_cmp['cohens_kappa']:.6f}"
    )
    report.append(
        f"JAGT-only correct / all-series wrong = "
        f"{int(regime_cmp['jagt_only_correct_all_wrong'])}"
    )
    report.append(
        f"All-series correct / JAGT-only wrong = "
        f"{int(regime_cmp['all_timeseries_correct_jagt_wrong'])}"
    )
    report.append(
        f"Exact McNemar p = "
        f"{fmt_p(regime_cmp['mcnemar_exact_p_two_sided'])}"
    )
    report.append("")
    report.append("")

    report.append("REPEATED HOLDOUT DESCRIPTIVE SUMMARY")
    report.append("-" * 80)
    report.append(
        "The 20 repeated 70/30 holdout splits overlap. Therefore, split-level "
        "values are summarized descriptively and are not treated as 20 "
        "independent observations for hypothesis testing."
    )
    report.append("")

    for regime in ["steady_jagt_only", "all_timeseries"]:
        report.append(regime)
        hs = holdout_df[holdout_df["regime"] == regime]

        for method in [
            "Random 50/50",
            "Random prevalence",
            "Always KB-KSSD",
            "Hybrid recommender",
        ]:
            hrow = hs[
                (hs["method"] == method)
                & (hs["metric"] == "accuracy")
            ].iloc[0]

            report.append(
                f"  {method}: "
                f"mean accuracy={100*hrow['mean']:.2f}%, "
                f"SD={100*hrow['sd']:.2f} pp, "
                f"median={100*hrow['median']:.2f}%, "
                f"range=[{100*hrow['min']:.2f}%, "
                f"{100*hrow['max']:.2f}%]"
            )

        report.append("")

    report.append("NOTE")
    report.append("-" * 80)
    report.append(
        "The repeated holdout splits overlap and therefore are not treated "
        "as independent experimental units for inferential testing. Exact "
        "tests use the aggregated unique-series decisions, while bootstrap "
        "analyses quantify uncertainty at the series and project levels."
    )

    report_text = "\n".join(report)

    (outdir / "statistical_validation_report.txt").write_text(
        report_text,
        encoding="utf-8",
    )

    print("\n" + report_text)
    print("\n" + "=" * 80)
    print(f"All outputs saved in: {outdir.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
