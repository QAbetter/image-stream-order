"""Independent schedule-paired analysis. Does not import the policy implementation.

Run from any directory: python scripts/analyze.py --split test
All saved rates are fractions. Figures and the reading note use percentage points.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[1]
PAIR = ["dataset", "seed", "split", "order", "score", "target", "method"]
STREAM = PAIR + ["schedule"]
METRICS = ["local_gap", "global_gap", "cancellation", "coverage", "signed_gap",
           "risk", "wrong_admission_rate", "onset_gap", "steady_gap", "full_error"]
CELLS = ["both", "neither", "blocked_only", "interleaved_only"]
ERRORS = [f"errors_{c}" for c in CELLS]
FLIP_METRICS = ["flip_rate", "jaccard", "signed_change", "absolute_change",
                "wrong_change", "volume", "reallocation", "blocked_only_rate",
                "interleaved_only_rate", "error_rate_blocked_only",
                "error_rate_interleaved_only"]
METHODS = ["fixed", "lag1", "lag4", "ew", "sgd", "scan"]
NAMES = ["Fixed", "Lag-1", "Lag-4", "EW", "SGD", "Scan"]
SCHEDULES = ["blocked", "interleaved"]
ALPHA, FAMILY = 0.05, 4


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, reason):
    if not np.all(condition):
        raise ValueError(reason)


def check_equal(actual, expected, name):
    ok = np.isclose(actual, expected, equal_nan=True, rtol=0, atol=2e-10)
    require(ok, f"{name}: {np.size(ok) - np.count_nonzero(ok)} mismatches")


def check_counts(d, columns):
    for c in columns:
        require(np.isfinite(d[c]) & (d[c] >= 0) & (d[c] % 1 == 0),
                f"non-integer or negative counts: {c}")


def validate_summary(d, cfg, split):
    """Require the full registered design and check every count/rate identity."""
    design = dict(dataset=cfg["datasets"], seed=cfg["seeds"], split=[split],
                  order=range(cfg["orders"]), schedule=cfg["schedule"],
                  score=cfg["scores"], target=cfg["targets"],
                  method=cfg["primary"] + cfg["ablation"])
    for field, values in design.items():
        require(set(d[field]) == set(values), f"unexpected levels in {field}")
    require(not d.duplicated(STREAM).any(), "duplicate stream")
    require(len(d) == np.prod([len(v) for v in design.values()]), "incomplete design")
    blocks = len(cfg["conditions"]) * cfg["episode_blocks"] * cfg["split_sweeps"][split]
    require((d.block_size == cfg["block_size"]) & (d.n_blocks == blocks) &
            (d.n == cfg["block_size"] * blocks), "stream size inconsistent with design")
    check_counts(d, ["accepted", "accepted_errors", "all_errors"])
    require((d.accepted_errors <= d.accepted) & (d.accepted <= d.n) &
            (d.accepted_errors <= d.all_errors) & (d.all_errors <= d.n) &
            (d.all_errors - d.accepted_errors <= d.n - d.accepted), "inconsistent error counts")
    check_equal(d.coverage, d.accepted / d.n, "coverage")
    check_equal(d.risk, d.accepted_errors / d.accepted.where(d.accepted > 0), "selective risk")
    check_equal(d.wrong_admission_rate, d.accepted_errors / d.n, "errors per arrival")
    check_equal(d.signed_gap, d.coverage - d.target, "signed gap")
    check_equal(d.global_gap, abs(d.signed_gap), "global gap")
    check_equal(d.cancellation, d.local_gap - d.global_gap, "cancellation")
    require((d.cancellation >= -2e-10) & (d.local_gap <= 1), "triangle inequality failed")
    for field in ["onset_gap", "steady_gap"]:
        require(d.loc[d.schedule == "interleaved", field].isna(), "undefined onset clock")
        require(d.loc[d.schedule == "blocked", field].between(0, 1), "missing episode summary")
    # All methods and orders see the same set of labeled examples and model outputs.
    require(d.groupby(["dataset", "seed"]).all_errors.nunique() == 1, "unmatched classifier errors")
    fixed = d[d.method == "fixed"].groupby(["dataset", "seed", "score", "target"])
    for field in ["accepted", "accepted_errors"]:
        require(fixed[field].nunique() == 1, f"fixed cutoff not invariant: {field}")
    check_equal(d[d.method.isin(["random", "oracle"])].local_gap, 0, "exact quota controls")
    d["full_error"] = d.all_errors / d.n


def validate_pairs(d, f):
    """Cross-check both schedules against ID-matched 2x2 outcomes and errors."""
    require(not f.duplicated(PAIR).any(), "duplicate pair")
    require(len(d) == 2 * len(f), "missing pairs")
    check_counts(f, ["n", *CELLS, *ERRORS])
    check_equal(f[CELLS].sum(axis=1), f.n, "paired population")
    for cell in CELLS:
        require(f[f"errors_{cell}"] <= f[cell], f"more errors than items: {cell}")
    idx = pd.MultiIndex.from_frame(f[PAIR])
    for schedule in SCHEDULES:
        side = d[d.schedule == schedule].set_index(PAIR).reindex(idx).reset_index()
        only = schedule + "_only"
        check_equal(side.n, f.n, f"{schedule} population")
        check_equal(side.accepted, f.both + f[only], f"{schedule} accepted")
        check_equal(side.accepted_errors, f.errors_both + f["errors_" + only], f"{schedule} errors")
        check_equal(side.all_errors, f[ERRORS].sum(axis=1), f"{schedule} total errors")
    check_equal(f.flip_rate, (f.blocked_only + f.interleaved_only) / f.n, "flips")
    union = f.n - f.neither
    check_equal(f.jaccard, f.both / union.where(union > 0), "Jaccard index")
    require(f.loc[f.method == "fixed", "flip_rate"] == 0, "fixed policy flipped")
    f["signed_change"] = (f.blocked_only - f.interleaved_only) / f.n
    f["absolute_change"] = abs(f.signed_change)
    f["wrong_change"] = (f.errors_blocked_only - f.errors_interleaved_only) / f.n
    f["volume"] = f[ERRORS].sum(axis=1) / f.n * f.signed_change
    f["reallocation"] = f.wrong_change - f.volume
    for side in SCHEDULES:
        name = side + "_only"
        f[name + "_rate"] = f[name] / f.n
        f["error_rate_" + name] = f["errors_" + name] / f[name].where(f[name] > 0)
    require(f.absolute_change <= f.flip_rate + 2e-10, "absolute change exceeds flip rate")


def summarize(x, keys, metrics, counts):
    """Equal-weight stream means, plus spread of descriptive fit-index summaries.

    A stratum with no valid risk is left blank. Intermediate quantities that
    can be missing use all defined streams; counts of defined rows accompany them.
    """
    g = x.groupby(keys, observed=True, sort=True)
    mean = g[metrics].mean().add_suffix("_mean")
    if "seed" not in keys:
        fit = x.groupby([*keys, "seed"], observed=True)[metrics].mean()
        spread = fit.groupby(level=keys).std(ddof=1).add_suffix("_sd")
        mean = mean.join(spread)
    counts = g[counts].sum().add_suffix("_total")
    valid = g[metrics].count().add_suffix("_defined")
    return pd.concat([mean, g.size().rename("n_streams"), counts, valid], axis=1).reset_index()


def mc_contrast(values):
    """Bonferroni t Monte Carlo interval for one finite-benchmark mean."""
    a = np.asarray(values, dtype=float)
    require(a.ndim == 1 and len(a) >= 2 and np.isfinite(a).all(), "invalid order draws")
    n = len(a)
    mu, sd = a.mean(), a.std(ddof=1)
    se = sd / np.sqrt(n)
    loo = (a.sum() - a) / (n - 1)
    critical = student.ppf(1 - ALPHA / (2 * FAMILY), df=n - 1)
    if np.ptp(a) == 0 or se == 0:
        lo = hi = p = np.nan
    else:
        lo, hi = mu - critical * se, mu + critical * se
        p = min(1.0, 2 * FAMILY * student.sf(abs(mu / se), df=n - 1))
    return dict(n_orders=n, mean=mu, sd_order=sd, mc_se=se, lo=lo, hi=hi,
                p_bonferroni=p, minimum=a.min(), maximum=a.max(), loo_min=loo.min(),
                loo_max=loo.max(), negative_orders=int((a < 0).sum()),
                zero_orders=int((a == 0).sum()), t_critical=critical,
                n_abs_z_above_3=int((abs(a - mu) > 3 * sd).sum()) if np.ptp(a) else 0)


def comparisons(d):
    """All paired comparisons are formed *before* averaging within order."""
    paired = d[d.method.isin(["scan", "lag1", "lag4"])].pivot(
        index=[k for k in STREAM if k != "method"], columns="method", values="local_gap")
    require(np.isfinite(paired).all().all(), "missing paired local error")
    rows, stream_deltas = [], []
    for schedule in SCHEDULES:
        p = paired.xs(schedule, level="schedule")
        for baseline in ["lag1", "lag4"]:
            delta = (p["scan"] - p[baseline]).rename("delta").reset_index()
            values = delta.groupby("order").delta.mean()
            key = dict(schedule=schedule, method="scan", baseline=baseline)
            rows.append({**key, **mc_contrast(values.to_numpy())})
            stream_deltas.append(delta.assign(**key))
    require(len(rows) == FAMILY, "primary family size changed")
    delta = pd.concat(stream_deltas, ignore_index=True)
    draws = delta.groupby(["schedule", "method", "baseline", "order"]).delta.agg(
        delta="mean", n_cells="size").reset_index()
    return pd.DataFrame(rows), draws, delta


def make_figures(main, comp, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    out.mkdir(parents=True, exist_ok=True)
    ink, blue, orange, grey = "#192E43", "#165B88", "#AB451B", "#9FAFBE"
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans",
                         "axes.labelsize": 8, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42,
                         "axes.spines.left": False, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.edgecolor": grey, "axes.linewidth": .6,
                         "xtick.major.size": 2, "ytick.major.size": 0})
    metadata = dict(CreationDate=None, ModDate=None)
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.10))
    fig.subplots_adjust(left=.093, right=.983, wspace=.33, top=.78, bottom=.23)
    g = main[main.method.isin(METHODS)].copy()
    xmax = max(g.local_gap_mean) * 100
    y = np.arange(len(METHODS))[::-1]
    for ax, schedule, letter in zip(axes, SCHEDULES, "ab"):
        x = g[g.schedule == schedule].set_index("method").loc[METHODS]
        local, glob = x.local_gap_mean * 100, x.global_gap_mean * 100
        ax.set_title(f"({letter})  {schedule.title()}", loc="left", pad=3,
                     fontsize=8.4, fontweight="bold")
        ax.hlines(y, glob, local, color=grey, lw=1.2)
        ax.scatter(glob, y, marker="s", color="white", edgecolors=blue, s=30,
                   linewidths=1.1, zorder=3)
        ax.scatter(local, y, marker="o", color=orange, s=20, zorder=4)
        ax.set_yticks(y, NAMES)
        ax.set_ylim(-.57, y[0] + .57)
        ax.set_xlim(-xmax * .027, xmax * 1.045)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.grid(axis="x", color="#DDE5EC", linewidth=.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("Absolute coverage error (pp)", labelpad=3)
    handles = [Line2D([], [], marker="s", markerfacecolor="white", markeredgecolor=blue,
                      markeredgewidth=1.1, markersize=4.8, ls="", label="Whole stream"),
               Line2D([], [], marker="o", color=orange, markersize=4.8, ls="",
                      label="Mean over 50-image blocks")]
    fig.legend(handles=handles, ncol=2, loc="upper center", borderaxespad=.15,
               frameon=False, handletextpad=.25)
    fig.savefig(out / "local_vs_global.pdf", metadata=metadata)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.25, 1.75))
    fig.subplots_adjust(left=.37, right=.84, bottom=.265, top=.95)
    y = [3.3, 2.3, .9, -.1]
    lo = min(0, comp.lo.min(), comp["mean"].min()) * 100
    hi = max(0, comp.hi.max(), comp["mean"].max()) * 100
    span = max(.02, hi - lo)
    ax.set_xlim(lo - span * .08, hi + span * .08)
    ax.set_ylim(-.68, 3.87)
    ax.axvline(0, color=ink, linewidth=.8, ls=(0, (3, 2)))
    ax.axhline(1.6, color="#DDE5EC", linewidth=.7, zorder=-2)
    labels = []
    for a, record in zip(y, comp.itertuples()):
        color = blue if record.schedule == "blocked" else orange
        labels.append(f"{record.schedule.title()} / Lag-{record.baseline[-1]}")
        v = record.mean * 100
        if np.isfinite(record.lo):
            ax.hlines(a, record.lo * 100, record.hi * 100, color=color, linewidth=1.7)
            ax.vlines([record.lo * 100, record.hi * 100], a-.14, a+.14,
                      color=color, linewidth=.9)
        ax.scatter(v, a, marker="D" if record.schedule == "blocked" else "o",
                   color=color, s=13, zorder=3)
        ax.text(1.025, a, f"{v:+.2f}".replace("-", "−"), color=color,
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5)
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_xlabel("Scan minus reference (pp)", labelpad=3, fontsize=7.7)
    fig.savefig(out / "coverage_contrasts.pdf", metadata=metadata)
    plt.close(fig)


def controller_latency(path, split):
    raw = json.loads(path.read_text(encoding="utf-8"))
    spec = raw["benchmark"]
    require(raw["split"] == split, "wrong timing split")
    require(spec["repeats"] == 31 and spec["warmup"] == 5, "incomplete timing study")
    common = {k: spec[k] for k in ["dataset", "seed", "order", "score", "target", "schedule",
                                   "n_blocks", "block_size", "repeats", "warmup"]}
    rows = []
    for method in METHODS:
        record = spec["policies"][method]
        samples = np.array(record["replay_mean_us_per_block"])
        require(len(samples) == spec["repeats"] and np.isfinite(samples).all()
                and (samples > 0).all(), "invalid timing samples")
        check_equal(np.median(samples), record["median_us_per_block"], "timing median")
        rows.append(dict(method=method, **common, median_us_per_block=np.median(samples),
                         q25_us_per_block=np.quantile(samples, .25),
                         q75_us_per_block=np.quantile(samples, .75),
                         p95_us_per_block=np.quantile(samples, .95)))
    return pd.DataFrame(rows)


def reading_note(split, d, f, main, fs, comp, latency):
    heading = "Formal test" if split == "test" else "Development only"
    lines = [f"# {heading}: statistical reading", "",
             "Generated by scripts/analyze.py. All source CSVs use fractions. "
             "This note reports rates in percent, differences in percentage points (pp).",
             "", "## Scope and checks", "",
             f"{len(d):,} complete streams; {len(f):,} matched pairs. "
             f"{d.n.iloc[0]:,} unique image origins per stream; blocks of {d.block_size.iloc[0]}. "
             "The same finite examples and models are reused. These totals are workload counts, "
             "not the number of independent samples. Group means weight streams equally. "
             "Each fit-level SD is the sample SD across five means, one for each fitted seed index. "
             f"{int((d.accepted == 0).sum())} streams had no admissions. "
             "Risk is undefined in such streams; all defined denominators are reported in the CSVs.",
             "",
             "Every fixed cutoff has identical whole-stream accepted and error counts across all "
             "orders and both schedules, with zero per-ID flips. Local error may change because "
             "block composition changes. Counts, rates, the triangle inequality, exact-quota "
             "controls, and all eight paired count cells were checked against the two schedules.",
             "", "## Pre-specified contrasts", "",
             "Negative is smaller block error for Scan. Intervals and adjusted p-values concern "
             "Monte Carlo variation over 24 independent draws of order only, conditioning on "
             "these benchmark images, fixed view assignments and fitted models. Within-order "
             "paired differences are averaged across all 40 dataset × seed × score × target "
             "cells. Four two-sided Student intervals use a Bonferroni family target of 95%; "
             "this approximation does not quantify performance on new images or other domains.",
             "", "| Order | Reference | Scan − ref. (pp) | Interval (pp) | Adjusted p | "
             "Draw range (pp) | Leave-one-out mean range (pp) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in comp.itertuples():
        interval = f"[{100*r.lo:.3f}, {100*r.hi:.3f}]" if np.isfinite(r.lo) else "not estimable"
        p = f"{r.p_bonferroni:.3g}" if np.isfinite(r.p_bonferroni) else "not estimable"
        lines.append(f"| {r.schedule} | {r.baseline} | {100*r.mean:+.3f} | {interval} | "
                     f"{p} | [{100*r.minimum:.3f}, {100*r.maximum:.3f}] | "
                     f"[{100*r.loo_min:.3f}, {100*r.loo_max:.3f}] |")
    lines.extend(["", f"Order deltas exceeding three within-contrast SDs: "
                  f"{int(comp.n_abs_z_above_3.sum())} of {int(comp.n_orders.sum())}. "
                  "No draws removed. The observed range is a sensitivity check, "
                  "not an estimate of variation on a new dataset.",
                  "", "## Descriptive diagnostics", "",
                  "| Order | Policy | Block (pp) | Global (pp) | Coverage (%) | Risk (%) | "
                  "Wrong per 100 | Onset (pp) | Later (pp) |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    show = METHODS + ["random", "oracle"]
    for schedule in SCHEDULES:
        for r in main[main.schedule == schedule].set_index("method").loc[show].itertuples():
            onset = f"{100*r.onset_gap_mean:.2f}" if schedule == "blocked" else "—"
            later = f"{100*r.steady_gap_mean:.2f}" if schedule == "blocked" else "—"
            lines.append(f"| {schedule} | {r.Index} | {100*r.local_gap_mean:.2f} | "
                         f"{100*r.global_gap_mean:.2f} | {100*r.coverage_mean:.2f} | "
                         f"{100*r.risk_mean:.2f} | {100*r.wrong_admission_rate_mean:.2f} | "
                         f"{onset} | {later} |")
    lines.extend(["", "Onset excludes the first block of the entire stream. Later includes "
                  "positions 2–7 in each blocked episode. These summaries do not establish "
                  "time to convergence. Selective risks at different achieved coverages are "
                  "not matched-throughput safety comparisons. The quota controls do not use "
                  "a past-only confidence threshold: random admission uses preassigned "
                  "position ranks, and oracle uses all scores in the current block.",
                  "", "### Paired reallocation, blocked minus interleaved", "",
                  "| Policy | ID flips (%) | Mean signed coverage (pp) | Mean absolute coverage "
                  "change (pp) | Wrong per 100 change | Volume | Covariance |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for r in fs.set_index("method").loc[show].itertuples():
        lines.append(f"| {r.Index} | {100*r.flip_rate_mean:.3f} | {100*r.signed_change_mean:+.3f} "
                     f"| {100*r.absolute_change_mean:.3f} | {100*r.wrong_change_mean:+.3f} "
                     f"| {100*r.volume_mean:+.3f} | {100*r.reallocation_mean:+.3f} |")
    lines.extend(["", "Volume is the full stream's error rate times its signed admission "
                  "difference. The residual is population Cov(error, admission difference). "
                  "All terms are computed within each matched pair, then averaged. A large "
                  "flip fraction alone does not imply a large accuracy or welfare effect.",
                  "", "The main tables retain every ablation. See by_dataset.csv, by_seed.csv, "
                  "by_target.csv, by_score.csv, and strata.csv to inspect heterogeneity. "
                  "The formal analysis does not select a new setting from test outcomes.", ""])
    ref = latency.iloc[0]
    lines.extend(["## Controller-only timing", "",
                  f"{ref.dataset}, fit {ref.seed}, order {ref.order}, {ref.schedule}, {ref.score}, "
                  f"target {ref.target:.0%}. Each of {ref.repeats} samples after {ref.warmup} "
                  f"warm-up runs times one sequential CPU replay divided by its {ref.n_blocks} "
                  f"blocks. Excludes calibration, inference, data I/O, and metrics. This is not "
                  "the distribution of individual block latencies or end-to-end service latency.",
                  "", "| Policy | Median microseconds per block | Interquartile range |",
                  "|---|---:|---:|"])
    for r in latency.itertuples():
        lines.append(f"| {r.method} | {r.median_us_per_block:.2f} | "
                     f"[{r.q25_us_per_block:.2f}, {r.q75_us_per_block:.2f}] |")
    lines.append("")
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", choices=["val", "test"], default="test")
    cli.add_argument("--results", type=Path, default=ROOT / "results",
                     help="directory containing controller/, output is its analysis/ folder")
    cli.add_argument("--figures", type=Path, help="optional separate plot directory")
    args = cli.parse_args()
    results = args.results.resolve()
    split = args.split
    cfgpath = ROOT / "configs/controllers.json"
    cfg = json.loads(cfgpath.read_text(encoding="utf-8"))
    source = results / "controller" / split
    branch = "val" if split == "val" else ""
    out = results / "analysis" / branch
    base = ROOT if results == ROOT / "results" else results
    figures = (args.figures or base / "figures") / branch
    files = [source / "summary.csv", source / "paired.csv", source / "timing.json", cfgpath,
             ROOT / "research_logs/STATISTICAL_PLAN.md",
             ROOT / "research_logs/STATISTICAL_ADDENDUM.md", Path(__file__).resolve()]
    manifest = {(("controller/" + split + "/" + p.name) if p.parent == source
                 else p.relative_to(ROOT).as_posix()): sha(p) for p in files}
    d, f = (pd.read_csv(p) for p in files[:2])
    validate_summary(d, cfg, split)
    validate_pairs(d, f)
    comp, draws, delta = comparisons(d)
    require((comp.n_orders == 24).all() and (draws.n_cells == 40).all(),
            "frozen order or within-draw cell count changed")
    out.mkdir(parents=True, exist_ok=True)
    tables = {"comparisons": comp, "order_deltas": draws, "paired_deltas": delta,
              "controller_latency": controller_latency(files[2], split)}
    for name, group in [("main", []), ("by_dataset", ["dataset"]), ("by_score", ["score"]),
                        ("by_target", ["target"]), ("by_seed", ["seed"]),
                        ("strata", ["dataset", "target", "score"])]:
        tables[name] = summarize(d, [*group, "schedule", "method"], METRICS,
                                 ["n", "accepted", "all_errors", "accepted_errors"])
        flip_name = "flips" if not group else "flips_" + name
        tables[flip_name] = summarize(f, [*group, "method"], FLIP_METRICS, ["n", *CELLS, *ERRORS])
    note = reading_note(split, d, f, tables["main"], tables["flips"], comp, tables["controller_latency"])
    for name, content in tables.items():
        content.to_csv(out / f"{name}.csv", index=False, float_format="%.14g", lineterminator="\n")
    make_figures(tables["main"], comp, figures)
    (out / "READOUT.md").write_text(note, encoding="utf-8")
    diagnostics = {"split": split, "input_sha256": manifest, "stream_count": len(d),
                   "matched_pairs": len(f), "n_per_stream": int(d.n.iloc[0]),
                   "n_order_draws": cfg["orders"], "n_primary_contrasts": FAMILY,
                   "zero_admissions": int((d.accepted == 0).sum()),
                   "fixed_flips": int(f.loc[f.method == "fixed", "flip_rate"].sum()),
                   "min_cancellation": float(d.cancellation.min()),
                   "exceedances_3sd": int(comp.n_abs_z_above_3.sum()), "draws_excluded": 0,
                   "checks": "passed"}
    (out / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    print(note)


if __name__ == "__main__":
    main()
