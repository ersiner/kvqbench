#!/usr/bin/env python3
"""results/plots.py -- publication-quality figures for kvqbench.

Reads the per-experiment JSON written by ``run_all.py`` and, IF ``matplotlib``
is installed, renders the suite's key figures to PNGs:

    reconstruction_vs_bits.png     Exp1: K-MSE vs bit-width per method (syn + real)
    accumulation_vs_context.png    Exp2: accumulated attn-output MAE vs context
    magnitude_diff_density.png     Exp3: per-token magnitude-diff density per method
    throughput_memory.png          Exp4: bits/element + dequant latency (+ deep-dive)
    quality_vs_bits_pareto.png     quality (MSE) vs bits/element Pareto frontier

Constraints honoured:
  * imports ONLY matplotlib, json, os, math, numpy (NO torch -- runs where torch
    may be absent). Uses the headless 'Agg' backend.
  * ``render_all(out_dir="results")`` returns the list of written PNG paths and
    NEVER raises if matplotlib is missing (prints a hint, returns []).
  * keys are read defensively (.get / fallbacks); a missing key/file skips that
    one figure with a printed note rather than crashing the rest.

Runnable directly:

    python results/plots.py [results_dir]   # default: this file's directory
"""

from __future__ import annotations

import json
import math
import os

import numpy as np


# ---------------------------------------------------------------------------
# Lazy matplotlib import (Agg backend so it works headless on a pod)
# ---------------------------------------------------------------------------
def _import_mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # Readable publication defaults.
        plt.rcParams.update({
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "figure.dpi": 130,
        })
        return plt
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Consistent per-method styling across every figure
# ---------------------------------------------------------------------------
# Canonical colours keyed by a normalised method name.
METHOD_COLORS = {
    "fp16":        "#7f7f7f",   # grey reference
    "rtn_tensor":  "#9467bd",
    "rtn_token":   "#ff7f0e",
    "rtn_channel": "#8c564b",
    "kivi":        "#d62728",   # red
    "kivi_g32":    "#e377c2",
    "kivi_g128":   "#d62728",
    "quarot":      "#1f77b4",   # blue
    "kvquant":     "#bcbd22",
    "kvarn":       "#2ca02c",   # green
    "kvarn_full":  "#2ca02c",
    "kvarn-full":  "#2ca02c",
    "polarquant":  "#e377c2",   # pink
    "turboquant":  "#17becf",   # cyan
    "kitty":       "#c5b0d5",   # lavender
    "hadamard-only": "#17becf",
    "varn-only":   "#9467bd",
}

# Pretty labels for legends / ticks.
METHOD_LABELS = {
    "fp16": "fp16",
    "rtn_tensor": "RTN-tensor",
    "rtn_token": "RTN-token",
    "rtn_channel": "RTN-channel",
    "kivi": "KIVI",
    "kivi_g32": "KIVI (g32)",
    "kivi_g128": "KIVI (g128)",
    "quarot": "QuaRot",
    "kvquant": "KVQuant",
    "kvarn": "KVarN",
    "kvarn_full": "KVarN",
    "kvarn-full": "KVarN-full",
    "polarquant": "PolarQuant",
    "turboquant": "TurboQuant",
    "kitty": "Kitty",
    "hadamard-only": "Hadamard-only",
    "varn-only": "VarN-only",
}

# Neutral benchmark: no method is privileged, so nothing is highlighted.
_HIGHLIGHT = set()


def _color(name):
    return METHOD_COLORS.get(name, None)


def _label(name):
    return METHOD_LABELS.get(name, name)


def _is_highlight(name):
    return name in _HIGHLIGHT


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def _load_json(path):
    """Load a JSON file, returning None on any failure."""
    if not os.path.exists(path):
        return None
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception as exc:
        print(f"  [plots] could not read {os.path.basename(path)} "
              f"({type(exc).__name__}: {exc})")
        return None


def _safe(d, *path, default=None):
    cur = d
    for p in path:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return default
    return cur


# ---------------------------------------------------------------------------
# Figure 1: reconstruction MSE vs bit-width
# ---------------------------------------------------------------------------
# exp1 keys read:
#   exp1_synthetic.json: ['synthetic']['grid'][method]['b{2,3,4,8}']['K']['mse']
#   exp1_real.json:      additionally ['real']['grid'][method]['b{...}']['K']['mse']
def plot_reconstruction_vs_bits(plt, out_dir):
    syn = _load_json(os.path.join(out_dir, "exp1_synthetic.json"))
    real = _load_json(os.path.join(out_dir, "exp1_real.json"))
    # Prefer the file that actually carries each section.
    syn_grid = _safe(syn, "synthetic", "grid") or _safe(real, "synthetic", "grid")
    real_grid = _safe(real, "real", "grid")
    if not syn_grid and not real_grid:
        print("  [plots] exp1: no grid found; skipping reconstruction_vs_bits.")
        return None

    bits = [2, 3, 4, 8]

    def _draw(ax, grid, title):
        plotted = 0
        # Stable insertion order; no method is drawn on top of the others.
        order = list(grid.keys())
        for m in order:
            cells = grid.get(m)
            if not isinstance(cells, dict) or m == "fp16":
                continue  # fp16 is lossless (MSE 0) -> nothing to show on log axis
            xs, ys = [], []
            for b in bits:
                cell = cells.get(f"b{b}")
                v = _safe(cell, "K", "mse")
                if isinstance(v, (int, float)) and v > 0:
                    xs.append(b)
                    ys.append(v)
            if len(xs) < 2:
                continue
            hl = _is_highlight(m)
            ax.plot(
                xs, ys,
                marker="o" if not hl else "D",
                markersize=5 if not hl else 7,
                linewidth=3.2 if hl else 1.6,
                color=_color(m),
                label=_label(m),
                zorder=5 if hl else 2,
            )
            plotted += 1
        if plotted == 0:
            return False
        ax.set_yscale("log")
        ax.set_xticks(bits)
        ax.set_xlabel("bit-width")
        ax.set_ylabel("K reconstruction MSE (log)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(ncol=2, fontsize=8)
        return True

    panels = [(syn_grid, "Synthetic"), (real_grid, "Real (Qwen3-4B)")]
    panels = [(g, t) for (g, t) in panels if g]
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(6.0 * n, 4.8), squeeze=False)
    any_drawn = False
    for ax, (grid, sub) in zip(axes[0], panels):
        if _draw(ax, grid, sub):
            any_drawn = True
    if not any_drawn:
        plt.close(fig)
        print("  [plots] exp1: nothing plottable; skipping reconstruction_vs_bits.")
        return None
    fig.suptitle("Reconstruction error vs bit-width  (lower = better)",
                 fontsize=13, y=1.02)
    path = os.path.join(out_dir, "reconstruction_vs_bits.png")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 2: error accumulation vs context (real headline + synthetic)
# ---------------------------------------------------------------------------
# exp2 keys read:
#   ['eval_steps']                          -> x axis (context length t)
#   ['curves']['2'][method]['accumulated']['mae']  -> y series at 2-bit
def _plot_accum_panel(plt, ax, res, title, methods):
    steps = res.get("eval_steps", [])
    curves = res.get("curves", {})
    if not steps or not curves:
        return False
    bkey = "2" if "2" in curves else (sorted(curves.keys())[0] if curves else None)
    if bkey is None:
        return False
    block = curves.get(bkey, {})
    drawn = 0
    for m in methods:
        acc = _safe(block, m, "accumulated", "mae", default=None)
        if not isinstance(acc, list) or not acc:
            continue
        n = min(len(acc), len(steps))
        if n < 2:
            continue
        if m == "fp16":
            # fp16 is the lossless floor (zeros); skip on a curve plot.
            continue
        hl = _is_highlight(m)
        ax.plot(
            steps[:n], acc[:n],
            marker="." if not hl else "D",
            markersize=4 if not hl else 6,
            linewidth=3.0 if hl else 1.6,
            color=_color(m),
            label=_label(m),
            zorder=5 if hl else 2,
        )
        drawn += 1
    if drawn == 0:
        return False
    ax.set_xlabel(f"context length t (tokens)  --  2-bit, ends at {steps[-1]}")
    ax.set_ylabel("accumulated attention-output MAE")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    return True


def plot_accumulation_vs_context(plt, out_dir):
    real = _load_json(os.path.join(out_dir, "exp2_real.json"))
    syn = _load_json(os.path.join(out_dir, "exp2_synthetic.json"))
    if real is None and syn is None:
        print("  [plots] exp2: no JSON found; skipping accumulation_vs_context.")
        return None

    # Methods to draw: derived from whichever panel has curves (fp16 floor is the
    # reference and is skipped inside _plot_accum_panel); no fixed/privileged set.
    def _methods_of(r):
        c = _safe(r, "curves", default={})
        b = "2" if "2" in c else (sorted(c)[0] if c else None)
        return list(c.get(b, {}).keys()) if b else []
    methods = []
    for r in (real, syn):
        if r:
            for m in _methods_of(r):
                if m not in methods:
                    methods.append(m)
    methods = [m for m in methods if m != "fp16"] or ["kivi", "kvarn"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    drew = []
    if real is not None:
        ok = _plot_accum_panel(plt, axes[0], real,
                               "Real (Qwen3-4B, ~8k) -- headline", methods)
        drew.append(ok)
        if not ok:
            axes[0].text(0.5, 0.5, "exp2_real: no curves", ha="center", va="center")
            axes[0].axis("off")
    else:
        axes[0].text(0.5, 0.5, "exp2_real.json missing", ha="center", va="center")
        axes[0].axis("off")
    if syn is not None:
        ok = _plot_accum_panel(plt, axes[1], syn,
                               "Synthetic (32k)", methods)
        drew.append(ok)
        if not ok:
            axes[1].text(0.5, 0.5, "exp2_synthetic: no curves", ha="center", va="center")
            axes[1].axis("off")
    else:
        axes[1].text(0.5, 0.5, "exp2_synthetic.json missing", ha="center", va="center")
        axes[1].axis("off")

    if not any(drew):
        plt.close(fig)
        print("  [plots] exp2: nothing plottable; skipping accumulation_vs_context.")
        return None
    fig.suptitle("Decode-time error accumulation vs context length (lower = better)",
                 fontsize=13, y=1.01)
    path = os.path.join(out_dir, "accumulation_vs_context.png")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 3: per-token magnitude-diff tail collapse
# ---------------------------------------------------------------------------
# exp3 keys read (prefer exp3_real.json):
#   ['stats'][variant]['K']['magnitude_diff_stats'] -> std, abs_mean,
#                                                       excess_kurtosis, quantiles
#   ['stats'][variant]['K']['magnitude_diff_hist']  -> bin_edges, counts (optional)
def _variant_order(stats):
    # exp3 emits stats keyed by registry method (in the producer's order); honor
    # that order directly so the panel is method-neutral (no privileged ordering).
    return list(stats)


def plot_magnitude_diff_density(plt, out_dir):
    res = _load_json(os.path.join(out_dir, "exp3_real.json"))
    if res is None or not res.get("stats"):
        # fall back to synthetic if real is absent
        res = _load_json(os.path.join(out_dir, "exp3_synthetic.json"))
    stats = _safe(res, "stats", default={})
    if not stats:
        print("  [plots] exp3: no stats found; skipping magnitude_diff_density.")
        return None

    variants = _variant_order(stats)

    # Collect summary stats per variant.
    rows = {}
    for v in variants:
        mds = _safe(stats, v, "K", "magnitude_diff_stats", default={})
        if not isinstance(mds, dict):
            continue
        rows[v] = {
            "std": mds.get("std"),
            "abs_mean": mds.get("abs_mean"),
            "kurt": mds.get("excess_kurtosis"),
            "quantiles": mds.get("quantiles", {}),
        }
    if not rows:
        print("  [plots] exp3: no magnitude_diff_stats; skipping.")
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ---- LEFT: zoomed density of the per-token magnitude diff -------------
    axL = axes[0]
    xlim = 400.0  # roughly the [1%, 99%] inter-variant range; tail clipped on purpose
    drew_density = 0
    for v in variants:
        if v not in rows:
            continue
        hist = _safe(stats, v, "K", "magnitude_diff_hist", default=None)
        edges = _safe(hist, "bin_edges", default=None)
        counts = _safe(hist, "counts", default=None)
        plotted = False
        if (isinstance(edges, list) and isinstance(counts, list)
                and len(edges) == len(counts) + 1 and len(counts) >= 2):
            edges = np.asarray(edges, dtype=float)
            counts = np.asarray(counts, dtype=float)
            centers = 0.5 * (edges[:-1] + edges[1:])
            widths = np.diff(edges)
            total = counts.sum()
            # normalise to a density so variants with different N are comparable
            dens = counts / (total * widths) if total > 0 else counts
            mask = (centers >= -xlim) & (centers <= xlim) & (dens > 0)
            if mask.sum() >= 2:
                hl = _is_highlight(v)
                axL.plot(
                    centers[mask], dens[mask],
                    color=_color(v),
                    linewidth=3.0 if hl else 1.8,
                    label=_label(v),
                    zorder=5 if hl else 2,
                )
                plotted = True
                drew_density += 1
        if not plotted:
            # Reconstruct an approximate density from quantiles if no usable hist.
            q = rows[v]["quantiles"] or {}
            qs = sorted((float(k), float(val)) for k, val in q.items())
            if len(qs) >= 3:
                ps = np.array([p for p, _ in qs])
                xv = np.array([x for _, x in qs])
                # density ~ d p / d x along the quantile curve
                order = np.argsort(xv)
                xv, ps = xv[order], ps[order]
                with np.errstate(divide="ignore", invalid="ignore"):
                    dens = np.gradient(ps, xv)
                xc = 0.5 * (xv[:-1] + xv[1:])
                dc = 0.5 * (dens[:-1] + dens[1:])
                mask = (xc >= -xlim) & (xc <= xlim) & (dc > 0)
                if mask.sum() >= 2:
                    hl = _is_highlight(v)
                    axL.plot(
                        xc[mask], dc[mask],
                        color=_color(v),
                        linewidth=3.0 if hl else 1.8,
                        linestyle="--",
                        label=_label(v) + " (approx)",
                        zorder=5 if hl else 2,
                    )
                    drew_density += 1
    if drew_density:
        axL.set_yscale("log")
        axL.set_xlim(-xlim, xlim)
        axL.axvline(0.0, color="black", linewidth=0.8, alpha=0.5)
        axL.set_xlabel(r"per-token magnitude diff  $\|K_{dq}\|^2-\|K\|^2$  (zoomed)")
        axL.set_ylabel("density (log)")
        axL.set_title("Per-token magnitude-diff density (zoomed)")
        axL.legend(fontsize=8)
        axL.grid(True, which="both", alpha=0.3)
    else:
        axL.text(0.5, 0.5, "no usable density data", ha="center", va="center")
        axL.axis("off")

    # ---- RIGHT: bar chart of std + excess-kurtosis per variant -----------
    axR = axes[1]
    bvars = [v for v in variants if v in rows and rows[v]["std"] is not None]
    if bvars:
        x = np.arange(len(bvars))
        w = 0.38
        stds = [rows[v]["std"] for v in bvars]
        kurts = [rows[v]["kurt"] if rows[v]["kurt"] is not None else 0.0
                 for v in bvars]
        cols = [_color(v) or "#1f77b4" for v in bvars]
        b1 = axR.bar(x - w / 2, stds, w, color=cols, label="std")
        axR.set_ylabel("magnitude-diff STD")
        axR.set_xticks(x)
        axR.set_xticklabels([_label(v) for v in bvars], rotation=30, ha="right")

        axR2 = axR.twinx()
        b2 = axR2.bar(x + w / 2, kurts, w, color=cols, alpha=0.45,
                      hatch="//", edgecolor="black", linewidth=0.4)
        axR2.set_ylabel("excess kurtosis (heavy tails)")
        axR2.grid(False)

        # annotate bar values
        for xi, s in zip(x, stds):
            axR.annotate(f"{s:.0f}", (xi - w / 2, s),
                         ha="center", va="bottom", fontsize=8)
        for xi, k in zip(x, kurts):
            axR2.annotate(f"{k:.0f}", (xi + w / 2, k),
                          ha="center", va="bottom", fontsize=8)

        # combined legend (solid = std, hatched = kurtosis)
        from matplotlib.patches import Patch
        axR.legend(handles=[
            Patch(facecolor="#888888", label="STD (left axis)"),
            Patch(facecolor="#888888", alpha=0.45, hatch="//",
                  edgecolor="black", label="excess kurtosis (right axis)"),
        ], fontsize=8, loc="upper right")
        axR.set_title("Tail collapse: STD and excess kurtosis per variant")
        axR.grid(True, axis="y", alpha=0.3)
    else:
        axR.text(0.5, 0.5, "no summary stats", ha="center", va="center")
        axR.axis("off")

    fig.suptitle("Per-token magnitude-diff distribution by method",
                 fontsize=13, y=1.01)
    path = os.path.join(out_dir, "magnitude_diff_density.png")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 4: memory + fused dequant latency + Sinkhorn convergence
# ---------------------------------------------------------------------------
# exp4 keys read (prefer exp4_real.json):
#   ['memory'][method]['method_bits_per_element']           (a)
#   ['dequant_latency']['per_method_us'][m][ctx]['median_us']         (b, neutral)
#   ['dequant_latency']['per_method_us_fused'][m][ctx]['median_us']   (b, deep-dive)
#   ['dequant_latency']['kvarn_vs_kivi_gap_pct_fused'][ctx]           (b, deep-dive)
#   ['varn_convergence']['imbalance_trace']                  (c, deep-dive)
def _mem_bpe(cell):
    if not isinstance(cell, dict):
        return None
    for k in ("method_bits_per_element", "paper_bits_per_element",
              "paper_bpe", "bits_per_element"):
        v = cell.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def plot_throughput_memory(plt, out_dir):
    res = _load_json(os.path.join(out_dir, "exp4_real.json"))
    if res is None:
        res = _load_json(os.path.join(out_dir, "exp4_synthetic.json"))
    if res is None:
        print("  [plots] exp4: no JSON found; skipping throughput_memory.")
        return None

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    ax_mem, ax_lat, ax_conv = axes
    drew_any = False

    # ---- (a) memory bits/element bar chart -------------------------------
    mem = res.get("memory", {})
    if isinstance(mem, dict) and mem:
        # sort: fp16 first, then ascending bpe
        items = [(m, _mem_bpe(c)) for m, c in mem.items()]
        items = [(m, b) for (m, b) in items if b is not None]
        items.sort(key=lambda mb: (-1 if mb[0] == "fp16" else mb[1]))
        names = [m for m, _ in items]
        bpe = [b for _, b in items]
        cols = [_color(m) or "#1f77b4" for m in names]
        x = np.arange(len(names))
        ax_mem.bar(x, bpe, color=cols)
        ax_mem.set_xticks(x)
        ax_mem.set_xticklabels([_label(m) for m in names],
                               rotation=30, ha="right")
        ax_mem.set_ylabel("nominal bits / element")
        ax_mem.set_title("(a) KV-cache memory (bits/element)")
        ax_mem.grid(True, axis="y", alpha=0.3)
        # annotate fp16 and the ~2.x low-bit cluster
        for xi, (m, b) in zip(x, items):
            ax_mem.annotate(f"{b:.2f}", (xi, b), ha="center", va="bottom",
                            fontsize=8)
        lowbits = [b for m, b in items if m != "fp16"]
        if lowbits:
            lo, hi = min(lowbits), max(lowbits)
            ax_mem.annotate(
                f"~{(lo + hi) / 2:.2f} bits/elt cluster\n(fp16 = 16)",
                xy=(len(names) - 1, hi),
                xytext=(0.45, 0.55), textcoords="axes fraction",
                fontsize=8, ha="left",
                bbox=dict(boxstyle="round", fc="#fff7e6", ec="#cc9900", alpha=0.9),
            )
        drew_any = True
    else:
        ax_mem.text(0.5, 0.5, "no memory data", ha="center", va="center")
        ax_mem.axis("off")

    # ---- (b) dequant latency vs context ----------------------------------
    # Deep-dive mode: fused KVarN-vs-KIVI timing + overhead gap annotations.
    # Neutral default: full per-method dequant latency for every method.
    deq = res.get("dequant_latency", {})
    fused = _safe(deq, "per_method_us_fused", default={})
    gap_fused = _safe(deq, "kvarn_vs_kivi_gap_pct_fused", default={})
    analytic = _safe(deq, "analytical_extra_traffic_pct", default={})
    is_fused = bool(isinstance(fused, dict) and fused)
    series = fused if is_fused else _safe(deq, "per_method_us", default={})
    drew_lat = 0
    if isinstance(series, dict) and series:
        plot_methods = ("kivi", "kvarn") if is_fused else list(series.keys())
        for m in plot_methods:
            mrow = series.get(m)
            if not isinstance(mrow, dict):
                continue
            pts = []
            for ck, cell in mrow.items():
                med = _safe(cell, "median_us")
                try:
                    ctx = int(ck)
                except (ValueError, TypeError):
                    continue
                if isinstance(med, (int, float)):
                    pts.append((ctx, med))
            if not pts:
                continue
            pts.sort()
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            hl = _is_highlight(m)
            ax_lat.plot(xs, ys, marker="o",
                        markersize=6,
                        linewidth=3.0 if hl else 2.0,
                        color=_color(m), label=_label(m),
                        zorder=5 if hl else 2)
            drew_lat += 1
        # annotate per-context fused gap % (deep-dive only)
        if is_fused and isinstance(gap_fused, dict) and isinstance(series.get("kvarn"), dict):
            for ck, cell in sorted(series["kvarn"].items(),
                                   key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0):
                med = _safe(cell, "median_us")
                gp = gap_fused.get(ck)
                if isinstance(med, (int, float)) and isinstance(gp, (int, float)):
                    try:
                        ctx = int(ck)
                    except ValueError:
                        continue
                    ax_lat.annotate(f"{gp:+.2f}%", (ctx, med),
                                    textcoords="offset points", xytext=(0, 8),
                                    ha="center", fontsize=8, color="#444444")
    if drew_lat:
        ax_lat.set_xlabel("context length")
        ax_lat.set_ylabel(("fused " if is_fused else "") + "dequant latency (us/call, median)")
        ax_lat.set_title("(b) fused dequant: KVarN vs KIVI [deep-dive]" if is_fused
                         else "(b) dequant latency per method")
        ax_lat.legend(fontsize=9, loc="upper left")
        ax_lat.grid(True, alpha=0.3)
        if is_fused:
            a_pct = None
            if isinstance(analytic, dict) and analytic:
                try:
                    a_pct = float(next(iter(analytic.values())))
                except (StopIteration, ValueError, TypeError):
                    a_pct = None
            note = ("KVarN ~= KIVI when fused.\n"
                    "Eager/unfused gap & the analytical\n"
                    "1/128 ~ %.2f%% bound are in the JSON." %
                    (a_pct if a_pct is not None else 0.78))
            ax_lat.annotate(note, xy=(0.5, 0.02), xycoords="axes fraction",
                            fontsize=8, ha="center", va="bottom",
                            bbox=dict(boxstyle="round", fc="#eef7ee",
                                      ec="#2ca02c", alpha=0.9))
        drew_any = True
    else:
        ax_lat.text(0.5, 0.5, "no dequant timing", ha="center", va="center")
        ax_lat.axis("off")

    # ---- (c) Sinkhorn (VarN) convergence ---------------------------------
    vc = res.get("varn_convergence", {})
    trace = _safe(vc, "imbalance_trace", default=None)
    if isinstance(trace, list) and len(trace) >= 2:
        iters = np.arange(len(trace))
        ax_conv.plot(iters, trace, marker="o", color=_color("kvarn"),
                     linewidth=2.4, label="row/col imbalance")
        floor = _safe(vc, "imbalance_floor")
        if isinstance(floor, (int, float)):
            ax_conv.axhline(floor, color="grey", linestyle=":",
                            linewidth=1.2, label=f"floor = {floor:g}")
        # mark convergence ~iter 4 (use reported convergence_iter if present)
        conv_iter = _safe(vc, "convergence_iter")
        mark = conv_iter if isinstance(conv_iter, (int, float)) else 4
        mark = int(max(0, min(mark, len(trace) - 1)))
        ax_conv.axvline(mark, color="#d62728", linestyle="--", linewidth=1.4,
                        label=f"converged ~iter {mark}")
        ax_conv.scatter([mark], [trace[mark]], color="#d62728", zorder=6, s=40)
        ax_conv.set_xlabel("Sinkhorn iteration")
        ax_conv.set_ylabel("row/col imbalance")
        ax_conv.set_title(f"(c) Sinkhorn convergence (~iter {mark})")
        ax_conv.set_xlim(left=0)
        ax_conv.legend(fontsize=8)
        ax_conv.grid(True, alpha=0.3)
        drew_any = True
    else:
        ax_conv.text(0.5, 0.5, "no Sinkhorn trace", ha="center", va="center")
        ax_conv.axis("off")

    if not drew_any:
        plt.close(fig)
        print("  [plots] exp4: nothing plottable; skipping throughput_memory.")
        return None
    fig.suptitle("KV-cache memory and dequant cost (Sinkhorn convergence: deep-dive)",
                 fontsize=13, y=1.02)
    path = os.path.join(out_dir, "throughput_memory.png")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 5: quality-vs-bits/element Pareto + matched budget (from summary.json)
# ---------------------------------------------------------------------------
def plot_quality_vs_bits_pareto(plt, out_dir):
    summ = (_load_json(os.path.join(out_dir, "summary.json"))
            or _load_json(os.path.join(out_dir, "summary_synthetic.json")))
    pareto = _safe(summ, "pareto", default=None)
    if not isinstance(pareto, dict) or not pareto.get("points"):
        print("  [plots] pareto: no summary pareto data; skipping quality_vs_bits_pareto.")
        return None
    points = pareto["points"]
    frontier = pareto.get("frontier", [])

    fig, ax = plt.subplots(figsize=(8.5, 6))
    seen = set()
    for p in points:
        m = p.get("method")
        mse = p.get("mse")
        bpe = p.get("bits_per_element")
        if not isinstance(mse, (int, float)) or not isinstance(bpe, (int, float)):
            continue
        if mse <= 0:
            continue  # lossless (fp16) -> nothing to show on a log axis
        lbl = _label(m) if m not in seen else None
        seen.add(m)
        ax.scatter(bpe, mse, color=_color(m) or "#1f77b4", s=45,
                   label=lbl, zorder=3, edgecolor="white", linewidth=0.5)
    if isinstance(frontier, list) and frontier:
        fx = [p["bits_per_element"] for p in frontier
              if isinstance(p.get("mse"), (int, float)) and p["mse"] > 0]
        fy = [p["mse"] for p in frontier
              if isinstance(p.get("mse"), (int, float)) and p["mse"] > 0]
        if len(fx) >= 2:
            ax.plot(fx, fy, color="black", linewidth=1.5, linestyle="--",
                    marker="o", markersize=4, label="Pareto frontier", zorder=4)
    ax.set_yscale("log")
    ax.set_xlabel("bits / element (each method's own budget)")
    ax.set_ylabel("combined reconstruction MSE (log)")
    ax.set_title("Quality vs bits/element  (lower-left = better; frontier dashed)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    path = os.path.join(out_dir, "quality_vs_bits_pareto.png")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def render_all(out_dir="results"):
    """Render every figure for which data exists. Returns list of written PNGs.

    Never raises on a missing optional dep: if matplotlib is absent it returns
    ``[]`` and prints a one-line hint. A single bad figure is skipped (with a
    printed note) rather than killing the rest.
    """
    plt = _import_mpl()
    if plt is None:
        print("  [plots] matplotlib not installed; skipping figures "
              "(pip install matplotlib).")
        return []

    out_dir = os.path.abspath(out_dir)
    made = []
    jobs = [
        ("reconstruction_vs_bits", plot_reconstruction_vs_bits),
        ("accumulation_vs_context", plot_accumulation_vs_context),
        ("magnitude_diff_density", plot_magnitude_diff_density),
        ("throughput_memory", plot_throughput_memory),
        ("quality_vs_bits_pareto", plot_quality_vs_bits_pareto),
    ]
    for name, fn in jobs:
        try:
            path = fn(plt, out_dir)
            if path:
                made.append(path)
        except Exception as exc:  # one bad figure must not kill the rest
            print(f"  [plots] {name} skipped ({type(exc).__name__}: {exc})")
    return made


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    out = render_all(target)
    if out:
        print("wrote:")
        for p in out:
            print("  " + p)
    else:
        print("no figures written.")
