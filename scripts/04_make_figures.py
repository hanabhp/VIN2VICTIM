#!/usr/bin/env python3
"""Render Figures 3 and 4 from results/run_results.json.

Figure 3: unicity vs sampled-points p, three real datasets plus the
random baseline. Replicates the paper's Figure 3.

Figure 4: bar chart of T-Drive unicity, Porto unicity, and T-Drive home
cluster yield as functions of broker sampling interval. Replicates the
paper's Figure 4.

Each figure is written in three forms:

    PNG  for quick visual inspection
    PDF  for inclusion in LaTeX
    .dat for the LaTeX source (paper-quality TikZ pgfplots)

The .dat files are plain whitespace-separated columns and can be
re-plotted by any tool. The paper's actual TikZ source is in the paper
repository; this artifact ships matplotlib renders for fast feedback.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display
import matplotlib.pyplot as plt
import numpy as np


# Colors aligned with the TikZ palette used in the paper.
COLORS = {
    "tdrive":  "#19377A",   # sysblue
    "porto":   "#226E32",   # sysgreen
    "geolife": "#C36414",   # sysorange
    "baseline": "#646464",  # sysgray
    "home":    "#006E6E",   # systeal
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
    )
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    log = logging.getLogger(__name__)

    results_path = args.results_dir / "run_results.json"
    if not results_path.exists():
        log.error("Run results not found at %s. Run scripts/02_run_pipeline.py first.",
                  results_path)
        return 1

    with results_path.open() as f:
        r = json.load(f)

    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    _render_figure_3(r, fig_dir)
    log.info("Wrote figure_3_unicity.{png,pdf,dat}")
    _render_figure_4(r, fig_dir)
    log.info("Wrote figure_4_broker.{png,pdf,dat}")
    return 0


def _render_figure_3(r: dict, fig_dir: Path) -> None:
    """Unicity vs sampled-points p, three datasets plus random baseline."""
    p_values = [1, 2, 3, 4]
    series = []
    for key, label, color in [
        ("tdrive",  "T-Drive (N=18)", COLORS["tdrive"]),
        ("porto",   "Porto (N=50)",   COLORS["porto"]),
        ("geolife", "GeoLife (N=11)", COLORS["geolife"]),
    ]:
        ds = r.get("trajlink", {}).get(key, {})
        if not ds:
            continue
        ys = [100.0 * ds.get(str(p), {}).get("fraction_unique", 0.0) for p in p_values]
        cis_lo = [100.0 * ds.get(str(p), {}).get("ci", {}).get("low", 0.0) for p in p_values]
        cis_hi = [100.0 * ds.get(str(p), {}).get("ci", {}).get("high", 0.0) for p in p_values]
        series.append((label, color, ys, cis_lo, cis_hi))

    baseline = r.get("trajlink", {}).get("random_baseline", {})
    baseline_ys = [
        100.0 * baseline.get(str(p), {}).get("fraction_unique", 0.0)
        for p in p_values
    ]

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    for label, color, ys, lo, hi in series:
        yerr = [[y - l for y, l in zip(ys, lo)], [h - y for y, h in zip(ys, hi)]]
        ax.errorbar(p_values, ys, yerr=yerr,
                    color=color, label=label,
                    marker="o", markersize=5, linewidth=2,
                    capsize=3, elinewidth=0.8)
    ax.plot(p_values, baseline_ys,
            color=COLORS["baseline"], linestyle="--", linewidth=1.4,
            label="Random baseline")

    ax.set_xlabel("Sampled points $p$")
    ax.set_ylabel("Unicity (%)")
    ax.set_xticks(p_values)
    ax.set_ylim(50, 105)
    ax.grid(True, color="lightgray", linestyle="-", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "figure_3_unicity.png", dpi=160, bbox_inches="tight")
    fig.savefig(fig_dir / "figure_3_unicity.pdf", bbox_inches="tight")
    plt.close(fig)

    # Plain-text data file for re-plotting in TikZ
    with (fig_dir / "figure_3_unicity.dat").open("w") as f:
        f.write("# p tdrive_pct porto_pct geolife_pct baseline_pct\n")
        td = r.get("trajlink", {}).get("tdrive", {})
        po = r.get("trajlink", {}).get("porto", {})
        gl = r.get("trajlink", {}).get("geolife", {})
        for p in p_values:
            f.write(
                f"{p} "
                f"{100.0 * td.get(str(p), {}).get('fraction_unique', 0.0):.2f} "
                f"{100.0 * po.get(str(p), {}).get('fraction_unique', 0.0):.2f} "
                f"{100.0 * gl.get(str(p), {}).get('fraction_unique', 0.0):.2f} "
                f"{100.0 * baseline.get(str(p), {}).get('fraction_unique', 0.0):.2f}\n"
            )


def _render_figure_4(r: dict, fig_dir: Path) -> None:
    """Bar chart: unicity and home yield as a function of sampling interval."""
    intervals = [1, 5, 15, 30, 60]
    coarsening = r.get("brokertest", {}).get("coarsening", {})

    td_uni = [100.0 * coarsening.get(str(i), {}).get("tdrive", {}).get("unicity_p2", 0.0)
              for i in intervals]
    po_uni = [100.0 * coarsening.get(str(i), {}).get("porto", {}).get("unicity_p2", 0.0)
              for i in intervals]
    td_home = [100.0 * coarsening.get(str(i), {}).get("tdrive", {}).get("home_yield_fraction", 0.0)
               for i in intervals]

    x = np.arange(len(intervals))
    width = 0.27

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.bar(x - width, td_uni, width,
           color=COLORS["tdrive"], alpha=0.85,
           label="T-Drive unicity", hatch="///", edgecolor="white")
    ax.bar(x, po_uni, width,
           color=COLORS["porto"], alpha=0.85,
           label="Porto unicity", hatch=r"\\\\", edgecolor="white")
    ax.bar(x + width, td_home, width,
           color=COLORS["home"], alpha=0.85,
           label="T-Drive home", hatch="...", edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in intervals])
    ax.set_xlabel("Sampling interval (min)")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 110)
    ax.grid(True, color="lightgray", linestyle="-", linewidth=0.5, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "figure_4_broker.png", dpi=160, bbox_inches="tight")
    fig.savefig(fig_dir / "figure_4_broker.pdf", bbox_inches="tight")
    plt.close(fig)

    with (fig_dir / "figure_4_broker.dat").open("w") as f:
        f.write("# interval_min tdrive_unicity_pct porto_unicity_pct tdrive_home_pct\n")
        for i, td_u, po_u, td_h in zip(intervals, td_uni, po_uni, td_home):
            f.write(f"{i} {td_u:.2f} {po_u:.2f} {td_h:.2f}\n")


if __name__ == "__main__":
    sys.exit(main())
