#!/usr/bin/env python3
"""Render Tables 1 and 2 from results/run_results.json.

Reads the single JSON produced by `02_run_pipeline.py` and writes:

    results/tables/table_1_amplifiers.tex   structural amplifiers (paper Table 1)
    results/tables/table_2_results.tex      headline results (paper Table 2)
    results/tables/table_2_results.csv      same data as plain CSV

Table 1 is essentially static; we materialise it here so the artifact ships
a single canonical copy. Table 2 is data-driven and reflects the actual run.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path


TABLE_1_TEX = r"""\begin{table}[t]
\centering
\caption{Each amplifier shifts the adversary's cost model in the same direction:
from per-device targeting (phones) to single-subscription, fleet-wide capability (vehicles).}
\label{tab:amplifiers}
\scriptsize
\begin{tabular}{@{}lll@{}}
\toprule
\textbf{Amplifier} & \textbf{Vehicle} & \textbf{Phone} \\
\midrule
Identifier      & VIN: immutable, 17-char     & IDFA/GAID: resettable \\
Lifespan        & 12 years avg.\              & App-level, revocable \\
Consent         & Per-vehicle, all occupants  & Per-app, per-user \\
Physical link   & VIN $\to$ plate $\to$ object & IMEI $\to$ subscriber only \\
Adversary cost  & Single subscription, all VINs & Per-device targeting \\
\bottomrule
\end{tabular}
\end{table}
"""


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

    tables_dir = args.results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Table 1: static structural amplifiers
    (tables_dir / "table_1_amplifiers.tex").write_text(TABLE_1_TEX)
    log.info("Wrote table_1_amplifiers.tex")

    # Table 2: headline numerical results
    rows = _build_table_2_rows(r)
    _write_table_2_csv(rows, tables_dir / "table_2_results.csv")
    _write_table_2_tex(rows, tables_dir / "table_2_results.tex")
    log.info("Wrote table_2_results.{csv,tex}")
    return 0


def _build_table_2_rows(r: dict) -> list[dict]:
    """Construct the Table 2 row list from the run_results JSON."""
    out: list[dict] = []
    datasets = ["tdrive", "geolife", "porto"]
    pretty = {"tdrive": "T-Drive", "geolife": "GeoLife", "porto": "Porto"}

    # Headline rows
    for ds in datasets:
        if ds not in r.get("trajlink", {}):
            continue
        p2 = r["trajlink"][ds].get("2", {})
        out.append({
            "section": "headline",
            "stage": "TrajLink",
            "metric": "Unicity p=2",
            "dataset": pretty[ds],
            "value_pct": _pct(p2.get("fraction_unique")),
            "ci_low_pct": _pct(p2.get("ci", {}).get("low")),
            "ci_high_pct": _pct(p2.get("ci", {}).get("high")),
        })

    for ds in datasets:
        if ds not in r.get("trajlink", {}):
            continue
        p4 = r["trajlink"][ds].get("4", {})
        out.append({
            "section": "headline",
            "stage": "TrajLink",
            "metric": "Unicity p=4",
            "dataset": pretty[ds],
            "value_pct": _pct(p4.get("fraction_unique")),
            "ci_low_pct": _pct(p4.get("ci", {}).get("low")),
            "ci_high_pct": _pct(p4.get("ci", {}).get("high")),
        })

    for ds in datasets:
        if ds not in r.get("locpin", {}):
            continue
        e = r["locpin"][ds]
        out.append({
            "section": "headline",
            "stage": "LocPin",
            "metric": "Home cluster yield",
            "dataset": pretty[ds],
            "value_pct": _pct(e["home_yield"]["fraction"]),
            "ci_low_pct": _pct(e["home_yield"]["ci"]["low"]),
            "ci_high_pct": _pct(e["home_yield"]["ci"]["high"]),
        })

    for ds in datasets:
        if ds not in r.get("locpin", {}):
            continue
        e = r["locpin"][ds]
        out.append({
            "section": "headline",
            "stage": "LocPin",
            "metric": "Work cluster yield",
            "dataset": pretty[ds],
            "value_pct": _pct(e["work_yield"]["fraction"]),
            "ci_low_pct": _pct(e["work_yield"]["ci"]["low"]),
            "ci_high_pct": _pct(e["work_yield"]["ci"]["high"]),
        })

    for ds in datasets:
        if ds not in r.get("schedpredict", {}):
            continue
        e = r["schedpredict"][ds]
        out.append({
            "section": "headline",
            "stage": "SchedPredict",
            "metric": "Predictability",
            "dataset": pretty[ds],
            "value_pct": _pct(e["mean_predictability"]),
            "ci_low_pct": "",
            "ci_high_pct": "",
        })

    # Under 60-min broker sampling
    for ds in datasets:
        c60 = r.get("brokertest", {}).get("coarsening", {}).get("60", {}).get(ds, {})
        if not c60:
            continue
        out.append({
            "section": "coarsening_60",
            "stage": "TrajLink",
            "metric": "Unicity p=2 @ 60-min",
            "dataset": pretty[ds],
            "value_pct": _pct(c60.get("unicity_p2")),
            "ci_low_pct": _pct(c60.get("unicity_ci", {}).get("low")),
            "ci_high_pct": _pct(c60.get("unicity_ci", {}).get("high")),
        })
    for ds in datasets:
        c60 = r.get("brokertest", {}).get("coarsening", {}).get("60", {}).get(ds, {})
        if not c60:
            continue
        out.append({
            "section": "coarsening_60",
            "stage": "LocPin",
            "metric": "Home yield @ 60-min",
            "dataset": pretty[ds],
            "value_pct": _pct(c60.get("home_yield_fraction")),
            "ci_low_pct": "",
            "ci_high_pct": "",
        })

    # Under geo-indist epsilon=0.1
    eps_key = "0.1"
    for ds in datasets:
        eg = r.get("brokertest", {}).get("geo_indist", {}).get(eps_key, {}).get(ds, {})
        if not eg:
            continue
        out.append({
            "section": "geo_indist",
            "stage": "TrajLink",
            "metric": f"Unicity p=2 @ eps={eps_key}",
            "dataset": pretty[ds],
            "value_pct": _pct(eg.get("unicity_p2")),
            "ci_low_pct": _pct(eg.get("unicity_ci", {}).get("low")),
            "ci_high_pct": _pct(eg.get("unicity_ci", {}).get("high")),
        })
    for ds in datasets:
        eg = r.get("brokertest", {}).get("geo_indist", {}).get(eps_key, {}).get(ds, {})
        if not eg:
            continue
        out.append({
            "section": "geo_indist",
            "stage": "LocPin",
            "metric": f"Home yield @ eps={eps_key}",
            "dataset": pretty[ds],
            "value_pct": _pct(eg.get("home_yield_fraction")),
            "ci_low_pct": "",
            "ci_high_pct": "",
        })

    return out


def _write_table_2_csv(rows: list[dict], path: Path) -> None:
    fieldnames = ["section", "stage", "metric", "dataset",
                  "value_pct", "ci_low_pct", "ci_high_pct"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _write_table_2_tex(rows: list[dict], path: Path) -> None:
    """Pivot rows into a (stage, metric) x dataset matrix and emit LaTeX."""
    lines: list[str] = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Across datasets, \trajlink and \locpin remain effective even after "
                 r"91\% data reduction or strong formal privacy, while \schedpredict is "
                 r"informative only for regular commuters; the pipeline degrades gracefully "
                 r"rather than failing.}")
    lines.append(r"\label{tab:results}")
    lines.append(r"\scriptsize")
    lines.append(r"\begin{tabular}{@{}llrrr@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Stage} & \textbf{Metric} & \textbf{T-Drive} & \textbf{Porto} & \textbf{GeoLife} \\")
    lines.append(r"\midrule")

    sections = [
        ("headline", None),
        ("coarsening_60", r"\multicolumn{5}{@{}l}{\textit{Under 60-min broker sampling:}} \\"),
        ("geo_indist", r"\multicolumn{5}{@{}l}{\textit{Under geo-indist.\ $\varepsilon{=}0.1$:}} \\"),
    ]
    for section, header in sections:
        section_rows = [r for r in rows if r["section"] == section]
        if not section_rows:
            continue
        if header:
            lines.append(r"\midrule")
            lines.append(header)

        # Group rows by (stage, metric)
        seen: list[tuple[str, str]] = []
        for r in section_rows:
            key = (r["stage"], r["metric"])
            if key not in seen:
                seen.append(key)
        for stage, metric in seen:
            cells = {row["dataset"]: row["value_pct"] for row in section_rows
                     if row["stage"] == stage and row["metric"] == metric}
            tdrive = cells.get("T-Drive", "")
            porto = cells.get("Porto", "")
            geolife = cells.get("GeoLife", "")
            stage_macro = {
                "TrajLink": r"\trajlink",
                "LocPin": r"\locpin",
                "SchedPredict": r"\schedpredict",
            }.get(stage, stage)
            metric_clean = (
                metric.replace("p=2", "$p{=}2$")
                      .replace("p=4", "$p{=}4$")
                      .replace("eps=0.1", r"$\varepsilon{=}0.1$")
                      .replace("@ 60-min", "@ 60-min")
            )
            lines.append(
                f"{stage_macro} & {metric_clean} & "
                f"{_fmt_pct(tdrive)} & {_fmt_pct(porto)} & {_fmt_pct(geolife)} \\\\"
            )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n")


def _pct(x: float | None) -> str:
    if x is None:
        return ""
    return f"{100.0 * x:.1f}"


def _fmt_pct(s: str) -> str:
    return f"{s}\\%" if s else "--"


if __name__ == "__main__":
    sys.exit(main())
