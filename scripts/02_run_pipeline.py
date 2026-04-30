#!/usr/bin/env python3
"""Run the full VIN2VICTIM pipeline and write a single results JSON.

The script does five things, in order:

    1. Load all three datasets (T-Drive, GeoLife, Porto).
    2. Run TrajLink unicity for p in {1, 2, 3, 4} on each dataset, plus
       a structureless random baseline matched to T-Drive's bounding box.
    3. Run LocPin home/work cluster yield on each dataset, plus the
       optional OSM residential-polygon overlap on GeoLife.
    4. Run SchedPredict predictability on each dataset.
    5. Run BrokerTest: temporal coarsening sweep over {1, 5, 15, 30, 60}
       minutes and geo-indistinguishability sweep over epsilon in
       {1.0, 0.5, 0.1}.

All numbers are written to results/run_results.json. Tables and figures
in steps 03 and 04 read from this single source of truth, which keeps the
reported values consistent across the paper, the artifact appendix, and
any downstream summaries.

Usage
-----
    python scripts/02_run_pipeline.py [--trials N] [--datasets LIST]
                                      [--stages LIST] [--quick]

Pass `--quick` for a fast smoke test (20 Monte Carlo trials, no OSM
overlap). Default is the full reproduction.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path

import pandas as pd

from vin2victim import (
    DEFAULT_MC_TRIALS,
    DEFAULT_SEED,
    __version__,
    brokertest,
    datasets,
    locpin,
    schedpredict,
    stats,
    trajlink,
)


# Defense parameter sweeps, matching the paper.
COARSE_INTERVALS = [1, 5, 15, 30, 60]
GEO_EPSILONS = [1.0, 0.5, 0.1]
P_VALUES = [1, 2, 3, 4]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=datasets.DEFAULT_DATA_DIR,
        help="Where datasets live",
    )
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
        help="Where to write outputs",
    )
    ap.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_MC_TRIALS,
        help="Monte Carlo trials for unicity",
    )
    ap.add_argument(
        "--datasets",
        type=str,
        default="tdrive,geolife,porto",
        help="Comma-separated list",
    )
    ap.add_argument(
        "--stages",
        type=str,
        default="trajlink,locpin,schedpredict,brokertest",
        help="Which stages to run",
    )
    ap.add_argument(
        "--osm-overlap",
        action="store_true",
        help="Run OSM residential overlap on GeoLife (needs network + extras)",
    )
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Smoke-test mode: 20 trials, no OSM overlap",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Master RNG seed",
    )
    ap.add_argument(
        "--synthetic",
        action="store_true",
        help="Skip real datasets; use synthetic data. For smoke-testing the "
             "pipeline wiring without a 5 GB download.",
    )
    args = ap.parse_args()

    if args.quick:
        args.trials = 20

    args.results_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.results_dir / "logs" / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _setup_logging(log_path)
    log = logging.getLogger(__name__)

    log.info("VIN2VICTIM pipeline v%s, seed=%d, trials=%d",
             __version__, args.seed, args.trials)

    requested_datasets = [s.strip() for s in args.datasets.split(",") if s.strip()]
    requested_stages = set(s.strip() for s in args.stages.split(",") if s.strip())
    log.info("Datasets: %s", requested_datasets)
    log.info("Stages:   %s", sorted(requested_stages))

    # -- Load datasets -------------------------------------------------------
    loaded: dict[str, datasets.Dataset] = {}
    if args.synthetic:
        log.warning("Synthetic mode: real datasets are NOT loaded; "
                    "results are for plumbing verification only.")
        synth_sizes = {"tdrive": 18, "geolife": 11, "porto": 50}
        for name in requested_datasets:
            n_users = synth_sizes.get(name, 10)
            ds = datasets.synthetic_dataset(
                n_users=n_users, n_points_per_user=400, seed=args.seed, name=name,
            )
            loaded[name] = ds
            log.info("[%s] synthetic, %d users, %d points",
                     name, ds.n_users, ds.n_points)
    else:
        for name in requested_datasets:
            log.info("Loading %s", name)
            t0 = time.perf_counter()
            try:
                if name == "tdrive":
                    loaded[name] = datasets.load_tdrive(data_dir=args.data_dir)
                elif name == "geolife":
                    loaded[name] = datasets.load_geolife(data_dir=args.data_dir)
                elif name == "porto":
                    loaded[name] = datasets.load_porto(data_dir=args.data_dir, seed=args.seed)
                else:
                    log.error("Unknown dataset: %s", name)
                    return 2
            except FileNotFoundError as exc:
                log.error("[%s] data missing. Run scripts/01_download_data.py first.", name)
                log.error("  detail: %s", exc)
                return 1
            log.info("[%s] %d users, %d points (%.1fs)",
                     name, loaded[name].n_users, loaded[name].n_points,
                     time.perf_counter() - t0)

    # -- Run requested stages -----------------------------------------------
    results: dict = {
        "version": __version__,
        "seed": args.seed,
        "trials": args.trials,
        "datasets": {name: ds.summary() for name, ds in loaded.items()},
    }

    if "trajlink" in requested_stages:
        log.info("=== Stage S2: TrajLink ===")
        results["trajlink"] = _run_trajlink(loaded, args.trials, args.seed)

    if "locpin" in requested_stages:
        log.info("=== Stage S3: LocPin ===")
        results["locpin"] = _run_locpin(loaded, args.osm_overlap and not args.quick,
                                        args.results_dir / "cache")

    if "schedpredict" in requested_stages:
        log.info("=== Stage S4: SchedPredict ===")
        results["schedpredict"] = _run_schedpredict(loaded)

    if "brokertest" in requested_stages:
        log.info("=== Stage S5: BrokerTest ===")
        results["brokertest"] = _run_brokertest(loaded, args.trials, args.seed)

    out_path = args.results_dir / "run_results.json"
    with out_path.open("w") as f:
        json.dump(results, f, indent=2, default=_json_default)
    log.info("Wrote results to %s", out_path)
    return 0


# -----------------------------------------------------------------------------
# Stage runners
# -----------------------------------------------------------------------------

def _run_trajlink(
    loaded: dict[str, datasets.Dataset],
    n_trials: int,
    seed: int,
) -> dict:
    out: dict = {}
    for name, ds in loaded.items():
        log = logging.getLogger(__name__)
        log.info("[%s] unicity sweep p=%s", name, P_VALUES)
        curve = trajlink.unicity_curve(
            ds.traces, p_values=P_VALUES, n_trials=n_trials, seed=seed,
        )
        out[name] = {p: _trajlink_to_dict(r) for p, r in curve.items()}

    # Random baseline matched to T-Drive's bbox
    if "tdrive" in loaded:
        log = logging.getLogger(__name__)
        log.info("Random baseline matched to T-Drive bbox")
        td = loaded["tdrive"]
        all_pts = pd.concat(td.traces) if td.traces else pd.DataFrame()
        if len(all_pts):
            lat_range = (all_pts["latitude"].min(), all_pts["latitude"].max())
            lon_range = (all_pts["longitude"].min(), all_pts["longitude"].max())
            time_range = (all_pts["timestamp"].min(), all_pts["timestamp"].max())
            n_pts = max(int(len(all_pts) / max(td.n_users, 1)), 100)
            baseline_traces = stats.random_baseline_dataset(
                n_users=td.n_users,
                n_points_per_user=n_pts,
                lat_range=lat_range,
                lon_range=lon_range,
                time_range=time_range,
                seed=seed,
            )
            baseline_curve = trajlink.unicity_curve(
                baseline_traces, p_values=P_VALUES,
                n_trials=n_trials, seed=seed,
            )
            out["random_baseline"] = {
                p: _trajlink_to_dict(r) for p, r in baseline_curve.items()
            }

    return out


def _run_locpin(
    loaded: dict[str, datasets.Dataset],
    do_osm: bool,
    cache_dir: Path,
) -> dict:
    out: dict = {}
    log = logging.getLogger(__name__)
    for name, ds in loaded.items():
        homes_k, homes_n = locpin.cluster_yield(ds.traces, kind="home")
        works_k, works_n = locpin.cluster_yield(ds.traces, kind="work")
        home_ci = stats.wilson_ci(homes_k, homes_n)
        work_ci = stats.wilson_ci(works_k, works_n)
        entry = {
            "home_yield": {"k": homes_k, "n": homes_n,
                           "fraction": homes_k / homes_n if homes_n else 0.0,
                           "ci": _ci_to_dict(home_ci)},
            "work_yield": {"k": works_k, "n": works_n,
                           "fraction": works_k / works_n if works_n else 0.0,
                           "ci": _ci_to_dict(work_ci)},
        }
        log.info("[%s] home %d/%d, work %d/%d", name, homes_k, homes_n, works_k, works_n)
        out[name] = entry

    if do_osm and "geolife" in loaded:
        from vin2victim import osm as osm_mod
        log.info("OSM residential overlap on GeoLife homes")
        homes: list[tuple[float, float]] = []
        for trace in loaded["geolife"].traces:
            res = locpin.infer_home_work(trace)
            if res.home is not None:
                homes.append((res.home.centroid_lat, res.home.centroid_lon))
        cache_dir.mkdir(parents=True, exist_ok=True)
        ov = osm_mod.residential_overlap(homes, cache_dir=cache_dir)
        if ov is not None:
            out["geolife"]["residential_overlap"] = {
                "n_homes": ov.n_homes,
                "n_inside": ov.n_inside,
                "fraction": ov.fraction,
            }
            log.info("OSM overlap: %d/%d inside residential polygons",
                     ov.n_inside, ov.n_homes)
        else:
            log.warning("OSM extras not installed; skipping residential overlap")

    return out


def _run_schedpredict(loaded: dict[str, datasets.Dataset]) -> dict:
    out: dict = {}
    log = logging.getLogger(__name__)
    for name, ds in loaded.items():
        homes: list[locpin.Cluster | None] = []
        for trace in ds.traces:
            res = locpin.infer_home_work(trace)
            homes.append(res.home)
        scores, n_with_home = schedpredict.predictability_yield(ds.traces, homes)
        mean_pred = sum(scores) / len(scores) if scores else 0.0
        # CI on "successful predictions" defined as predictability above 0.5
        successes = sum(1 for s in scores if s > 0.5)
        ci = stats.wilson_ci(successes, len(scores)) if scores else None
        out[name] = {
            "n_users_with_home": n_with_home,
            "mean_predictability": mean_pred,
            "n_predictable_users": successes,
            "ci": _ci_to_dict(ci) if ci is not None else None,
            "per_user_scores": scores,
        }
        log.info("[%s] mean predictability %.3f (%d/%d above 0.5)",
                 name, mean_pred, successes, len(scores))
    return out


def _run_brokertest(
    loaded: dict[str, datasets.Dataset],
    n_trials: int,
    seed: int,
) -> dict:
    out: dict = {"coarsening": {}, "geo_indist": {}}
    log = logging.getLogger(__name__)

    for interval in COARSE_INTERVALS:
        log.info("Temporal coarsening %d-min", interval)
        out["coarsening"][interval] = {}
        for name, ds in loaded.items():
            coarse, summary = brokertest.coarsen_temporal(ds.traces, interval)
            u = trajlink.unicity(coarse, p=2, n_trials=n_trials,
                                 seed=seed, progress=False)
            home_k, home_n = locpin.cluster_yield(coarse, kind="home")
            out["coarsening"][interval][name] = {
                "reduction": summary.reduction,
                "unicity_p2": u.fraction_unique,
                "unicity_ci": _ci_to_dict(u.ci),
                "home_yield_k": home_k,
                "home_yield_n": home_n,
                "home_yield_fraction": home_k / home_n if home_n else 0.0,
            }

    for eps in GEO_EPSILONS:
        log.info("Geo-indist epsilon=%.3f", eps)
        out["geo_indist"][f"{eps:g}"] = {}
        for name, ds in loaded.items():
            noisy, summary = brokertest.add_planar_laplace_noise(
                ds.traces, epsilon=eps, seed=seed,
            )
            u = trajlink.unicity(noisy, p=2, n_trials=n_trials,
                                 seed=seed, progress=False)
            home_k, home_n = locpin.cluster_yield(noisy, kind="home")
            out["geo_indist"][f"{eps:g}"][name] = {
                "mean_displacement_m": summary.mean_displacement_m,
                "unicity_p2": u.fraction_unique,
                "unicity_ci": _ci_to_dict(u.ci),
                "home_yield_k": home_k,
                "home_yield_n": home_n,
                "home_yield_fraction": home_k / home_n if home_n else 0.0,
            }
    return out


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _setup_logging(log_path: Path) -> None:
    fmt = "%(asctime)s %(levelname)s %(message)s"
    datefmt = "%H:%M:%S"
    formatter = logging.Formatter(fmt, datefmt=datefmt)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    # Stream handler
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(formatter)
    root.addHandler(sh)
    # File handler
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(formatter)
    root.addHandler(fh)


def _trajlink_to_dict(r: trajlink.UnicityResult) -> dict:
    return {
        "p": r.p,
        "delta_s_km": r.delta_s_km,
        "delta_t_min": r.delta_t_min,
        "n_trials": r.n_trials,
        "n_users": r.n_users,
        "fraction_unique": r.fraction_unique,
        "ci": _ci_to_dict(r.ci),
    }


def _ci_to_dict(ci: stats.WilsonCI) -> dict:
    return {
        "point": ci.point,
        "low": ci.low,
        "high": ci.high,
        "n": ci.n,
        "k": ci.k,
        "confidence": ci.confidence,
    }


def _json_default(obj):
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if is_dataclass(obj):
        return asdict(obj)
    raise TypeError(f"Cannot serialise {type(obj).__name__}")


if __name__ == "__main__":
    sys.exit(main())
