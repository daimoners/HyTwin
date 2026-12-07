"""
run_campaign.py
================
Evaluation-campaign harness: for a given scenario (single-site / 3-node /
7-node / 13-node network) and a set of seeds, runs every requested control
strategy under IDENTICAL stochastic conditions per seed (same weather/price/
outage draw -- only the control policy differs) and appends one row of KPIs
per (seed, strategy) to a CSV.

This is a thin wrapper around the framework's own
`hytwin.network.compare.compare_controllers` -- it adds nothing to the
simulation itself, only structured multi-seed logging suitable for building
figures/tables (mean +/- std across seeds) later.

Usage
-----
    python scripts/run_campaign.py \\
        --config config/italy_network_large.yaml \\
        --scenario-name S3_large \\
        --steps 4320 \\
        --seeds 100-109 \\
        --rl-model output/rl_models/S3_large/best_model \\
        --out output/campaign_results/campaign_results.csv

`--seeds` accepts either "A-B" (inclusive range) or a comma list "1,2,3".
Omit `--rl-model` to evaluate only the "none" and "classical" strategies
(useful before a scenario's RL model has finished training).

Runtime note: meant to be run OUT OF BAND (background / nohup / tmux) for
long horizons x many seeds -- it prints one progress line per (seed,
strategy) completed so a `tail -f` on redirected output shows liveness.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from hytwin.simulation.scenario import Scenario  # noqa: E402
from hytwin.network.compare import compare_controllers  # noqa: E402


def parse_seeds(spec: str) -> list[int]:
    if "-" in spec and "," not in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(s) for s in spec.split(",") if s.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-seed KPI campaign for one scenario")
    ap.add_argument("--config", required=True, help="Path to a scenario YAML (single-site or network:)")
    ap.add_argument("--scenario-name", required=True, help="Short label written into the CSV's 'scenario' column")
    ap.add_argument("--steps", type=int, required=True, help="Simulation steps per run (dt=600s -> steps/6 = hours)")
    ap.add_argument("--dt", type=float, default=600.0)
    ap.add_argument("--seeds", required=True, help='"A-B" inclusive range or comma list, e.g. "100-109"')
    ap.add_argument("--rl-model", default=None, help="Path (no .zip) to a trained network RL model; omit to skip 'rl'")
    ap.add_argument("--mpc", action="store_true", help="Include the receding-horizon LP ('optimal') controller as strategy 'mpc'")
    ap.add_argument("--mpc-horizon-hours", type=float, default=6.0, help="MPC forecast/planning horizon [hours] (default: 6.0)")
    ap.add_argument("--out", required=True, help="Output CSV path (appended to if it already exists)")
    ap.add_argument("--soc-target", type=float, default=0.5)
    args = ap.parse_args()

    topo = Scenario.from_yaml(args.config).topology()
    n_sites = len(topo.sites)

    strategies = {"none": "none", "classical": "classical"}
    if args.rl_model:
        from hytwin.control.network_rl_controller import NetworkRLController
        strategies["rl"] = NetworkRLController.factory(args.rl_model)
    if args.mpc:
        from hytwin.control.network_mpc_controller import NetworkMPCController
        strategies["mpc"] = NetworkMPCController.factory(horizon_hours=args.mpc_horizon_hours)

    seeds = parse_seeds(args.seeds)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_path.exists()

    # Idempotency: skip a seed already logged for THIS scenario with ALL
    # requested strategies (running the sim is fully deterministic given a
    # seed, so a re-run would just append byte-identical duplicate rows --
    # this is what silently happened the first time this script was run
    # twice back to back).
    if out_path.exists():
        done = {}
        with out_path.open() as f:
            for row in csv.DictReader(f):
                if row["scenario"] == args.scenario_name:
                    done.setdefault(row["seed"], set()).add(row["strategy"])
        wanted = set(strategies)
        already = [s for s in seeds if wanted.issubset(done.get(str(s), set()))]
        if already:
            print(f"[{datetime.now().isoformat(timespec='seconds')}] "
                  f"{len(already)} seed già presenti per {args.scenario_name} "
                  f"(salto): {already}", flush=True)
        seeds = [s for s in seeds if s not in already]

    print(f"[{datetime.now().isoformat(timespec='seconds')}] scenario={args.scenario_name} "
          f"config={args.config} n_sites={n_sites} steps={args.steps} "
          f"({args.steps * args.dt / 86400:.1f} sim-days) seeds={seeds} "
          f"strategies={list(strategies)}", flush=True)
    if not seeds:
        print(f"[{datetime.now().isoformat(timespec='seconds')}] nulla da fare, esco.", flush=True)
        return

    with out_path.open("a", newline="") as f:
        writer = None
        for seed in seeds:
            t0 = time.perf_counter()
            results = compare_controllers(
                topo, steps=args.steps, seed=seed, dt_seconds=args.dt,
                strategies=strategies, soc_target=args.soc_target,
            )
            elapsed = time.perf_counter() - t0
            for strategy_name, kpis in results.items():
                row = {
                    "scenario": args.scenario_name,
                    "n_sites": n_sites,
                    "steps": args.steps,
                    "seed": seed,
                    "strategy": strategy_name,
                    **kpis,
                }
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                    if write_header:
                        writer.writeheader()
                writer.writerow(row)
            f.flush()
            print(f"[{datetime.now().isoformat(timespec='seconds')}] seed={seed} done "
                  f"in {elapsed:.1f}s ({elapsed/max(1,len(strategies)):.1f}s/strategy)", flush=True)

    print(f"[{datetime.now().isoformat(timespec='seconds')}] campaign complete -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
