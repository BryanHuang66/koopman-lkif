"""Batch Lorenz-63 experiments for nonlinear information flow."""

from __future__ import annotations

from dataclasses import dataclass
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from koopman_lkif import SourcewiseWeakLKIF


@dataclass(frozen=True)
class LorenzConfig:
    rho: float
    dt: float
    n_steps: int
    burn_steps: int
    noise_std: float
    downsample: int
    segments_mode: str


def lorenz63_rhs(x: np.ndarray, *, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0) -> np.ndarray:
    return np.array(
        [
            sigma * (x[1] - x[0]),
            x[0] * (rho - x[2]) - x[1],
            x[0] * x[1] - beta * x[2],
        ],
        dtype=float,
    )


def generate_lorenz63(
    *,
    dt: float,
    n_steps: int,
    burn_steps: int,
    rho: float,
    noise_std: float,
    downsample: int,
) -> np.ndarray:
    x = np.array([1.0, 1.0, 1.0], dtype=float)
    traj = np.zeros((n_steps, 3), dtype=float)
    for t in range(n_steps):
        traj[t] = x
        k1 = lorenz63_rhs(x, rho=rho)
        k2 = lorenz63_rhs(x + 0.5 * dt * k1, rho=rho)
        k3 = lorenz63_rhs(x + 0.5 * dt * k2, rho=rho)
        k4 = lorenz63_rhs(x + dt * k3, rho=rho)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    data = traj[burn_steps:]
    if noise_std > 0.0:
        data = data + np.random.normal(scale=noise_std, size=data.shape)
    if downsample > 1:
        data = data[::downsample]
    return data


def segments_for_mode(mode: str):
    if mode == "single":
        return ((0,), (1,), (2,))
    if mode == "joint_xy_z":
        return ((0, 1), (2,))
    raise ValueError(f"unknown segments_mode: {mode}")


def run_config(config: LorenzConfig):
    data = generate_lorenz63(
        dt=config.dt,
        n_steps=config.n_steps,
        burn_steps=config.burn_steps,
        rho=config.rho,
        noise_std=config.noise_std,
        downsample=config.downsample,
    )
    estimator = SourcewiseWeakLKIF(
        data,
        dt=config.dt * config.downsample,
        segments=segments_for_mode(config.segments_mode),
        polynomial_degree=2,
        ridge_moment=1e-8,
        ridge_weak_action=1e-5,
        ridge_weak_nuisance=1e-3,
    )
    flows, details = estimator.compute_all_pairwise()
    return flows, details


def write_results(path: Path, rows: list[dict]):
    fieldnames = [
        "experiment_id",
        "rho",
        "dt",
        "n_steps",
        "burn_steps",
        "noise_std",
        "downsample",
        "segments_mode",
        "source",
        "target",
        "flow",
        "weak_action_r2",
        "moment_condition_number",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    np.random.seed(0)
    output_dir = Path(__file__).resolve().parent
    output_path = output_dir / "lorenz_suite_results.csv"

    rho_grid = [10.0, 20.0, 24.0, 28.0, 40.0, 60.0]
    noise_grid = [0.0, 0.1, 0.3]
    downsample_grid = [1, 2, 4]
    segments_modes = ["single", "joint_xy_z"]

    rows = []
    experiment_id = 0
    for rho in rho_grid:
        for noise_std in noise_grid:
            for downsample in downsample_grid:
                for segments_mode in segments_modes:
                    config = LorenzConfig(
                        rho=rho,
                        dt=0.005,
                        n_steps=7000,
                        burn_steps=1000,
                        noise_std=noise_std,
                        downsample=downsample,
                        segments_mode=segments_mode,
                    )
                    flows, details = run_config(config)
                    for (target, source), detail in details.items():
                        rows.append(
                            {
                                "experiment_id": experiment_id,
                                "rho": rho,
                                "dt": config.dt,
                                "n_steps": config.n_steps,
                                "burn_steps": config.burn_steps,
                                "noise_std": noise_std,
                                "downsample": downsample,
                                "segments_mode": segments_mode,
                                "source": source,
                                "target": target,
                                "flow": detail.value,
                                "weak_action_r2": detail.weak_action_r2,
                                "moment_condition_number": detail.moment_condition_number,
                            }
                        )
                    experiment_id += 1

    write_results(output_path, rows)
    print(f"Wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
