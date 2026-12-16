# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: MIT AND AGPL-3.0-or-later

"""Simulate episodes of the IZ-TSP100 dataset again from its stored configurations.

    python -m IZ_TSP100.src.replay iz_tsp100 out/ --site atlanta/140 --arm mp_tsp_sp0p5 --route 6611
    python -m IZ_TSP100.src.replay iz_tsp100 out/ --site atlanta/140 --arm morlNg975_s5611 --route 6611 --weights 0.4 0.8

The first argument is the unpacked dataset: `episodes.parquet` gives the reward ranges of the run, `configs/` the
configuration of the arm and `checkpoints/` the policies. The scenario is generated with the `intersection_zoo`
package of the dataset's code repository. Every episode is written as the logger's three tables
(`steps.parquet`, `vehicles.parquet`, `vehicle_events.parquet`), `metadata.json` and the environment's episode
summary (`summary.json`) to `<out>/<city>__<id>/<arm>/route<route>/episodes/`.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from intersection_zoo.env.config import IntersectionZooEnvConfig
from intersection_zoo.env.task_context import PathTaskContext
from intersection_zoo.scenario_generation_wrapper import (
    BusTimetableConfig,
    ScenarioGenerationWrapperWithBusTimetable,
    VehicleAttributeConfig,
)
from intersection_zoo.sumo_adapter import generate_files

from IZ_TSP100.src.dataset import DatasetLogger, DatasetWriter
from IZ_TSP100.src.dataset.utils import sha256_file
from morl_tsp import config
from morl_tsp.environment.env import SumoEnvironment

# controller of the classical arms: phase controller class and whether it follows the signal program
CONTROLLERS = {
    "fixed_time": ("FixedTimePhaseController", True),
    "tsp": ("RuleBasedTSPPhaseController", True),
    "max_pressure": ("MaxPressurePhaseController", False),
    "max_pressure_tsp": ("MaxPressureTSPPhaseController", False),
}
BUS_TIMETABLE = {
    "line_prefix": "tt",
    "maintain_total_vehicles": True,
    "suppress_original_buses": True,
    "allow_route_reuse": True,
    "depart_lane": "0",
    "depart_speed": "5",
    "log_path": None,
}
BUS_ATTRIBUTES = {
    "occupancy_zero_prob": 0.3,
    "occupancy_lognormal_mean": 2.0,
    "occupancy_lognormal_sigma": 0.5,
    "occupancy_max": 50,
    "schedule_deviation_mean": 0.0,
    "schedule_deviation_std": 5.0,
}


def episode_config(root: Path, episode: pd.Series, out: Path) -> dict[str, Any]:
    """The configuration of an episode's run: its arm's template with the values of the intersection and route."""
    site, route = str(episode.site), int(episode.route)
    text = (root / "configs" / f"{episode.config}.json").read_text()
    for placeholder, value in (
        ('"{norm_bus}"', json.dumps([episode.norm_lo_bus, episode.norm_hi_bus])),
        ('"{norm_car}"', json.dumps([episode.norm_lo_car, episode.norm_hi_car])),
        ('"{pen_scale}"', repr(float(episode.pen_scale))),
        ('"{checkpoint}"', "null"),
        ('"{path}"', "null"),
        ("{route}", str(route)),
        ("{timing}", str(route + 1000)),
        ("{site_key}", site.replace("/", "__")),
        ("{site_flat}", site.replace("/", "_")),
        ("{site}", site),
    ):
        text = text.replace(placeholder, value)
    cfg = json.loads(text)
    cfg["log_dir"] = str(out)
    cfg["additional_sumo_cmd"] = (
        f"--statistic-output {out / 'statistics.xml'} --error-log {out / 'sumo_warnings.log'}"
    )
    for model in cfg.pop("baseline_eval_models", []):
        phase_controller, follows_program = CONTROLLERS[model["controller"]]
        cfg.update(phase_controller=phase_controller, fixed_ts=follows_program, actuated_ts=False)
        cfg.update(model.get("sim_config_overrides", {}))
    return cfg


def generate_scenario(cfg: dict[str, Any]) -> tuple[str, str]:
    """Network and route file of the configured intersection, route seed and timing seed."""
    net = Path(config.INTERSECTION_ZOO_DATA_PATH) / cfg["iz_net_rel_paths"][0]
    city, number = net.parts[-3], net.parts[-2]
    scenario_dir = Path(cfg["log_dir"]) / "sumo" / f"{city}_{number}"
    scenario_dir.mkdir(parents=True, exist_ok=True)
    task = PathTaskContext(
        dir=net.parent,
        single_approach=False,
        penetration_rate=cfg.get("electric_penetration_rate", 0),
        temperature_humidity="25_50",
        electric_or_regular="REGULAR",
        demand_version=int(cfg["iz_demand_version"]),
    )
    iz_config = IntersectionZooEnvConfig(
        working_dir=scenario_dir,
        task_context=task,
        visualize_sumo=False,
        simulation_duration=int(cfg["iz_scenario_duration_seconds"]) + cfg["run_up_time"],
        sim_step_duration=cfg["step_length"],
    )
    seed = cfg["iz_bus_gen_seed"]
    timetable = BUS_TIMETABLE | {
        "bus_seed": seed,
        "bus_route_seed": cfg["iz_bus_route_seed"],
        "bus_timing_seed": cfg["iz_bus_timing_seed"],
    }
    ScenarioGenerationWrapperWithBusTimetable(generate_files).generate(
        config=iz_config,
        attribute_config=VehicleAttributeConfig(**BUS_ATTRIBUTES),
        prefix="",
        seed=seed,
        task_context=task,
        bus_config=BusTimetableConfig(**(timetable | cfg["iz_bus_timetable_config"])),
    )
    return str(scenario_dir / "sumo" / "net.net.xml"), str(scenario_dir / "sumo" / "routes.rou.xml")


class Policy:
    """A released per-intersection policy: Q-network over the observation and the weights [w_bus, w_car]."""

    def __init__(self, path: Path):
        arrays = np.load(path)
        meta = json.loads(str(arrays["meta"]))
        layers: list[torch.nn.Module] = []
        for i in range(meta["layers"]):
            weight, bias = arrays[f"w{i}"], arrays[f"b{i}"]
            linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
            with torch.no_grad():
                linear.weight.copy_(torch.from_numpy(weight))
                linear.bias.copy_(torch.from_numpy(bias))
            layers += [linear, torch.nn.ReLU()]
        self.net = torch.nn.Sequential(*layers[:-1])
        self.phases = int(meta["phases"])
        self.identity = str(meta["source"])
        self.step = int(meta["step"])

    @torch.no_grad()
    def act(self, observation: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> int:
        """The feasible phase with the largest weighted value."""
        obs = torch.as_tensor(observation).float()
        w = torch.as_tensor(weights).float()
        q_values = self.net(torch.cat((obs, w), dim=w.dim() - 1)).view(-1, self.phases, len(w))
        scores = torch.einsum("r,bar->ba", w, q_values)
        scores = scores.masked_fill(
            ~torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0), -torch.inf
        )
        return int(torch.argmax(scores, dim=1).item())


def build_env(cfg: dict[str, Any], policy: Policy | None) -> DatasetLogger:
    """Environment of the run, wrapped by the logger."""
    net_file, route_file = generate_scenario(cfg)
    kwargs = {k: v for k, v in cfg.items() if k in inspect.signature(SumoEnvironment).parameters}
    kwargs.update(
        scenarios=[(net_file, route_file)],
        agent_id="TL",
        eval_mode=True,
        multi_objective=policy is not None,
        collect_history=False,
    )
    if cfg.get("track_standstill") is not None:
        kwargs["out_standstill_name"] = f"{cfg['log_dir']}/standstill/standstill"
    logging = cfg["dataset_logging"]
    metadata = {
        "policy_training_seed": cfg.get("policy_training_seed"),
        "checkpoint_identity": None if policy is None else policy.identity,
        "checkpoint_step": None if policy is None else policy.step,
        "collection_mode": "deterministic",
        "sumo_seed": cfg.get("random_seed"),
        "scenario_seed": cfg["iz_seed"],
        "route_seed": cfg["iz_bus_route_seed"],
        "timing_seed": cfg["iz_bus_timing_seed"],
    }
    return DatasetLogger(
        SumoEnvironment(**kwargs),
        DatasetWriter(Path(cfg["log_dir"])),
        controller_name=str(logging["controller_name"]),
        scenario_id=str(logging["scenario_id"]),
        net_file=net_file,
        route_file=route_file,
        controller_config=cfg,
        metadata_overrides=metadata | logging["metadata"],
    )


def run_episode(env: DatasetLogger, policy: Policy | None, weights: np.ndarray) -> None:
    """One episode; the logger writes it when it ends."""
    env.configure(weights)
    observation, _ = env.reset()
    done = False
    while not done:
        action = (
            None
            if policy is None
            else policy.act(np.asarray(observation), weights, env.action_mask())
        )
        observation, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    summary = {k: v for k, v in info["episode_info"].items() if isinstance(v, (int, float))}
    (env.last_episode_dir / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n"
    )


def replay(
    root: Path, out: Path, site: str, arm: str, route: int, weights: list[float] | None = None
) -> Path:
    """Simulate the episodes of one (intersection, arm, route) again; returns the output directory."""
    episodes = pd.read_parquet(root / "episodes.parquet")
    episodes = episodes[(episodes.site == site) & (episodes.arm == arm) & (episodes.route == route)]
    if episodes.empty:
        raise ValueError(f"The dataset has no episode of {site}, {arm}, route {route}.")
    run_dir = out / site.replace("/", "__") / arm / f"route{route}"
    cfg = episode_config(root, episodes.iloc[0], run_dir)
    policy = None
    if cfg.get("policy_training_seed") is not None:
        checkpoints = pd.read_csv(root / "checkpoints" / "checkpoints.csv")
        entry = checkpoints[(checkpoints.site == site) & (checkpoints.arm == arm)].iloc[0]
        if sha256_file(root / entry.file) != entry.sha256:
            raise ValueError(f"{entry.file} does not have the SHA-256 of checkpoints.csv.")
        policy = Policy(root / entry.file)
    env = build_env(cfg, policy)
    try:
        if policy is None:
            run_episode(env, None, np.asarray([0.5, 0.5]))
        else:
            for pair in cfg["morl_eval_weights"]:
                if weights is None or any(abs(pair[0] - w) < 1e-9 for w in weights):
                    run_episode(env, policy, np.asarray(pair, dtype=np.float64))
    finally:
        env.close()
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulate episodes of the IZ-TSP100 dataset again.")
    ap.add_argument("root", type=Path, help="dataset directory")
    ap.add_argument("out", type=Path, help="output directory")
    ap.add_argument("--site", required=True, help="intersection as city/id")
    ap.add_argument(
        "--arm", required=True, help="controller arm, e.g. fixed_ts, mp_tsp_sp0p5, morlNg975_s5611"
    )
    ap.add_argument("--route", required=True, type=int, help="route seed, 6611 to 6630")
    ap.add_argument(
        "--weights", nargs="+", type=float, help="bus weights of an RL arm (default: all logged)"
    )
    a = ap.parse_args()
    print(replay(a.root, a.out.resolve(), a.site, a.arm, a.route, a.weights))


if __name__ == "__main__":
    main()
