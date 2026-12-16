# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: MIT AND AGPL-3.0-or-later

"""The replay of an IZ-TSP100 episode. The simulation test needs the dataset (IZTSP_ROOT) and SUMO."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("intersection_zoo")
replay = pytest.importorskip("IZ_TSP100.src.replay")

ROOT = os.environ.get("IZTSP_ROOT")

TEMPLATE = """{
 "baseline_eval_models": [{"controller": "max_pressure_tsp", "name": "mp_tsp_sp0p3",
   "sim_config_overrides": {"max_green": 50, "max_pressure_bus_priority_weight": 0.3, "min_green": 20}}],
 "iz_bus_route_seed": {route},
 "iz_bus_timing_seed": {timing},
 "iz_net_rel_paths": ["{site}/net.net.xml"],
 "log_dir": "{path}",
 "max_green": 120,
 "min_green": 10,
 "name": "{site_key}__route{route}",
 "phase_controller": "BasicPhaseController",
 "reward_scales": {"mean_delay_bus": "{norm_bus}", "mean_delay_nonbus": "{norm_car}"},
 "shared_reward_penalties": {"nonbus_tail_guardrail": {"alpha": 0.1, "coefficient": 0.25, "scale": "{pen_scale}", "threshold": 120.0}}
}"""


def test_episode_config_fills_the_template(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "mp_tsp_sp0p3.json").write_text(TEMPLATE)
    episode = pd.Series(
        dict(site="atlanta/140", route=6611, config="mp_tsp_sp0p3", norm_lo_bus=-150.0, norm_hi_bus=0.0,
             norm_lo_car=-40.0, norm_hi_car=0.0, pen_scale=64.5)
    )  # fmt: skip
    cfg = replay.episode_config(tmp_path, episode, tmp_path / "out")
    assert cfg["iz_net_rel_paths"] == ["atlanta/140/net.net.xml"]
    assert (cfg["iz_bus_route_seed"], cfg["iz_bus_timing_seed"]) == (6611, 7611)
    assert cfg["reward_scales"] == {
        "mean_delay_bus": [-150.0, 0.0],
        "mean_delay_nonbus": [-40.0, 0.0],
    }
    assert cfg["shared_reward_penalties"]["nonbus_tail_guardrail"]["scale"] == 64.5
    assert cfg["phase_controller"] == "MaxPressureTSPPhaseController"
    assert (cfg["min_green"], cfg["max_green"], cfg["max_pressure_bus_priority_weight"]) == (
        20,
        50,
        0.3,
    )
    assert cfg["name"] == "atlanta__140__route6611"


def test_policy_picks_the_best_feasible_phase(tmp_path):
    meta = dict(layers=1, phases=3, step=1, source="test")
    weight = np.zeros((6, 4), np.float32)
    weight[:, 0] = [
        1,
        0,
        3,
        0,
        2,
        0,
    ]  # bus value of the phases 0, 1, 2 from the first observation entry
    np.savez(
        tmp_path / "policy.npz",
        meta=np.array(json.dumps(meta)),
        w0=weight,
        b0=np.zeros(6, np.float32),
    )
    policy = replay.Policy(tmp_path / "policy.npz")
    obs, w = np.asarray([1.0, 0.0], np.float32), np.asarray([1.0, 0.0])
    assert policy.act(obs, w, np.array([True, True, True])) == 1
    assert policy.act(obs, w, np.array([True, False, True])) == 2


@pytest.mark.skipif(not ROOT, reason="IZTSP_ROOT not set")
def test_replayed_decisions_equal_the_released_ones(tmp_path):
    root = Path(ROOT)
    run_dir = replay.replay(root, tmp_path, "salt-lake-city/78", "max_pressure", 6611)
    steps = pd.read_parquet(run_dir / "episodes" / "episode-000000" / "steps.parquet")
    episodes = pd.read_parquet(root / "episodes.parquet")
    episode = episodes[
        (episodes.site == "salt-lake-city/78")
        & (episodes.arm == "max_pressure")
        & (episodes.route == 6611)
    ].iloc[0]
    released = pd.read_parquet(
        root / "decisions" / "salt-lake-city__78.parquet",
        filters=[("episode", "=", int(episode.episode))],
    )
    assert steps.executed_action.tolist() == released.executed_action.tolist()
    assert steps.signal_state.tolist() == released.signal_state.astype(str).tolist()
