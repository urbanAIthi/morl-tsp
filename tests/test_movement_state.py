# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: MIT AND AGPL-3.0-or-later

import numpy as np

from morl_tsp.environment.movement_state import (
    MOVEMENT_FEATURE_NAMES,
    PHASE_FEATURE_NAMES,
    add_queue_features,
    base_state,
    movement_lane_groups,
)

STATIC = {
    "movement_ids": ["link-0", "link-1", "link-2"],
    "phase_ids": [0, 1],
    "phase_to_movement_incidence": {"0": [1, 1, 0], "1": [0, 0, 1]},
    "movement_to_incoming_lane": {"link-0": "a_0", "link-1": "a_0", "link-2": "b_0"},
    "lane_lengths": {"a_0": 300.0, "b_0": 125.0},
    "speed_limits": {"a_0": 10.0, "b_0": 25.0},
    "max_vehicles_per_lane": 250.0 / 7.5,
    "state_range_m": 250.0,
    "max_green_s": 50.0,
}
STEP = {
    "current_phase": 0,
    "previous_phase": 0,
    "time_since_phase_start_s": 25.0,
    "min_green_satisfied": True,
    "max_green_remaining_s": 28.0,
    "phase_last_seen_s": [0.0, 450.0],
}


def vehicle(order, movement, queued, is_bus=False):
    return {
        "snapshot_order": order,
        "vehicle_id": f"v{order}",
        "movement_id": movement,
        "queue_flag": queued,
        "is_bus": is_bus,
        "normalized_delay": 1.5,
        "distance_to_stopline_m": 50.0,
        "eta_to_stopline_s": 10.0,
        "schedule_deviation_s": 60.0,
        "occupancy": 25.0,
    }


def state():
    vehicles = [
        vehicle(0, "link-0", True),
        vehicle(1, "link-1", False),
        vehicle(2, "link-2", True, is_bus=True),
    ]
    movement, phase = base_state(STEP, vehicles, STATIC)
    incidence = np.asarray([[1, 1, 0], [0, 0, 1]], np.float32)
    return add_queue_features(movement, phase, incidence, movement_lane_groups(STATIC), 50.0)


def test_shapes_follow_the_feature_names():
    movement, phase = state()
    assert movement.shape == (3, len(MOVEMENT_FEATURE_NAMES))
    assert phase.shape == (2, len(PHASE_FEATURE_NAMES))


def test_movements_of_one_lane_share_its_counts():
    movement, _ = state()
    vehicles = MOVEMENT_FEATURE_NAMES.index("lane_vehicles_log1p")
    queue = MOVEMENT_FEATURE_NAMES.index("lane_queue_log1p")
    assert movement[0, vehicles] == movement[1, vehicles] == np.float32(np.log1p(2))
    assert movement[0, queue] == np.float32(np.log1p(1))
    assert movement[2, MOVEMENT_FEATURE_NAMES.index("bus_occupancy_norm")] == 0.5


def test_timing_is_independent_of_the_green_limits():
    _, phase = state()
    assert phase[0, PHASE_FEATURE_NAMES.index("time_since_phase_start_norm")] == np.float32(
        25.0 / 120.0
    )
    assert phase[0, PHASE_FEATURE_NAMES.index("maximum_green_remaining_norm")] == 0.0
    assert phase[1, PHASE_FEATURE_NAMES.index("phase_last_seen_norm")] == 1.0


def test_pressure_margin_is_antisymmetric_for_two_phases():
    _, phase = state()
    margin = phase[:, PHASE_FEATURE_NAMES.index("pressure_margin_slog1p")]
    assert margin[0] == -margin[1] == np.float32(np.log1p(1))
