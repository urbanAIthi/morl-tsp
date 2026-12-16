# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: MIT AND AGPL-3.0-or-later

"""Movement and phase state of an intersection, independent of its layout.

One token per movement (controlled link) and one per green phase, with the incidence between them.
`TransferableMovementSCObservation` is the flat form the per-intersection MORL policies of the IZ-TSP100
dataset observe.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from heapq import nlargest
from typing import TYPE_CHECKING, Any

import numpy as np
from gymnasium import spaces

from IZ_TSP100.src.dataset.logger import (
    capture_decision,
    controlled_links,
    extract_intersection_metadata,
)

from .observations import ObservationFunction
from .typing import obs_type

if TYPE_CHECKING:
    from .traffic_signal import TrafficSignal

MOVEMENT_FEATURE_NAMES = (
    "vehicle_density",
    "queue_density",
    "mean_delay_norm",
    "cvar_delay_norm",
    "idle_co2_norm",
    "lane_capacity_norm",
    "speed_limit_norm",
    "bus_density",
    "nearest_bus_distance_norm",
    "nearest_bus_eta_norm",
    "bus_schedule_deviation_norm",
    "bus_occupancy_norm",
    "bus_dwell_probability",
    "bus_dwell_mean_norm",
    "bus_dwell_std_norm",
    "lane_vehicles_log1p",
    "lane_queue_log1p",
)
PHASE_FEATURE_NAMES = (
    "active_phase",
    "phase_last_seen_norm",
    "time_since_phase_start_norm",
    "minimum_green_satisfied",
    "maximum_green_remaining_norm",
    "served_vehicle_density",
    "served_bus_density",
    "pressure_margin_slog1p",
    "served_queue_log1p",
    "served_vehicles_log1p",
)
_BASE_MOVEMENT_FEATURES = 15
_BASE_PHASE_FEATURES = 7
_TIMING_DIVISOR_S = 120.0


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _tail_mean(values: list[float], alpha: float = 0.10) -> float:
    if not values:
        return 0.0
    count = max(1, math.ceil(alpha * len(values)))
    return float(sum(nlargest(count, values)) / count)


def _slog1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def incidence_matrix(static: Mapping[str, Any]) -> np.ndarray:
    """[phases, movements]: 1 where the phase gives the movement green."""
    mapping = static["phase_to_movement_incidence"]
    return np.stack(
        [np.asarray(mapping[str(int(p))], dtype=np.float32) for p in static["phase_ids"]], axis=0
    )


def movement_lane_groups(static: Mapping[str, Any]) -> np.ndarray:
    """Per movement, the index of its incoming lane; movements that share a lane share the index."""
    lanes = [str(static["movement_to_incoming_lane"][str(m)]) for m in static["movement_ids"]]
    index = {lane: position for position, lane in enumerate(dict.fromkeys(lanes))}
    return np.asarray([index[lane] for lane in lanes], dtype=np.int16)


def base_state(
    step: Mapping[str, Any],
    vehicles: Sequence[Mapping[str, Any]],
    static: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Movement features [movements, 15] and phase features [phases, 7] of one decision."""
    vehicle_rows = sorted(vehicles, key=lambda row: int(row.get("snapshot_order", 0)))
    movement_ids = [str(value) for value in static["movement_ids"]]
    phase_ids = [int(value) for value in static["phase_ids"]]
    incidence = incidence_matrix(static)
    capacity = max(_finite(static["max_vehicles_per_lane"], 1.0), 1e-6)
    state_range = max(_finite(static["state_range_m"], 1.0), 1e-6)

    rows_by_movement: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in vehicle_rows:
        movement_id = row.get("movement_id")
        if movement_id is not None and str(movement_id) in movement_ids:
            rows_by_movement[str(movement_id)].append(row)

    movement_features: np.ndarray = np.zeros(
        (len(movement_ids), _BASE_MOVEMENT_FEATURES), dtype=np.float32
    )
    incoming_lanes = static["movement_to_incoming_lane"]
    lane_lengths = static["lane_lengths"]
    speed_limits = static["speed_limits"]
    for index, movement_id in enumerate(movement_ids):
        movement_rows = rows_by_movement.get(movement_id, [])
        buses = [row for row in movement_rows if bool(row.get("is_bus", False))]
        delays = [_finite(row.get("normalized_delay")) for row in movement_rows]
        lane_id = str(incoming_lanes[movement_id])
        nearest_bus = min(
            buses,
            key=lambda row: (
                _finite(row.get("distance_to_stopline_m"), state_range),
                str(row.get("vehicle_id", "")),
            ),
            default=None,
        )
        if nearest_bus is None:
            bus_features = [0.0] * 7
        else:
            bus_distance = _finite(nearest_bus.get("distance_to_stopline_m"), state_range)
            bus_eta = _finite(nearest_bus.get("eta_to_stopline_s"), 300.0)
            schedule_deviation = _finite(nearest_bus.get("schedule_deviation_s"), -120.0)
            bus_features = [
                1.0 - _clip01(bus_distance / state_range),
                _clip01(bus_eta / 300.0),
                _clip01((schedule_deviation + 120.0) / 720.0),
                _clip01(_finite(nearest_bus.get("occupancy")) / 50.0),
                _clip01(_finite(nearest_bus.get("dwell_time_p0"))),
                _clip01(_finite(nearest_bus.get("dwell_time_mean_s")) / 60.0),
                _clip01(_finite(nearest_bus.get("dwell_time_std_s")) / 30.0),
            ]
        movement_features[index] = np.asarray(
            [
                len(movement_rows) / capacity,
                sum(bool(row.get("queue_flag", False)) for row in movement_rows) / capacity,
                (sum(delays) / len(delays) if delays else 0.0) / 30.0,
                _tail_mean(delays) / 30.0,
                sum(_finite(row.get("idle_co2_emission")) for row in movement_rows) / 1000.0,
                _clip01(_finite(lane_lengths.get(lane_id)) / state_range),
                _clip01(_finite(speed_limits.get(lane_id)) / 20.0),
                len(buses) / capacity,
                *bus_features,
            ],
            dtype=np.float32,
        )

    phase_features: np.ndarray = np.zeros((len(phase_ids), _BASE_PHASE_FEATURES), dtype=np.float32)
    phase_last_seen = list(step.get("phase_last_seen_s", []))
    selected_phase = int(step.get("previous_phase", step["current_phase"]))
    max_green = max(_finite(static["max_green_s"], 1.0), 1e-6)
    vehicle_density = movement_features[:, 0]
    bus_density = movement_features[:, 7]
    incident_counts = np.maximum(incidence.sum(axis=1), 1.0)
    for index, phase_id in enumerate(phase_ids):
        is_active = phase_id == selected_phase
        phase_features[index] = np.asarray(
            [
                float(is_active),
                _finite(phase_last_seen[phase_id] if phase_id < len(phase_last_seen) else 0.0)
                / 300.0,
                _finite(step.get("time_since_phase_start_s")) / max_green if is_active else 0.0,
                float(bool(step.get("min_green_satisfied", False))) if is_active else 0.0,
                _finite(step.get("max_green_remaining_s")) / max_green if is_active else 0.0,
                float(np.dot(incidence[index], vehicle_density) / incident_counts[index]),
                float(np.dot(incidence[index], bus_density) / incident_counts[index]),
            ],
            dtype=np.float32,
        )
    return movement_features, phase_features


def add_queue_features(
    movement_features: np.ndarray,
    phase_features: np.ndarray,
    incidence: np.ndarray,
    lane_group: np.ndarray,
    max_green_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Append the lane counts per movement and the pressure margin and served counts per phase.

    Counts are recovered from the densities (`density * max_vehicles_per_lane`). The timing columns are made
    independent of the controller's green limits: time since phase start in units of 120 s, maximum green remaining
    0, phase last seen clipped at 300 s.
    """
    capacity = 250.0 / 7.5
    movement_features = np.asarray(movement_features, np.float32)
    phase_features = np.array(phase_features, np.float32)
    vehicles = np.rint(movement_features[..., 0] * capacity)
    queued = np.rint(movement_features[..., 1] * capacity)
    same_lane = (lane_group[:, None] == lane_group[None, :]).astype(np.float32)
    lane_queued = np.einsum("...mn,...n->...m", same_lane, queued)
    lane_vehicles = np.einsum("...mn,...n->...m", same_lane, vehicles)
    pressure = np.einsum("...pm,...m->...p", incidence, lane_queued)
    order = np.sort(pressure, axis=-1)
    top = order[..., -1:]
    second = order[..., -2:-1] if pressure.shape[-1] > 1 else top
    other = np.where(pressure >= top, second, top)
    margin = _slog1p(pressure - other)
    served_queue = np.einsum("...pm,...m->...p", incidence, queued)
    served_vehicles = np.einsum("...pm,...m->...p", incidence, vehicles)

    phase_features[..., 2] *= np.asarray(max_green_s, np.float32) / _TIMING_DIVISOR_S
    phase_features[..., 4] = 0.0
    phase_features[..., 1] = np.minimum(phase_features[..., 1], 1.0)
    phase_features = np.concatenate(
        [
            phase_features,
            margin[..., None],
            np.stack([np.log1p(served_queue), np.log1p(served_vehicles)], -1),
        ],
        -1,
    )
    movement_features = np.concatenate(
        [movement_features, np.stack([np.log1p(lane_vehicles), np.log1p(lane_queued)], -1)], -1
    )
    return movement_features.astype(np.float32), phase_features.astype(np.float32)


class TransferableMovementSCObservation(ObservationFunction):
    """Flat movement and phase state: movement features, movement mask, phase features, phase mask, incidence."""

    def __init__(self, ts: TrafficSignal):
        self._static: dict[str, Any] | None = None
        self._movement_count = len(controlled_links(ts))
        self._phase_count = int(ts.num_green_phases)
        super().__init__(ts)

    def _static_metadata(self) -> dict[str, Any]:
        if self._static is None:
            self._static = asdict(extract_intersection_metadata(self.env, net_file_hash="live"))
            self._lane_group = movement_lane_groups(self._static)
            self._incidence = incidence_matrix(self._static)
        return self._static

    def __call__(self) -> obs_type:
        static = self._static_metadata()
        snapshot = capture_decision(self.env, "live", 0)
        movement, phase = base_state(
            {
                "current_phase": snapshot.current_phase,
                "previous_phase": snapshot.previous_phase,
                "time_since_phase_start_s": snapshot.time_since_phase_start_s,
                "min_green_satisfied": snapshot.min_green_satisfied,
                "max_green_remaining_s": snapshot.max_green_remaining_s,
                "phase_last_seen_s": snapshot.phase_last_seen_s,
            },
            [asdict(record) for record in snapshot.vehicles],
            static,
        )
        movement, phase = add_queue_features(
            movement, phase, self._incidence, self._lane_group, float(static["max_green_s"])
        )
        return np.concatenate(
            [
                movement.reshape(-1),
                np.ones(self._movement_count, dtype=np.float32),
                phase.reshape(-1),
                np.ones(self._phase_count, dtype=np.float32),
                self._incidence.reshape(-1),
            ]
        )

    def observation_space(self) -> spaces.Box:
        return spaces.Box(
            low=np.zeros(self._observation_len(), dtype=np.float32),
            high=np.full(self._observation_len(), np.inf, dtype=np.float32),
        )

    def _observation_len(self) -> int:
        return (
            self._movement_count * len(MOVEMENT_FEATURE_NAMES)
            + self._movement_count
            + self._phase_count * len(PHASE_FEATURE_NAMES)
            + self._phase_count
            + self._phase_count * self._movement_count
        )

    def _get_dict_obs(self) -> dict[str, Any]:
        raise NotImplementedError

    def _init_additional_obs(self) -> None:
        return None
