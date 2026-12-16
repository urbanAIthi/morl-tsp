# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: MIT AND AGPL-3.0-or-later

"""Episode logger of the IZ-TSP100 dataset.

`DatasetLogger` wraps a `SumoEnvironment` and records at every decision the signal state, the action mask, the
rewards and the vehicles within range of the signal; when a vehicle leaves the range (or the episode ends) it adds
one crossing record for it. At the end of an episode `DatasetWriter` writes everything to disk.

`controlled_links`, `extract_intersection_metadata` and `capture_decision` are also used by
`morl_tsp.environment.movement_state`: the transferable state of the MORL policies is computed from the same
records that the dataset stores, so it can be rebuilt from the dataset.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from .io import DatasetWriter
from .schema import (
    EpisodeMetadata,
    IntersectionMetadata,
    StepRecord,
    VehicleEventRecord,
    VehicleRecord,
)
from .utils import sha256_file, stable_hash, utc_now_iso

_EPISODE_METADATA_FIELDS = frozenset(
    field.name for field in fields(EpisodeMetadata)
)


def _safe_call(obj: Any, name: str, *args: Any, default: Any = None) -> Any:
    try:
        return getattr(obj, name)(*args)
    except Exception:
        return default


def _edge_from_lane(lane_id: str) -> str:
    edge_id, separator, lane_index = lane_id.rpartition("_")
    return edge_id if separator and lane_index.isdigit() else lane_id


def _reward_value(
    names: list[str], values: list[float], candidates: tuple[str, ...]
) -> float | None:
    for candidate in candidates:
        if candidate in names:
            return float(values[names.index(candidate)])
    return None


def controlled_links(ts: Any) -> list[dict[str, Any]]:
    raw_links = _safe_call(ts.sumo.trafficlight, "getControlledLinks", ts.id, default=()) or ()
    links: list[dict[str, Any]] = []
    for link_index, alternatives in enumerate(raw_links):
        if not alternatives:
            continue
        incoming_lane, outgoing_lane, via_lane = alternatives[0][:3]
        links.append(
            {
                "movement_id": f"link-{link_index}",
                "link_index": link_index,
                "incoming_lane": str(incoming_lane),
                "outgoing_lane": str(outgoing_lane),
                "via_lane": str(via_lane),
            }
        )
    return links


def extract_intersection_metadata(
    env: Any,
    *,
    net_file: str = "",
    net_file_hash: str = "",
) -> IntersectionMetadata:
    ts = env.traffic_signals[env.tls_id]
    mapper = ts.intersection_mapper
    ordered_lanes = [str(lane) for lane in mapper.ordered_lanes]
    incoming_lanes = list(ordered_lanes)
    links = controlled_links(ts)
    outgoing_lanes = sorted({link["outgoing_lane"] for link in links})
    all_phases = list(ts.all_phases)
    phase_states = [str(phase.state) for phase in all_phases]
    movement_ids = [str(link["movement_id"]) for link in links]

    phase_to_movement: dict[str, list[int]] = {}
    phase_to_lane: dict[str, list[int]] = {}
    for phase_index, phase_state in enumerate(phase_states):
        movement_bits = [
            int(
                int(link["link_index"]) < len(phase_state)
                and phase_state[int(link["link_index"])].lower() == "g"
            )
            for link in links
        ]
        phase_to_movement[str(phase_index)] = movement_bits
        phase_to_lane[str(phase_index)] = [
            int(
                any(
                    bit and link["incoming_lane"] == lane
                    for bit, link in zip(movement_bits, links, strict=True)
                )
            )
            for lane in ordered_lanes
        ]

    bus_routes: dict[str, list[str]] = {}

    resolved_net_hash = net_file_hash or sha256_file(net_file)
    static_metadata_id = stable_hash(
        {"intersection_id": str(ts.id), "net_file_hash": resolved_net_hash}
    )[:24]
    return IntersectionMetadata(
        static_metadata_id=static_metadata_id,
        intersection_id=str(ts.id),
        net_file_hash=resolved_net_hash,
        ordered_lanes=ordered_lanes,
        incoming_lanes=incoming_lanes,
        outgoing_lanes=outgoing_lanes,
        lane_lengths={
            lane: float(_safe_call(ts.sumo.lane, "getLength", lane, default=0.0))
            for lane in ordered_lanes
        },
        speed_limits={
            lane: float(ts.speed_limit_per_lane.get(lane, 0.0)) for lane in ordered_lanes
        },
        lane_to_approach_mapping={
            lane: (
                None
                if mapper.canonical_mapping.get(lane) is None
                else str(mapper.canonical_mapping[lane])
            )
            for lane in ordered_lanes
        },
        approach_ids=sorted(
            {str(value) for value in mapper.canonical_mapping.values() if value is not None}
        ),
        movement_ids=movement_ids,
        movement_to_incoming_lane={
            str(link["movement_id"]): str(link["incoming_lane"]) for link in links
        },
        movement_to_outgoing_lane={
            str(link["movement_id"]): str(link["outgoing_lane"]) for link in links
        },
        phase_ids=list(range(int(ts.num_green_phases))),
        green_phase_ids=list(range(int(ts.num_green_phases))),
        yellow_phase_ids=list(range(int(ts.num_green_phases), len(all_phases))),
        phase_states=phase_states,
        phase_to_movement_incidence=phase_to_movement,
        phase_to_lane_incidence=phase_to_lane,
        phase_duration_defaults={
            str(index): float(getattr(phase, "duration", 0.0))
            for index, phase in enumerate(all_phases)
        },
        min_green_s=float(ts.min_green),
        max_green_s=float(ts.max_green),
        yellow_duration_s=float(ts.yellow_time),
        all_red_duration_s=float(getattr(env, "all_red_phase_length", 0.0) or 0.0),
        state_range_m=float(ts.state_range),
        max_vehicles_per_lane=float(ts.max_q_in_state),
        bus_routes=bus_routes,
        controlled_links=links,
    )


def _next_tls_link_index(ts: Any, vehicle_id: str) -> int | None:
    next_tls = _safe_call(ts.sumo.vehicle, "getNextTLS", vehicle_id, default=()) or ()
    for tls_id, tls_index, _distance, _state in next_tls:
        if str(tls_id) == str(ts.id):
            return int(tls_index)
    return None


def _vehicle_records(
    env: Any,
    *,
    episode_id: str,
    step_idx: int,
    time_s: float,
) -> list[VehicleRecord]:
    ts = env.traffic_signals[env.tls_id]
    records: list[VehicleRecord] = []
    for snapshot_order, (vehicle_id, state) in enumerate(ts.vids_in_state.items()):
        distance, speed, mapped_lane = state
        vehicle = ts.sumo.vehicle
        is_bus = vehicle_id in ts.buses_in_state
        bus = env.buses[vehicle_id] if is_bus and vehicle_id in env.buses else None
        lane_id = str(_safe_call(vehicle, "getLaneID", vehicle_id, default=mapped_lane))
        edge_id = str(
            _safe_call(vehicle, "getRoadID", vehicle_id, default=_edge_from_lane(lane_id))
        )
        route_id = str(_safe_call(vehicle, "getRouteID", vehicle_id, default=""))
        vehicle_type = str(_safe_call(vehicle, "getTypeID", vehicle_id, default=""))
        acceleration = float(_safe_call(vehicle, "getAcceleration", vehicle_id, default=0.0))
        waiting_time = float(_safe_call(vehicle, "getWaitingTime", vehicle_id, default=0.0))
        accumulated_waiting = float(
            _safe_call(vehicle, "getAccumulatedWaitingTime", vehicle_id, default=waiting_time)
        )
        time_loss = float(_safe_call(vehicle, "getTimeLoss", vehicle_id, default=0.0))
        entry_time = float(ts.vid_enter_time.get(vehicle_id, time_s))
        free_flow_time = float(ts.free_flow_time_per_lane.get(mapped_lane, 0.0))
        elapsed = max(0.0, time_s - entry_time)
        delay = max(0.0, elapsed - free_flow_time)
        normalized_delay = max(0.0, (elapsed - free_flow_time) / (free_flow_time + 1e-6))
        link_index = _next_tls_link_index(ts, vehicle_id)
        served = [
            bool(
                link_index is not None
                and link_index < len(phase.state)
                and phase.state[link_index].lower() == "g"
            )
            for phase in ts.green_phases
        ]
        occupancy = float(
            getattr(bus, "occupancy", getattr(env, "default_occupancy", 1.0))
            if is_bus
            else getattr(env, "default_occupancy", 1.0)
        )
        records.append(
            VehicleRecord(
                episode_id=episode_id,
                step_idx=step_idx,
                time_s=time_s,
                snapshot_order=snapshot_order,
                vehicle_id=str(vehicle_id),
                vehicle_type=vehicle_type,
                is_bus=is_bus,
                lane_id=lane_id,
                mapped_lane_id=str(mapped_lane),
                edge_id=edge_id,
                route_id=route_id,
                position_on_lane_m=float(
                    _safe_call(vehicle, "getLanePosition", vehicle_id, default=0.0)
                ),
                distance_to_stopline_m=float(distance),
                speed_mps=float(speed),
                acceleration_mps2=acceleration,
                waiting_time_s=waiting_time,
                accumulated_waiting_time_s=accumulated_waiting,
                time_loss_s=time_loss,
                state_entry_time_s=entry_time,
                accumulated_delay_s=delay,
                normalized_delay=normalized_delay,
                eta_to_stopline_s=(
                    float(distance) / abs(float(speed)) if abs(float(speed)) > 1e-9 else None
                ),
                queue_flag=float(speed) < 1.0,
                approach_id=(
                    None
                    if ts.intersection_mapper.canonical_mapping.get(mapped_lane) is None
                    else str(ts.intersection_mapper.canonical_mapping[mapped_lane])
                ),
                movement_id=None if link_index is None else f"link-{link_index}",
                occupancy=occupancy,
                schedule_deviation_s=(None if bus is None else float(getattr(bus, "delay", 0.0))),
                bus_route_id=None if bus is None else str(getattr(bus, "line", route_id)),
                served_by_current_phase=(
                    0 <= int(ts.current_phase) < len(served) and served[int(ts.current_phase)]
                ),
                served_by_candidate_phases=served,
                tls_link_index=link_index,
                at_bus_stop=None if bus is None else bool(getattr(bus, "at_bus_stop", False)),
                dwell_time_p0=None if bus is None else 0.0,
                dwell_time_mean_s=None if bus is None else 0.0,
                dwell_time_std_s=None if bus is None else 0.0,
                idle_co2_emission=float(
                    _safe_call(ts, "get_iz_vehicle_idle_emissions", vehicle_id, default=0.0)
                ),
            )
        )
    return records


def _authoritative_action_mask(env: Any) -> list[bool]:
    """The environment's action mask for the current decision."""
    action_mask = getattr(env, "action_mask", None)
    if not callable(action_mask):
        raise AttributeError(
            "The logged environment does not expose the public action_mask() API; "
            "the canonical dataset cannot record an authoritative action mask."
        )
    return [bool(value) for value in np.asarray(action_mask(), dtype=bool).reshape(-1)]


def _phase_last_seen_seconds(ts: Any) -> list[float]:
    """Seconds since each green phase was last active, in phase order."""
    metrics = getattr(ts, "green_phase_last_seen_s", None)
    if metrics is not None:
        return [float(value) for value in metrics]
    last_seen = dict(ts.green_phase_last_seen)
    return [
        float(last_seen.get(phase_id, 0.0))
        for phase_id in range(int(ts.num_green_phases))
    ]


@dataclass(frozen=True)
class DecisionSnapshot:
    time_s: float
    current_phase: int
    previous_phase: int
    time_since_phase_start_s: float
    min_green_satisfied: bool
    max_green_remaining_s: float
    action_mask: list[bool]
    phase_last_seen_s: list[float]
    signal_state: str
    is_yellow: bool
    is_red: bool
    is_red_yellow: bool
    next_phase_is_red: bool
    vehicles: list[VehicleRecord]
    instant_bus_delay: float
    instant_nonbus_delay: float
    instant_all_delay: float
    instant_tail_delay_cvar: float


def _reward_tail_delay(ts: Any) -> float | None:
    """Return the non-bus tail delay the reward used on this step, if available."""
    history = getattr(getattr(ts, "rewards", None), "nonbus_tail_delay_history", None)
    if not history:
        return None
    return float(history[-1])


def capture_decision(env: Any, episode_id: str, step_idx: int) -> DecisionSnapshot:
    ts = env.traffic_signals[env.tls_id]
    time_s = float(env.sim_step)
    phase_last_seen_s = _phase_last_seen_seconds(ts)
    current_hold = float(getattr(ts.phase_controller, "_current_green_run_seconds", 0.0))
    max_green = float(ts.max_green)
    nonbus_delays = [float(value) for value in ts.car_delays]
    alpha = 0.10
    tail_count = max(1, int(np.ceil(alpha * len(nonbus_delays)))) if nonbus_delays else 0
    tail_delay = (
        float(np.mean(sorted(nonbus_delays, reverse=True)[:tail_count])) if tail_count else 0.0
    )
    return DecisionSnapshot(
        time_s=time_s,
        current_phase=int(ts.current_phase),
        previous_phase=int(ts.green_phase),
        time_since_phase_start_s=float(ts.time_since_last_phase_change),
        min_green_satisfied=bool(ts.can_change_phase()),
        max_green_remaining_s=max(0.0, max_green - current_hold),
        action_mask=_authoritative_action_mask(env),
        phase_last_seen_s=phase_last_seen_s,
        signal_state=str(ts.sumo.trafficlight.getRedYellowGreenState(ts.id)),
        is_yellow=bool(ts.is_yellow),
        is_red=bool(ts.is_red),
        is_red_yellow=bool(ts.is_red_yellow),
        next_phase_is_red=bool(ts.next_phase_is_red),
        vehicles=_vehicle_records(
            env,
            episode_id=episode_id,
            step_idx=step_idx,
            time_s=time_s,
        ),
        instant_bus_delay=float(sum(ts.bus_delays)),
        instant_nonbus_delay=float(sum(ts.car_delays)),
        instant_all_delay=float(sum(ts.vehicle_delays)),
        instant_tail_delay_cvar=tail_delay,
    )


class DatasetLogger(gym.Wrapper):
    """Environment wrapper that records every decision, the vehicles in range and the crossings of an episode."""

    def __init__(
        self,
        env: Any,
        writer: DatasetWriter,
        *,
        controller_name: str,
        scenario_id: str,
        controller_version: str = "",
        controller_config: Mapping[str, Any] | None = None,
        city_id: str | None = None,
        net_file: str = "",
        route_file: str = "",
        metadata_overrides: Mapping[str, Any] | None = None,
        episode_id_factory: Callable[[], str] | None = None,
    ) -> None:
        super().__init__(env)
        self.sumo_env: Any = env
        self.writer = writer
        self.controller_name = controller_name
        self.scenario_id = scenario_id
        self.controller_version = controller_version
        self.controller_config = dict(controller_config or {})
        self.city_id = city_id
        self.net_file = net_file
        self.route_file = route_file
        self.metadata_overrides = dict(metadata_overrides or {})
        self._episode_index = self._existing_episode_count()
        self.episode_id_factory = episode_id_factory or self._next_episode_id
        self._episode_metadata: EpisodeMetadata | None = None
        self._steps: list[StepRecord] = []
        self._vehicles: list[VehicleRecord] = []
        self._vehicle_events: list[VehicleEventRecord] = []
        self._known_exit_ids: set[str] = set()
        self._event_vehicle_ids: set[str] = set()
        self._last_vehicle_records: dict[str, VehicleRecord] = {}
        self._behavior_preference: list[float] = []
        self.last_episode_dir: Path | None = None

    def __getattr__(self, name: str) -> Any:
        """Preserve access to the environment's project-specific helper API."""
        return getattr(self.sumo_env, name)

    def _existing_episode_count(self) -> int:
        episode_root = self.writer.root / "episodes"
        if not episode_root.exists():
            return 0
        return sum(path.is_dir() for path in episode_root.iterdir())

    def _next_episode_id(self) -> str:
        while True:
            episode_id = f"episode-{self._episode_index:06d}"
            self._episode_index += 1
            if not (self.writer.root / "episodes" / episode_id).exists():
                return episode_id

    def configure(self, behavior_preference: list[float] | np.ndarray) -> None:
        """Set the objective weights the controller of the next episodes acts for."""
        preference = np.asarray(behavior_preference, dtype=float).reshape(-1)
        if not np.isfinite(preference).all() or np.any(preference < 0.0) or float(preference.sum()) <= 0.0:
            raise ValueError("behavior_preference must be finite, non-negative and not all zero")
        self._behavior_preference = (preference / preference.sum()).tolist()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if self._episode_metadata is not None:
            self.finalize()
        result = self.sumo_env.reset(seed=seed, options=options)
        current_scenario = None
        scenarios = getattr(self.sumo_env, "scenarios", None)
        scenario_index = getattr(self.sumo_env, "scenario_idx", None)
        if isinstance(scenarios, list) and isinstance(scenario_index, int):
            if 0 <= scenario_index < len(scenarios):
                current_scenario = scenarios[scenario_index]
        if isinstance(current_scenario, (list, tuple)) and len(current_scenario) >= 2:
            self.net_file = str(current_scenario[0])
            self.route_file = str(current_scenario[1])
        episode_id = self.episode_id_factory()
        resolved_seed = int(seed if seed is not None else getattr(self.sumo_env, "sumo_seed", 0))
        ts = self.sumo_env.traffic_signals[self.sumo_env.tls_id]
        reward_weights = dict(ts.reward_weights)
        reward_names = [str(name) for name in reward_weights]
        behavior_preference = list(self._behavior_preference)
        preference_weight = None
        for index, name in enumerate(reward_names):
            if "bus" in name.lower():
                preference_weight = float(behavior_preference[index])
                break
        collection_metadata = self.metadata_overrides | {"behavior_preference": behavior_preference}

        values: dict[str, Any] = {
            "episode_id": episode_id,
            "intersection_id": str(ts.id),
            "static_metadata_id": stable_hash(
                {
                    "intersection_id": str(ts.id),
                    "net_file_hash": sha256_file(self.net_file),
                }
            )[:24],
            "scenario_id": self.scenario_id,
            "seed": resolved_seed,
            "controller_name": self.controller_name,
            "controller_version": self.controller_version,
            "controller_config_hash": stable_hash(self.controller_config),
            "sumo_version": str(_safe_call(self.sumo_env.sumo, "getVersion", default="")),
            "start_time": utc_now_iso(),
            "simulation_start_time_s": float(self.sumo_env.sim_step),
            "simulation_duration_s": float(
                getattr(self.sumo_env, "sim_max_time", 0.0) - float(self.sumo_env.sim_step)
            ),
            "decision_interval_s": float(self.sumo_env.delta_time),
            "detection_range_m": float(ts.state_range),
            "city_id": self.city_id,
            "net_file": self.net_file,
            "net_file_hash": sha256_file(self.net_file),
            "route_file": self.route_file,
            "route_file_hash": sha256_file(self.route_file),
            "preference_weight": preference_weight,
            "behavior_preference": behavior_preference,
            "reward_config": {
                "view_version": "1.0.0",
                "names": list(reward_weights),
                "weights": reward_weights,
                "objective_weights": reward_weights,
                "kwargs": dict(ts.reward_kwargs),
                "scales": dict(ts.reward_scales),
                "clip": list(ts.reward_clip),
                "shared_penalties": dict(ts.shared_reward_penalties),
            },
            "feasibility_config": {
                "min_green_s": float(ts.min_green),
                "max_green_s": float(ts.max_green),
                "yellow_duration_s": float(ts.yellow_time),
                "all_red_duration_s": float(
                    getattr(self.sumo_env, "all_red_phase_length", 0.0) or 0.0
                ),
            },
            "environment_config": {
                "observation_class": type(ts.observation_fn).__name__,
                "observation": {
                    key: getattr(ts.observation_fn, key)
                    for key in (
                        "add_phase_id",
                        "add_min_green",
                        "add_phase_last_seen",
                        "add_density",
                        "add_queue",
                        "add_co2",
                        "add_mean_delay",
                        "add_cvar_delay",
                        "add_reward_weights_to_obs",
                        "time_of_day",
                        "add_distance",
                        "add_delay",
                        "add_occupancy",
                        "n_buses_per_lane",
                        "delay_normalize_range",
                        "occupency_normalize_range",
                    )
                    if hasattr(ts.observation_fn, key)
                }
                | {
                    "in_state_distance_factor": float(
                        getattr(ts.observation_fn, "in_state_distance", ts.state_range)
                    )
                    / float(ts.state_range)
                },
            },
            "source_config": self.controller_config,
        }
        values.update(
            {
                key: value
                for key, value in collection_metadata.items()
                if key in _EPISODE_METADATA_FIELDS
            }
        )
        self._episode_metadata = EpisodeMetadata(**values)
        self._steps = []
        self._vehicles = []
        self._vehicle_events = []
        self._event_vehicle_ids = set()
        self._last_vehicle_records = {}
        self._known_exit_ids = set(ts.vid_enter_exit_time)
        self.writer.write_static_metadata(
            extract_intersection_metadata(
                self.sumo_env,
                net_file=self.net_file,
                net_file_hash=self._episode_metadata.net_file_hash,
            )
        )
        return result

    def _teleported_vehicle_ids(self) -> set[str]:
        simulation = self.sumo_env.sumo.simulation
        current = set(
            _safe_call(simulation, "getStartingTeleportIDList", default=()) or ()
        ) | set(_safe_call(simulation, "getEndingTeleportIDList", default=()) or ())
        persisted: set[str] = {
            str(vehicle_id)
            for vehicle_id in getattr(
                self.sumo_env, "teleported_vehicle_ids", ()
            )
        }
        return persisted | {str(vehicle_id) for vehicle_id in current}

    def _collect_completed_vehicle_events(self, step_idx: int) -> None:
        if self._episode_metadata is None:
            return
        ts = self.sumo_env.traffic_signals[self.sumo_env.tls_id]
        exit_ids = set(ts.vid_enter_exit_time) - self._known_exit_ids
        if not exit_ids:
            return
        teleported = self._teleported_vehicle_ids()
        for vehicle_id in sorted(exit_ids):
            entry_time, exit_time = ts.vid_enter_exit_time[vehicle_id]
            last = self._last_vehicle_records.get(vehicle_id)
            entry_lane = str(ts.vid_enter_lane.get(vehicle_id, ""))
            free_flow_time = float(ts.free_flow_time_per_lane.get(entry_lane, 0.0))
            crossing_time = max(0.0, float(exit_time) - float(entry_time))
            time_loss = _safe_call(
                ts.sumo.vehicle, "getTimeLoss", vehicle_id, default=None
            )
            completed = vehicle_id not in teleported
            self._vehicle_events.append(
                VehicleEventRecord(
                    episode_id=self._episode_metadata.episode_id,
                    vehicle_id=str(vehicle_id),
                    vehicle_type=(
                        str(last.vehicle_type)
                        if last is not None
                        else str(
                            _safe_call(
                                ts.sumo.vehicle,
                                "getTypeID",
                                vehicle_id,
                                default="",
                            )
                        )
                    ),
                    is_bus=(
                        bool(last.is_bus)
                        if last is not None
                        else str(vehicle_id) in ts.buses_in_state
                    ),
                    status="completed" if completed else "censored",
                    completed=completed,
                    censored=not completed,
                    censor_reason=None if completed else "teleported",
                    state_entry_time_s=float(entry_time),
                    intersection_exit_time_s=float(exit_time) if completed else None,
                    completed_crossing_time_s=crossing_time if completed else None,
                    entry_lane_id=entry_lane,
                    free_flow_time_s=free_flow_time,
                    delay_at_exit_s=(
                        max(0.0, crossing_time - free_flow_time) if completed else None
                    ),
                    time_loss_at_exit_s=(
                        float(time_loss) if completed and time_loss is not None else None
                    ),
                    time_loss_status=(
                        "observed_at_exit"
                        if completed and time_loss is not None
                        else "unavailable"
                    ),
                    exit_step_idx=step_idx,
                    last_observed_time_s=(
                        None if last is None else float(last.time_s)
                    ),
                    last_distance_to_stopline_m=(
                        None
                        if last is None
                        else float(last.distance_to_stopline_m)
                    ),
                )
            )
            self._event_vehicle_ids.add(str(vehicle_id))
        self._known_exit_ids.update(exit_ids)

    def _collect_censored_vehicle_events(self) -> None:
        if self._episode_metadata is None:
            return
        ts = self.sumo_env.traffic_signals[self.sumo_env.tls_id]
        teleported = self._teleported_vehicle_ids()
        active_ids = set(ts.vid_enter_time) | set(self._last_vehicle_records)
        for vehicle_id in sorted(active_ids - self._event_vehicle_ids):
            last = self._last_vehicle_records.get(vehicle_id)
            entry_time = float(
                ts.vid_enter_time.get(
                    vehicle_id,
                    last.state_entry_time_s if last is not None else self.sumo_env.sim_step,
                )
            )
            entry_lane = str(
                ts.vid_enter_lane.get(
                    vehicle_id, last.mapped_lane_id if last is not None else ""
                )
            )
            self._vehicle_events.append(
                VehicleEventRecord(
                    episode_id=self._episode_metadata.episode_id,
                    vehicle_id=str(vehicle_id),
                    vehicle_type="" if last is None else str(last.vehicle_type),
                    is_bus=False if last is None else bool(last.is_bus),
                    status="censored",
                    completed=False,
                    censored=True,
                    censor_reason=(
                        "teleported" if str(vehicle_id) in teleported else "episode_end"
                    ),
                    state_entry_time_s=entry_time,
                    intersection_exit_time_s=None,
                    completed_crossing_time_s=None,
                    entry_lane_id=entry_lane,
                    free_flow_time_s=float(
                        ts.free_flow_time_per_lane.get(entry_lane, 0.0)
                    ),
                    delay_at_exit_s=None,
                    time_loss_at_exit_s=None,
                    time_loss_status="censored",
                    exit_step_idx=None,
                    last_observed_time_s=(
                        None if last is None else float(last.time_s)
                    ),
                    last_distance_to_stopline_m=(
                        None
                        if last is None
                        else float(last.distance_to_stopline_m)
                    ),
                )
            )
            self._event_vehicle_ids.add(str(vehicle_id))

    def step(self, action: int | None):
        if self._episode_metadata is None:
            raise RuntimeError("reset() must be called before step()")
        step_idx = len(self._steps)
        snapshot = capture_decision(self.sumo_env, self._episode_metadata.episode_id, step_idx)
        self._last_vehicle_records.update(
            {record.vehicle_id: record for record in snapshot.vehicles}
        )
        result = self.sumo_env.step(action)
        _observation, reward, terminated, truncated, _info = result
        ts = self.sumo_env.traffic_signals[self.sumo_env.tls_id]
        executed_action = int(ts.green_phase)
        controller_driven = action is None and bool(
            getattr(self.sumo_env, "fixed_ts", False)
            or getattr(self.sumo_env, "actuated_ts", False)
        )
        requested_action = (
            executed_action if controller_driven else int(action) if action is not None else None
        )
        invalid_requested = bool(
            not controller_driven
            and requested_action is not None
            and (
                requested_action < 0
                or requested_action >= len(snapshot.action_mask)
                or not snapshot.action_mask[requested_action]
            )
        )
        vector_reward = np.asarray(reward, dtype=float).reshape(-1).tolist()
        if not bool(getattr(self.sumo_env, "multi_objective", False)):
            raw_reward = getattr(ts, "last_reward", vector_reward)
            vector_reward = np.asarray(raw_reward, dtype=float).reshape(-1).tolist()
        reward_names = list(ts.reward_weights)
        reward_weights = [float(value) for value in ts.reward_weights.values()]
        reward_view = dict(getattr(ts.rewards, "last_reward_view", {}))
        raw_objective_reward = [
            float(value) for value in reward_view.get("raw_objectives", vector_reward)
        ]
        normalized_objective_reward = [
            float(value)
            for value in reward_view.get("normalized_objectives", vector_reward)
        ]
        shared_penalty = float(reward_view.get("shared_penalty", 0.0))
        penalized_objective_reward = [
            float(value)
            for value in reward_view.get(
                "penalized_objectives", normalized_objective_reward
            )
        ]
        weighted_reward_before_clip = [
            float(value)
            for value in reward_view.get("weighted_before_clip", vector_reward)
        ]
        behavior_preference = list(self._episode_metadata.behavior_preference)
        if len(behavior_preference) != len(vector_reward):
            raise ValueError(
                "behavior_preference dimension does not match the reward vector: "
                f"preference={len(behavior_preference)}, reward={len(vector_reward)}, "
                f"reward_names={reward_names}"
            )
        behavior_scalar_reward = float(
            np.dot(
                np.asarray(penalized_objective_reward, dtype=float),
                np.asarray(behavior_preference, dtype=float),
            )
        )
        is_switch = bool(executed_action is not None and executed_action != snapshot.previous_phase)
        if controller_driven:
            action_type = "controller_switch" if is_switch else "controller_hold"
        elif action is None:
            action_type = "uncontrolled"
        elif invalid_requested:
            action_type = "infeasible"
        elif executed_action != requested_action:
            action_type = "overridden"
        elif is_switch:
            action_type = "switch"
        else:
            action_type = "hold"

        record = StepRecord(
            episode_id=self._episode_metadata.episode_id,
            step_idx=step_idx,
            time_s=snapshot.time_s,
            wbus=self._episode_metadata.preference_weight,
            current_phase=snapshot.current_phase,
            previous_phase=snapshot.previous_phase,
            time_since_phase_start_s=snapshot.time_since_phase_start_s,
            min_green_satisfied=snapshot.min_green_satisfied,
            max_green_remaining_s=snapshot.max_green_remaining_s,
            requested_action=requested_action,
            executed_action=executed_action,
            executed_action_type=action_type,
            is_switch=is_switch,
            transition_inserted=bool(
                is_switch
                and (
                    bool(ts.is_yellow)
                    or bool(ts.is_red)
                    or bool(ts.is_red_yellow)
                    or bool(ts.next_phase_is_red)
                )
            ),
            action_mask=snapshot.action_mask,
            num_feasible_actions=sum(snapshot.action_mask),
            invalid_requested_action=invalid_requested,
            scalar_reward=float(np.sum(vector_reward)),
            vector_reward=vector_reward,
            reward_weights=reward_weights,
            behavior_preference=behavior_preference,
            objective_reward_weights=reward_weights,
            raw_objective_reward=raw_objective_reward,
            normalized_objective_reward=normalized_objective_reward,
            shared_penalty=shared_penalty,
            penalized_objective_reward=penalized_objective_reward,
            weighted_reward_before_clip=weighted_reward_before_clip,
            behavior_scalar_reward=behavior_scalar_reward,
            vector_reward_bus=_reward_value(
                reward_names, vector_reward, ("delay_bus", "mean_delay_bus", "sum_ppd_bus")
            ),
            vector_reward_all=_reward_value(
                reward_names, vector_reward, ("delay", "mean_delay", "sum_ppd")
            ),
            vector_reward_nonbus=_reward_value(
                reward_names,
                vector_reward,
                (
                    "delay_nonbus",
                    "mean_delay_nonbus",
                    "delay_car",
                    "mean_delay_car",
                    "cvar_delay_nonbus",
                ),
            ),
            instant_bus_delay=snapshot.instant_bus_delay,
            instant_nonbus_delay=snapshot.instant_nonbus_delay,
            instant_all_delay=snapshot.instant_all_delay,
            instant_tail_delay_cvar=snapshot.instant_tail_delay_cvar,
            reward_tail_delay_cvar=_reward_tail_delay(ts),
            num_vehicles_detected=len(snapshot.vehicles),
            num_buses_detected=sum(record.is_bus for record in snapshot.vehicles),
            phase_last_seen_s=snapshot.phase_last_seen_s,
            signal_state=snapshot.signal_state,
            is_yellow=snapshot.is_yellow,
            is_red=snapshot.is_red,
            is_red_yellow=snapshot.is_red_yellow,
            next_phase_is_red=snapshot.next_phase_is_red,
        )
        self._steps.append(record)
        self._vehicles.extend(snapshot.vehicles)
        self._collect_completed_vehicle_events(step_idx)
        if terminated or truncated:
            self.finalize()
        return result

    def finalize(self) -> Path | None:
        if self._episode_metadata is None:
            return None
        if not self._steps:
            self._episode_metadata = None
            self._vehicles = []
            return None
        self._collect_completed_vehicle_events(len(self._steps) - 1)
        self._collect_censored_vehicle_events()
        metadata = replace(self._episode_metadata, end_time=utc_now_iso())
        path = self.writer.write_episode(
            metadata, self._steps, self._vehicles, self._vehicle_events
        )
        self.last_episode_dir = path
        self._episode_metadata = None
        self._steps = []
        self._vehicles = []
        self._vehicle_events = []
        return path

    def close(self) -> None:
        self.finalize()
        self.sumo_env.close()
