# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: MIT AND AGPL-3.0-or-later

"""Records of the dataset: one frozen dataclass per table or JSON file.

The field names are the column names of the Parquet tables. Increase DATASET_SCHEMA_VERSION when a field is
added, removed or changes its meaning; the IZ-TSP100 episodes were logged with 2.2.0.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

DATASET_SCHEMA_VERSION = "2.2.0"


@dataclass(frozen=True)
class DatasetManifest:
    dataset_id: str
    created_at: str
    schema_version: str = DATASET_SCHEMA_VERSION
    description: str = ""
    source_repository: str = ""
    source_revision: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EpisodeMetadata:
    episode_id: str
    intersection_id: str
    static_metadata_id: str
    scenario_id: str
    seed: int
    controller_name: str
    controller_version: str
    controller_config_hash: str
    sumo_version: str
    start_time: str
    simulation_start_time_s: float
    simulation_duration_s: float
    decision_interval_s: float
    detection_range_m: float
    schema_version: str = DATASET_SCHEMA_VERSION
    city_id: str | None = None
    net_file: str = ""
    net_file_hash: str = ""
    route_file: str = ""
    route_file_hash: str = ""
    end_time: str | None = None
    bus_prevalence_regime: str | None = None
    timetable_regime: str | None = None
    preference_weight: float | None = None
    behavior_preference: list[float] = field(default_factory=list)
    source_repository: str = ""
    source_revision: str = ""
    policy_training_seed: int | None = None
    checkpoint_identity: str | None = None
    checkpoint_step: int | None = None
    collection_mode: str = ""
    collection_epsilon: float | None = None
    collection_temperature: float | None = None
    sumo_seed: int | None = None
    scenario_seed: int | None = None
    route_seed: int | None = None
    timing_seed: int | None = None
    reward_config: dict[str, Any] = field(default_factory=dict)
    feasibility_config: dict[str, Any] = field(default_factory=dict)
    environment_config: dict[str, Any] = field(default_factory=dict)
    source_config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IntersectionMetadata:
    static_metadata_id: str
    intersection_id: str
    net_file_hash: str
    ordered_lanes: list[str]
    incoming_lanes: list[str]
    outgoing_lanes: list[str]
    lane_lengths: dict[str, float]
    speed_limits: dict[str, float]
    lane_to_approach_mapping: dict[str, str | None]
    approach_ids: list[str]
    movement_ids: list[str]
    movement_to_incoming_lane: dict[str, str]
    movement_to_outgoing_lane: dict[str, str]
    phase_ids: list[int]
    green_phase_ids: list[int]
    yellow_phase_ids: list[int]
    phase_states: list[str]
    phase_to_movement_incidence: dict[str, list[int]]
    phase_to_lane_incidence: dict[str, list[int]]
    phase_duration_defaults: dict[str, float]
    min_green_s: float
    max_green_s: float
    yellow_duration_s: float
    all_red_duration_s: float
    state_range_m: float
    max_vehicles_per_lane: float
    schema_version: str = DATASET_SCHEMA_VERSION
    bus_routes: dict[str, list[str]] = field(default_factory=dict)
    bus_route_to_lanes: dict[str, list[str]] = field(default_factory=dict)
    controlled_links: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class StepRecord:
    episode_id: str
    step_idx: int
    time_s: float
    current_phase: int
    previous_phase: int
    time_since_phase_start_s: float
    min_green_satisfied: bool
    max_green_remaining_s: float
    requested_action: int | None
    executed_action: int | None
    executed_action_type: str
    is_switch: bool
    transition_inserted: bool
    action_mask: list[bool]
    num_feasible_actions: int
    invalid_requested_action: bool
    scalar_reward: float
    vector_reward: list[float]
    reward_weights: list[float]
    behavior_preference: list[float]
    objective_reward_weights: list[float]
    raw_objective_reward: list[float]
    normalized_objective_reward: list[float]
    shared_penalty: float
    penalized_objective_reward: list[float]
    weighted_reward_before_clip: list[float]
    behavior_scalar_reward: float
    num_vehicles_detected: int
    num_buses_detected: int
    phase_last_seen_s: list[float]
    signal_state: str
    is_yellow: bool
    is_red: bool
    is_red_yellow: bool
    next_phase_is_red: bool
    wbus: float | None = None
    vector_reward_bus: float | None = None
    vector_reward_all: float | None = None
    vector_reward_nonbus: float | None = None
    instant_bus_delay: float | None = None
    instant_nonbus_delay: float | None = None
    instant_all_delay: float | None = None
    instant_tail_delay_cvar: float | None = None
    # ``instant_tail_delay_cvar`` is captured before the environment advances,
    # while the shared penalty on this row is evaluated after it. This field
    # records the tail value the reward actually used, so reconstructing the
    # penalty needs no off-by-one alignment against the next row.
    reward_tail_delay_cvar: float | None = None


@dataclass(frozen=True)
class VehicleRecord:
    episode_id: str
    step_idx: int
    time_s: float
    snapshot_order: int
    vehicle_id: str
    vehicle_type: str
    is_bus: bool
    lane_id: str
    mapped_lane_id: str
    edge_id: str
    route_id: str
    position_on_lane_m: float
    distance_to_stopline_m: float
    speed_mps: float
    acceleration_mps2: float
    waiting_time_s: float
    accumulated_waiting_time_s: float
    time_loss_s: float
    state_entry_time_s: float
    accumulated_delay_s: float
    normalized_delay: float
    eta_to_stopline_s: float | None
    queue_flag: bool
    approach_id: str | None
    movement_id: str | None
    occupancy: float
    schedule_deviation_s: float | None
    bus_route_id: str | None
    served_by_current_phase: bool
    served_by_candidate_phases: list[bool]
    tls_link_index: int | None
    at_bus_stop: bool | None
    dwell_time_p0: float | None
    dwell_time_mean_s: float | None
    dwell_time_std_s: float | None
    idle_co2_emission: float


@dataclass(frozen=True)
class VehicleEventRecord:
    episode_id: str
    vehicle_id: str
    vehicle_type: str
    is_bus: bool
    status: str
    completed: bool
    censored: bool
    censor_reason: str | None
    state_entry_time_s: float
    intersection_exit_time_s: float | None
    completed_crossing_time_s: float | None
    entry_lane_id: str
    free_flow_time_s: float
    delay_at_exit_s: float | None
    time_loss_at_exit_s: float | None
    time_loss_status: str
    exit_step_idx: int | None
    last_observed_time_s: float | None
    last_distance_to_stopline_m: float | None


def record_to_dict(record: Any) -> dict[str, Any]:
    return asdict(record)
