# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: MIT AND AGPL-3.0-or-later

import numpy as np

from morl_tsp.environment.phase_controllers import apply_max_red, basic_action_mask


def mask(**state):
    defaults = dict(
        num_green_phases=3,
        green_phase=1,
        in_transition=False,
        time_since_last_phase_change=30.0,
        green_run_seconds=27.0,
        min_green=10,
        max_green=50,
        yellow_time=3,
    )
    return basic_action_mask(**(defaults | state)).tolist()


def test_only_the_current_phase_during_a_transition_or_minimum_green():
    assert mask(in_transition=True) == [False, True, False]
    assert mask(time_since_last_phase_change=12.5) == [False, True, False]
    assert mask(time_since_last_phase_change=13.0) == [True, True, True]


def test_maximum_green_forbids_the_current_phase():
    assert mask(green_run_seconds=50.0) == [True, False, True]
    assert mask(num_green_phases=1, green_phase=0, green_run_seconds=50.0) == [True]


def test_maximum_red_forces_the_longest_waiting_phase():
    free = np.array([True, True, True])
    assert apply_max_red(free, 1, [310.0, 0.0, 305.0], 300).tolist() == [True, False, False]
    assert apply_max_red(free, 1, [299.5, 0.0, 120.0], 300).tolist() == [True, True, True]
    assert apply_max_red(free, 1, [310.0, 0.0, 305.0], None).tolist() == [True, True, True]


def test_maximum_red_leaves_a_decision_without_choice_alone():
    locked = np.array([False, True, False])
    assert apply_max_red(locked, 1, [400.0, 0.0, 400.0], 300).tolist() == [False, True, False]
