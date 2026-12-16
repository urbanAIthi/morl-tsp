# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: MIT AND AGPL-3.0-or-later

"""Vehicles that the delay statistics leave out: teleports, collisions, insertion and long standstills.

The delays of ``ts_metrics`` cover the vehicles that crossed the signal's state range. This module
counts what that leaves out or bends, in the measured part of an episode (after the run-up):

- ``EpisodeAccounting``: teleports by cause, collisions and
  insertion. SUMO teleports a vehicle after a collision (``--collision.action teleport``, its default)
  or after the leader of its lane stood ``--time-to-teleport`` seconds ("stuck": jam, yield or wrong
  lane). A vehicle that could not be inserted within ``--max-depart-delay`` seconds is discarded and
  never enters any statistic.
- ``StandstillTracker`` (with ``track_standstill``): every vehicle's continuous standstill (SUMO's
  waiting time, the quantity the teleport check uses) each step, and its long standstills with the
  signal state of its link, the material to tell a long red from a gridlock.
"""

from __future__ import annotations

import csv
import gzip
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

STANDSTILL_THRESHOLDS: tuple[int, ...] = (60, 120, 300, 600, 900, 1200)
EVENT_FIELDS: tuple[str, ...] = ("vid", "bus", "start", "end", "max_wait", "reason", "lane", "internal", "pos", "lane_length", "front",
                                 "lane_connects_route", "tls_link", "tls_distance", "red_s", "yellow_s", "green_s", "green_minor_s",
                                 "last_green_start", "link_state_end", "move_after_green_s")


class EpisodeAccounting:
    """Teleports by cause, collisions and insertion counts of the measured part of an episode (always on)."""

    def __init__(self) -> None:
        self.start(None)

    def start(self, sumo: Any | None) -> None:
        '''Begin the measured window (after the run-up): counters to zero, the vehicles in or waiting for the network noted.'''
        self.teleports:     Counter[str]            = Counter() # teleport starts by cause ("collision" | "stuck")
        self.teleported:    dict[str, set[str]]     = {"collision": set(), "stuck": set()}
        self.last_teleports:dict[str, str]          = {} # vehicle -> cause of the teleports that started in the last step
        self.collisions:    int                     = 0
        self.loaded:        int                     = 0
        self.arrived:       int                     = 0
        self.expected_start:int                     = int(sumo.simulation.getMinExpectedNumber()) if sumo is not None else 0

    def on_step(self, sumo: Any) -> dict[str, str]:
        '''Count the step's collisions, teleports (by cause), loaded and arrived vehicles; returns the step's teleports.'''
        collisions = sumo.simulation.getCollisions()
        self.collisions += len(collisions)
        colliding = {vid for collision in collisions for vid in (collision.collider, collision.victim)}
        self.last_teleports = {str(vid): "collision" if vid in colliding else "stuck" for vid in sumo.simulation.getStartingTeleportIDList()}
        for vid, cause in self.last_teleports.items():
            self.teleports[cause] += 1
            self.teleported[cause].add(vid)
        self.loaded  += int(sumo.simulation.getLoadedNumber())
        self.arrived += int(sumo.simulation.getArrivedNumber())
        return self.last_teleports

    def episode_info(self, sumo: Any) -> dict[str, float]:
        '''Counters of the measured window; discarded = loaded - arrived - change of the expected vehicles (running + waiting).'''
        expected_end = int(sumo.simulation.getMinExpectedNumber())
        return {
            "teleports_collision":              float(self.teleports["collision"]),
            "teleports_stuck":                  float(self.teleports["stuck"]),
            "teleported_vehicles_collision":    float(len(self.teleported["collision"])),
            "teleported_vehicles_stuck":        float(len(self.teleported["stuck"])),
            "collisions":                       float(self.collisions),
            "vehicles_loaded":                  float(self.loaded),
            "vehicles_arrived":                 float(self.arrived),
            "vehicles_discarded":               float(self.loaded - self.arrived - (expected_end - self.expected_start)),
            "vehicles_running_end":             float(len(sumo.vehicle.getIDList())),
            "vehicles_pending_end":             float(len(sumo.simulation.getPendingVehicles())),
        }


class StandstillTracker:
    """Every vehicle's continuous standstill and its long standstills (opt-in: ``track_standstill``).

    Each step reads every vehicle's waiting time (continuous time below 0.1 m/s, reset when it moves).
    A standstill that reaches ``event_from`` seconds becomes an event: its lane, position, whether it
    leads its lane, whether its lane connects to its next route edge, its link at the signal; when it
    ends (the vehicle moves, teleports, leaves, or the episode ends) the event gets the seconds its link
    showed red, yellow and green during the standstill and how long after the link's last green start
    the vehicle moved.
    """

    def __init__(self, tls_id: str, bus_prefix: str, event_from: float = 120.0) -> None:
        self.tls_id:        str                         = tls_id
        self.bus_prefix:    str                         = bus_prefix.lower()
        self.event_from:    float                       = float(event_from)
        self.max_wait:      dict[str, float]            = {} # vehicle -> its longest continuous standstill in the measured window
        self.open:          dict[str, dict[str, Any]]   = {} # vehicle -> its open long-standstill event
        self.events:        list[dict[str, Any]]        = []
        self.states:        list[tuple[float, str]]     = [] # (time, signal state) at every change
        self.now:           float                       = 0.0
        self.saved:         bool                        = False

    '''
    Main flow: start, on_step, episode_info, save
    '''
    def start(self, sumo: Any, now: float) -> None:
        self.states = [(now, str(sumo.trafficlight.getRedYellowGreenState(self.tls_id)))]
        self.now = now

    def on_step(self, sumo: Any, now: float, teleports: dict[str, str]) -> None:
        self.now = now
        state = str(sumo.trafficlight.getRedYellowGreenState(self.tls_id))
        if state != self.states[-1][1]:
            self.states.append((now, state))
        present = set(sumo.vehicle.getIDList())
        for vid in present:
            wait = float(sumo.vehicle.getWaitingTime(vid))
            if wait > self.max_wait.get(vid, -1.0):
                self.max_wait[vid] = wait
            event = self.open.get(vid)
            if wait >= self.event_from:
                if event is None:
                    self.open[vid] = self._open_event(sumo, vid, now, wait)
                else:
                    event["max_wait"] = max(event["max_wait"], wait)
            elif event is not None:
                self._close(vid, now, "moved") # the waiting time restarted: it moved
        for vid in [vid for vid in self.open if vid not in present]:
            self._close(vid, now, f"teleport_{teleports[vid]}" if vid in teleports else "left")

    def episode_info(self) -> dict[str, float]:
        '''Distribution of the per-vehicle longest standstill and the long-standstill events by how they ended.'''
        for vid in list(self.open):
            self._close(vid, self.now, "episode_end")
        waits = np.asarray(list(self.max_wait.values()), dtype=np.float64)
        info: dict[str, float] = {"standstill_vehicles": float(waits.size)}
        for q in (50, 90, 99):
            info[f"standstill_max_p{q}"] = float(np.percentile(waits, q)) if waits.size else float("nan")
        info["standstill_max_max"] = float(waits.max()) if waits.size else float("nan")
        for threshold in STANDSTILL_THRESHOLDS:
            info[f"standstill_ge_{threshold}"] = float((waits >= threshold).sum())
        reasons = Counter(str(event["reason"]) for event in self.events)
        info["standstill_events"] = float(len(self.events))
        for reason in ("moved", "teleport_collision", "teleport_stuck", "left", "episode_end"):
            info[f"standstill_events_{reason}"] = float(reasons[reason])
        return info

    def save(self, prefix: str) -> None:
        '''Write ``<prefix>_events.csv`` (long standstills) and ``<prefix>_vehicles.csv.gz`` (every vehicle's longest standstill).'''
        self.episode_info() # closes the open events
        Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        with open(f"{prefix}_events.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(EVENT_FIELDS))
            writer.writeheader()
            writer.writerows(self.events)
        with gzip.open(f"{prefix}_vehicles.csv.gz", "wt", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["vid", "bus", "max_wait"])
            writer.writerows((vid, int(self.bus_prefix in vid.lower()), wait) for vid, wait in self.max_wait.items())
        self.saved = True

    '''
    Events
    '''
    def _open_event(self, sumo: Any, vid: str, now: float, wait: float) -> dict[str, Any]:
        lane = str(sumo.vehicle.getLaneID(vid))
        internal = lane.startswith(":")
        pos = float(sumo.vehicle.getLanePosition(vid))
        on_lane = [str(other) for other in sumo.lane.getLastStepVehicleIDs(lane)] if lane else []
        link = next(((int(index), float(distance)) for tls, index, distance, _ in sumo.vehicle.getNextTLS(vid) if tls == self.tls_id), (None, None))
        route, route_index = list(sumo.vehicle.getRoute(vid)), int(sumo.vehicle.getRouteIndex(vid))
        next_edge = route[route_index + 1] if 0 <= route_index < len(route) - 1 else None
        connects = None
        if lane and not internal and next_edge is not None:
            connects = any(str(to_lane).rsplit("_", 1)[0] == next_edge for to_lane, *_ in sumo.lane.getLinks(lane))
        return {"vid": vid, "bus": int(self.bus_prefix in vid.lower()), "start": now - wait, "end": None, "max_wait": wait, "reason": None,
                "lane": lane, "internal": int(internal), "pos": pos, "lane_length": float(sumo.lane.getLength(lane)) if lane else float("nan"),
                "front": int(all(pos >= float(sumo.vehicle.getLanePosition(other)) for other in on_lane if other != vid)),
                "lane_connects_route": connects, "tls_link": link[0], "tls_distance": link[1]}

    def _close(self, vid: str, now: float, reason: str) -> None:
        event = self.open.pop(vid)
        event.update(end=now, reason=reason)
        if event["tls_link"] is not None:
            event.update(self._link_history(int(event["tls_link"]), float(event["start"]), now))
        self.events.append(event)

    def _link_history(self, link: int, start: float, end: float) -> dict[str, Any]:
        '''Seconds the link showed red / yellow / green (and minor green: permissive, yield to foes) in [start, end], its
        last green start and its state at the end.'''
        seconds = {"r": 0.0, "y": 0.0, "g": 0.0}
        minor = 0.0
        last_green_start: float | None = None
        previous = None
        for index, (since, state) in enumerate(self.states):
            until = self.states[index + 1][0] if index + 1 < len(self.states) else end
            colour = self._colour(state[link] if link < len(state) else "r")
            if colour == "g" and previous != "g" and since <= end:
                last_green_start = since
            previous = colour
            overlap = min(until, end) - max(since, start)
            if overlap > 0:
                seconds[colour] += overlap
                minor += overlap if link < len(state) and state[link] in "go" else 0.0
        state_end = self._colour(next((state for since, state in reversed(self.states) if since <= end), self.states[0][1])[link])
        return {"red_s": seconds["r"], "yellow_s": seconds["y"], "green_s": seconds["g"], "green_minor_s": minor, "last_green_start": last_green_start,
                "link_state_end": state_end,
                "move_after_green_s": end - last_green_start if state_end == "g" and last_green_start is not None else None}

    @staticmethod
    def _colour(char: str) -> str:
        '''SUMO link state -> "g" (green, priority or not, or off), "y" (yellow) or "r" (red, red-yellow, stop).'''
        return "g" if char in "gGoO" else "y" if char in "yY" else "r"
