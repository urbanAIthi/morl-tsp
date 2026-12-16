# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: MIT AND AGPL-3.0-or-later

"""Writes the logged episodes to disk.

Layout below the output root:

    manifest.json
    static/<static_metadata_id>.json             intersection metadata, written once per intersection
    episodes/<episode_id>/metadata.json
    episodes/<episode_id>/steps.parquet          one row per decision
    episodes/<episode_id>/vehicles.parquet       vehicles on the incoming lanes at each decision
    episodes/<episode_id>/vehicle_events.parquet one row per vehicle that entered the range

JSON and Parquet files are written to a .tmp file first and renamed, so a crashed run leaves no half-written
table behind. The column order of the tables follows the dataclasses in schema.py.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from .schema import (
    DATASET_SCHEMA_VERSION,
    DatasetManifest,
    EpisodeMetadata,
    IntersectionMetadata,
    StepRecord,
    VehicleEventRecord,
    VehicleRecord,
    record_to_dict,
)
from .utils import utc_now_iso

MANIFEST_FILE = "manifest.json"
STATIC_DIR = "static"
EPISODES_DIR = "episodes"
EPISODE_METADATA_FILE = "metadata.json"
STEPS_FILE = "steps.parquet"
VEHICLES_FILE = "vehicles.parquet"
VEHICLE_EVENTS_FILE = "vehicle_events.parquet"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    temporary_path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_parquet(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=columns)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    try:
        frame.to_parquet(temporary_path, index=False, engine="pyarrow")
    except ImportError as exc:
        raise RuntimeError(
            "Parquet output requires pyarrow. Install the project environment with `uv sync`."
        ) from exc
    temporary_path.replace(path)


class DatasetWriter:
    def __init__(
        self,
        root: str | Path,
        manifest: DatasetManifest | None = None,
        *,
        overwrite_manifest: bool = False,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        manifest_path = self.root / MANIFEST_FILE
        if manifest is None:
            manifest = DatasetManifest(
                dataset_id=self.root.name,
                created_at=utc_now_iso(),
            )
        if manifest.schema_version != DATASET_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported manifest schema {manifest.schema_version!r}; "
                f"expected {DATASET_SCHEMA_VERSION!r}"
            )
        if not manifest_path.exists() or overwrite_manifest:
            _write_json(manifest_path, record_to_dict(manifest))

    def write_static_metadata(self, metadata: IntersectionMetadata) -> Path:
        path = self.root / STATIC_DIR / f"{metadata.static_metadata_id}.json"
        if path.exists():
            existing = _read_json(path)
            if existing != record_to_dict(metadata):
                raise ValueError(f"Static metadata already exists with different content: {path}")
            return path
        _write_json(path, record_to_dict(metadata))
        return path

    def write_episode(
        self,
        metadata: EpisodeMetadata,
        steps: Iterable[StepRecord],
        vehicles: Iterable[VehicleRecord],
        vehicle_events: Iterable[VehicleEventRecord] = (),
    ) -> Path:
        episode_dir = self.root / EPISODES_DIR / metadata.episode_id
        if episode_dir.exists():
            raise FileExistsError(f"Episode already exists: {episode_dir}")

        step_rows = [record_to_dict(record) for record in steps]
        vehicle_rows = [record_to_dict(record) for record in vehicles]
        vehicle_event_rows = [record_to_dict(record) for record in vehicle_events]
        end_time = metadata.end_time or utc_now_iso()
        finalized_metadata = replace(metadata, end_time=end_time)

        episode_dir.mkdir(parents=True, exist_ok=False)
        try:
            _write_json(episode_dir / EPISODE_METADATA_FILE, record_to_dict(finalized_metadata))
            _write_parquet(
                episode_dir / STEPS_FILE,
                step_rows,
                list(StepRecord.__dataclass_fields__),
            )
            _write_parquet(
                episode_dir / VEHICLES_FILE,
                vehicle_rows,
                list(VehicleRecord.__dataclass_fields__),
            )
            _write_parquet(
                episode_dir / VEHICLE_EVENTS_FILE,
                vehicle_event_rows,
                list(VehicleEventRecord.__dataclass_fields__),
            )
        except Exception:
            for path in episode_dir.iterdir():
                path.unlink()
            episode_dir.rmdir()
            raise
        return episode_dir


