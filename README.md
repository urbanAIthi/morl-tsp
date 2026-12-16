# MORL-TSP

Preference-conditioned multi-objective reinforcement learning for runtime-tunable transit signal priority (TSP) in SUMO/IntersectionZoo.

This repository contains the code and configuration files for the ITSC 2026 paper:

> **Preference-Conditioned Multi-Objective Reinforcement Learning for Runtime-Tunable Transit Signal Priority**  
> Philip-Roman Adam and Stefanie Schmidtner

Commit `839500f` is the version of this paper. The current commit also simulates the episodes of the IZ-TSP100
dataset ([10.5281/zenodo.25012857](https://doi.org/10.5281/zenodo.25012857)) of the paper:

> **IZ-TSP100: An Offline Dataset for Traffic Signal Control with Bus Priority at 100 IntersectionZoo Intersections**  
> Philip-Roman Adam, Alexander Horn, Manas Gowda and Stefanie Schmidtner  
> arXiv: [10.48550/arXiv.XXXX.XXXXX](https://doi.org/10.48550/arXiv.XXXX.XXXXX)

The code of the dataset is in `IZ_TSP100/` (see `IZ_TSP100/README.md`) and works with [iz-tsp100](https://github.com/urbanAIthi/iz-tsp100).

The project studies single-intersection transit signal priority as a constrained phase-selection problem. Instead of training one controller for one fixed bus-priority setting, it trains a preference-conditioned MORL policy `pi(a | s, w)` that can be tuned at evaluation time with a runtime preference weight `w_bus`. The resulting policy trades off bus delay against all-vehicle and non-bus delay without retraining.

## What is included

- **TSP environment wrappers** for IntersectionZoo-derived SUMO intersections, including constrained phase requests, bus-state extraction, bus-prevalence augmentation, and timetable-based bus insertion.
- **Controllers and baselines** for fixed-time control, a rule-based green-extension / early-green TSP overlay, fixed-weight PPO specialists, and the preference-conditioned MORL controller.
- **Paper experiment configs** for training, evaluation, hyperparameter tuning, distribution-shift evaluation, and generation of the reported figures and tables.
- **Reproducibility metadata** for the SUMO version, third-party licenses, and intentionally excluded generated artifacts.

## Setup

```bash
uv sync                  # simulation, evaluation and replay
uv sync --extra morl     # also MORL training (morl-baselines)
```

Python 3.12 or 3.13 (SUMO 1.25.0 has no `libsumo` for 3.14); `uv.lock` holds the tested versions. The `intersection_zoo`
package is installed separately as described below.

## IntersectionZoo Runtime Dependency

The environment imports the package `intersection_zoo` with the corrected demand generator and the bus timetables.
It is the `IntersectionZoo/` directory of [iz-tsp100](https://github.com/urbanAIthi/iz-tsp100), which also holds the
networks of the 100 intersections of the IZ-TSP100 dataset:

```bash
git clone https://github.com/urbanAIthi/iz-tsp100.git ../iz-tsp100
uv pip install -e ../iz-tsp100/IntersectionZoo
```

Networks of other intersections come from the IntersectionZoo download. Set `INTERSECTION_ZOO_DATA_PATH` to the
directory that contains the city folders if it is not `dataset/` inside that package.

The ITSC 2026 results were produced with SUMO 1.25.0 and the original IntersectionZoo at revision `912d102`
(commit `839500f` of this repository pins it as a submodule). The original demand generator schedules more vehicles
than many signals can serve, and many of them never enter the network. We therefore suggest running the ITSC code,
like everything else here, with the corrected IntersectionZoo of iz-tsp100 (`IntersectionZoo/CHANGES.md` there
lists the corrections).

## IZ-TSP100 Dataset

`IZ_TSP100/` holds the code of the dataset: the logger that writes its tables (`IZ_TSP100/src/dataset/`) and the
replay of its episodes (`IZ_TSP100/src/replay.py`). The episodes come from fixed time, rule-based TSP, max pressure,
MP-TSP and the per-intersection MORL policies at a 0.5 s step. With the unpacked dataset in `iz_tsp100/`:

```bash
export SUMO_HOME=$(python -c "import sumo, os; print(os.path.dirname(sumo.__file__))")  # SUMO of the environment
python -m IZ_TSP100.src.replay iz_tsp100 out/ --site atlanta/140 --arm mp_tsp_sp0p5 --route 6611
python -m IZ_TSP100.src.replay iz_tsp100 out/ --site atlanta/140 --arm morlNg975_s5611 --route 6611 --weights 0.4 0.8
```

`scripts/check_replay.py` of iz-tsp100 compares the output with the released records.

To re-run the ITSC 2026 paper exactly, use commit `839500f`. Later commits serve the dataset: the environment keeps
the ITSC interface but differs in details, for example the observation is sized by the lanes and phases of the
intersection.

## Experiment Pipeline

The paper-specific instructions live in `ITSC_2026/README.md`.

Key entry points:

- `ITSC_2026/configs/train` for training and HPT configs
- `ITSC_2026/configs/eval` for evaluation configs
- `ITSC_2026/src/plot_publication_figures.py` for figures
- `ITSC_2026/src/generate_publication_tables.py` for tables
- `scripts/slurm_experiment.py` and the `slurm_experiment` console command for local or Slurm execution

## Outputs

Generated checkpoints, evaluation rows, figures, tables, W&B runs, logs, and local Slurm profiles are intentionally not included. The expected output locations are:

```text
ITSC_2026/models/morl
ITSC_2026/models/ppo
ITSC_2026/results/evaluations
ITSC_2026/results/figures
ITSC_2026/results/tables
```

## Citation

If you use this code, please cite our ITSC 2026 paper:

```bibtex
@inproceedings{adam2026preference,
  author    = {Adam, Philip-Roman and Schmidtner, Stefanie},
  title     = {Preference-Conditioned Multi-Objective Reinforcement Learning for Runtime-Tunable Transit Signal Priority},
  booktitle = {Proceedings of the 2026 IEEE International Conference on Intelligent Transportation Systems (ITSC)},
  year      = {2026},
  address   = {Naples, Italy},
  note      = {Accepted}
}
```

If you use the IZ-TSP100 code or data, please also cite the dataset paper and the dataset:

```bibtex
@misc{adam2026iztsp100,
  author        = {Adam, Philip-Roman and Horn, Alexander and Gowda, Manas and Schmidtner, Stefanie},
  title         = {{IZ-TSP100}: An Offline Dataset for Traffic Signal Control with Bus Priority at 100
                   {IntersectionZoo} Intersections},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.XXXX.XXXXX}
}

@misc{adam2026iztsp100data,
  title     = {{IZ-TSP100}: An Offline Dataset for Traffic Signal Control with Bus Priority at 100
               {IntersectionZoo} Intersections},
  author    = {Adam, Philip-Roman and Horn, Alexander and Gowda, Manas and Schmidtner, Stefanie},
  publisher = {Zenodo},
  version   = {1.0.0},
  year      = {2026},
  doi       = {10.5281/zenodo.25012857}
}
```

## License

This repository is licensed under the GNU Affero General Public License v3.0 or later, except where otherwise noted.

The repository contains code copied or adapted from SUMO-RL, which is MIT-licensed. The preserved SUMO-RL license text is available in `LICENSES/MIT-SUMO-RL.txt`. The adapted code is based on SUMO-RL commit `596b7c63c6d98e2a38785146b75f40ed0f7f456e`.

IntersectionZoo is an external dependency (the corrected version of iz-tsp100) and remains MIT-licensed. The preserved IntersectionZoo license text is available in `LICENSES/MIT-INTERSECTIONZOO.txt`.

See `THIRD_PARTY_NOTICES.md` for third-party license details.
