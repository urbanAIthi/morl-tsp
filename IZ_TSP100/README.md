# IZ-TSP100

Code of the IZ-TSP100 dataset:

> **IZ-TSP100: An Offline Dataset for Traffic Signal Control with Bus Priority at 100 IntersectionZoo Intersections**  
> Philip-Roman Adam, Alexander Horn, Manas Gowda and Stefanie Schmidtner

Data: [10.5281/zenodo.25012857](https://doi.org/10.5281/zenodo.25012857). Loader, checks and the corrected
IntersectionZoo: [iz-tsp100](https://github.com/urbanAIthi/iz-tsp100). Run commands from the repository root.

## Contents

- `src/dataset/`: the episode logger that writes the dataset's tables (`steps`, `vehicles`, `vehicle_events`).
- `src/replay.py`: simulates released episodes again from their stored configurations.

## Replay

Install `intersection_zoo` from iz-tsp100 as described in the main README, then, with the unpacked dataset in
`iz_tsp100/`:

```bash
export SUMO_HOME=$(uv run python -c "import sumo, os; print(os.path.dirname(sumo.__file__))")
uv run python -m IZ_TSP100.src.replay iz_tsp100 out/ --site atlanta/140 --arm mp_tsp_sp0p5 --route 6611
uv run python -m IZ_TSP100.src.replay iz_tsp100 out/ --site atlanta/140 --arm morlNg975_s5611 --route 6611 --weights 0.4 0.8
```

Episodes are written to `out/<city>__<id>/<arm>/route<route>/episodes/`. `scripts/check_replay.py` of iz-tsp100
compares them with the released records.
