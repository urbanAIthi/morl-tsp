# Third-party notices

## SUMO-RL

This repository contains code copied or adapted from SUMO-RL.

- Project: SUMO-RL
- Upstream repository: https://github.com/LucasAlegre/sumo-rl
- Original author: Lucas Alegre and contributors
- Original license: MIT License
- Upstream commit used as adaptation base: `596b7c63c6d98e2a38785146b75f40ed0f7f456e`
- Preserved license text: `LICENSES/MIT-SUMO-RL.txt`

The original SUMO-RL copyright and permission notice must be preserved in all copies or substantial portions of the software.

## SUMO / Eclipse SUMO

This repository depends on Eclipse SUMO packages such as `eclipse-sumo`, `sumolib`, `traci`, and/or `libsumo`. Treat these as external dependencies. Do not copy SUMO source code into this repository unless its license notices are separately preserved.

## IntersectionZoo

This repository imports the `intersection_zoo` package as an external dependency, from the corrected IntersectionZoo
in https://github.com/urbanAIthi/iz-tsp100. It contains no IntersectionZoo code.

- Project: IntersectionZoo
- Upstream repository: https://github.com/mit-wu-lab/IntersectionZoo
- Original license: MIT License
- Revision used for the ITSC 2026 paper: `912d10262cad8ce100d6582459d138e3b34efa4b` (`912d102`), a submodule up to commit `839500f`
- Preserved license text: `LICENSES/MIT-INTERSECTIONZOO.txt`

IntersectionZoo remains under its original MIT License.

## Other dependencies

Python package dependencies are listed in `pyproject.toml`. Their inclusion as dependencies does not change the license of this repository.
