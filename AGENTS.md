# AGENTS.md

KiCad 9 action plugin that places PCB components automatically: categorizes
parts by function, packs them, compacts, and adds edge cuts. Global OpenCode
rules apply in addition to this file.

## Layout

- `kicad_auto_designer.py`: the whole plugin, including the
  `KiCadAutoDesigner` layout class and the `KiCadAutoDesignerPlugin` entry.
- `README.md`: front door, install, quick start, limitations.
- `docs/DESIGN.md`: algorithm, grouping patterns, tunable constants.
- `LICENSE`: GNU General Public License version 3.0.

## Testing and checks

No test suite, lint configuration, or CI. The script imports `pcbnew` and `wx`
from KiCad 9 and only runs inside the KiCad PCB Editor Python environment.
Install by copying or symlinking the file into KiCad's `scripting/plugins`
directory, then run Tools > External Plugins > Auto Layout Components.

## Traps

- Placement only: existing traces are ignored, so run before routing and check
  design rules afterwards.
- Tunables (spacing, margins, iteration counts) are constants inside the file;
  `docs/DESIGN.md` documents them.
- Written by GitHub Copilot from prompts, README included; verify README claims
  against the code.
