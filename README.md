# KiCad Auto Designer

KiCad 9 action plugin that groups and places printed circuit board (PCB)
footprints automatically, then creates an edge-cut outline when the board has
none.

Experimental: there is no test suite in this repository. A benchmark of this
plugin on a 58-footprint board, recorded in the README of the separate
`kicad-floorplan` project (KiCad Floorplan Seed), measured 69 courtyard
overlaps and 56 of 58 footprints outside the board outline. Review and correct
the placement before routing.

## Requirements

- KiCad 9.0, which provides the `pcbnew` and `wx` Python modules used by the
  plugin.
- A PCB open in KiCad PCB Editor with at least one footprint on it.
- No extra Python packages.

## Install

Copy or symlink `kicad_auto_designer.py` into KiCad 9's user scripting plugins
directory ([KiCad 9 PCB Editor documentation](https://docs.kicad.org/9.0/en/pcbnew/pcbnew.html)):

| Platform | Plugins directory |
| --- | --- |
| macOS | `~/Documents/KiCad/9.0/scripting/plugins/` |
| Linux | `~/.local/share/kicad/9.0/scripting/plugins/` |
| Windows | `%HOME%\Documents\KiCad\9.0\scripting\plugins\` |

From the repository root, macOS:

```bash
mkdir -p ~/Documents/KiCad/9.0/scripting/plugins
ln -s "$PWD/kicad_auto_designer.py" ~/Documents/KiCad/9.0/scripting/plugins/
```

Linux:

```bash
mkdir -p ~/.local/share/kicad/9.0/scripting/plugins
ln -s "$PWD/kicad_auto_designer.py" ~/.local/share/kicad/9.0/scripting/plugins/
```

Windows: copy `kicad_auto_designer.py` into
`%HOME%\Documents\KiCad\9.0\scripting\plugins\`.

Restart KiCad PCB Editor, or use **Tools → External Plugins → Refresh
Plugins**.

## Quick start

1. Save a copy of the board file. The plugin changes footprint positions on
   the open board and does not save the file or create a backup.
2. Open the `.kicad_pcb` file in KiCad PCB Editor.
3. Select **Tools → External Plugins → Auto Layout Components**. This is the
   plugin name registered by `KiCadAutoDesignerPlugin`.
4. On success KiCad shows a **Components laid out successfully!** dialog. The
   plugin log in the console reports the component groups and placement counts.
   If the board has no footprints, the run stops with **Layout failed. Check
   the console for details.**
5. Verify the result: check for courtyard overlaps, confirm parts sit inside
   the outline, and run KiCad's design rule check (DRC) before routing.

The run does not save the board or check design rules.

## Capabilities

The plugin processes all footprints returned by the board in one run:

- **Groups** footprints by reference-designator patterns into wireless, power,
  processor, motor control, interface, and passive groups.
- **Packs** them into rows with next-fit decreasing height shelf packing and
  optional 90-degree rotation, targeting a square layout inside the board
  margin.
- **Compacts** the result with up to 80 local move, swap, and gravity passes.
- **Relaxes** overlaps for up to 20 iterations with a 0.05 mm spacing target.
- **Centers** the footprint layout at (100 mm, 100 mm) on the sheet.
- **Adds edge cuts** as a rectangle 5 mm outside the footprint bounding box
  when the board has no existing `Edge.Cuts`. An existing board outline is
  preserved and not resized.

It does not read nets, traces, keepouts, or design rules, and it measures
footprints with `GetBoundingBox()` rather than courtyards. Existing routing is
ignored, so run it before routing. See [docs/DESIGN.md](docs/DESIGN.md) for
the algorithm, grouping patterns, and tuning constants.

## Configuration

Placement constants are defined in `kicad_auto_designer.py`. The main values
are the 0.01 mm minimum spacing, 1 mm inner-area margin, 80 compaction
iterations, 20 relaxation iterations with 0.05 mm target spacing, 5 mm edge-cut
margin, and the (100 mm, 100 mm) centering point. Edit them in the script and
reload the plugin. [docs/DESIGN.md](docs/DESIGN.md) lists where each value is
set.

## Troubleshooting

- **Layout failed**: check that the board has footprints and inspect the
  console log for the `[AUTO DESIGNER]` messages.
- **Parts overlap or land outside the outline**: the placer uses bounding
  boxes and does not fully resolve collisions. Move parts manually or use a
  different placer, then run DRC.
- **Edge cuts unchanged**: the plugin preserves an existing board outline and
  only creates one when none exists.
- **Reports and questions**: use this repository's GitHub issue tracker.

## Development

The repository contains a single Python file, `kicad_auto_designer.py`, with
the layout class `KiCadAutoDesigner` and the action plugin entry
`KiCadAutoDesignerPlugin`. There is no test suite, linter configuration, or
continuous integration. To iterate, symlink the file into KiCad's plugins
directory, run it in PCB Editor, and reload with **Refresh Plugins** after each
edit.

## License

GNU General Public License version 3.0. See [LICENSE](LICENSE).
