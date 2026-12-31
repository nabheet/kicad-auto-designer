# Design notes

This document records the behaviour implemented in `kicad_auto_designer.py`.
The plugin runs from `KiCadAutoDesignerPlugin.Run()`, which calls
`KiCadAutoDesigner.execute_layout()`.

## Run path

1. `layout_optimized()` reads the board footprints and assigns them to groups
   by reference-designator keyword.
2. `_place_components_in_tight_grid_in_area()` packs the ordered groups with
   shelf packing.
3. `_compact_2d_pack()` runs up to 80 iterations of local moves, swaps, and
   gravity.
4. `_relax_component_positions()` runs 20 iterations of pairwise overlap
   resolution.
5. `_center_layout_at_origin()` moves the layout to (100 mm, 100 mm).
6. `create_edge_cut_boundary()` adds a rectangle around the footprint bounding
   boxes when the board has no `Edge.Cuts`.

The plugin never calls `SaveBoard()`, does not create a temporary backup, and
does not run KiCad's design rule checker. All spacing and placement math uses
`footprint.GetBoundingBox()`, not courtyard geometry.

## Footprint grouping

`layout_optimized()` tests reference designators case-insensitively:

- **Wireless**: `U1`, `ANTENNA`, `ANT`, `U2`; capacitors `C1`, `C2`, `C4`,
  `C5`.
- **Power**: `AP62`, `AP6225`, `D12V`; capacitors `C3`, `C8`, `C_BULK`.
- **Processor**: `U4`; capacitors `C6`, `C7`.
- **Motor**: `DRV`, `MOTOR`, `U3`, `R8`, `R9`, `R10`.
- **Interface**: `USB`, `CONN`, `J`, `RJ`, `HDMI`, `ETHERNET`, `JACK`, `PORT`,
  `PLUG`.
- **Passive**: every footprint not assigned above.

Groups are ordered as power, wireless, processor, motor, interface, then
remaining passives before packing.

Antenna matching (`ANTENNA`, `ANT`, `U2`) and connector-type helpers exist in
the file. The connector-to-edge helper methods `_move_connectors_to_edges()`
and `_move_to_edge_with_orientation()` are not called by `execute_layout()`, so
the default run does not perform a separate edge-placement pass.

## Packing and compaction

- **Shelf packing**: footprint heights are sorted descending. `GetBoundingBox()`
  dimensions include silkscreen, fabrication, and text graphics. The target
  width is `sqrt(total_area)` clamped between 30% of the available width and
  the available width. Items try the current rows, optionally rotating 90
  degrees, then start a new row. The board area is the existing edge-cut
  bounds minus `margin_nm`, or a 200 mm × 150 mm default when no edge cuts
  exist.
- **2D compaction**: `_compact_2d_pack()` tests moves in a 0.05 mm step,
  rotations, random pair swaps, and gravity moves (left and up). It scores
  candidates by pairwise overlap plus a small bounding-box-area weight and
  stops when an iteration makes no improvement.
- **Relaxation**: `_relax_component_positions()` detects overlapping
  bounding boxes with a spacing buffer, pushes pairs apart along their centre
  line, caps each move at 0.2 mm per iteration, and clamps footprints inside
  the board bounds.

## Centering and edge cuts

`_center_layout_at_origin()` places the layout centre at the sheet point
(100 mm, 100 mm). `create_edge_cut_boundary()` checks for any existing drawing
on `Edge_Cuts`; if one exists it leaves the outline untouched. Otherwise it
adds a rectangular `PCB_SHAPE` on `Edge_Cuts` with a 5 mm margin around all
footprints.

## Constants

The current code defines these values inline:

| Value | Location | Setting |
| --- | --- | --- |
| 0.01 mm | `layout_optimized()` `min_spacing_nm` | Minimum pack spacing |
| 1 mm | `layout_optimized()` `margin_nm` | Fit margin inside the board |
| 80 | `_compact_2d_pack()` `max_iter` | Compaction iteration limit |
| 0.05 mm | `_compact_2d_pack()` `step` | Local move step |
| 20 | `execute_layout()` relaxation call | Relaxation iteration limit |
| 0.05 mm | `execute_layout()` relaxation call | Relaxation spacing target |
| 0.2 mm | `_relax_component_positions()` `max_move` | Per-step move cap |
| 100 mm, 100 mm | `_center_layout_at_origin()` | Sheet centering point |
| 5 mm | `create_edge_cut_boundary()` `margin_nm` | Edge-cut margin |

The unused edge helpers contain hard-coded 4 mm margin and 2 mm edge-spacing
values.

## Measured behaviour

The `kicad-floorplan` project's README reports that running this plugin on a
58-footprint board produced 69 courtyard overlaps and 56 of 58 footprints
outside the outline. Two implementation causes it names are that
`GetBoundingBox()` includes silkscreen, fabrication, and text geometry rather
than the courtyard, and that footprint anchors are not the centre of the
occupied rectangle. The plugin has no measurement or verification step of its
own.
