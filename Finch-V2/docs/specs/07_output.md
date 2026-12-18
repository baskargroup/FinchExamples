# Module: `output` — solution dump format + shared exporter

Files: `src/output/vtk.jl`, `src/output/csv.jl`,
`src/output/export_data.jl` (input-side mesh/grid export),
`src/output/load_finch_data.jl` (input-side loader for Julia targets),
`src/output/results_dump.jl` (NEW: solution-dump writer + reader),
`src/output/finch_export.jl` (NEW: shared exporter — reads the dump,
writes VTU/PVD).

## Goal (iter 2k+)

Every codegen target — Julia, C++, future CUDA / MLIR / MATLAB —
dumps the solution in **one shared on-disk format** (a JSON manifest +
`Float64` binaries), and a **single Julia-side exporter** reads that
format and produces VTU / PVD. Backends never link a VTK library;
their only output responsibility is "write Float64 vectors and a
small manifest".

This decouples solvers from visualisation libraries and makes
multiphysics / time-stepping / partitioned output a manifest-schema
extension instead of a per-target writer rewrite.

## The dump format

### `results/manifest.json`

```jsonc
{
  "format_version": "1.0",
  "variables": [
    { "name": "u",
      "components": 1,           // 1 = scalar, 2+ = vector / tensor field
      "dofs": 289,               // nnodes × components (linear layout)
      "layout": "component_major" }
  ],
  "snapshots": [
    { "step": 0, "t": 0.0,  "files": { "u": "u_step0.bin" } }
    // … one entry per recorded step …
  ]
}
```

* **Static problems** write exactly one snapshot with `step = 0,
  t = 0.0`.
* **Time-stepping with `store_trajectory = true`** writes one
  snapshot per recorded step (the existing `snapshot_every`
  knob still controls cadence).
* **Multiphysics** adds more entries to `variables` and to each
  snapshot's `files`. A weak-form coupling two variables (e.g.
  `u, p` for Stokes) appears as two `variables` entries; each
  snapshot lists both.
* **Future tensor fields** stay in the same shape — `components`
  rises (3 → vector, 9 → rank-2 tensor) and the layout key allows
  switching from `component_major` to `node_major` if needed.

### Binary layout

Each `*.bin` file is a flat `Float64` array, native endian, of length
`dofs`. The `layout` field on the variable entry tells the exporter
how to recover `(component, node)` pairs:

* `"component_major"` (default — matches the IR's `u_curr` layout):
  `u[(c - 1) * nnodes + n]`.
* `"node_major"` (reserved, not yet emitted):
  `u[(n - 1) * components + c]`.

### `data/` is the input side (unchanged)

The mesh / grid / refel binaries + their `manifest.json` already live
under `<project>/data/` — see `docs/specs/06_data_export.md`. The
exporter reads both manifests to reconstruct the full picture.

## Top-level `manifest.json`

Every project also ships an outer manifest at
`<project>/manifest.json` describing what the project is and where the
pieces live:

```jsonc
{
  "format_version": "1.0",
  "problem": "poisson_2d",
  "target": "cpp",                          // cpp / julia / cuda / matlab / mlir
  "dim": 2,
  "components": 1,
  "variables": [
    { "name": "u", "components": 1, "kind": "scalar" }
  ],
  "time_stepping": null,                    // or { dt, T, n_steps, store_trajectory }
  "paths": {
    "data":     "data/",
    "results":  "results/",
    "src":      "src/",
    "helpers":  "helpers/",
    "main":     "main.cpp",                 // per target
    "build":    "build.sh",
    "run":      "run.sh"
  },
  "exporter": {
    "tool":    "finch_export",
    "default_format": "vtu"
  }
}
```

The exporter consults this manifest first to figure out problem
dimensionality, variable layout, and whether the run is static or
time-stepping. Backends emit it at solve-time alongside everything
else.

## `Finch.finch_export(project_dir; format = :vtu)`

The single shared exporter. Takes a project directory (the one that
contains `manifest.json`, `data/`, `results/`), reads all three
manifests, reconstructs the FEM mesh via the existing
`src/output/vtk.jl` sub-cell tessellation, and writes:

* `results/<problem>.vtu` for static problems (one snapshot).
* `results/<problem>.pvd` + `results/<problem>_step<k>.vtu` for
  time series.

### CLI invocation

`run.sh` for every target ends with:

```bash
julia --project=<finch> -e 'using Finch; finch_export("'$PWD'")'
```

(or the equivalent for whichever path Finch is installed at). The
exporter is a pure Julia function; no extra dependencies the user has
to install beyond `Finch.jl` + `WriteVTK.jl` (already in Finch's
deps).

### Library invocation

For interactive sessions (REPL, Pluto, notebook), the same function:

```julia
using Finch
finch_export("output/poisson_2d")               # writes .vtu / .pvd
finch_export("output/poisson_2d"; format = :csv)  # planned
```

## Format roadmap

| Format | Status | Notes |
|---|---|---|
| `:vtu` (`WriteVTK.jl`, sub-cell tessellation) | iter 2k | inherits the existing `viz_mode = :sub_cells / :element` machinery |
| `:csv` (existing) | iter 2k+ | re-skin around the dump |
| `:vtkhdf` | future | one-file modern variant; format-only addition, no IR change |
| `:xdmf` | future | XDMF + HDF5 backing — useful for very large outputs |
| `:custom` | future | user-supplied closure receiving the dump |

## Mesh reconstruction in the exporter

`vtk.jl` already knows how to turn `(grid, var_history)` into a VTU.
The new `finch_export` thin-wraps it after reading the binaries:

```
finch_export(dir)
 ├─ read <dir>/manifest.json            (top-level meta)
 ├─ read <dir>/data/manifest.json       (mesh/grid/refel inputs)
 ├─ load_finch_data(dir/data)           (existing loader)
 ├─ read <dir>/results/manifest.json
 ├─ for each snapshot:
 │    read <dir>/results/u_step<k>.bin → Vector{Float64}
 │    build Variable view with values laid out per the schema
 ├─ if time series ⇒ write_vtk_series
 │  else            ⇒ write_vtk
 └─ done
```

So the exporter is short — most of the work was already done; this
iter just changes WHO calls `write_vtk` (no longer the solver kernel,
now the exporter, post-solve, off the back of disk data).

## Replaces v1

* The v1 `output_data.jl` ad-hoc writer.

## Trajectory streaming

The emitted driver calls the runtime trajectory helpers in
`src/output/results_dump.jl` around its schedule loop; they write per-step
`<var>_step<k>.bin` files and append `results/manifest.json` —
no WriteVTK at run time. `Finch.finch_export(project_dir)`
consumes the dump after the run and produces `.pvd` +
`.vtu` series ready for ParaView.

## Public API

```julia
finch_export(project_dir; format = :vtu, viz_mode = :sub_cells)

# Convenience for one-off in-process VTU writes (post-solve in the
# REPL when var.values is already populated):
write_vtk(path, grid, vars; collection = nothing, time = 0.0)
write_csv(path, grid, var)
```

`output_values(vars, path; format = OUT_VTK, …)` (the in-process
convenience function) remains for REPL workflows where the user
already has `u.values` in memory. It internally writes a one-shot
dump + invokes the exporter, so its behaviour matches the
project-emit flow.
