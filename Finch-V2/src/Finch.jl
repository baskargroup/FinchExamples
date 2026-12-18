module Finch

using LinearAlgebra
using SparseArrays
using Printf
using Symbolics
using SymbolicUtils
using OrderedCollections: OrderedDict
using Gmsh: gmsh

# ---- enums --------------------------------------------------------------
include("constants/enums.jl")

# ---- problem-side types (Variable, Coefficient, Term, WeakForm) ---------
include("sym/types.jl")

# ---- state types (FinchContext etc.) -------------------------------------
include("state/types.jl")

# ---- verbose-step logger -------------------------------------------------
include("util/log.jl")

# ---- IR types ------------------------------------------------------------
include("ir/types.jl")
include("ir/program.jl")
include("ir/buffers.jl")
include("ir/pprint.jl")
include("ir/lower_fem_to_linalg.jl")

# ---- codegen target types (need to be visible before state/init.jl) -----
include("codegen/iree_config.jl")
include("codegen/target.jl")

# ---- symbolic layer + weak-form parser -----------------------------------
include("sym/func_trace.jl")
include("sym/forms.jl")

# ---- mesh / refel / grid -------------------------------------------------
include("mesh/data.jl")
include("mesh/kinds.jl")
include("mesh/elements.jl")
include("mesh/simple.jl")
include("mesh/gmsh.jl")
include("refel/types.jl")
include("refel/jacobi.jl")
include("refel/lattice.jl")
include("refel/line.jl")
include("refel/quad.jl")
include("refel/hex.jl")
include("refel/simplex.jl")
include("grid/types.jl")
include("grid/build.jl")

# ---- FEM IR builders -----------------------------------------------------
include("fem/runtime.jl")
include("fem/dofmap.jl")
include("solvers/stepper_recipes.jl")
include("fem/build_ir.jl")
include("fem/schedule.jl")
include("ir/interpret.jl")

# ---- codegen target generators ------------------------------------------
include("codegen/julia_target.jl")
include("codegen/schedule_julia.jl")
include("codegen/mlir_target.jl")
include("codegen/schedule_mlir.jl")

# ---- output --------------------------------------------------------------
include("output/csv.jl")
include("output/vtk.jl")
include("output/export_data.jl")
include("output/load_finch_data.jl")
include("output/results_dump.jl")

# ---- state lifecycle and public API --------------------------------------
include("state/init.jl")
include("api.jl")

# ---- exports -------------------------------------------------------------

# Public API verbs.
export linear_solver, nonlinear_solver, NL_NEWTON, NL_QUASI_NEWTON
export init_finch, finalize_finch!, current_context, set_target
export domain, mesh, function_space, test_symbol
export variable, coefficient, boundary, weak_form, solve
export step_schedule, update, monitor, with, monolithic, segregated
export time_interval, time_stepper, initial
export output_values, write_csv, write_vtk, write_vtk_series
export finch_export, write_results_dump, write_top_manifest
export read_results_manifest, load_snapshot_values
export run_emitted_julia!

# Enum kinds.
export StepperKind, STEP_NONE, STEP_EULER_EXPLICIT, STEP_EULER_IMPLICIT, STEP_CRANK_NICOLSON,
       STEP_THETA, STEP_BDF2, STEP_RK
export BCKind, BC_DIRICHLET
export VariableKind, VAR_SCALAR, VAR_VECTOR
export MeshKind, MESH_LINE, MESH_QUAD, MESH_TRI, MESH_HEX, MESH_TET
export OutputKind, OUT_VTK, OUT_CSV

# Code targets
export JuliaCPUTarget, MLIRTarget

# IREE toolchain (paths live in codegen/iree_config.jl)
export build_iree_runtime, setup_iree

end # module
