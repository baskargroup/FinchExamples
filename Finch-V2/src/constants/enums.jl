#==============================================================================
constants/enums.jl

Strong types for the categorical knobs Finch exposes — boundary kind, time
stepper, variable kind, mesh kind, output format. The public API takes these
enum values directly; string spellings are not accepted. Only implemented
values exist.
==============================================================================#

@enum StepperKind begin
    STEP_NONE             = 0
    STEP_EULER_EXPLICIT   = 1
    STEP_EULER_IMPLICIT   = 2
    STEP_CRANK_NICOLSON   = 3
    STEP_THETA            = 4
    STEP_BDF2             = 5
    STEP_RK               = 6
end

# Dirichlet is the only boundary *condition*; natural conditions are `ds`
# terms of the weak form.
@enum BCKind begin
    BC_DIRICHLET = 1
end

@enum VariableKind begin
    VAR_SCALAR     = 1
    VAR_VECTOR     = 2
end

# MESH_TRI / MESH_TET are declared; their mesh builders and reference
# elements are not implemented yet (typed errors).
@enum MeshKind begin
    MESH_LINE = 1
    MESH_QUAD = 2
    MESH_TRI  = 3
    MESH_HEX  = 4
    MESH_TET  = 5
end

@enum OutputKind begin
    OUT_VTK    = 1
    OUT_CSV    = 3
end

# Nonlinear solver methods (see `NonlinearConfig` / `nonlinear_solver`).
const NL_NEWTON       = :newton
const NL_QUASI_NEWTON = :quasi_newton
