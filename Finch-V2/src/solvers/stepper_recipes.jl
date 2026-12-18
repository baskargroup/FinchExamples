#==============================================================================
solvers/stepper_recipes.jl

Time steppers: the step (dt, Nsteps) and the scheme. A scheme is a rewrite
of the weak form into the form of one step (`discretize_in_time`,
fem/build_ir.jl); the program then solves that form for the new level
every step, linear or Newton like any other form.

  - ThetaRecipe(θ): the θ-scheme — θ = 1 backward Euler, 0 forward Euler,
    1/2 Crank–Nicolson.
  - BDF2Recipe: two-step backward differentiation (backward Euler for the
    first step).
  - RKRecipe(A, b, c): explicit Runge–Kutta with a Butcher tableau (A
    strictly lower triangular) — a stage scheme, built by `_build_rk_program`.
Wire a new enum value into `_build_recipe` in `api.jl`.
==============================================================================#

# (`AbstractStepperRecipe` is in state/types.jl.)

struct ThetaRecipe <: AbstractStepperRecipe
    dt::Float64
    Nsteps::Int
    θ::Float64
end

struct BDF2Recipe <: AbstractStepperRecipe
    dt::Float64
    Nsteps::Int
end

struct RKRecipe <: AbstractStepperRecipe
    dt::Float64
    Nsteps::Int
    A::Matrix{Float64}
    b::Vector{Float64}
    c::Vector{Float64}
end

# Named explicit tableaux (A, b, c).
const RK_TABLEAUX = Dict{Symbol,Any}(
    :euler    => ([0.0;;], [1.0], [0.0]),
    :heun     => ([0.0 0.0; 1.0 0.0], [0.5, 0.5], [0.0, 1.0]),
    :midpoint => ([0.0 0.0; 0.5 0.0], [0.0, 1.0], [0.0, 0.5]),
    :ssprk3   => ([0.0 0.0 0.0; 1.0 0.0 0.0; 0.25 0.25 0.0], [1/6, 1/6, 2/3], [0.0, 1.0, 0.5]),
    :rk4      => ([0.0 0.0 0.0 0.0; 0.5 0.0 0.0 0.0; 0.0 0.5 0.0 0.0; 0.0 0.0 1.0 0.0],
                  [1/6, 1/3, 1/3, 1/6], [0.0, 0.5, 0.5, 1.0]))

function RKRecipe(dt::Float64, Nsteps::Int, tableau)
    A, b, c = tableau isa Symbol ?
        get(RK_TABLEAUX, tableau) do
            error("time_stepper(STEP_RK): unknown tableau :$tableau " *
                  "(available: $(join(sort!(collect(keys(RK_TABLEAUX))), ", ")), or (A, b, c))")
        end : (tableau.A, tableau.b, tableau.c)
    s = length(b)
    size(A) == (s, s) && length(c) == s || error("time_stepper(STEP_RK): tableau sizes disagree")
    all(A[i, j] == 0 for i in 1:s for j in i:s) ||
        error("time_stepper(STEP_RK): only explicit tableaux (A strictly lower triangular)")
    return RKRecipe(dt, Nsteps, Matrix{Float64}(A), Vector{Float64}(b), Vector{Float64}(c))
end
