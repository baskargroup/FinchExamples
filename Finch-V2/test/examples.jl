#==============================================================================
test/examples.jl — opt-in example smoke check (NOT part of test/runtests.jl)

    julia --project=. test/examples.jl                 # every example
    julia --project=. test/examples.jl poisson mlir_heat  # substring filter

Runs each example in its own process (they own global Finch state, so they
cannot share one) and asserts a clean exit. For Julia-target examples that
is a full emit + solve; for MLIR-target examples it is EMISSION ONLY — no
`iree-compile`. The compiled numerical check lives in `test/mlir_goldens.jl`.

Kept out of the default suite because it costs minutes, not seconds. Its
job is catching the failure mode unit tests structurally cannot: an example
drifting out of sync with an internal API it reaches into.
==============================================================================#

const ROOT     = normpath(joinpath(@__DIR__, ".."))
const EX_DIR   = joinpath(ROOT, "examples")
const TIMEOUT  = 600            # seconds per example

# Each worker is a full Julia process with Finch loaded (~2 GB resident), so
# the ceiling here is memory, not cores. Budget against MemAvailable (which
# counts reclaimable page cache), NOT MemFree — on a warm machine MemFree is
# routinely a couple of GB while several more are reclaimable. Two workers is
# a safe default on a 16 GB desktop; raise it when you have the headroom:
#
#     FINCH_TEST_WORKERS=6 julia --project=. test/examples.jl
const NWORKERS = parse(Int, get(ENV, "FINCH_TEST_WORKERS", "2"))

filters = ARGS
all_ex  = sort(filter(f -> endswith(f, ".jl"), readdir(EX_DIR)))
chosen  = isempty(filters) ? all_ex :
          filter(f -> any(occursin(p, f) for p in filters), all_ex)

isempty(chosen) && error("no example matched $(filters); have:\n  " *
                         join(all_ex, "\n  "))

println("Running $(length(chosen)) example(s), $NWORKERS at a time…\n")

mutable struct Result
    name::String
    ok::Bool
    secs::Float64
    tail::String
end

function run_one(fname)
    path = joinpath(EX_DIR, fname)
    out  = IOBuffer()
    t0   = time()
    ok   = try
        cmd = `julia --project=$ROOT $path`
        p = run(pipeline(cmd; stdout = out, stderr = out), wait = false)
        # poll so a hung example cannot wedge the whole run
        while process_running(p) && time() - t0 < TIMEOUT
            sleep(0.25)
        end
        process_running(p) && (kill(p); false)
        success(p)
    catch
        false
    end
    txt   = String(take!(out))
    lines = split(strip(txt), "\n")
    tail  = join(lines[max(1, end - 5):end], "\n")
    r = Result(replace(fname, ".jl" => ""), ok, time() - t0, tail)
    # Report as each finishes rather than batching at the end, so a killed
    # run (OOM, Ctrl-C) still shows how far it got.
    println(rpad(r.ok ? "PASS" : "FAIL", 5), rpad(r.name, 34),
            lpad(round(r.secs; digits = 1), 7), "s")
    flush(stdout)
    return r
end

results = asyncmap(run_one, chosen; ntasks = NWORKERS)

failed = filter(r -> !r.ok, results)
println("\n", "=" ^ 70)
println("$(length(results) - length(failed))/$(length(results)) passed")
if !isempty(failed)
    for r in failed
        println("\n───── $(r.name) — last lines ─────\n", r.tail)
    end
    exit(1)
end
