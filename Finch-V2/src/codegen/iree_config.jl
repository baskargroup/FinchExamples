#==============================================================================
codegen/iree_config.jl — the IREE toolchain: which version, where it lives, and
how it gets there.

This is the ONLY place IREE is configured. `setup_iree()` installs the pinned
toolchain into `.iree/` in this repository (gitignored) and `MLIRTarget` finds it
there, so examples never pass paths. To use a copy elsewhere, for instance one
shared by a group, in precedence order:

  1. an explicit `MLIRTarget(iree_root = ..., iree_tools = ...)` keyword,
  2. an environment variable:

         FINCH_IREE_ROOT      IREE source checkout
         FINCH_IREE_TOOLS     directory holding the prebuilt `iree-compile`
         FINCH_IREE_RUNTIME   prebuilt runtime cache root
         FINCH_CUDA_ARCH      `--iree-cuda-target` value, e.g. "sm_80"
         FINCH_IREE_WHEEL_URL where `setup_iree` downloads the compiler from

The source checkout and the prebuilt compiler MUST be the same IREE revision.
A newer compiler's `.vmfb` fails on an older runtime with
`hal module version mismatch; have N but require M`. `setup_iree` checks this.
==============================================================================#

# ── the pinned toolchain ──────────────────────────────────────────────────
const IREE_VERSION  = "3.12.0rc20260428"
const IREE_REVISION = "af030e43d8343263a6c869eae32f958f229ff7af"
const IREE_REPO     = "https://github.com/iree-org/iree"

# The compiler wheel for each CPU, with its sha256. It is only unzipped, so
# Python is never involved; abi3 is just the tag that fits any recent Python.
const IREE_WHEELS = Dict(
    :x86_64  => ("iree_base_compiler-$IREE_VERSION-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
                 "4ff68766fc500ea29c8a4674f8971836c6b60751a77a4897ad74513bde49f39c"),
    :aarch64 => ("iree_base_compiler-$IREE_VERSION-cp312-abi3-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
                 "caa7acb82b09f6fa29387e054e7660b03254546729e14a57e9898a30747ee1f6"))

# ── default locations ─────────────────────────────────────────────────────
# Keep the version in the source directory's name: the runtime cache is keyed
# by it, so a pin bump can never link the wrong runtime.
const IREE_HOME          = normpath(joinpath(@__DIR__, "..", "..", ".iree"))
const IREE_ROOT_DEFAULT  = joinpath(IREE_HOME, "iree-src-$IREE_VERSION")
const IREE_TOOLS_DEFAULT = joinpath(IREE_HOME, "iree-compiler-$IREE_VERSION")

# Prebuilt runtime cache: one CMake build tree per IREE checkout and device,
# reused by every emitted project so a driver build is seconds instead of a
# minute. Keyed by both so a device switch or a pin bump can never link the
# wrong runtime.
const IREE_RUNTIME_CACHE_DEFAULT = joinpath(IREE_HOME, "runtime")

default_iree_root()  = get(ENV, "FINCH_IREE_ROOT",  IREE_ROOT_DEFAULT)
default_iree_tools() = get(ENV, "FINCH_IREE_TOOLS", IREE_TOOLS_DEFAULT)

# `--iree-cuda-target`. Empty means "detect the local GPU at emit time".
default_cuda_arch() = get(ENV, "FINCH_CUDA_ARCH", "")

iree_runtime_cache() = get(ENV, "FINCH_IREE_RUNTIME", IREE_RUNTIME_CACHE_DEFAULT)
iree_runtime_cache(device::Symbol; iree_root = default_iree_root()) =
    joinpath(iree_runtime_cache(), basename(normpath(iree_root)), String(device))

# True once `build_iree_runtime` has populated the cache for `device`.
iree_runtime_cached(device::Symbol) =
    isfile(joinpath(iree_runtime_cache(device), "lib", "cmake", "IREE",
                    "IREERuntimeConfig.cmake"))

"""
    build_iree_runtime(; device = :cpu, force = false, jobs = Sys.CPU_THREADS)

Build the shared IREE runtime once so emitted drivers link against it instead
of rebuilding IREE per project (≈60 s → ≈7 s per driver).

The cache is a CMake build tree under `.iree-runtime/<iree checkout>/<device>`;
emitted projects consume it through its build-tree export (`IREERuntimeConfig.cmake`)
and take headers from the `iree_root` checkout. A project whose cache is
missing still builds — it falls back to compiling the vendored runtime — so
emitted projects stay standalone.

`device` is `:cpu` or `:cuda`; the CUDA variant additionally builds the CUDA
HAL driver and therefore needs a CUDA toolkit.
"""
function build_iree_runtime(; device::Symbol = :cpu, force::Bool = false,
                            jobs::Int = Sys.CPU_THREADS)
    device in (:cpu, :cuda) ||
        error("build_iree_runtime: device must be :cpu or :cuda, got $(repr(device))")
    dir = iree_runtime_cache(device)
    if iree_runtime_cached(device) && !force
        @info "IREE runtime cache already present" device dir
        return dir
    end
    src = default_iree_root()
    isdir(src) || error("build_iree_runtime: iree_root does not exist: $src\n" *
                        "Run setup_iree(), or set FINCH_IREE_ROOT.")
    force && rm(dir; recursive = true, force = true)
    mkpath(dir)
    cuda = device === :cuda ? "ON" : "OFF"
    @info "Configuring IREE runtime cache (once)" device src dir
    run(`cmake -S $src -B $dir -G Ninja
         -DCMAKE_BUILD_TYPE=RelWithDebInfo
         -DIREE_BUILD_COMPILER=OFF -DIREE_BUILD_TESTS=OFF -DIREE_BUILD_SAMPLES=OFF
         -DIREE_HAL_DRIVER_DEFAULTS=ON
         -DIREE_HAL_DRIVER_LOCAL_SYNC=ON -DIREE_HAL_DRIVER_LOCAL_TASK=ON
         -DIREE_HAL_DRIVER_CUDA=$cuda
         -DIREE_HAL_EXECUTABLE_LOADER_DEFAULTS=ON
         -DIREE_HAL_EXECUTABLE_LOADER_EMBEDDED_ELF=ON`)
    @info "Building IREE runtime cache" jobs
    run(`cmake --build $dir -j $jobs`)
    iree_runtime_cached(device) ||
        error("build_iree_runtime: cache build finished but no package config " *
              "at $dir/lib/cmake/IREE — check the CMake output above.")
    return dir
end

"""
    setup_iree(; device = :auto, jobs = Sys.CPU_THREADS)

Install the pinned IREE toolchain: the prebuilt compiler, a shallow source
checkout with only the submodules the runtime needs (with the CUDA runtime's
per-dispatch buffer limit raised from 16 to 64), and the runtime cache.
`device = :auto` builds the `:cpu` runtime, and `:cuda` too if a GPU is present
(which needs its CUDA toolkit on the path). Steps already done are skipped.

Needs Linux on x86_64 or aarch64, a C++ compiler, and `curl`, `sha256sum`,
`unzip`, `git`, `cmake` and `ninja`. Run it once, on a machine with internet.
"""
function setup_iree(; device::Symbol = :auto, jobs::Int = Sys.CPU_THREADS)
    device in (:auto, :cpu, :cuda) ||
        error("setup_iree: device must be :auto, :cpu or :cuda, got $(repr(device))")
    Sys.islinux() && haskey(IREE_WHEELS, Sys.ARCH) ||
        error("setup_iree: no compiler wheel for this machine (Linux on x86_64 or " *
              "aarch64 only). Install IREE $IREE_VERSION yourself and set " *
              "FINCH_IREE_ROOT and FINCH_IREE_TOOLS.")
    absent = filter(t -> Sys.which(t) === nothing,
                    ("curl", "sha256sum", "unzip", "git", "cmake", "ninja"))
    isempty(absent) || error("setup_iree: not found on PATH: $(join(absent, ", "))")

    tools, src = default_iree_tools(), default_iree_root()
    _install_iree_compiler(tools)
    _install_iree_source(src)
    _raise_cuda_binding_limit(src)
    gpu = _mlir_detect_cuda_arch() !== nothing
    devices = device !== :auto ? (device,) : gpu ? (:cpu, :cuda) : (:cpu,)
    foreach(d -> build_iree_runtime(; device = d, jobs), devices)
    @info "IREE $IREE_VERSION is ready" tools src runtime = iree_runtime_cache()
end

# Builds `dest` in a temporary directory beside it, so `dest` exists only once
# complete and an interrupted setup starts that step over. `fill(tmp)` returns
# the directory to install.
function _iree_install(fill::Function, dest::AbstractString)
    isdir(dest) && return
    mkpath(dirname(dest))
    mktempdir(tmp -> mv(fill(tmp), dest), dirname(dest); prefix = "partial-")
end

function _install_iree_compiler(tools::AbstractString)
    _iree_install(tools) do tmp
        name, sha = IREE_WHEELS[Sys.ARCH]
        url = get(ENV, "FINCH_IREE_WHEEL_URL",
                  "$IREE_REPO/releases/download/iree-$IREE_VERSION/$name")
        wheel = joinpath(tmp, "compiler.whl")
        @info "Downloading the IREE compiler" url
        run(`curl -fsSL --retry 3 -o $wheel $url`)
        got = first(split(read(`sha256sum $wheel`, String)))
        got == sha || error("setup_iree: checksum mismatch for $url\n" *
                            "expected $sha\ngot      $got")
        run(`unzip -q $wheel "iree/compiler/_mlir_libs/*" -d $tmp`)
        joinpath(tmp, "iree", "compiler", "_mlir_libs")
    end
    version = read(`$(joinpath(tools, "iree-compile")) --version`, String)
    occursin(IREE_REVISION, version) ||
        error("setup_iree: the compiler in $tools is not IREE $IREE_REVISION:\n$version")
end

# By commit, not tag: IREE deletes old snapshot tags, and the commit outlives them.
function _install_iree_source(src::AbstractString)
    _iree_install(src) do tmp
        @info "Fetching the IREE source" IREE_REVISION
        git(args...) = run(Cmd(`git $args`; dir = tmp))
        git("init", "-q")
        git("remote", "add", "origin", "$IREE_REPO.git")
        git("fetch", "-q", "--depth", "1", "origin", IREE_REVISION)
        git("checkout", "-q", "FETCH_HEAD")
        run(Cmd(`bash build_tools/scripts/git/update_runtime_submodules.sh`; dir = tmp))
        tmp
    end
    revision = readchomp(Cmd(`git rev-parse HEAD`; dir = src))
    revision == IREE_REVISION ||
        error("setup_iree: the source in $src is at $revision, not $IREE_REVISION")
end

# IREE's CUDA runtime refuses to load a dispatch with more than 16 buffers. It is
# a policy check only (kernel arguments are sized per dispatch), and IREE's own
# fusion does not keep under it: it does not count function or loop arguments,
# so an operator with face terms on four boundaries fused with a BiCGSTAB(ℓ)
# update reached 19. Raised to 64, the CPU runtime's limit, so a module that
# loads on the CPU loads on CUDA. Edits the source the runtime is built from.
function _raise_cuda_binding_limit(src::AbstractString)
    path = joinpath(src, "runtime", "src", "iree", "hal", "drivers", "cuda", "native_executable.h")
    key = "#define IREE_HAL_CUDA_MAX_DISPATCH_BINDING_COUNT "
    old, new = key * "16", key * "64"
    text = read(path, String)
    occursin(new, text) && return
    occursin(old, text) || error("setup_iree: `$old` not found in $path")
    write(path, replace(text, old => new))
end
