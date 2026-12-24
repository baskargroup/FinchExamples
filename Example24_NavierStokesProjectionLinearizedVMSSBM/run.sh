#!/bin/bash
# Run this example with Finch V2 (branch dev).
# Usage:  ./run.sh                          CPU, Julia target, cylinder in a channel, Re = 100, SBM, two passes per step
#         NS_RE=150 ./run.sh                NS_HC, NS_HF, NS_T, NS_DT, NS_DSUR, ... see main.jl
#         NS_SBM=0 ./run.sh                 no shift: Nitsche's method on the surrogate circle
#         FINCH_TARGET=mlir_cuda ./run.sh   GPU through the MLIR/IREE target (Linux, IREE set up)
# Output lands in output/cylinder/ (CDI_OUTDIR overrides), with the printed log in runlog.txt.
# FINCH_V2_DIR is the Finch-V2 checkout (default ~/Packages/Finch-V2), run with Julia 1.12
# (JULIA overrides the command, e.g. JULIA=julia where juliaup's `julia +1.12` is not available).
set -e
set -o pipefail          # a Julia failure must not be masked by tee
FINCH_V2_DIR="${FINCH_V2_DIR:-$HOME/Packages/Finch-V2}"
cd "$(dirname "$0")"
OUT="${CDI_OUTDIR:-output/cylinder}"
mkdir -p "$OUT"
${JULIA:-julia +1.12} --project="$FINCH_V2_DIR" main.jl 2>&1 | tee "$OUT/runlog.txt"
