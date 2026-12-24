#!/bin/bash
# The time-step study: Galerkin, quasi-static, orthogonal and dynamic (nodal) fine scales in Finch,
# and the dynamic fine scale at the Gauss points (reference_gauss.jl). One run at a time.
# CD_CASE=layer (default): outflow boundary layer, dt = 0.1, 0.01, 0.001, 0.0001,
#   output output/<method>/DT<dt>/solution.csv (x, u, u').
# CD_CASE=pulse: periodic square pulse, dt = 0.05, 0.01, 0.001, 0.0001,
#   output output/pulse/<method>/DT<dt>/solution.csv (CD_ROOT overrides output/pulse; CD_NU is passed on).
set -e
cd "$(dirname "$0")"
CASE="${CD_CASE:-layer}"
if [ "$CASE" = pulse ]; then DTS="0.05 0.01 0.001 0.0001"; ROOT=${CD_ROOT:-output/pulse}; else DTS="0.1 0.01 0.001 0.0001"; ROOT=output; fi
for dt in $DTS; do
    tag="DT$(echo $dt | tr . P)"
    for m in galerkin qs oss dss; do
        CD_CASE=$CASE CD_METHOD=$m CD_DT=$dt CDI_OUTDIR=$ROOT/$m/$tag ./run.sh | grep -E "^case|run time|min u"
    done
    CD_CASE=$CASE ${JULIA:-julia +1.12} reference_gauss.jl dss_gauss $dt $ROOT/dss_gauss/$tag
done
