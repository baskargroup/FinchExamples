#!/bin/bash
# Submit every example and case as its own NOVA job (tools/nova_run.sh).
# Run from the repository root on NOVA after `git pull`:   bash tools/nova_submit_all.sh
# Each line: example folder | case | extra env | run log
cd "$(dirname "$0")/.."
submit() {   # folder case extra log
    local folder=$1 case=$2 extra=$3 log=$4
    local name="${folder%%_*}${case:+_$case}"
    [ -d "$folder" ] || { echo "skip $name: no folder $folder (not on this branch yet)"; return; }
    squeue -u "$USER" -h -o "%j" | grep -qx "$name" && { echo "skip $name: already queued or running"; return; }
    sbatch --chdir="$folder" --job-name="$name" \
           --export=ALL,CDI_CASE=$case,LOG=$log${extra:+,$extra} \
           "$(pwd)/tools/nova_run.sh"
}
submit Example1_Poisson1D                                            ""        "" output/runlog.txt
submit Example2_Poisson2D                                            ""        "" output/runlog.txt
submit Example3_ConvectionDiffusion1D                                ""        "" output/runlog.txt
submit Example4_ConvectionDiffusion2D                                ""        "" output/runlog.txt
submit Example5_ConservativeDiffusiveInterfaceExplicit1D             ""        "" output/runlog.txt
submit Example6_ConservativeDiffusiveInterfaceExplicit2D             circle    "" output/circle/runlog.txt
submit Example6_ConservativeDiffusiveInterfaceExplicit2D             zalesak   "" output/zalesak/runlog.txt
submit Example6_ConservativeDiffusiveInterfaceExplicit2D             sheardrop "" output/sheardrop/runlog.txt
submit Example7_ConservativeDiffusiveInterfaceImplicit1D             ""        "" output/runlog.txt
submit Example8_ConservativeDiffusiveInterfaceImplicit2D             circle    "" output/circle/runlog.txt
submit Example8_ConservativeDiffusiveInterfaceImplicit2D             zalesak   "" output/zalesak/runlog.txt
submit Example8_ConservativeDiffusiveInterfaceImplicit2D             sheardrop "" output/sheardrop/runlog.txt
submit Example21_NavierStokesConservativeDiffusiveInterfaceExplicit2D A         "" output_caseA/runlog.txt
submit Example21_NavierStokesConservativeDiffusiveInterfaceExplicit2D E         "" output_caseE/runlog.txt
squeue -u $USER -o "%.10i %.22j %.8T %.10M %.10l %.20R"
