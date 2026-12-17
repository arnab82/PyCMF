#!/bin/bash
# Cr2 def2-SVP threshold scan on Big Red 200: for each M, one TPSCI job (thresholds 1e-3, 8e-4, 6e-4, 4e-4,
# thresh_foi = thresh / 100, PT2 and TPSCI-PDFT at every threshold) and one separate PT1-cMF + PT1-cMF-PDFT job.
#
#   ACCOUNT=r01859 ./submit_scan.sh                 # M = 10 25 50 75 100, both kinds
#   ACCOUNT=r01859 ./submit_scan.sh 10 25           # some M
#   STEPS=pt1 ACCOUNT=r01859 ./submit_scan.sh 100   # only one kind
#
# Resources are guesses (M = 75 with thresh_foi = thresh / 10 needed ~20 GB to 6e-4 on a 32 GB Mac; /100 and 4e-4
# make the search spaces and CI larger). At most 160G / 64 cores per job, what the allocation gets in practice. Check sacct -j <id> -o JobID,MaxRSS,Elapsed after the small M.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${ACCOUNT:?set ACCOUNT to your Big Red allocation (sbatch -A)}"
Ms=${*:-"10 25 50 75 100"}
STEPS=${STEPS:-"scan pt1"}

#                  mem  cores  time
scan_10=(  32G  16  1-00:00:00)
scan_25=(  64G  32  2-00:00:00)
scan_50=( 128G  64  2-00:00:00)
scan_75=( 160G  64  2-00:00:00)
scan_100=(160G  64  2-00:00:00)
pt1_10=(   32G  16  0-12:00:00)
pt1_25=(   48G  32  1-00:00:00)
pt1_50=(   96G  64  2-00:00:00)
pt1_75=(   96G  32  2-00:00:00)
pt1_100=( 160G  64  2-00:00:00)

cd "$here"
[ -e ../svp/cmf_32e38o.npz ] || { echo "run setup.sh first" >&2; exit 1; }
for M in $Ms; do
    for S in $STEPS; do
        v="${S}_$M[@]"; r=(${!v:-160G 64 2-00:00:00})
        echo "submit $S M=$M: mem ${r[0]}, ${r[1]} cores, time ${r[2]}"
        sbatch -A "$ACCOUNT" -J "cr2_${S}_M$M" --mem="${r[0]}" -c "${r[1]}" -t "${r[2]}" \
            --export=ALL,M="$M",STEP="$S" scan.sbatch
    done
done
