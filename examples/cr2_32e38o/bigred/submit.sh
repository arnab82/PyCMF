#!/bin/bash
# Submit one Big Red 200 job per M (default 75 100 125 150) for the Cr2 def2-SVP study.
#
#   ACCOUNT=r00000 ./submit.sh                 # all four
#   ACCOUNT=r00000 ./submit.sh 100 150         # some of them
#
# Resources per M below: guesses from M = 50 (about 10 GB with 4 threads, about 4 h on 4 cores) and the M = 75 failure
# here (over 14 GB while building the cluster operators). Edit them after the first jobs show what they use
# (sacct -j <id> -o JobID,MaxRSS,Elapsed). A job that runs out of time or memory can be resubmitted as it is: it
# continues from the checkpoints in $WORKDIR/svp/M<M>.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${ACCOUNT:?set ACCOUNT to your Big Red allocation (sbatch -A)}"
Ms=${*:-"75 100 125 150"}

#            mem  cores  time
res_75=( 120G  32  2-00:00:00)
res_100=(160G  64  2-00:00:00)
res_125=(240G 128  2-00:00:00)
res_150=(240G 128  2-00:00:00)

cd "$here"
[ -e ../svp/cmf_32e38o.npz ] || { echo "run setup.sh first" >&2; exit 1; }
for M in $Ms; do
    v="res_$M[@]"; r=(${!v:-240G 128 2-00:00:00})
    sbatch -A "$ACCOUNT" -J "cr2_M$M" --mem="${r[0]}" -c "${r[1]}" -t "${r[2]}" \
        --export=ALL,M="$M" cr2_M.sbatch
done
