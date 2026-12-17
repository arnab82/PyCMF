#!/bin/bash
# Submit the excited-state TPSCI + SI-SOC jobs of the Cr2 properties study (after setup.sh).
#
#   ACCOUNT=r00000 ./submit_excited.sh            # both jobs below
#   ACCOUNT=r00000 ./submit_excited.sh r24        # one of them
#
#   r24: M = 25, all spins full, 24 roots (ground ladder + 2E/2T1 x 4A2 pair states), 1e-3. On the 32 GB Mac the
#        TPSCI took 1 h 10 min with 4 threads (25,523 configurations); the densities with all cluster operators ran
#        the Mac out of memory, now one-body operators only.
#   r60: the same with 60 roots, to reach the 4T2 x 4A2 pair states (4 + 20 + 12 2T2 x 4A2 + 24 4T2 x 4A2), which
#        carry most of the single-ion D. Memory and time are guesses: check r24 first (sacct -j <id> -o MaxRSS,Elapsed).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${ACCOUNT:?set ACCOUNT to your Big Red allocation (sbatch -A)}"
jobs=${*:-"r24 r60"}
#              M   M_HI NROOTS THRESHS  mem   cores time
cfg_r24=(      25  25   24     1e-3     64G   16    1-00:00:00)
cfg_r60=(      25  25   60     1e-3     200G  64    2-00:00:00)
cd "$here"
[ -e ../svp/cmf_32e38o.npz ] || { echo "run setup.sh first" >&2; exit 1; }
for j in $jobs; do
    v="cfg_$j[@]"; c=(${!v})
    sbatch -A "$ACCOUNT" -J "cr2_exc_$j" --mem="${c[4]}" -c "${c[5]}" -t "${c[6]}" \
        --export=ALL,M="${c[0]}",M_HI="${c[1]}",NROOTS="${c[2]}",THRESHS="${c[3]}" excited.sbatch
done
