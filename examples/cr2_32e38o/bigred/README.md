# Cr2 (32e,38o) def2-SVP M study on Big Red 200: M = 75, 100, 125, 150

Same calculation as `../results_svp/` (M = 10, 25, 50 in the 15 GB cloud container; M = 75 ran out of memory there),
one Slurm job per M:

1. TPSCI with thresholds 1e-3 -> 8e-4 -> 6e-4, 4 roots (S = 0..3), PT2 at 6e-4 only (`TPSCI_PT2_LAST=1`)
2. TPSCI-PDFT, 12 on-top functionals, on the 6e-4 RDMs
3. PT1-cMF in the same cluster states (reuses `cluster_bases.jld2`)
4. PT1-cMF-PDFT

The work is `../queue_svp.sh "<M>"`; every step is skipped when its output exists, so a job that hits its time or
memory limit is resubmitted as it is and continues from the checkpoints.

`inputs/` holds the exact integrals of `results_svp/` (27 MB, checked against `SHA256SUMS`): `cmf_32e38o.npz`
(ooCMF orbitals, |g| 6.5e-5, E = -3344.2845173020), `orbitals.npz` and `rohf.chk` (for the PDFT densities).

## Steps

```bash
git clone -b claude/determined-gates-duqsxs https://github.com/arnab82/PyCMF.git
cd PyCMF/examples/cr2_32e38o/bigred
./setup.sh                          # once, on a login node: TPSChem.jl, Julia packages, Python venv, inputs
ACCOUNT=<allocation> ./submit.sh    # M = 75 100 125 150; or ./submit.sh 75 to start with one
```

Settings: `WORKDIR` (default `/N/scratch/$USER/cr2_svp`, where the outputs go; `../svp` links to `$WORKDIR/svp`),
`JULIA_MODULE` and `PYTHON_MODULE` (default `julia`, `python`; set them if `module load` needs a version).

Resources per M are at the top of `submit.sh`, as guesses: M = 50 used about 10 GB with 4 threads, M = 75 needed
more than 14 GB just for the cluster operators. Starting with `./submit.sh 75` and reading
`sacct -j <id> -o JobID,MaxRSS,Elapsed` before submitting the larger M is the safer order. Partition `general`,
time 2 days; change them if your allocation has other limits.

## On a local computer (Linux or macOS)

`setup.sh` puts everything in `$HOME/cr2_svp` when there is no `/N/scratch`; it needs `julia` on the PATH (juliaup:
`curl -fsSL https://install.julialang.org | sh`) and a Python with pyscf wheels (3.10-3.12: `PYTHON=python3.12
./setup.sh`). Then

```bash
caffeinate -i ./run_local.sh 75 > run_M75.log 2>&1 &     # macOS; elsewhere nohup instead of caffeinate -i
```

uses 75% of the RAM (`MEM_GB` to change) and all performance cores (`THREADS`). M = 75 needed more than 14 GB for
the cluster operators alone; 32 GB should be enough for it, not for M >= 100.

## Results

Each job's output is `cr2_M<M>_<jobid>.out` here, with
- `$WORKDIR/svp/M<M>/summary.txt`: J(var), J(var+PT2) per threshold (`t02` = 6e-4)
- `$WORKDIR/svp/M<M>/rdms_t02_pdft.json`, `$WORKDIR/svp/PT1_M<M>/rdms_pt1_pdft.json`: PDFT J per functional
- `$WORKDIR/svp/PT1_M<M>/summary.txt`: PT1-cMF Jref, ref + E2, <H>

The functional-by-functional table over all M, together with M = 10, 25, 50 if their directories are copied into
`$WORKDIR/svp`:

```bash
cd .. && python3 pdft_by_functional.py svp --Ms 10 25 50 75 100 125 150
```

## Threshold scan with thresh_foi = thresh / 100 (`submit_scan.sh`)

For each M = 10, 25, 50, 75, 100, two separate jobs:

| job | what it runs | output |
|---|---|---|
| `cr2_scan_M<M>` | `../queue_scan.sh`: TPSCI 1e-3 -> 8e-4 -> 6e-4 -> 4e-4, 4 roots, thresh_foi = thresh / 100 (`TPSCI_FOIS_RATIO`), TPSCI+PT2 after every threshold, TPSCI-PDFT (12 functionals) on the RDMs of every threshold | `$WORKDIR/svp/scan_f100/M<M>/`: `summary.txt`, `rdms_t00..t03.npz`, `rdms_tNN_pdft.json` |
| `cr2_pt1_M<M>` | `../queue_pt1.sh`: PT1-cMF (thresh_foi 1e-5) and PT1-cMF-PDFT in its own cluster states | `$WORKDIR/svp/scan_f100/PT1_M<M>/` |

```bash
git pull                                   # in PyCMF, to get these scripts
cd examples/cr2_32e38o/bigred
ACCOUNT=r01859 ./submit_scan.sh            # all ten jobs; or ./submit_scan.sh 10 25 to start small
```

The runs are kept apart from the earlier `svp/M<M>` runs, which used thresh_foi = thresh / 10 and stopped at 6e-4.
Resources per job are at the top of `submit_scan.sh`, as guesses.

## Cu acetate (66e,68o)/def2-SVP (`submit_cu.sh`)

Same jobs as the Cr2 scan, for M = 10, 25, 50, 2 roots (S = 0, 1): `cu_scan_M<M>` (TPSCI 1e-3 -> 4e-4,
thresh_foi = thresh / 100, PT2 and TPSCI-PDFT at every threshold) and `cu_pt1_M<M>` (PT1-cMF + PT1-cMF-PDFT).
The integrals (172 MB) are not in git: the first `submit_cu.sh` copies the ROHF and converged ooCMF orbitals of the
cloud run (`inputs_cu/`) to `$WORKDIR/cu_svp` and submits `cu_integrals.sbatch` (make_integrals.py re-converges ooCMF
from them, E(cMF) = -4338.7772571733); the other jobs wait for it. Outputs in `$WORKDIR/cu_svp/scan_f100/`.

```bash
ACCOUNT=r01859 ./submit_cu.sh              # setup.sh must have been run once (it has, for Cr2)
```

## Cu acetate in def2-TZVP with tighter thresholds (`submit_cu_tzvp.sh`)

TPSCI 1e-3 -> 8e-4 -> 6e-4 -> 4e-4 -> 2e-4 -> 1e-4 with a fixed thresh_foi = 1e-6, 2 roots, PT2 and TPSCI-PDFT at
every threshold, PT1-cMF-PDFT; M = 25, 50. The def2-TZVP integrals (744 AOs) come first (`cu_tzvp_integrals.sbatch`:
ROHF from the SVP ROHF, ooCMF to |g| < 1e-5, 200G / 96 cores); the scan jobs wait for it.

```bash
ACCOUNT=r01859 ./submit_cu_tzvp.sh                         # def2-TZVP
BASIS=svp STEPS=scan ACCOUNT=r01859 ./submit_cu_tzvp.sh    # the same thresholds in def2-SVP, for the basis effect
./status.sh cu_tzvp                                        # or ./status.sh cu
```
