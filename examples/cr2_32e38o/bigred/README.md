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

## Excited states and SI-SOC on the 32 GB Mac (`run_excited_local.sh`)

The properties study (branch `claude/cr2-properties`, `../properties/README.md`) needs M = 25 TPSCI with the
high-spin cluster states, which does not fit in the 15 GB cloud container. On the Mac:

```bash
git clone -b claude/cr2-properties https://github.com/arnab82/PyCMF.git     # or: git fetch; git checkout claude/cr2-properties
cd PyCMF/examples/cr2_32e38o/bigred
PYTHON=python3.12 ./setup.sh                                               # once (skip if done: it reuses $HOME/cr2_svp)
caffeinate -i ./run_excited_local.sh > run_excited.log 2>&1 &
tail -f run_excited.log
```

Defaults: M = 25 per M_s sector, all spins with full M (M_HI = 25), 24 roots, threshold 1e-3, 75% of RAM, all
performance cores. Steps: tpsci_excited.jl (cluster bases ~25 min, cluster operators, TPSCI), somf_cmf.py,
tpsci_soc_densities.jl, tpsci_si_soc.py (with and without the Cr 3p orbitals in h_SO). Outputs in
`../svp/EXC_M25_HI25_R24/`; the files to send back are printed at the end (`summary.txt`, the logs, `si_soc*.txt`,
`si_soc*.json`). A stopped run continues where it stopped (rerun the same command).

### Excited states on Big Red (`submit_excited.sh`, `excited.sbatch`)

The same chain under Slurm (`excited.sbatch` runs `run_excited_local.sh` with the job's memory and cores):

```bash
git fetch && git checkout claude/cr2-properties && git pull
./setup.sh                                   # once, if not done for this WORKDIR
ACCOUNT=<allocation> ./submit_excited.sh r24 # M = 25, all spins full, 24 roots: 64 GB, 16 cores, 1 day
ACCOUNT=<allocation> ./submit_excited.sh r60 # 60 roots (up to the 4T2 x 4A2 pair states): 200 GB, 64 cores, 2 days
```

The densities and S^2 steps build only the one-body cluster operators (A, a, B, b, Aa, Bb, Ab, Ba): identical
densities, on the M = 4 test 18 s instead of 195 s for the operators and 2 GB peak for the whole step. Outputs in
`$WORKDIR/svp/EXC_M25_HI25_R<roots>/`; send back `summary.txt`, `si_soc*.txt`, `si_soc*.json` and the job's .out file.
