# def2-TZVP pipeline (Big Red 200), step by step

The final numbers of the properties paper are in def2-TZVP (1197 AOs; def2-SVP has 665). Same active space as the
def2-SVP study, (32e,38o) with the Cr 3d4d and O 2p3p clusters, so TPSCI costs about the same as in SVP; the ROHF,
the ooCMF and the PDFT grids are what grow (the density-fitting tensor alone is 19 GB).

Once, on a login node (if not done for the SVP jobs):

```bash
cd PyCMF/examples/cr2_32e38o/bigred && ./setup.sh && cd tzvp
```

| step | command | what | about |
|---|---|---|---|
| 1 | `ACCOUNT=<alloc> ./submit_tzvp.sh 1` | ROHF from the SVP ROHF (projected), ooCMF (Newton, \|g\| < 1e-5), integrals: `$WORKDIR/tzvp/cmf_32e38o.npz` | 240 GB, 128 cores; the longest step |
| 2 | `ACCOUNT=<alloc> ./submit_tzvp.sh 2 "25 50"` | per M: TPSCI to 6e-4 (PT2 at 6e-4), TPSCI-PDFT, PT1-cMF, PT1-cMF-PDFT | like SVP: M = 50 about 10 GB with 4 threads |
| 3 | `./submit_tzvp.sh 3 "25 50"` | J per functional over M: `$WORKDIR/tzvp/pdft_by_functional.md` | seconds |

`./submit_tzvp.sh all "25 50"` submits step 1 and step 2 with step 2 waiting for step 1 to succeed. If step 1 stops at
its time limit, the waiting step-2 jobs never start (cancel them with `scancel`); resubmit step 1 with the same
command, it continues: the ROHF from `rohf_running.chk`, the ooCMF from `cmf_orbitals.npy`. Same for step 2.

Watch: `tail -f $WORKDIR/tzvp/integrals.log` and `$WORKDIR/tzvp/pycmf.log` (step 1), `$WORKDIR/tzvp/M<M>/tpsci.log`
(step 2). Resources and times are at the top of `submit_tzvp.sh`; set them from
`sacct -j <id> -o JobID,MaxRSS,Elapsed` after the first jobs, and to your partition's time limit.

The tighter ooCMF (|g| < 1e-5, the default here; SVP stopped at 6.5e-5) is part of step 1. Set
`CONV_TOL_GRAD=1e-4` in the environment of `submit_tzvp.sh 1` for a quicker, looser run.
