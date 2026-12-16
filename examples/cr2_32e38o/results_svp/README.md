# Cr2 (32e, 38o), def2-SVP: ooCMF and TPSCI M = 50

Logs of the def2-SVP runs of this folder's scripts (`../make_integrals.py`, `../newton_diis_cr2.py`, `../tpsci_m.jl`).
The large files (ROHF checkpoint, orbitals, integrals, TPSCI states) are not in the repository; they are reproduced by
`python ../make_integrals.py --basis def2-svp --out svp` (ROHF ~17 min, ooCMF ~2.5 h on 4 cores).

## ROHF

18 cycles, E = -3343.9294537746 Eh (high spin, S = 3, density fitted with def2-universal-jkfit).

## ooCMF (trust-region Newton)

| file | iterations | E / Eh | \|g\| |
|---|---|---|---|
| `oocmf_newton_iter00-07.log` | 0-7 | -3344.135060 -> -3344.244511 | 2.0e-1 -> 2.8e-2 |
| `oocmf_newton_iter07-84.log` | 7-84 (restart after a container restart) | -> -3344.284516907 | -> 1.3e-4 |
| `oocmf_newton_diis_from84.log` | 84-105, `newton-diis` | -> -3344.284517302 | 6.5e-5 |

From |g| ~ 1e-3 on, Newton converges slowly: the actual/predicted energy ratio stays at 1.8-1.95, the step comes from
1-2 CG iterations, and |g| oscillates between 3e-5 and 1.6e-4 while E drops by 1e-8 to 1e-7 Eh per iteration.

`newton-diis` from the iteration-84 orbitals took two DIIS steps (iterations 2-3), then fell back to plain Newton for
the rest; it did not change this behavior (|g| still 3e-5 to 8e-5, ratio ~1.9). The run was stopped at iteration 21.

The integrals (`make_integrals.log`) were written from these orbitals with `--conv-tol-grad 1e-4`:
E(ooCMF) = -3344.2845173020 Eh, |g| = 6.5e-5. The remaining energy change per iteration (~1e-8 Eh) is far below
1 cm-1 in J (4.6e-6 Eh).

## TPSCI, M = 50

`TPSCI_M=50 TPSCI_PT2=0`, thresholds 1e-3, 8e-4, 6e-4, 4e-4, 2e-4, 4 roots (S = 0, 1, 2, 3). J for H = -2J S_A.S_B
(experiment -66 cm-1). Summary in `tpsci_M50_summary.txt`, log in `tpsci_M50_part*.log`.

| threshold | configurations | E(S=0) / Eh | J(var) / cm-1 | E2(S=0) / Eh | J(var+PT2) / cm-1 |
|---|---|---|---|---|---|
| 1e-3 | 7,304 | -3344.3012305119 | -21.32 | -0.0037982 | -25.11 |
| 8e-4 | 7,665 | -3344.3013340460 | -21.14 | — | — |
| 6e-4 | 14,083 | -3344.3028424962 | -22.84 | -0.0025658 | -25.56 |

PT2 (Hcmf as H0) was added afterwards to the saved states. The study uses PT2 at the final 6e-4 threshold only
(`TPSCI_PT2_LAST=1`); 1e-3 had been done before that was decided, 8e-4 was skipped. Logs `tpsci_M50_pt2_t00.log`,
`tpsci_M50_pt2_t02.log`.

Part 1 was killed for lack of memory (14 GB of 15) while building the Hamiltonian at 4e-4 (17,858 configurations);
part 2 continues from the saved 6e-4 state with `julia --heap-size-hint=11G` and `TPSCI_MAX_MEM_CI=4`.

**Final threshold for PDFT: 6e-4 for every M** (`run_m_scan.sh` default `TPSCI_THRESHS=1e-3,8e-4,6e-4`). The M = 50
run was stopped at 4e-4 once that was decided.

## TPSCI-PDFT, M = 50, threshold 6e-4

RDMs of the four spin states (`rdms_t02.npz`, 14,083 configurations), grid level 3, density-fitted integrals
(`pdft_M50_t02.json`, `pdft_summary.csv`). J in cm-1 for H = -2J S_A.S_B; experiment -66.

| method | J |
|---|---|
| TPSCI (variational) | -22.84 |
| RDM energy, DF integrals (check) | -22.87 |
| tLDA / ftLDA | -37.61 / -38.15 |
| tPBE / ftPBE | -35.26 / -35.07 |
| tBLYP / ftBLYP | -34.35 / -35.28 |
| trevPBE / ftrevPBE | -34.73 / -34.22 |
| tOPBE | -32.75 |
| tM06L | -32.29 |
| tPBE0 | -32.17 |
| MC23 | -33.57 |

## M scan at 6e-4 (queue_svp.sh), J / cm-1

Same integrals (`cmf_32e38o.npz`) for every M, thresholds 1e-3, 8e-4, 6e-4, PT2 at 6e-4 only. Every functional for
every M: `pdft_by_functional.md`.

| | M = 10 | M = 25 | M = 50 |
|---|---|---|---|
| configurations | 2,205 | 6,824 | 14,083 |
| TPSCI var | -20.29 | -23.71 | -22.84 |
| TPSCI + PT2 | -20.86 | -25.94 | -25.56 |
| TPSCI-PDFT (12 functionals) | -25.6 to -30.7 | -31.4 to -36.8 | -32.2 to -38.2 |
| PT1-cMF ref + E2 | -10.95 | -10.81 | -11.40 |
| PT1-cMF <H> | -16.80 | -17.53 | -17.02 |
| PT1-cMF-PDFT (12 functionals) | -14.4 to -19.0 | -14.8 to -19.5 | -15.4 to -19.7 |

M = 75 was killed for lack of memory (14 GB of the 15 GB container) while building the cluster operators,
before TPSCI (`tpsci_M75_oom.log`).

Functional-by-functional comparison over M: `pdft_by_functional.md` (`python3 pdft_by_functional.py svp`).
