# Cr2 properties study: phases 0 and 1

Scripts (run from this folder, no data outside git needed except where noted):

| script | what | output |
|---|---|---|
| `spin_model.py` | pair spin Hamiltonian of two S = 3/2 (J, biquadratic j, single-ion D, pair D_AB, Zeeman), ladder fit, strong-exchange projection coefficients, chi T | module |
| `ladder_fit.py` | J and j of every method and M of `../results_svp` | `ladder_fit.md` |
| `exp_zfs.py` | single-ion D and pair D_AB from the measured multiplet ZFS | `exp_zfs.md` |
| `rdm_analysis.py` | local spins <S_X.S_Y>, cluster charges and their fluctuations from the TPSCI RDMs (needs `../svp/M*/rdms_t02.npz`) | `rdm_M*.md` |

Convention throughout: H = -2J SA.SB - j (SA.SB)^2 + D_loc (SAz^2 + SBz^2 - 5/2) + D_AB (3 SAz SBz - SA.SB),
z along Cr-Cr.

## Phase 0: experiment and symmetry

The publisher sites (ACS, Elsevier, Taylor & Francis, PMC, arXiv) are blocked from the cloud container; the numbers
below are from abstracts and need checking against the full texts.

| quantity | value | source |
|---|---|---|
| Cr-Cr | 2.642 A (our geometry, rohf.chk); Cr-O(H) 1.972 A | X-ray: Wieghardt, Chaudhuri, Nuber, Weiss, Inorg. Chem. 1982 (iodide salt) |
| S=0-1, S=1-2 gaps | 138, 267 cm-1 | optical (absorption, luminescence, Zeeman, MCD), Riesen & Gudel, CPL 1984 (perchlorate) |
| J, j | 2J = -128 cm-1, j = 1.6 cm-1 (H = -2J SA.SB - j (SA.SB)^2 reproduces 138.4, 267.2) | same |
| J (susceptibility) | -66 cm-1 (H = -2J SA.SB) | cited by the TPSCI papers and Sharma/Truhlar/Gagliardi JACS 2020 |
| ZFS of S = 1 | -2.25 cm-1 (ground-level, sign from optics) | Riesen & Gudel 1984 |
| ZFS of S = 1, 2, 3 | \|D1\| = 2.28, \|D2\| = 0.08, \|D3\| = 0.23 cm-1, axial | single-crystal X/Q-band EPR, Kremer, Inorg. Chem. 24, 887 (1985) |
| pair excited states | 2E x 4A2 and 2T1 x 4A2 pair states strongly mixed by exchange; unusually large g_par in the lowest excited states | Riesen & Gudel, Mol. Phys. 60, 1221 (1987) |
| earlier theory | CASSCF+QDPT D qualitative for all S, DFT fails; spin-spin needed for sign/size of D | Bennie, Collison, McDouall, JCTC 8, 4915 (2012) |
| | BS-DFT / DMRG: mainly direct Cr-Cr exchange | Pantazis et al., JCTC 15, 938 (2019) |
| | DMRG-PDFT gives the ladder; superexchange + through-space | Sharma, Truhlar, Gagliardi, JACS 142, 16644 (2020) |

Symmetry. The heavy-atom frame of our structure is C3h (C3 along Cr-Cr, sigma_h through the three O exchanging the
two Cr; pyscf detect_symm without H, tolerance 1e-3); the hydroxo hydrogens lower it to Cs/C1. Consequences:
- all second-rank tensors (single-ion D, D_AB, D_S, g) are axial along Cr-Cr: E = 0, g_par / g_perp;
- the Dzyaloshinskii-Moriya vector vanishes: the C3 axis along A-B forces d || AB, the mirror perpendicular to AB
  through the midpoint forces d perpendicular to AB (Moriya's rules). Only the H atoms can break this; the computed
  d is a check, not a property;
- the two Cr are equivalent (D_A = D_B, g_A = g_B).

The ladder: 138 : 267 is sub-Lande (r2 = gap2 / 2 gap1 = 0.965). The Heisenberg fit of the optical levels gives
J = -65.1 cm-1, consistent with -66 from susceptibility.

ZFS (`exp_zfs.md`). In the strong-exchange limit of two S = 3/2:

    D1 = -2.4 D_loc + 5.1 D_AB,   D2 = 1.5 D_AB,   D3 = 0.4 D_loc + 0.9 D_AB

so D2 has no single-ion part: it measures the pair anisotropy alone. With D1 < 0 the only sign choice that fits
all three (rms 0.02 cm-1) is D2 < 0, D3 > 0, giving **D_loc = +0.80 cm-1, D_AB = -0.072 cm-1**. The point-dipole D_AB
(g = 2, 2.642 A) is -0.094 cm-1, which leaves an anisotropic-exchange part of only ~ +0.02 cm-1. So:
- the single-ion D (+0.8) dominates D1 and D3: it is the main SOC target;
- the pair term is mostly through-space dipolar: the SOC anisotropic exchange is ~0.02 cm-1, below what SI-SOC can
  resolve reliably. The dimer SOC result is a check (it should be small), not a headline number;
- spin-spin coupling matters: the inter-site dipolar term is 4x the exchange part, and Bennie 2012 found the
  single-ion SSC needed for D.

## Phase 1: spin ladders (`ladder_fit.md`)

From the committed summaries (no rerun needed). All theoretical ladders are close to Lande; the deviation is
small and, for the TPSCI states, of the wrong sign:

| method (M = 50) | J (Heis.) | j | r2 | r3 |
|---|---|---|---|---|
| experiment (optical) | -65.1 | +1.6 | 0.965 | 0.908 (predicted) |
| TPSCI var | -22.84 | -0.19 | 1.014 | 1.034 |
| TPSCI+PT2 | -25.56 | -0.24 | 1.014 | 1.038 |
| TPSCI-PDFT (12 functionals) | -32.2 to -38.2 | -0.32 to -0.41 | 1.011-1.015 | 1.036-1.043 |
| PT1-cMF <H> | -17.02 | +0.01 | 1.013 | 1.005 |
| PT1-cMF-PDFT (12) | -15.4 to -19.7 | +0.05 to +0.11 | 0.991-0.998 | 0.974-0.991 |

- j/J: experiment -0.025; TPSCI and TPSCI-PDFT +0.008 to +0.011 (super-Lande), the same at M = 10, 25, 50;
  PT1-cMF-PDFT -0.003 to -0.006 (right sign, 5x too small). The 3-parameter fit has one degree of freedom left;
  its rms (0.01-0.2 cm-1) is below the j signal, so the sign is not threshold noise.
- The experimental j may also hold exchange striction (the J of each level at its own geometry), which a
  fixed-geometry calculation does not have; the paper should say so rather than claim j as a test.
- The cMF reference ladder is exactly Lande and ferromagnetic (J = +12.76): the PT1-cMF summary lists the roots
  in the order S = 3, 2, 1, 0 (the J study's numbers are right; the parser here reverses them).

Local spins and charges (`rdm_analysis.py`, `rdm_M10.md`, `rdm_M25.md`, `rdm_PT1_M10.md`; RDMs regenerated here
with `queue_svp.sh "10 25"`, energies and J identical to `results_svp`). Total <S^2> from the 2RDM = S(S+1) to 1e-4;
formulas checked against pyscf FCI.

| | S | <S_Cr^2> (s_eff) | <S_A.S_B> (Heis.) | sum <S_Cr.S_O> | var N(Cr) |
|---|---|---|---|---|---|
| TPSCI M = 10 | 0 | 3.7457 (1.4989) | -3.7429 (-3.75) | -0.0056 | 0.0050 |
| | 3 | 3.7496 (1.4999) | 2.2480 (2.25) | 0.0001 | 0.0027 |
| TPSCI M = 25 | 0 | 3.7467 (1.4992) | -3.7423 (-3.75) | -0.0087 | 0.0069 |
| | 1 | 3.7473 | -2.7438 (-2.75) | -0.0078 | 0.0064 |
| | 2 | 3.7487 | -0.7469 (-0.75) | -0.0059 | 0.0055 |
| | 3 | 3.7511 (1.5003) | 2.2480 (2.25) | -0.0028 | 0.0041 |
| PT1-cMF M = 10 | 0 | 3.7475 | -3.7460 | -0.0029 | 0.0026 |
| | 3 | 3.7496 | 2.2488 | 0.0003 | 0.0014 |

- The states are local s = 3/2 to 0.1%: <S_A.S_B> deviates from the Heisenberg value by < 0.01 and the bridge
  carries a spin correlation of < 0.01. The cluster basis describes this complex as two Cr(III) S = 3/2 with
  a weakly polarized bridge, so a spin Hamiltonian in SA, SB is well founded (for the SOC projection of phase 5).
- The Cr charge fluctuation var N(Cr) (Cr <-> O charge transfer) is largest in S = 0 and falls with S: 0.0069,
  0.0064, 0.0055, 0.0041 at M = 25, the kinetic (Anderson) exchange in the cluster language. It grows from M = 10 to
  25 as J does, and PT1-cMF has half of it, as it has a smaller J: a quantitative link between the charge-transfer
  content and J for the paper (to be followed at M = 50).
- The three O bridges are C3 equivalent but their spin correlation with each Cr is not equal at M = 10
  (Cr_A-O: -0.0011, -0.0015, -0.0003 in S = 0) and much closer at M = 25 (-0.0015, -0.0016, -0.0012): a truncation
  effect of the O cluster states, not of the cMF orbitals.
- The states have M_S = 0, so their spin densities vanish; spin densities of the M_S = S components need the
  spin (triplet) density, available once the M_S = 1 components of phase 4 exist.

## Phases 3-5: spin-orbit pipeline (SI-SOC from TPSCI densities)

Approved by Arnab (via the parent session): reuse `pycmf/soc.py`; TPSCI or TPSCI+PT2 energies on the SI diagonal,
never PDFT; ask before any Big Red run.

| piece | where | check |
|---|---|---|
| Wigner-Eckart assembly: all M_S components from one M_S per state (`reduced_spin_densities`, `si_soc_from_densities`) | `pycmf/soc.py` | equals explicit-component SI-SOC to 1e-10 for C (S = 0, 1) and N (S = 1/2, 3/2), `test_wigner_eckart_assembly` |
| M_S = 1 components S+ psi in the cluster basis (cluster "Ab" operators), transition 1RDMs aa, bb, ab (TPSChem `compute_1rdm`, `compute_1rdm_sf`) | `../../properties/tpsci_soc/tpsci_soc_densities.jl` | FCI-limit test below; on Cr2 M = 10: \|S+ psi\|^2 = S(S+1) to 1e-6 (cluster bases spin complete) |
| FCI-limit test: O2 (2.0 A) two clusters (O 2p each), complete cluster bases, full space | `../../properties/tpsci_soc/fci_limit_test.py` | 30 SO levels equal CASCI SI-SOC to 8e-8 cm-1; D, E, g of the quintet and triplet identical |
| spin-spin D (first order, McWeeny-Mizuno), local-AO option | `soc.ssc_integrals`, `soc.ssc_dtensor` | point-dipole limit of triplet H2 (4 A) and Li2 (10 A, 1s pairs active) to 0.2%, `test_ssc_point_dipole_limit` |
| SOMF (AMFI) and L in the 38 cMF orbitals | `somf_cmf.py` | free Cr3+ def2-SVP zeta(3d) = 238 cm-1 (exp ~275); in the complex 201 cm-1 (covalency) |
| dimer SI-SOC, D and g per multiplet | `tpsci_si_soc.py` | M = 10, ground manifold only (4 roots): D ~ 1e-5 cm-1, g = g_e (expected: D needs the excited states, phase 2); anti-Hermitian part of H from the approximate spin purity of TPSCI: 9e-5 cm-1 |

Fixes on the way: `soc.spin_states` now diagonalizes CI spaces <= 4000 determinants densely (Davidson from
determinant guesses missed the degenerate pi quintets of the O2 model: a risk for any symmetric molecule);
`soc_casscf.py --df` (665 AOs need density fitting).

**The cMF orbitals of the J study contain Cr 3p.** In each Cr cluster ("Cr 3d4d", 10 orbitals, 7 electrons) the
ooCMF rotated two of the three Cr 3p orbitals into the cluster: Lowdin populations of Cr_A's orbitals are 3p 0.94,
0.94 (occupation 1.992), 3d 0.89/0.88/0.88 (the t2g, occupation 1.000), 3d 0.89/0.81 (eg, 0.008/0.003), and three
orbitals with < 0.15 on Cr (occupations ~0.001). So the clusters are 3p(2 of 3) + 3d + 3 weakly occupied
ligand orbitals, not 3d + 4d. Consequences: (i) semicore 3p->3d correlation is in the J of the J study;
(ii) only two of the three 3p are active, which breaks the local C3 symmetry; (iii) h_SO is large on them
(zeta(3p) ~ 1180 cm-1), so their effect on D must be checked (`tpsci_si_soc.py --drop-3p`). Re-running the
ooCMF with the 3p kept doubly occupied (or all three in) is an option for the property orbitals; to discuss.

### Single-ion D of Cr in the Cr-Ga fragment (`crga_svp/`)

The J-study geometry with Cr atom 1 replaced by Ga(III), charge +3, quartet; def2-SVP, density fitting
(def2-universal-jkfit), DIIS ROHF (12 min; the second-order ROHF took 25 min per iteration), AVAS Cr 3d with
threshold 0.5 (0.2 adds the two Cr-L sigma bonding pairs: 7e,7o), CAS(3,5), 10 quartets + 15 doublets,
SOMF (AMFI) with the ROHF density, SSC with the AOs of Cr and its six donor atoms. 4 cores, 12 GB, cloud.

SA-CASSCF of the 25 states did not finish one macro-iteration in 45 min (665 AOs): the numbers below are CASCI on
the ROHF/AVAS orbitals (`--casci`), i.e. ligand-field quality.

| | D / cm-1 | E / cm-1 | axis | g_perp, g_par |
|---|---|---|---|---|
| SOC (SI, 100 spin-orbit states) | +0.387 | 1e-4 | Cr-Cr (0.7 deg) | 1.9856, 1.9864 |
| SSC (first order) | +0.136 | 4e-5 | Cr-Cr | |
| total | **+0.523** | 1e-4 | | |
| experiment (exp_zfs.md) | +0.80 | 0 (C3) | | |

The spin-free CASCI puts 4T2 at 30,600 cm-1 and 2E at 18,300 cm-1, far above typical Cr(III) N/O values (4T2 ~
19-21k, 2E ~ 13.5-14.5k cm-1): without orbital relaxation and dynamic correlation the ligand field is too strong,
and D(SOC), dominated by 4T2 and the doublets, is too small. This CASCI number only checks the SOMF integrals and
the SI machinery (soc.si_soc); the study's D_loc comes from Arnab's methods (TPSCI, TPSCI-PDFT, cMF-PT1-PDFT,
cMF-QDPT2), not from CASSCF/NEVPT2: (i) the Cr-Ga fragment through cMF + TPSCI with the ligand-field roots and the
TPSCI SI-SOC, spin-free energies from TPSCI / TPSCI+PT2 / cMF-QDPT2; (ii) the dimer's own local states (r60: the
4T2 x 4A2 pair states), with D_loc from D1, D2, D3 by the projection of exp_zfs.py.

### What the dimer ZFS needs (phase 2 before phase 5)

The spin-adapted cluster bases solve the lowest-|M_s| sector (4,3) of each Cr cluster for M roots and build (5,2)
by S+: at M = 10 the (5,2) sector holds 2 quartets (4A2 and one component of 4T2), at M = 25 seven (4A2, 4T2, 4T1).
The 4T2 states that give most of the single-ion D are therefore incomplete (and C3-broken) at M = 10: the dimer
SI-SOC needs M >= 25 and the pair states up to 4T2 x 4A2 in the TPSCI roots: 4 (ground) + 8 (2E x 4A2, S = 1, 2)
+ 12 (2T1 x 4A2) + 24 (4T2 x 4A2, S = 0..3) ~ 48 roots, M_S = 0.

## Phase 2: excited-state TPSCI in the cloud (`../tpsci_excited.jl`)

Following Arnab's direction: cluster bases per M_s sector and a start space built in Fock space.
- Cluster bases (`spin_complete_basis`): for each electron count (reference +- 3), each M_s sector from the highest
  down is solved for its own lowest states of S = M_s, and these are lowered by S- into every M_s sector. The basis is
  spin complete (S+ psi stays in it: |S+ psi|^2 = S(S+1) for all 23 S >= 1 roots of the M = 10 run) and holds M
  quartets in (5,2) of each Cr (the spin-adapted bases of the J study: two quartets at M = 10).
  Independently solved sectors without this completion (compute_cluster_eigenbasis) broke the spin: S^2 = 1.5, 2.2,
  4.5, 11.8 for the ground ladder.
- Start space: the 4 spin-coupled reference sectors with products of the 10 lowest states of each Cr, plus the 154
  one-electron transfer sectors (Cr-O, O-Cr, Cr-Cr, alpha and beta) with cluster ground states: 554 configurations.

24 roots (the ground ladder and the 20 2E/2T1 x 4A2 pair states, S = 1, 2), threshold 1e-3, 4 cores:

| run | per-sector states | Cr (5,2), (4,3) | configurations | gaps E1-E0, E2-E1, E3-E2 (cm-1) | J (cm-1) | pair states (cm-1) | time, memory |
|---|---|---|---|---|---|---|---|
| M = 10, M_HI = 3 | M up to ref spin, 3 above | 16, 26 | 9,512 | 22.7, 46.2, 72.1 | ~ -11.5 | 19,900-21,700 | 35 min |
| M = 25, M_HI = 3 | | 31, 56 | 13,541 | 22.6, 46.0, 72.0 | ~ -11.3 | 20,000-21,800 | 1 h, 11 GB |
| M = 10, M_HI = 3, full M to ref spin + 1/2 | | 16, 26 | (stopped) | ~23, ~44 | ~ -11.6 | | |
| M = 10, M_HI = 10 (all spins full) | | 30, 40 | 12,718 | 45.4, 91.8, 141.2 | ~ -23 | 20,100-21,700 | 50 min, 11 GB |
| M = 25, M_HI = 10 | | 45, 70 | out of memory (15 GB) in compute_cluster_ops | | | | bases 25 min |
| M = 25, M_HI = 6 | | 37, 62 | out of memory (15 GB) in compute_cluster_ops | | | | bases 20 min |
| J study, spin-adapted M = 10, 4 roots, 1e-3 | | 2, 10 | 1,149 | 39.7 (6e-4: 39.7, 80.4, 123.2) | -19.98 | | |

The higher-spin cluster states (above the reference spin: O-bridge triplets, Cr sextets/octets) carry about half of
J: capping them at 3 per sector halves J, with or without the high-spin charge-transfer states. All ladders are
exactly spin pure. The SI-SOC densities of the 24-root M = 10 state: S+ norms 1.000, M_S = 0 transition 1RDMs
16.5 min (24 x 24 roots), spin-flip block longer (S+ psi has 69k configurations).

Cloud limit (15 GB): M = 25 fits only with M_HI = 3, which halves J; M = 25 with the high-spin cluster states
(M_HI >= 6) needs more memory, already for the cluster operators. Options: the 32 GB Mac or Big Red
(bigred/run_local.sh, cr2_M.sbatch with tpsci_excited.jl), or a smaller charge range (delta 2) in the cloud.

### M = 25, all spins full (M_HI = 25), 24 roots, 1e-3: Arnab's Mac (32 GB, 4 threads, 24 GB budget)

25,523 configurations, TPSCI 1 h 10 min (11:05 -> 12:15 EST, Dec 17). Ground ladder: gaps 46.9, 94.9, 146.3 cm-1
(J ~ -23.7; J study M = 25 at 1e-3: -21.8), r2 = 1.011, r3 = 1.039 (super-Lande as before). 20 pair states at
20,349-21,906 cm-1; six of them spin mixed (<S^2> = 2.53, 5.55, 4.31, 3.68, 3.80, 4.20: near-degenerate S = 1 / S = 2
pairs). `tpsci_si_soc.py` now rotates the roots into S^2 eigenstates within their span (S^2 = S- S+ for M_S = 0:
the Gram matrix of S+ psi, saved by tpsci_soc_densities.jl as s2mat or computed by tpsci_s2_matrix.jl) and
re-diagonalizes H within each spin; checked by mixing an S = 1 and an S = 2 root by 35 deg (SO levels back to 1e-6 cm-1)
and on the M = 4 run (Tz/X consistency 5.7e-3 -> 5.4e-4: even the ground roots carry ~0.5% S = 1/2 mixing).

## Literature: computed J and D for this complex (search snippets / abstracts, Dec 2026)

J (H = -2J SA.SB), cm-1; experiment -66 (susceptibility), -64 with j = 1.6 (optical):

| method | J | source |
|---|---|---|
| CASSCF (6e,10o), metal only | -16.8 | Pantazis et al., JCTC 15, 938 (2019) |
| NEVPT2 on CASSCF(6e,10o) (SC / FIC) | -31.8 / -35.3 | same |
| DMRG-SCF (30e,22o) | -23.9 (quoted by the TPSCI paper; "short of quantitative") | same |
| TPSCI (Mayhall group) | -31.3 | arXiv 2403.06913 |
| this work: TPSCI var / +PT2, M = 50, 6e-4 | -22.8 / -25.6 | results_svp |
| this work: TPSCI-PDFT, 12 functionals, M = 50 | -32.2 to -38.2 | results_svp |
| this work: PT1-cMF-PDFT | -15.4 to -19.7 | results_svp |

So TPSCI-PDFT is at the NEVPT2 level (-32 to -35) with the (32e,38o) space; TPSCI+PT2 between DMRG-SCF and NEVPT2.
None reaches -66.

D: Bennie, Collison, McDouall, JCTC 8, 4915 (2012): B3LYP gives a wrong ladder (S = 0 < 3 < 1 < 2) and poor D;
CASSCF + QDPT reproduces D of all S "qualitatively"; state-optimized orbitals better than state-averaged; spin-spin
coupling essential for the sign and magnitude of D; E ~ 0 (C3h, as the experimental analysis). No D numbers in the
abstracts: the full text is needed. Liakos, Ganyushin, Neese, Inorg. Chem. 48, 10572 (2009), [Cr(H2O)6]2+/3+: SSC
~16% of D (Cr(II)); our Cr-Ga CASCI check gives SSC 26% of D_loc (+0.14 of +0.52).

### Dimer SI-SOC, old orbitals (Cr 3p in the clusters), Big Red r24: M = 25 all spins full, 24 roots, 1e-3

Job 9556508: 15 h 35 min, 7.5 GB peak (one-body cluster operators for the densities). Spin purification: max
|<S^2> - S(S+1)| 1.05 -> 2e-5. Ground multiplets (no 4T2 pair states in the 24 roots, no spin-spin):

| S | D / cm-1 | E / cm-1 | g | experiment D |
|---|---|---|---|---|
| 1 | +0.036 | 0.005 | 2.0023 | -2.25 |
| 2 | +0.001 | 0.000 | 2.0023 | -0.08 |
| 3 | -0.006 | 0.001 | 2.0023 | +0.23 |

The 2E/2T1 x 4A2 pair states alone leave the ground multiplets essentially unsplit (and g = g_e): the D's need the
4T2 x 4A2 pair states (r60) and the dipolar pair term (D_AB = -0.094 cm-1, D1 = 5.1 D_AB). The anti-Hermitian part of
H is 0.045 cm-1 here (residual spin impurity of the large TPSCI, Tz/X 1.3e-3), as large as these D's: they are not
resolved; it matters little once the 4T2 contributions (~cm-1) are in. Same with the Cr 3p removed from h_SO.
Superseded by the frozen-core orbitals (r24/r60 to be rerun on them).
