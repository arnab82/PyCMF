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

Local spins and charges (`rdm_analysis.py`): pending the regenerated M = 10, 25 RDMs (`queue_svp.sh "10 25"`).
The TPSCI states have M_S = 0, so their spin densities vanish; <S_A^2>, <S_A.S_B> and the Cr-O spin correlation
come from the spin-free 2RDM.
