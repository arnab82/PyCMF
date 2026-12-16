# Cr2 properties paper: plan

System: [Cr2(OH)3(tmtacn)2]3+, two Cr(III) (d3, S = 3/2 each), face-sharing tris(hydroxo) bridge. Starting point is the
J study in `results_svp/`: def2-SVP, cMF orbitals of the (32e,38o) space (Cr 3d4d on each metal, three O 2p3p
clusters), TPSCI / TPSCI+PT2 / TPSCI-PDFT / PT1-cMF-PDFT for M = 10, 25, 50 (M >= 75 on Big Red or a 32 GB Mac,
`bigred/`). J(TPSCI+PT2) is about -26 cm-1, TPSCI-PDFT -32 to -38 cm-1, experiment -66 cm-1 (H = -2J SA.SB).

The paper: the magnetic properties of an exchange-coupled pair beyond the isotropic J, from one cluster-based
wavefunction (TPSCI in the cMF cluster basis), with the spin-orbit coupling added by state interaction.

## What exists, what has to be written

Exists:
- cMF / ooCMF orbitals and integrals (`make_integrals.py`), TPSCI with checkpoints (`tpsci_m.jl`), spin-free 1- and
  2-RDMs of each root (`tpsci_rdm_tools.jl`), transition 2RDMs between roots (`intercluster_2rdm(...; pairs=...)`),
  PT1-cMF (`tps_pt1_m.jl`), PDFT (`tpsci_pdft.py`, pycmf.pdft), `<S^2>` of TPSCI states.
- TPSChem.jl `compute_transition_dipoles` (one-body transition densities between TPSCI states).

Missing (no spin-orbit code in pycmf or TPSChem.jl):
1. Spin-orbit integrals in the active space: SOMF (Breit-Pauli one-electron + mean-field two-electron, the
   AMFI-like mean field of the doubly occupied core and the state-averaged active density), from pyscf
   (`mol.intor('int1e_pnucxp')`, `int2e_p1vxp1` or `pyscf.prop.zfs`/`x2c` pieces), transformed to the 38 cMF
   orbitals. Check against pyscf's CASSCF-SOC / `pyscf.mcscf` SOC examples on a small Cr(III) model.
2. Spin-adapted transition 1-RDMs <I S M_S| a+_p a_q (triplet, k = -1, 0, 1) |J S' M_S'> between TPSCI states of
   S' = S, S +/- 1, by the Wigner-Eckart theorem from one reduced (triplet) transition density per pair of states
   (the M_S = S components). TPSCI states of the same Fock sectors: the inter-cluster part follows
   intercluster_2rdm's one-body analogue, the on-cluster part from the FCI vectors of the cluster states.
3. SI-SOC: the spin-orbit matrix over all M_S components of the TPSCI states, diagonalized with the spin-free energies
   on the diagonal (TPSCI, TPSCI+PT2, or PDFT energies: "PDFT-SI", as in MC-PDFT SO studies).
4. Property code from the SO states: effective spin Hamiltonian by projection (des Cloizeaux), g tensors (Zeeman
   matrix elements L + g_e S), magnetic susceptibility and magnetization.

## Properties, in order of cost

| # | property | from | new code | checked against |
|---|---|---|---|---|
| 1 | spin ladder E(S), S = 0..3, Lande interval rule, biquadratic j [S(S+1)]^2 | existing 4 roots | fit only | J study |
| 2 | spin populations, local spins <S_A.S_B>, <S_A^2>, spin density plots | 1-, 2-RDMs | small | Mulliken of ROHF/cMF |
| 3 | ligand-field excited states: 4A2 -> 4T2/4T1 on one Cr, 2E/2T1 spin flips, exchange-split pair states | TPSCI with more roots per S | none (more roots, state-specific Fock sectors) | absorption / luminescence of Cr(III) pairs (Gudel et al.) |
| 4 | single-ion ZFS of Cr(III) (D, E) | SI-SOC on one Cr: the monomer model and the dimer's local states | 1-3 | CASSCF/NEVPT2-SOC (pyscf), EPR of mononuclear Cr(III) tacn complexes |
| 5 | ZFS of the S = 1, 2, 3 multiplets, anisotropic exchange tensor D_AB, antisymmetric (DM) exchange if allowed by the D3h symmetry | SI-SOC on the dimer, projection | 1-4 | EPR of the dimer if published; the local-D + dipolar model |
| 6 | g tensors of each multiplet | SI-SOC + Zeeman | 4 | g about 1.98 of Cr(III) |
| 7 | chi T(T), M(H) | spin Hamiltonian from 1, 5, 6 | small | measured susceptibility (the source of J = -66) |

Items 1, 2 and 3 need no spin-orbit code and can start at once; 4 to 7 need the SOC pipeline, built and validated
on the monomer first.

## Phases

0. Literature and data (first days): the experimental J, susceptibility, EPR, optical spectra of
   [Cr2(OH)3(tmtacn)2]3+ and close Cr(III) dimers; which properties have measurements to compare with. Symmetry of
   the structure used (D3h idealized?) and what it allows (DM vector, axial D).
1. Cheap results from the existing runs: spin ladder fit with biquadratic term, spin populations and <S_A.S_B> for
   M = 10, 25, 50 (and 75 when it arrives). Figure: spin ladder vs M and method.
2. Excited states: TPSCI with more roots per spin (nroots 8-20, spin-resolved), at M = 25 first. Assign states by
   cluster-state character (which Cr is excited, which ligand-field state). Cheap to test, decides the SI space.
3. SOC pipeline on a monomer: [Cr(OH)3(tmtacn)] or CrF6^3- model with a CAS(3,5) or (3,10) space, SOMF integrals,
   SI-SOC, D and E, compared with pyscf CASSCF-SOC (or literature CASSCF/NEVPT2). Unit tests in pycmf/tests.
4. TPSCI transition densities (spin-adapted), validated: TPSCI with all cluster states = FCI-like limit on a tiny
   two-center model where a direct CASCI-SOC is possible.
5. Dimer SI-SOC: ZFS of S = 1..3, anisotropic exchange by projection, g tensors; convergence with M and with the
   number of roots in the SI space; spin-free energies from TPSCI, +PT2, PDFT.
6. Susceptibility and magnetization, comparison with experiment; basis set check (def2-TZVP for the final numbers,
   at one M); scalar relativity (X2C) check of D.
7. Writing.

Compute: phases 1-3 fit in the cloud container (15 GB); dimer TPSCI with many roots at M >= 50 needs Big Red.

## Paper outline (draft)

1. Introduction: magnetic anisotropy of exchange-coupled pairs; cluster-based wavefunctions for polynuclear complexes.
2. Methods: cMF/TPSCI, PT2, PDFT; spin-adapted transition densities in the cluster basis; SOMF and SI-SOC;
   effective spin Hamiltonian by projection.
3. Validation: monomer ZFS against CASSCF/NEVPT2-SOC; FCI-limit test of the transition densities.
4. Results: isotropic exchange and its M convergence (from the J study); spin ladder and biquadratic exchange; spin
   populations; ligand-field and pair excited states; ZFS, anisotropic exchange, g tensors; susceptibility vs
   experiment.
5. Discussion: what the cluster basis captures (local excitations, ligand-to-metal charge transfer through the O
   clusters), cost vs CASSCF-based approaches.

## Decisions (Arnab)

- Scope: properties only. The J method comparison (`results_svp/`) is cited as the starting point, not a section.
- Target: J. Chem. Theory Comput. (methods with validation: phases 3-4 carry weight).
- Final numbers in def2-TZVP: new ROHF, ooCMF and integrals with `make_integrals.py --basis def2-tzvp` (Big Red);
  def2-SVP for development and convergence studies.
