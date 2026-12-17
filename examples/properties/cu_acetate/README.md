# Cu(II) acetate monohydrate: CASSCF-SOC reference (first run)

Geometry: `cu2oac4h2o2_model.xyz`, an idealized D4h model from the neutron bond lengths (`build_model.py`), a
stand-in until the crystal structure (CIF) is supplied. Cu-Cu 2.616 A. Water H placement lowers the symmetry
slightly (it splits the e-type d-d pair by ~160 cm-1 and gives a small E).

Run (cloud, 4 cores): def2-SVP, SA-CASSCF(18,10) on the AVAS Cu 3d orbitals, 9 triplets + 9 singlets averaged
equally, AMFI SOMF. The SA-CASSCF was stopped by a container restart at macro iteration 47 (dE ~1e-6 Eh per
iteration over the last 25); SI-SOC was then run from the checkpointed orbitals:

    python ../soc_casscf.py --xyz cu2oac4h2o2_model.xyz --charge 0 --twos 2 --ncas 10 --nelecas 18 \
        --avas "Cu 3d" --roots 2:9,0:9 --basis def2-svp --somf amfi --origin charge \
        --mo-chk casscf_it47.chk --out svp_cas18_10.json

Active orbitals: Cu 3d (+7% 4d), gerade/ungerade combinations over the two Cu; natural occupations 1.48 / 1.52
for the d(x2-y2) pair.

| quantity | CASSCF(18,10)/SVP | experiment | note |
|---|---|---|---|
| 2J (singlet - triplet), H = -2J S1.S2 | -18.9 cm-1 | about -296 cm-1 | CASSCF gets ~6%: the known failure, needs dynamic correlation (DDCI/NEVPT2, or TPSCI with ligand clusters) |
| d-d excitations | 8.5-11.9 x 10^3 cm-1 | ~14 x 10^3 cm-1 (absorption band) | too low, hence g shifts too large |
| D(SOC) of the triplet | -0.020 cm-1, along Cu-Cu | | Maurice et al. 2011: the SOC part grows strongly with dynamic correlation |
| D(dipolar), point dipole, g = 2 | -0.145 cm-1 | | -(3/2) k, k = (mu0/4pi) g^2 muB^2 / r^3 |
| D total | about -0.165 cm-1 | about -0.34 cm-1 (negative per Ozarowski; check) | the missing part is the correlated anisotropic exchange |
| g (triplet) | 2.66 (along Cu-Cu), 2.04 / 2.08 | about 2.34 / 2.05 (check) | g_par too large because the d-d energies are too low |

Reading: CASSCF gets the signs and the axis right, but not the magnitudes of J and of the SOC part of D. Both are
the dynamic-correlation problem Maurice et al. describe, and the case for a cluster wavefunction that adds the
carboxylate bridges as clusters (the Cr2 recipe). Experimental values are from memory/abstracts: verify.

Next: crystal-structure geometry; NEVPT2 diagonal (`--energies`); TPSCI with Cu 3d4d + 4 O2C bridge clusters;
exact SSC (ssc_integrals over the full CAS) instead of the point dipole.

## TPSCI, TPSCI+PT2 and TPSCI-PDFT, (66e,68o)/def2-SVP, M = 10

ooCMF clusters: two Cu 3d4d (10 orbitals each) and four acetate bridges (O 2p + C 2p + O 3p, 12 orbitals each).
TPSCI 1e-3 -> 8e-4 -> 6e-4 (thresh_foi = thresh / 10), 2 roots (S = 0, 1), PT2 at 6e-4. J for H = -2J S_A.S_B
(experiment 2J ~ -296 cm-1, J ~ -148). Files in `results_tpsci_svp/`.

| method | J / cm-1 | 2J / cm-1 |
|---|---|---|
| CASSCF(18,10) (above) | -9.5 | -18.9 |
| TPSCI var, 6e-4 (2284 configurations) | -21.20 | -42.4 |
| TPSCI + PT2 | -20.72 | -41.4 |
| TPSCI-PDFT, 12 functionals | -30.1 (MC23) to -35.7 (ftLDA) | -60 to -71 |
