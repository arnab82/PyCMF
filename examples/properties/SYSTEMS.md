# Magnetic properties beyond Cr2: systems and problems

Scope: exchange-coupled transition-metal complexes where a cluster wavefunction (cMF / TPSCI / PT1-cMF, plus PDFT)
gives what single-reference DFT and small CASSCF cannot. The goal is to go past the isotropic J to ZFS, anisotropic
exchange, g tensors, non-Heisenberg ladders, and excited pair states, all compared with measurements.
Cr2 ([Cr2(OH)3(tmtacn)2]3+) is handled in `../cr2_32e38o/properties` (other thread); it is listed here only for comparison.

Literature notes come from abstracts and search snippets; the publisher sites are blocked from the cloud
container. Check every number against the paper before using it.

## Tools in this folder

| file | what |
|---|---|
| `../../pycmf/soc.py` | SOMF integrals (full / one-centre AMFI), spin states with all M_S, SI-SOC with any spin-free diagonal (CASSCF, NEVPT2, TPSCI, PDFT), des Cloizeaux effective Hamiltonian, D and g fits |
| `../../pycmf/tests/test_soc.py` | C 3P fine structure (Lande 1:3, 15 vs exp 16.4 cm-1), B 2P1/2 g = 0.666 |
| `soc_casscf.py` | driver: xyz -> SA-CASSCF -> SI-SOC -> D, E, g of the ground multiplet; `--replace i:Ga` builds the single-ion fragment of a pair; `--energies` swaps in NEVPT2/PDFT diagonals |

Checks so far (cc-pVTZ, CASSCF):

| system | quantity | here | reference |
|---|---|---|---|
| C atom (2,3) | 3P1, 3P2 | 15.3, 45.7 cm-1 | 16.4, 43.4 (exp) |
| B atom (1,3) | 2P3/2 | 14.3 cm-1 | 15.3 (exp) |
| B 2P1/2 | g | 0.666 | 2/3 (Lande) |
| O2 (8,6) | D(SOC) | +2.0 to +2.1 cm-1, E = 0, axis along O-O | exp D = +3.96 total; about 1/3 of it is spin-spin |
| O2 | AMFI vs full SOMF | 2.03 vs 2.09 | 3% |

Not yet included: spin-spin (SSC) coupling. Single-ion SSC matters for Cr(III) (Bennie 2012) and for O2. The
inter-site dipolar term of a pair is a point-dipole formula and can be added in the spin model.

## Candidate systems

Ranked by (measured anisotropy data) x (cluster method adds something) / cost.

### 1. Cu(II) acetate monohydrate, [Cu2(OAc)4(H2O)2], the anisotropic-exchange benchmark
- Two S = 1/2 Cu(II) bridged by four carboxylates. The triplet ZFS comes from anisotropic exchange plus the dipolar
  term, with no single-ion term (S = 1/2), so it is the cleanest test of the pair part.
- Wavefunction reference: Maurice, Sivalingam, Ganyushin, Guihery, de Graaf, Neese, *Inorg. Chem.* 50, 6229
  (2011). Their finding: the spin-spin part does not depend on the method, but the SOC part of D depends strongly
  on dynamic correlation.
- Experiment: the triplet D was measured by EPR (Bleaney-Bowers 1952; Hagen broadband EPR). Ozarowski found that
  D in Cu(II) carboxylates is negative. Check the size and sign of D before quoting it.
- Clusters: Cu 3d(+4d) x 2, four carboxylate O2C clusters. This is the 2-metal + bridging-ligand pattern of Cr2,
  only smaller.
- Problem: the SOC part of D_AB from TPSCI, and whether PT2 or PDFT diagonals recover the dynamic correlation
  that Maurice found essential.

### 2. [Mn2(mu-O)3(tmtacn)2]2+, the d3-d3 analogue of Cr2
- Mn(IV)2, isoelectronic with Cr(III)2, with the same tmtacn caps and face-sharing bridge, but oxo instead of
  hydroxo bridges. Mn-Mn is 2.3 A and 2J = -780 cm-1, which is 6x the Cr2 value.
- Delfs & Stranger found superexchange through the oxo bridges, not a Mn-Mn bond (ANU, Inorg. Chem.).
- The same (Me 3d4d)x2 + 3 bridge-cluster partition and the same scripts (`make_integrals.py`, `tpsci_m.jl`) can be
  used with only the geometry changed. This gives a transferability test of the cluster partition and of the
  TPSCI-PDFT J gap, from weak coupling (Cr2, -66) to strong coupling (Mn2, -390 in H = -2J convention).
- Problem: does the M convergence and the PDFT spread seen in Cr2 hold when the bridges are more covalent?

### 3. Face-sharing [Cr2X9]3- (X = Cl, Br) in Cs3Cr2X9
- The same d3-d3 face-sharing pair without organic ligands: 9 halides, so it is cheaper than Cr2-tmtacn.
- Inelastic neutron scattering gives the singlet-triplet dimer excitation directly (Leuenberger, Gudel et al.,
  *Inorg. Chem.* 24, 1035, 1985 for the chloride; the bromide is also measured, with field-induced ordering in PRL 2004).
- Cl to Br raises the ligand SOC, so the anisotropic exchange should grow. This tests the SOMF ligand
  contribution that one-centre metal-only models miss.
- Problem: the SOC part of anisotropic exchange coming from ligands, and J(Cl) vs J(Br) with one method.

### 4. [Fe2S2(SCH3)4]2-/3-, ferredoxin models
- Fe(III)2 (S = 5/2 x 2) oxidized and Fe(II)Fe(III) reduced (S = 1/2 ground).
- DMRG spin ladders deviate from Heisenberg. In the reduced form, the double-exchange model fails for S = 1/2 to
  3/2 (Sharma, Sivalingam, Neese, Chan, *Nat. Chem.* 2014, arXiv:1408.5080). CASSCF/FCIQMC ladders were mapped to
  biquadratic models (arXiv:2106.07775).
- g tensors of the reduced S = 1/2 state come from DMRG-SISO (Roemelt & Chan et al., arXiv:1711.07195). They
  converge with the number of doublets and quartets at the 0.01 level, and the geometry matters (solvated model).
  The protein measures roughly g = 2.04, 1.94, 1.89.
- This is the main showcase for a cluster method: a large active space (Fe 3d4d + S 3p) where DMRG is the current
  reference, and TPSCI can be compared with it directly (ladder, biquadratic j, g tensor).
- Problem: are non-Heisenberg ladders and S = 1/2 g anisotropy reproduced at a fraction of the DMRG cost, and do
  PDFT diagonals change the ladder?

### 5. Ni(II) dimers (weak exchange, J comparable to D)
- S = 1 pairs. When J ~ D the giant-spin / strong-exchange projection fails. Ab initio effective Hamiltonians show
  that anisotropic exchange enters as a fourth-rank tensor, not the usual second-rank D_AB (Maurice et al., HAL
  in2p3-00983068).
- HFEPR data: heterometallic and Ni(II) Schiff-base dimers with J = +7.7 / -6.5 cm-1 and D of opposite signs
  (*Dalton Trans.* 2021, d0dt03957h).
- Problem: the effective Hamiltonian over the full S_A x S_B space (9 x 9). This is the multispin model rather than
  the giant spin, and it is the regime where cluster states (local S = 1 on each Ni) are the natural basis. The
  `effective_hamiltonian` code takes any model space.

### 6. Mn(III) dimers (HFEPR series)
- Twelve dinuclear Mn(III) complexes: DFT J and ab initio D agree with experiment (*Dalton Trans.* 2018, C8DT01410H).
  Cano/Telser/Arion (*Dalton Trans.* 2019, c8dt04596h) used CASSCF and MRCI for SSC. In a mono-oxo bis-acetato
  Mn(III)2, the spin-flip states dominate D.
- Problem: spin-flip (quintet to triplet) SOC inside a pair. TPSCI holds these states naturally as excited local
  cluster states.

### Single-ion validation set (for the SOC/PDFT part, not pairs)
- Cr(III) S = 3/2: D is small (< 1 cm-1) in octahedral fields and large in organochromium complexes. HFEPR
  (*Organometallics* 2019) gives D >= 3 cm-1; [CrCp2]+ has D = +4.82(1), E = 0, g = 2.00. This gives a Cr(III)
  series from 0.1 to 5 cm-1 for the same code that gives D_loc in the pairs.
- Cr(IV) aryls (qubits): S = 1. MC-PDFT ZFS and SOC protocol (PMC9516709). D is second-order and sensitive to
  excited states.
- Gagliardi group: CMS-PDFT with WSA-CASSCF orbitals gives accurate ZFS (Wu, Zhou, Bao, Gagliardi, JCTC 2022);
  SO-MC-PDFT for ZFS and g (OSTI 1875663; UMN Zeeman paper); MC-PDFT for SIM anisotropy (arXiv:2503.06483).
  This is the literature our PDFT-SI comparison sits in.

## Problems for a paper (beyond one system)

1. **PDFT state interaction from a cluster wavefunction.** Use TPSCI-PDFT (12 functionals) or PT1-cMF-PDFT energies
   on the SI-SOC diagonal, with TPSCI spin-orbit couplings off the diagonal. Compare with SA-CASSCF-SOC,
   NEVPT2-SOC and CMS-PDFT. Systems: the Cr(III) series and O2 for single ions; Cu acetate for the pair. This uses
   the PDFT work directly, and no cluster-based PDFT-SI exists in the literature.
2. **Anisotropic exchange: SOC vs dipolar.** Cu acetate, Cr2, Cs3Cr2Cl9/Br9. The dipolar part is exact; the SOC
   part tests the method. Maurice 2011 is the wavefunction reference.
3. **Non-Heisenberg ladders.** Cr2 (sub-Lande in experiment, super-Lande in TPSCI) and Fe2S2 (DMRG reference).
   The question is whether the deviation comes from biquadratic exchange, from ligand charge transfer (the O/S
   clusters in TPSCI), or from exchange striction.
4. **The single ion inside the pair.** Compare D_loc from projecting the pair with D from the fragment where the
   other metal is replaced by Ga or Zn (`--replace`). Experiment uses the same trick (diamagnetic doping), so this
   tests a widely used assumption.
5. **Transferability of the cluster partition.** One partition recipe (metal 3d4d + one cluster per bridge)
   applied to Cr2 -> Mn2 (d3, oxo) -> Cr2X9 (halide) -> Fe2S2 (thiolate), with the same M-convergence and PDFT
   protocol as the Cr2 J study.

Suggested order:
1. Cu acetate (small; validates the pair SOC against Maurice 2011).
2. [Mn2O3(tmtacn)2]2+ (reuses every Cr2 script).
3. Fe2S2 (showcase against DMRG).
4. Cs3Cr2X9 (ligand SOC trend).
5. Ni(II) dimers (the general multispin Hamiltonian).

Geometries: Cu acetate, Mn2, Cs3Cr2X9 and the Ni dimers need X-ray structures from the CSD or ICSD, which the
container cannot reach. They have to be supplied. The Fe2S2(SCH3)4 models are in the DMRG papers' SI.

## Sources
- Bennie, Collison, McDouall, JCTC 8, 4915 (2012) (Cr2 tris-hydroxo, CASSCF/QDPT D)
- Maurice et al., Inorg. Chem. 50, 6229 (2011): https://hal.archives-ouvertes.fr/hal-00864012
- Ozarowski (Cu carboxylate D sign): https://nationalmaglab.org/library/publications/nhmfl_publication-4216.pdf
- Delfs & Stranger, Mn2O3(tmtacn)2: https://researchportalplus.anu.edu.au/en/publications/magnetic-exchange-in-mnsub2sub%CE%BC-osub3subtmtacnsub2subsup2sup-meta/
- Cs3Cr2Cl9 / Cs3Cr2Br9 INS: https://arxiv.org/abs/cond-mat/0403215
- Fe2S2 ladders, DMRG: https://arxiv.org/pdf/1408.5080 ; biquadratic mapping: https://web3.arxiv.org/pdf/2106.07775
- DMRG-SISO g tensors: https://arxiv.org/pdf/1711.07195
- Ni(II) dimer effective Hamiltonians: https://hal.in2p3.fr/in2p3-00983068/document ; HFEPR Ni dimers: https://pubs.rsc.org/en/content/articlehtml/2021/dt/d0dt03957h
- Mn(III) dimers: https://www.doi.org/10.1039/C8DT01410H ; https://pubs.rsc.org/en/content/articlepdf/2019/dt/c8dt04596h
- Organochromium HFEPR: https://heibib.ub.uni-heidelberg.de/search/Record/168607977X
- Cr(IV) MC-PDFT ZFS: https://pmc.ncbi.nlm.nih.gov/articles/PMC9516709
- CMS-PDFT ZFS (Wu et al. 2022): https://www.bohrium.com/paper-details/zero-field-splitting-calculations-by-multiconfiguration-pair-density-functional-theory/812519274550657025-3358
- SO-MC-PDFT: https://www.osti.gov/biblio/1875663 ; MC-PDFT SIMs: https://arxiv.org/html/2503.06483v1
- ICE-SCI SOC/SSC (Lang, Chilkuri, Neese 2025): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12243094/
- TPSCI exchange couplings: https://arxiv.org/pdf/2508.13002
