#!/usr/bin/env python
"""Idealized D4h model of [Cu2(OAc)4(H2O)2] from experimental bond lengths (STAND-IN for the crystal structure).

Parameters (neutron diffraction of copper acetate monohydrate, Brown & Chidambaram, Acta Cryst. B 1973, averages;
check before publishing): Cu-Cu 2.616, Cu-O(carboxylate) 1.969, Cu-O(water) 2.156, C-O 1.26, C-C 1.50,
O-C-O 125 deg. Methyl and water H idealized (C-H 1.09, O-H 0.96, H-O-H 104.5). Replace with the CIF geometry
(CSD CUAQAC / Brown-Chidambaram) for the final numbers: the SOC part of D is geometry sensitive.
"""
import numpy as np
cucu, cuo, cuow, co, cc, oco = 2.616, 1.969, 2.156, 1.26, 1.50, np.radians(125)
zo = co * np.sin(oco / 2)
xo = np.sqrt(cuo ** 2 - (cucu / 2 - zo) ** 2)
xc = xo + co * np.cos(oco / 2)
atoms = [("Cu", (0, 0, cucu / 2)), ("Cu", (0, 0, -cucu / 2))]
for k in range(4):
    ph = k * np.pi / 2
    R = np.array([[np.cos(ph), -np.sin(ph), 0], [np.sin(ph), np.cos(ph), 0], [0, 0, 1]])
    loc = [("O", (xo, 0, zo)), ("O", (xo, 0, -zo)), ("C", (xc, 0, 0)), ("C", (xc + cc, 0, 0))]
    xm = xc + cc
    for j in range(3):  # methyl H, staggered
        t = 2 * np.pi * j / 3 + np.pi / 2
        loc.append(("H", (xm + 1.09 * np.cos(np.radians(70.5)) * 1.0 * (1),
                          1.09 * np.sin(np.radians(109.5)) * np.cos(t), 1.09 * np.sin(np.radians(109.5)) * np.sin(t))))
    atoms += [(el, tuple(R @ np.array(p))) for el, p in loc]
for s in (1, -1):
    zw = s * (cucu / 2 + cuow)
    atoms.append(("O", (0, 0, zw)))
    a = np.radians(104.5 / 2)
    for sg in (1, -1):  # water plane rotated 45 deg between the acetates, tilted away from Cu
        d = np.array([sg * np.sin(a) / np.sqrt(2), sg * np.sin(a) / np.sqrt(2), s * np.cos(a)])
        atoms.append(("H", tuple(np.array([0, 0, zw]) + 0.96 * d)))
with open("cu2oac4h2o2_model.xyz", "w") as f:
    f.write(f"{len(atoms)}\nidealized D4h model of Cu2(OAc)4(H2O)2 from neutron bond lengths (stand-in)\n")
    for el, p in atoms:
        f.write(f"{el:2s} {p[0]:12.6f} {p[1]:12.6f} {p[2]:12.6f}\n")
# sanity: shortest contacts
X = np.array([p for _, p in atoms]); d = np.linalg.norm(X[:, None] - X[None], axis=-1) + 9 * np.eye(len(X))
print(len(atoms), "atoms; min distance", d.min().round(3))
