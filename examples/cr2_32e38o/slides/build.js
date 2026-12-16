// Builds PDFT_TPSCI.pptx (PDFT theory and its use with TPSCI for Cr2). npm install pptxgenjs; node build.js out.pptx
// (theme colours applied by apply_theme.js of the pptx tooling; set APPLY_THEME to its path)
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.APPLY_THEME || "./apply_theme.js");

const OUT = process.argv[2] || "PDFT_TPSCI.pptx";
const THEME = {
  name: "Chromium",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2A26", lt1: "FFFFFF", dk2: "1F4E43", lt2: "EAF3EF",
    accent1: "2E8B6E", accent2: "C9782E", accent3: "4F7A93", accent4: "8DB8A6",
    accent5: "B23A48", accent6: "6F6399", hlink: "2E8B6E", folHlink: "4F7A93",
  },
};
const H = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625
pres.title = "Pair-density functional theory on TPSCI wavefunctions";
pres.author = "PyCMF";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: H.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.35, w: 5.6, h: 1.6, fontSize: 34, bold: true,
      color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.1, w: 5.6, h: 1.3, fontSize: 15,
      color: C.accent4, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION",
  background: { color: H.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 8.4, h: 1.0, fontSize: 36, bold: true,
      color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.05, w: 8.4, h: 0.8, fontSize: 16,
      color: C.accent4, valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 9.2, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: H.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.75, fontSize: 24, bold: true,
      color: C.text2, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "PDFT on TPSCI  ·  Cr2 (32e,38o)", options: { x: 0.5, y: 5.2, w: 5, h: 0.3, fontSize: 10,
      color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
});

pres.defineSlideMaster({
  title: "DARK",
  background: { color: H.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.45, w: 8.4, h: 0.9, fontSize: 32, bold: true,
      color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 9.2, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});

// ---------------------------------------------------------------- helpers
function card(slide, x, y, w, h, fill, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill },
    line: { color: fill }, objectName: name });
}
function txt(slide, text, opts) {
  slide.addText(text, Object.assign({ isTextBox: true, margin: 0, valign: "top", fontSize: 14, color: C.text1 }, opts));
}
// "a_{x}" -> runs with x as subscript; opts go on every run, breakLine only on the last
function sub(str, opts, last) {
  const parts = str.split(/_\{([^}]*)\}/);
  const runs = parts.map((t, i) => ({ text: t, options: Object.assign({}, opts || {}, i % 2 ? { subscript: true } : {}) }))
    .filter(r => r.text.length);
  delete runs[0].options.breakLine;
  // (not for bulleted text: pptxgenjs splits a paragraph of several runs with a bullet)
  if (!last) runs[runs.length - 1].options.breakLine = true;
  return runs;
}
// a cluster bubble: the deck's motif (cMF clusters)
function bubble(slide, x, y, d, fill, label, sub, name, labelColor) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: name });
  txt(slide, [{ text: label, options: { bold: true, fontSize: d > 1 ? 16 : 12, breakLine: !!sub } }]
      .concat(sub ? [{ text: sub, options: { fontSize: d > 1 ? 11 : 9 } }] : []),
      { x, y, w: d, h: d, align: "center", valign: "middle", color: labelColor || C.background1 });
}
function stepNum(slide, x, y, n, fill) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.42, h: 0.42, fill: { color: fill }, line: { color: fill },
    objectName: "step " + n });
  txt(slide, String(n), { x, y, w: 0.42, h: 0.42, align: "center", valign: "middle", bold: true, fontSize: 14,
    color: C.background1 });
}

// ---------------------------------------------------------------- 1 title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
s.addText("Pair-density functional theory on TPSCI wavefunctions", { placeholder: "title" });
s.addText("How on-top functionals turn a cluster-based wavefunction into an exchange coupling: " +
  "[Cr2(OH)3(tmtacn)2]3+, def2-SVP, (32e,38o)", { placeholder: "body" });
bubble(s, 6.75, 1.05, 1.45, H.accent1, "Cr A", "3d4d  (5α,2β)", "cluster Cr A");
bubble(s, 8.05, 2.35, 1.45, H.accent1, "Cr B", "3d4d  (2α,5β)", "cluster Cr B");
bubble(s, 6.55, 2.75, 0.95, H.accent2, "O", "2p3p", "cluster O1");
bubble(s, 7.45, 3.75, 0.95, H.accent2, "O", "2p3p", "cluster O2");
bubble(s, 8.5, 1.1, 0.95, H.accent2, "O", "2p3p", "cluster O3");
s.addNotes("The deck explains the two ingredients of the Cr2 study: MC-PDFT, which evaluates the energy from the " +
  "density and on-top pair density of a wavefunction, and TPSCI, the wavefunction we build in the basis of cMF cluster " +
  "states. The five circles are the five clusters of the (32e,38o) active space.");

// ---------------------------------------------------------------- 2 problem
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("The wavefunction alone recovers about a third of the exchange coupling", { placeholder: "title" });
txt(s, [
  { text: "Two Cr(III), d³ each with spin 3/2, coupled antiferromagnetically through three OH bridges",
    options: { bullet: true, breakLine: true } },
  { text: "J of the Heisenberg model H = −2J Ŝ(Cr A)·Ŝ(Cr B), from the spin ladder S = 0, 1, 2, 3",
    options: { bullet: true, breakLine: true } },
  { text: "Static correlation (spin coupling) is in the active space; most of the dynamic correlation that " +
    "enlarges |J| (ligand-to-metal charge transfer, core polarization) is not", options: { bullet: true, breakLine: true } },
  { text: "PDFT takes only ρ and Π from the TPSCI RDMs; its functional estimates the whole correlation energy, " +
    "including the part outside the active space, at no extra wavefunction cost", options: { bullet: true } },
], { x: 0.5, y: 1.3, w: 4.6, h: 3.6, fontSize: 15, paraSpaceAfter: 8 });
const stats = [["−22.8", "TPSCI variational, M = 50", H.accent3], ["−25.6", "TPSCI + PT2, M = 50", H.accent1],
  ["−66", "experiment", H.accent5]];
stats.forEach(([v, l, col], i) => {
  const y = 1.25 + i * 1.25;
  card(s, 5.6, y, 3.9, 1.05, H.lt2, "stat card " + i);
  txt(s, v, { x: 5.8, y: y + 0.12, w: 1.9, h: 0.8, fontSize: 40, bold: true, color: col, valign: "middle",
    fontFace: THEME.headFontFace });
  txt(s, [{ text: "cm⁻¹", options: { bold: true, breakLine: true } }, { text: l }],
    { x: 7.7, y: y + 0.18, w: 1.75, h: 0.75, fontSize: 13, color: C.text1, valign: "middle" });
});
s.addNotes("J values in cm-1 for the def2-SVP (32e,38o) space at the 6e-4 TPSCI threshold. The wavefunction " +
  "methods saturate near -26 cm-1; the experimental -66 cm-1 needs dynamic correlation outside the active space.");

// ---------------------------------------------------------------- 3 section PDFT
pres.addSection({ title: "PDFT" });
s = pres.addSlide({ masterName: "SECTION", sectionTitle: "PDFT" });
s.addText("1 · Pair-density functional theory", { placeholder: "title" });
s.addText("The energy from ρ and Π instead of the two-electron wavefunction energy", { placeholder: "body" });
s.addNotes("First the theory of MC-PDFT as implemented in pyscf.mcpdft and used through pycmf.pdft.");

// ---------------------------------------------------------------- 3a what rho and Pi are
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "PDFT" });
s.addText("ρ and Π are the one- and two-electron densities of the wavefunction", { placeholder: "title" });
[[0.5, "ρ(r): electron density", H.accent3], [5.1, "Π(r): on-top pair density", H.accent2]].forEach(([x, h, col], i) => {
  card(s, x, 1.2, 4.4, 2.95, H.lt2, "def card " + i);
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.37, w: 0.3, h: 0.3, fill: { color: col }, line: { color: col },
    objectName: "def dot " + i });
  txt(s, h, { x: x + 0.6, y: 1.32, w: 3.7, h: 0.4, bold: true, fontSize: 16, color: C.text2, valign: "middle" });
});
txt(s, [
  { text: "ρ(r) = N ∫ |Ψ(r, x" }, { text: "2", options: { subscript: true } }, { text: ", …, x" },
  { text: "N", options: { subscript: true } }, { text: ")|² ds dx" }, { text: "2", options: { subscript: true } },
  { text: "…dx" }, { text: "N", options: { subscript: true } },
], { x: 0.7, y: 1.85, w: 4.0, h: 0.45, fontSize: 15, fontFace: THEME.headFontFace });
txt(s, [
  { text: "Probability density of finding an electron at r, either spin. ∫ρ dr = N.", options: { breakLine: true } },
  { text: " ", options: { fontSize: 6, breakLine: true } },
  ...sub("In orbitals: ρ(r) = Σ D_{pq} φ_{p}(r) φ_{q}(r), with the 1-RDM D_{pq} = ⟨Ψ| Σ_{σ} a†_{pσ} a_{qσ} |Ψ⟩", {}, true),
], { x: 0.7, y: 2.4, w: 4.0, h: 1.7, fontSize: 13 });
txt(s, [
  { text: "Π(r" }, { text: "1", options: { subscript: true } }, { text: ", r" }, { text: "2", options: { subscript: true } },
  { text: ") = " }, { text: "N(N−1)/2", options: {} }, { text: " ∫ |Ψ|² ds" }, { text: "1", options: { subscript: true } },
  { text: " ds" }, { text: "2", options: { subscript: true } }, { text: " dx" }, { text: "3", options: { subscript: true } },
  { text: "…   and   Π(r) = Π(r, r)" },
], { x: 5.3, y: 1.8, w: 4.0, h: 0.6, fontSize: 13, fontFace: THEME.headFontFace });
txt(s, [
  { text: "Probability density of finding two electrons at the same point r. Same-spin pairs vanish there (Pauli), " +
    "so Π counts only ↑↓ pairs.", options: { breakLine: true } },
  { text: " ", options: { fontSize: 6, breakLine: true } },
  ...sub("In orbitals: Π(r) = ½ Σ Γ_{pqrs} φ_{p} φ_{q} φ_{r} φ_{s}, with the 2-RDM Γ_{pqrs} = Σ_{στ} ⟨a†_{pσ} a†_{rτ} a_{sτ} a_{qσ}⟩", {}, true),
], { x: 5.3, y: 2.4, w: 4.0, h: 1.7, fontSize: 13 });
card(s, 0.5, 4.3, 9.0, 0.75, H.lt2, "xc hole card");
txt(s, [
  { text: "Why a functional wants Π: ", options: { bold: true, color: C.text2 } },
  ...sub("Π(r_{1}, r_{2}) = ½ ρ(r_{1}) [ρ(r_{2}) + ρ_{xc}(r_{1}, r_{2})]. The exchange-correlation hole ρ_{xc} " +
    "is what E_{xc} integrates, and its depth at r_{2} = r_{1} is set by the on-top value Π(r).", {}, true),
], { x: 0.7, y: 4.38, w: 8.6, h: 0.62, fontSize: 13, valign: "middle" });
s.addNotes("rho is the diagonal of the 1-RDM in real space, Pi the diagonal (r1 = r2) of the pair density, the " +
  "diagonal of the 2-RDM. Both are expectation values of the wavefunction: no density functional is involved yet. " +
  "Normalization: integral of rho = N, double integral of Pi(r1, r2) = N(N-1)/2. In pyscf.mcpdft, Pi is built from " +
  "the core part plus the active 2-RDM cumulant (otpd.get_ontop_pair_density). Kohn-Sham DFT uses only rho_alpha " +
  "and rho_beta; PDFT replaces the spin densities by (rho, Pi), which are well defined for spin-pure multiconfigurational " +
  "states.");

// ---------------------------------------------------------------- 3b why Pi: H2 picture
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "PDFT" });
s.addText("Π sees local spin that the spin densities of a singlet cannot", { placeholder: "title" });
const h2rows = [
  ["H₂ at equilibrium", 1.95, "both electrons in one σ orbital", "ρ²/4", "1", "0", "closed shell", 0.05],
  ["H₂ stretched, singlet", 3.1, "one electron on each H, never together", "≈ 0", "≈ 0", "≈ 1",
    "each H looks like a free atom", 0.6],
];
txt(s, sub("ρ_{α} = ρ_{β} = ρ/2 in both: a restricted Kohn-Sham functional cannot tell them apart", {}, true),
  { x: 0.5, y: 1.12, w: 9.0, h: 0.35, fontSize: 13, italic: true, color: C.accent3 });
const hx = [4.3, 5.4, 6.5, 7.6];
["Π(r)", "R = 4Π/ρ²", "ζ = √(1−R)", "functional sees"].forEach((t, j) =>
  txt(s, t, { x: hx[j], y: 1.6, w: j == 3 ? 1.85 : 1.0, h: 0.3, bold: true, fontSize: 12, color: C.text2,
    align: j == 3 ? "left" : "center" }));
h2rows.forEach(([lab, y, desc, pi, R, z, sees, sep], i) => {
  card(s, 0.5, y, 9.0, 1.0, H.lt2, "h2 card " + i);
  bubble(s, 0.7, y + 0.2, 0.6, H.accent3, "H", "", "H left " + i);
  bubble(s, 1.3 + sep, y + 0.2, 0.6, H.accent3, "H", "", "H right " + i);
  txt(s, [{ text: lab, options: { bold: true, breakLine: true, color: C.text2 } }, { text: desc }],
    { x: 2.65, y: y + 0.12, w: 1.6, h: 0.8, fontSize: 12, valign: "middle" });
  [pi, R, z].forEach((v, j) => txt(s, v, { x: hx[j], y: y + 0.25, w: 1.0, h: 0.5, fontSize: 18, bold: true,
    align: "center", valign: "middle", color: j == 2 ? C.accent2 : C.text1, fontFace: THEME.headFontFace }));
  txt(s, sees, { x: hx[3], y: y + 0.2, w: 1.85, h: 0.6, fontSize: 13, valign: "middle" });
});
txt(s, "Same idea in Cr2: each Cr d³ site has R < 1 (locally high spin) in every S. The spin states differ only in the " +
  "small parts of Π that connect the two Cr and the O bridges.", { x: 0.5, y: 4.3, w: 9.0, h: 0.7, fontSize: 13 });
s.addNotes("H2 is the textbook case. At equilibrium the wavefunction is nearly one closed-shell determinant and " +
  "Pi = rho_alpha rho_beta = rho^2/4. Stretched, the singlet is (ab + ba)/sqrt2: the two electrons are never on the " +
  "same atom, so Pi -> 0 although rho_alpha = rho_beta. Restricted KS-DFT sees the same spin densities in both cases and " +
  "fails to dissociate; broken-symmetry KS fixes it by breaking spin symmetry. PDFT keeps the pure singlet and reads the " +
  "local polarization (zeta = 1 on each atom) from Pi. Cr2 is the multi-electron version: the local moments are " +
  "there in every spin state, and J comes from how the moments correlate across the bridge.");

// ---------------------------------------------------------------- 3c where translation comes from
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "PDFT" });
s.addText("Translation inverts the single-determinant relation between Π and spin densities", { placeholder: "title" });
card(s, 0.5, 1.2, 4.4, 3.85, H.lt2, "derivation card");
txt(s, "Derivation", { x: 0.7, y: 1.32, w: 4.0, h: 0.35, bold: true, fontSize: 15, color: C.text2 });
txt(s, [
  ...sub("1. One Slater determinant: only ↑↓ pairs at one point, so Π = ρ_{α} ρ_{β}", {}),
  { text: " ", options: { fontSize: 6, breakLine: true } },
  ...sub("2. Write ρ_{α,β} = ρ(1 ± ζ)/2, ζ the spin polarization: Π = ρ²(1 − ζ²)/4", {}),
  { text: " ", options: { fontSize: 6, breakLine: true } },
  { text: "3. So R ≡ 4Π/ρ² = 1 − ζ², and ζ = √(1 − R)", options: { breakLine: true } },
  { text: " ", options: { fontSize: 6, breakLine: true } },
  ...sub("4. For any wavefunction, compute R from its ρ and Π, define ζ_{t} = √(1 − R), and evaluate a KS functional " +
    "at ρ_{α,β} = ρ(1 ± ζ_{t})/2:  E_{ot}[ρ, Π] = E_{xc}[ρ_{α,t}, ρ_{β,t}]", {}, true),
], { x: 0.7, y: 1.75, w: 4.0, h: 3.25, fontSize: 13 });
card(s, 5.1, 1.2, 4.4, 1.75, H.lt2, "t card 2");
txt(s, [{ text: "Translated (t), Li Manni et al. 2014", options: { bold: true, color: C.text2, breakLine: true } },
  ...sub("ζ_{t} = √(1 − R) for R < 1, 0 for R ≥ 1 (more pairing than a closed shell). Gradients: ∇ρ_{σ} = " +
    "(1 ± ζ_{t}) ∇ρ / 2, no ∇ζ", {}, true)],
  { x: 5.3, y: 1.3, w: 4.0, h: 1.6, fontSize: 13 });
card(s, 5.1, 3.1, 4.4, 1.95, H.lt2, "ft card 2");
txt(s, [{ text: "Fully translated (ft), Carlson et al. 2015", options: { bold: true, color: C.text2, breakLine: true } },
  ...sub("ζ_{ft} = √(1 − R) below R_{0} = 0.9; a polynomial A x⁵ + B x⁴ + C x³ (x = R − R_{1}) up to R_{1} = 1.15; 0 above. " +
    "Smooth, so ∇ρ_{σ} = (1 ± ζ)∇ρ/2 ± ρ∇ζ/2 and ∇ζ brings in ∇Π", {}, true)],
  { x: 5.3, y: 3.2, w: 4.0, h: 1.8, fontSize: 13 });
s.addNotes("The translation is exact for a single determinant and an ansatz otherwise. pyscf.mcpdft.otfnal: R = " +
  "4 Pi / rho^2, zeta = sqrt(1 - R) for R < 1 (transfnal), and the ft polynomial with R0 = 0.9, R1 = 1.15, " +
  "A = -475.60656009, B = -379.47331922, C = -85.38149682 (ftransfnal). E_ot replaces the exchange-correlation energy " +
  "only; the Coulomb energy of rho stays in the classical part, so nothing is counted twice.");

// ---------------------------------------------------------------- 4 energy expression
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "PDFT" });
s.addText("MC-PDFT keeps the classical energy and replaces the rest by an on-top functional", { placeholder: "title" });
card(s, 0.5, 1.25, 9.0, 1.1, H.lt2, "equation card");
txt(s, [
  { text: "E", options: { bold: true } }, { text: "PDFT", options: { subscript: true } },
  { text: "  =  V" }, { text: "nn", options: { subscript: true } },
  { text: "  +  Σ h" }, { text: "pq", options: { subscript: true } }, { text: " D" }, { text: "pq", options: { subscript: true } },
  { text: "  +  ½ Σ D" }, { text: "pq", options: { subscript: true } }, { text: " D" }, { text: "rs", options: { subscript: true } },
  { text: " (pq|rs)" },
  { text: "  +  E" }, { text: "ot", options: { subscript: true } }, { text: "[ρ, Π]", options: { bold: true, color: C.accent2 } },
], { x: 0.7, y: 1.3, w: 8.6, h: 1.0, fontSize: 24, align: "center", valign: "middle", fontFace: THEME.headFontFace,
  color: C.text2 });
const cols4 = [
  ["Classical energy", "Nuclear repulsion, one-electron energy and Coulomb energy of the total density D: core " +
    "(116 doubly occupied orbitals) plus the active-space 1-RDM", H.accent3],
  ["On-top energy", "Exchange and correlation from a functional of the density ρ(r) and the on-top pair density " +
    "Π(r), on a DFT integration grid", H.accent2],
  ["From the wavefunction", "Inputs only: core + active-space RDMs (TPSCI, PT1-cMF). The functional returns the " +
    "whole xc energy, inside and outside the active space", H.accent1],
];
cols4.forEach(([h, b, col], i) => {
  const x = 0.5 + i * 3.08;
  card(s, x, 2.65, 2.84, 2.3, H.lt2, "term card " + i);
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 2.85, w: 0.32, h: 0.32, fill: { color: col }, line: { color: col },
    objectName: "term dot " + i });
  txt(s, h, { x: x + 0.62, y: 2.82, w: 2.1, h: 0.4, bold: true, fontSize: 15, color: C.text2, valign: "middle" });
  txt(s, b, { x: x + 0.2, y: 3.35, w: 2.5, h: 1.5, fontSize: 13 });
});
s.addNotes("Inputs vs output: rho and Pi come only from the core orbitals and the active-space RDMs, so the " +
  "reference decides the densities. The on-top functional is a KS xc functional (translated): it was built to give " +
  "the total exchange-correlation energy of a real system from its densities, so it estimates correlation from all " +
  "excitations, including those into orbitals outside the active space (Li Manni et al. 2014). The active-space " +
  "wavefunction's own two-electron energy, which holds the static and part of the dynamic correlation inside the " +
  "space, is discarded and replaced; that is why there is no double counting. The approximation is that the " +
  "functional sees outside-space correlation only through rho and Pi of the reference. " +
  "The wavefunction's own two-electron energy is not used (except for the hybrid functionals): the " +
  "exchange-correlation part comes from the on-top functional. pycmf.pdft._classical computes the classical part " +
  "with the density-fitted J of pyscf; energies_ot the on-top part.");

// ---------------------------------------------------------------- 5 on-top density
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "PDFT" });
s.addText("In Cr2, the on-top pair density carries the spin coupling", { placeholder: "title" });
card(s, 0.5, 1.25, 4.4, 3.7, H.lt2, "density card");
txt(s, "From the RDMs, on every grid point", { x: 0.75, y: 1.4, w: 4.0, h: 0.4, bold: true, fontSize: 15, color: C.text2 });
txt(s, [
  { text: "ρ(r) = Σ D", options: { breakLine: false } }, { text: "pq", options: { subscript: true } },
  { text: " φ" }, { text: "p", options: { subscript: true } }, { text: "(r) φ" }, { text: "q", options: { subscript: true } },
  { text: "(r)", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Π(r) = Σ Γ" }, { text: "pqrs", options: { subscript: true } },
  { text: " φ" }, { text: "p", options: { subscript: true } }, { text: " φ" }, { text: "q", options: { subscript: true } },
  { text: " φ" }, { text: "r", options: { subscript: true } }, { text: " φ" }, { text: "s", options: { subscript: true } },
  { text: "(r)" },
], { x: 0.75, y: 1.95, w: 4.0, h: 1.3, fontSize: 20, fontFace: THEME.headFontFace, color: C.text1 });
txt(s, "Π(r) is the probability of finding two electrons at the same point: core and active parts, the active " +
  "part from the cumulant of Γ (pyscf.mcpdft.otpd)", { x: 0.75, y: 3.5, w: 4.0, h: 1.3, fontSize: 13 });
txt(s, "Why it carries the spin coupling", { x: 5.3, y: 1.3, w: 4.2, h: 0.4, bold: true, fontSize: 15, color: C.text2 });
txt(s, [
  { text: "The four spin states S = 0…3 have nearly the same density ρ", options: { bullet: true, breakLine: true } },
  { text: "They differ in how the unpaired d electrons on the two Cr pair up: that is Π", options: { bullet: true, breakLine: true } },
  { text: "For a product of cluster states (cMF), all S have the same ρ and classical energy: the whole spin " +
    "splitting comes from the on-top energy through Π", options: { bullet: true, breakLine: true } },
  { text: "With TPSCI, ρ changes slightly with S too, and Π picks up the correlation the selected CI adds",
    options: { bullet: true } },
], { x: 5.3, y: 1.8, w: 4.2, h: 3.2, fontSize: 14, paraSpaceAfter: 6 });
s.addNotes("Schematic formulas; index conventions as in pyscf.mcpdft. The statement about cMF product states is " +
  "from the pycmf.pdft module docstring: the exchange part of the inter-cluster 2RDM carries <S_I.S_J>, everything " +
  "else is the same for all S.");

// ---------------------------------------------------------------- 6 translation
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "PDFT" });
s.addText("Translation turns ρ and Π into the spin densities a Kohn-Sham functional expects", { placeholder: "title" });
const flow = [
  ["ρ, Π", "from the RDMs", H.accent3],
  ["R = 4Π / ρ²", "pairing ratio", H.accent1],
  ["ζ = √(1 − R)", "effective spin polarization (0 when R ≥ 1)", H.accent1],
  ["ρ_{α,β} = ρ(1±ζ)/2", "into any KS functional", H.accent2],
];
flow.forEach(([h, b, col], i) => {
  const x = 0.5 + i * 2.32;
  card(s, x, 1.35, 2.05, 1.55, H.lt2, "flow card " + i);
  txt(s, sub(h, {}, true), { x: x + 0.05, y: 1.45, w: 1.95, h: 0.7, bold: true, fontSize: 16, align: "center",
    valign: "middle", color: col, fontFace: THEME.headFontFace });
  txt(s, b, { x: x + 0.1, y: 2.15, w: 1.85, h: 0.65, fontSize: 12, align: "center" });
  if (i < flow.length - 1) {
    s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.08, y: 1.98, w: 0.2, h: 0.28,
      fill: { color: H.accent4 }, line: { color: H.accent4 }, objectName: "arrow " + i });
  }
});
card(s, 0.5, 3.2, 4.35, 1.45, H.lt2, "t card");
txt(s, [{ text: "Translated (t)", options: { bold: true, color: C.text2, breakLine: true, fontSize: 15 } },
  { text: "The ζ above; the gradients are translated with ρ only. tLDA, tPBE, tBLYP, trevPBE, tOPBE, tM06L" }],
  { x: 0.7, y: 3.35, w: 3.95, h: 1.2, fontSize: 13 });
card(s, 5.15, 3.2, 4.35, 1.45, H.lt2, "ft card");
txt(s, [{ text: "Fully translated (ft)", options: { bold: true, color: C.text2, breakLine: true, fontSize: 15 } },
  { text: "ζ is continued smoothly through R ≈ 1 and its gradient (with ∇Π) enters the GGA. ftLDA, ftPBE, " +
    "ftBLYP, ftrevPBE" }],
  { x: 5.35, y: 3.35, w: 3.95, h: 1.2, fontSize: 13 });
s.addNotes("Li Manni et al. (2014) for the translated functionals, Carlson et al. (2015) for full translation. " +
  "R >= 1 means more pairing than a closed shell: zeta is set to 0 in the translated scheme.");

// ---------------------------------------------------------------- 7 functionals table
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "PDFT" });
s.addText("Twelve on-top functionals, from LDA to hybrid meta-GGA", { placeholder: "title" });
const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: H.dk2 } } });
const rows = [
  [hdr("Family"), hdr("Functionals"), hdr("Ingredients")],
  ["Translated LDA / GGA", "tLDA, tPBE, tBLYP, trevPBE, tOPBE", "ρ, Π, ∇ρ"],
  ["Fully translated", "ftLDA, ftPBE, ftBLYP, ftrevPBE", "ρ, Π, ∇ρ, ∇Π"],
  ["Translated meta-GGA", "tM06L", "+ kinetic energy density"],
  ["Hybrid", "tPBE0, MC23", "+ λ of the wavefunction energy"],
];
s.addTable(rows, { x: 0.5, y: 1.3, w: 5.4, colW: [1.7, 2.2, 1.5], fontSize: 13, color: H.dk1,
  border: { type: "solid", pt: 0.75, color: H.accent4 }, rowH: 0.5, valign: "middle", margin: 0.06 });
card(s, 6.2, 1.3, 3.3, 3.6, H.lt2, "hybrid card");
txt(s, "Hybrids mix in the wavefunction", { x: 6.4, y: 1.45, w: 2.9, h: 0.45, bold: true, fontSize: 15, color: C.text2 });
txt(s, [
  { text: "E = E" }, { text: "cl", options: { subscript: true } }, { text: " + λ (E" },
  { text: "wfn", options: { subscript: true } }, { text: " − E" }, { text: "cl", options: { subscript: true } },
  { text: ") + E" }, { text: "ot", options: { subscript: true } },
], { x: 6.4, y: 2.0, w: 2.9, h: 0.5, fontSize: 16, fontFace: THEME.headFontFace });
txt(s, sub("E_{wfn} from the active-space RDMs and Hamiltonian, E_{ot} scaled by (1 − λ). tPBE0: λ = 0.25. All " +
  "twelve are evaluated in one pass over the grid (pycmf.pdft.functional_scan)", {}, true),
  { x: 6.4, y: 2.65, w: 2.9, h: 2.1, fontSize: 13 });
s.addNotes("functional_scan builds rho and Pi once, to the derivative order the most demanding functional needs, and " +
  "gives each functional its components; hybrids follow pyscf.mcpdft: E = E_cl + lambda (E_wfn - E_cl) + E_ot.");

// ---------------------------------------------------------------- 8 section TPSCI
pres.addSection({ title: "TPSCI" });
s = pres.addSlide({ masterName: "SECTION", sectionTitle: "TPSCI" });
s.addText("2 · TPSCI in a cMF cluster basis", { placeholder: "title" });
s.addText("Where the RDMs come from", { placeholder: "body" });
s.addNotes("Second part: the wavefunction that supplies D and Gamma.");

// ---------------------------------------------------------------- 9 cMF + TPSCI
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "TPSCI" });
s.addText("cMF defines the clusters, TPSCI selects products of cluster states", { placeholder: "title" });
bubble(s, 0.55, 1.35, 1.35, H.accent1, "Cr A", "10 orb (5α,2β)", "Cr A");
bubble(s, 2.15, 1.35, 1.35, H.accent1, "Cr B", "10 orb (2α,5β)", "Cr B");
bubble(s, 0.45, 3.0, 0.95, H.accent2, "O1", "6 orb", "O1");
bubble(s, 1.55, 3.0, 0.95, H.accent2, "O2", "6 orb", "O2");
bubble(s, 2.65, 3.0, 0.95, H.accent2, "O3", "6 orb", "O3");
txt(s, "(32e, 38o): Cr 3d4d and O 2p3p", { x: 0.45, y: 4.1, w: 3.3, h: 0.4, fontSize: 12, color: C.accent3, align: "center" });
const steps9 = [
  ["ooCMF orbitals", "Each cluster's FCI in the mean field of the others; orbitals optimized (Newton)"],
  ["Cluster states", "The M lowest states of each cluster per Fock sector, up to Δ = 3 electrons moved"],
  ["Selected CI", "Tensor products |α⟩|β⟩…|ε⟩ kept above a threshold: 10⁻³ → 8×10⁻⁴ → 6×10⁻⁴; 4 roots, S = 0…3"],
  ["PT2", "Second-order correction with the cMF H₀, at 6×10⁻⁴"],
];
steps9.forEach(([h, b], i) => {
  const y = 1.25 + i * 0.93;
  stepNum(s, 4.25, y + 0.05, i + 1, H.dk2);
  txt(s, [{ text: h, options: { bold: true, color: C.text2, breakLine: true } }, { text: b, options: { fontSize: 12 } }],
    { x: 4.85, y, w: 4.65, h: 0.85, fontSize: 14 });
});
s.addNotes("M is the number of cluster states per Fock sector; the study runs M = 10, 25, 50 (75+ on Big Red). At " +
  "M = 50 and 6e-4 the TPSCI space has 14,083 tensor-product configurations.");

// ---------------------------------------------------------------- 10 RDMs
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "TPSCI" });
s.addText("The RDMs are assembled cluster by cluster, never from determinants", { placeholder: "title" });
const rdm = [
  ["Inter-cluster blocks", "Γ elements with indices on 2-4 different clusters: cluster operators between cluster " +
    "states, summed over the 620 combinations of four clusters, threaded"],
  ["On-cluster blocks", "Indices on one cluster: from the FCI vectors of its states, as Gram matrices of two-hole " +
    "vectors (two BLAS products per state)"],
  ["Per spin state", "D (38×38) and Γ (38⁴) for each of the 4 roots; the lowest root of each S goes to PDFT"],
];
rdm.forEach(([h, b], i) => {
  const x = 0.5 + i * 3.08;
  card(s, x, 1.3, 2.84, 2.55, H.lt2, "rdm card " + i);
  stepNum(s, x + 0.2, 1.45, i + 1, H.accent1);
  txt(s, h, { x: x + 0.75, y: 1.45, w: 1.95, h: 0.42, bold: true, fontSize: 15, color: C.text2, valign: "middle" });
  txt(s, b, { x: x + 0.2, y: 2.05, w: 2.45, h: 1.75, fontSize: 13 });
});
card(s, 0.5, 4.1, 9.0, 0.85, H.dk2, "check card");
txt(s, [{ text: "Check: ", options: { bold: true, color: C.accent4 } },
  { text: "E from the RDMs and the active-space Hamiltonian equals E(TPSCI) to 10⁻¹² Eh for every root",
    options: { color: C.background1 } }],
  { x: 0.75, y: 4.15, w: 8.5, h: 0.75, fontSize: 15, valign: "middle" });
s.addNotes("examples/tpsci_rdm_tools.jl: intercluster_2rdm and oncluster_2rdm!. The RDM file of one threshold " +
  "(4 roots) is 67 MB. The same routines give the PT1-cMF RDMs, with checkpoints in 8 parts.");

// ---------------------------------------------------------------- 11 pipeline
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "TPSCI" });
s.addText("From integrals to J in five steps", { placeholder: "title" });
const pipe = [
  ["Integrals", "make_integrals.py", "ROHF, ooCMF, (32e,38o) Hamiltonian"],
  ["TPSCI", "tpsci_m.jl", "M states per sector, 6×10⁻⁴, PT2"],
  ["RDMs", "rdms_t02.npz", "D, Γ of S = 0…3"],
  ["PDFT", "tpsci_pdft.py", "ρ, Π once; 12 functionals; grid level 3"],
  ["J", "fit", "E(S) = E₀ − J S(S+1)"],
];
pipe.forEach(([h, f, b], i) => {
  const x = 0.5 + i * 1.84;
  bubble(s, x + 0.35, 1.35, 1.0, i === 4 ? H.accent2 : H.accent1, h, null, "pipe " + i);
  txt(s, f, { x, y: 2.5, w: 1.7, h: 0.35, fontSize: 12, bold: true, align: "center", color: C.accent3 });
  txt(s, b, { x, y: 2.85, w: 1.7, h: 0.9, fontSize: 12, align: "center" });
});
card(s, 0.5, 3.9, 9.0, 1.05, H.lt2, "fit card");
txt(s, [{ text: "Spin ladder fit: ", options: { bold: true, color: C.text2 } },
  ...sub("H = −2J S_{A}·S_{B} gives E(S) = E₀ − J S(S+1); J by least squares over the lowest root of each S = 0, " +
    "1, 2, 3, for TPSCI, TPSCI+PT2 and every functional", {}, true)],
  { x: 0.75, y: 4.0, w: 8.5, h: 0.85, fontSize: 14, valign: "middle" });
s.addNotes("All scripts are in examples/cr2_32e38o; queue_svp.sh runs the chain for several M with checkpoints. A " +
  "PDFT run of one RDM file (4 states, 12 functionals) takes about 14 minutes on 4 cores at def2-SVP.");

// ---------------------------------------------------------------- 12 PT1-cMF
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "TPSCI" });
s.addText("PT1-cMF gives a cheaper reference for the same functionals", { placeholder: "title" });
txt(s, [
  { text: "ψ₀: the spin-coupled products of cluster ground states (4 states, S = 0…3)", options: { bullet: true, breakLine: true } },
  { text: "ψ₁: first-order correction with the cMF H₀, in the first-order interacting space of the same cluster " +
    "states (threshold 10⁻⁵)", options: { bullet: true, breakLine: true } },
  { text: "PDFT on the RDMs of the normalized ψ₀ + ψ₁", options: { bullet: true, breakLine: true } },
  { text: "No selected-CI iterations: one σ build, then the RDMs", options: { bullet: true } },
], { x: 0.5, y: 1.3, w: 5.2, h: 3.6, fontSize: 15, paraSpaceAfter: 8 });
card(s, 6.1, 1.3, 3.4, 1.6, H.lt2, "pt1 stat 1");
txt(s, "760,491", { x: 6.3, y: 1.4, w: 3.0, h: 0.8, fontSize: 38, bold: true, color: C.accent1, valign: "middle",
  fontFace: THEME.headFontFace });
txt(s, "first-order configurations at M = 50", { x: 6.3, y: 2.2, w: 3.0, h: 0.55, fontSize: 13 });
card(s, 6.1, 3.2, 3.4, 1.7, H.lt2, "pt1 stat 2");
txt(s, "−15 to −20", { x: 6.3, y: 3.3, w: 3.0, h: 0.8, fontSize: 34, bold: true, color: C.accent3, valign: "middle",
  fontFace: THEME.headFontFace });
txt(s, "cm⁻¹, PT1-cMF-PDFT at M = 50, nearly independent of M", { x: 6.3, y: 4.1, w: 3.0, h: 0.7, fontSize: 13 });
s.addNotes("tps_pt1_m.jl. The RDM build is the expensive part at M = 50 (about 4 h on 4 cores), checkpointed in 8 " +
  "parts.");

// ---------------------------------------------------------------- 13 results vs M
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("TPSCI-PDFT grows with M while the wavefunction J levels off", { placeholder: "title" });
const labels = ["M = 10", "M = 25", "M = 50"];
s.addChart(pres.charts.LINE, [
  { name: "ftLDA (TPSCI)", labels, values: [30.69, 36.84, 38.15] },
  { name: "tPBE (TPSCI)", labels, values: [28.26, 33.99, 35.26] },
  { name: "MC23 (TPSCI)", labels, values: [28.06, 32.61, 33.57] },
  { name: "TPSCI + PT2", labels, values: [20.86, 25.94, 25.56] },
  { name: "TPSCI var", labels, values: [20.29, 23.71, 22.84] },
  { name: "tPBE (PT1-cMF)", labels, values: [16.51, 16.91, 17.44] },
], { x: 0.4, y: 1.15, w: 6.3, h: 3.9, chartColors: [H.accent2, H.accent1, H.accent6, H.dk2, H.accent3, H.accent4],
  lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 7,
  showLegend: true, legendPos: "r", legendFontSize: 11, legendFontFace: "+mn-lt", legendColor: H.dk1,
  showValAxisTitle: true, valAxisTitle: "−J / cm⁻¹", valAxisTitleFontSize: 11, valAxisTitleColor: H.dk1,
  valAxisTitleFontFace: "+mn-lt", valAxisMinVal: 10, valAxisMaxVal: 40,
  catAxisLabelColor: H.dk1, valAxisLabelColor: H.dk1, catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: "DDE6E2", size: 0.5 }, catGridLine: { style: "none" } });
card(s, 6.95, 1.25, 2.55, 3.75, H.lt2, "result notes");
txt(s, [
  { text: "M = 10 → 50", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "TPSCI-PDFT: −5.5 to −7.5 cm⁻¹ for every functional", options: { bullet: true, breakLine: true } },
  { text: "TPSCI + PT2: flat near −26 from M = 25", options: { bullet: true, breakLine: true } },
  { text: "PT1-cMF-PDFT: under −1 cm⁻¹", options: { bullet: true, breakLine: true } },
  { text: "Experiment: −66 cm⁻¹", options: { bold: true, color: C.accent5 } },
], { x: 7.1, y: 1.4, w: 2.3, h: 3.5, fontSize: 13, paraSpaceAfter: 6 });
s.addNotes("def2-SVP, 6e-4 threshold, same integrals for every M. -J plotted so that larger antiferromagnetic " +
  "coupling is up. Full table: results_svp/pdft_by_functional.md.");

// ---------------------------------------------------------------- 14 functionals at M = 50
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("At M = 50 the functionals keep their order on both references", { placeholder: "title" });
const fn = ["tLDA", "ftLDA", "tPBE", "ftPBE", "tBLYP", "ftBLYP", "trevPBE", "ftrevPBE", "tOPBE", "tM06L", "tPBE0", "MC23"];
s.addChart(pres.charts.BAR, [
  { name: "TPSCI-PDFT", labels: fn, values: [37.61, 38.15, 35.26, 35.07, 34.35, 35.28, 34.73, 34.22, 32.75, 32.29, 32.17, 33.57] },
  { name: "PT1-cMF-PDFT", labels: fn, values: [18.43, 19.05, 17.44, 17.57, 16.92, 18.11, 17.16, 17.05, 15.35, 16.09, 17.34, 19.66] },
], { x: 0.4, y: 1.15, w: 9.2, h: 3.9, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
  chartColors: [H.accent1, H.accent2], showLegend: true, legendPos: "t", legendFontSize: 11, legendFontFace: "+mn-lt",
  legendColor: H.dk1, showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 8, dataLabelFormatCode: "0",
  dataLabelColor: H.dk1, dataLabelFontFace: "+mn-lt",
  showValAxisTitle: true, valAxisTitle: "−J / cm⁻¹", valAxisTitleFontSize: 11, valAxisTitleColor: H.dk1,
  valAxisTitleFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 45,
  catAxisLabelColor: H.dk1, valAxisLabelColor: H.dk1, catAxisLabelFontSize: 10, valAxisLabelFontSize: 10,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: "DDE6E2", size: 0.5 }, catGridLine: { style: "none" } });
s.addNotes("LDA-type functionals give the largest |J|, then the PBE/BLYP/revPBE family, then tOPBE, tM06L, tPBE0. " +
  "MC23 is the exception: the largest on PT1-cMF, mid-range on TPSCI. Spread across functionals: 6 cm-1 (TPSCI), " +
  "4.3 cm-1 (PT1-cMF).");

// ---------------------------------------------------------------- 15 closing
pres.addSection({ title: "Summary" });
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Summary" });
s.addText("What we learn, what comes next", { placeholder: "title" });
const close = [
  ["PDFT adds what the active space misses", "−32 to −38 cm⁻¹ at M = 50, against −26 for TPSCI + PT2"],
  ["The reference matters", "TPSCI-PDFT is twice PT1-cMF-PDFT and still moves with M"],
  ["Next", "M ≥ 75 and def2-TZVP on Big Red; SOC, ZFS and g tensors for the properties paper"],
];
close.forEach(([h, b], i) => {
  const y = 1.65 + i * 1.12;
  s.addShape(pres.shapes.OVAL, { x: 0.8, y: y + 0.08, w: 0.5, h: 0.5, fill: { color: i === 2 ? H.accent2 : H.accent1 },
    line: { color: i === 2 ? H.accent2 : H.accent1 }, objectName: "close dot " + i });
  txt(s, [{ text: h, options: { bold: true, fontSize: 18, color: C.background1, breakLine: true } },
    { text: b, options: { fontSize: 14, color: C.accent4 } }], { x: 1.55, y, w: 7.7, h: 0.95 });
});
s.addNotes("Closing: PDFT on TPSCI RDMs brings J from about -26 to -32...-38 cm-1; the remaining gap to -66 and " +
  "the M dependence are what the larger M (Big Red) and the def2-TZVP runs will test.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
