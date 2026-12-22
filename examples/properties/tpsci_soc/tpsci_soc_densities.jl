# Transition densities of TPSCI states for SI-SOC by the Wigner-Eckart theorem (pycmf.soc.reduced_spin_densities,
# si_soc_from_densities).
#
#   julia --project=$TPSCHEM tpsci_soc_densities.jl ints.npz full NROOTS out.npz      # FCI limit (complete cluster
#                                                                                     # bases, full space): tests
#   julia --project=$TPSCHEM tpsci_soc_densities.jl ints.npz RUNDIR/tpsci_t02.jld2 out.npz
#                                                                                     # states of a tpsci_m.jl run
#                                                                                     # (cluster_bases.jld2 next to it)
# ints.npz: h0, h1, h2, cluster_index, fspace, rdm1a, rdm1b (make_integrals.py / pycmf export_fermicg format).
#
# For the M_S = 0 states psi_I (integer total spin; the TPSCI states of this project) the script forms
# psi1_I = S+ psi_I / sqrt(S(S+1)) with the cluster S+ = sum_p a+_pa a_pb of each cluster ("Ab" cluster operators;
# S+ is particle-number conserving on every cluster, so no fermionic sign) and writes, with (I, J) the roots:
#   e (R,), s2 (R,)                    energies (with h0) and <S^2>
#   dsf (R, R, n, n)                  <I| E_pq |J>             (aa + bb, M_S = 0 components)
#   tz  (R, R, n, n)                  <I| aa - bb |J>
#   x   (R, R, n, n)                  <I, M+1| a+_pa a_qb |J, M>   (M = M_S of the states: 0, or 1/2 for odd electrons)
#   splus_norm2 (R,)                  |S+ psi_I|^2 / S(S+1): 1 when the cluster bases hold the spin partners
#   s2mat (R, R)                      <I|S^2|J> = <S+ I|S+ J>; x_scale (R,): the 1/sqrt(S(S+1)) applied to x
#                                     (tpsci_si_soc.py rotates near-degenerate spin-mixed roots into spin eigenstates)
using TPSChem
using TPSChem.QCBase
using TPSChem.InCoreIntegrals
using TPSChem.RDM
using NPZ
using JLD2
using Printf
using LinearAlgebra
using StaticArrays
using OrderedCollections

include(joinpath(@__DIR__, "tpsci_soc_tools.jl"))

intsfile, src = ARGS[1], ARGS[2]
outfile = src == "full" ? ARGS[4] : ARGS[3]
d = npzread(intsfile)
ints = InCoreInts(first(d["h0"]), d["h1"], d["h2"])
nclus = maximum(d["cluster_index"])
clusters = [MOCluster(i, findall(==(i), d["cluster_index"])) for i in 1:nclus]
init_fspace = FockConfig([Tuple(d["fspace"][i, :]) for i in 1:nclus])
d1 = RDM1(d["rdm1a"], d["rdm1b"])

if src == "full"
    nroots = parse(Int, ARGS[3])
    deltas = [sum(length(c) for c in clusters) for c in clusters]
    cluster_bases = TPSChem.compute_cluster_eigenbasis_spin(ints, clusters, d1, deltas, init_fspace, max_roots=100000,
                                                            verbose=0)
    na = sum(f[1] for f in init_fspace.config); nb = sum(f[2] for f in init_fspace.config)
    psi = TPSChem.TPSCIstate(clusters; R=nroots)
    TPSChem.expand_to_full_space!(psi, cluster_bases, na, nb)
    clustered_ham = TPSChem.extract_ClusteredTerms(ints, clusters)
    cluster_ops = TPSChem.compute_cluster_ops(cluster_bases, ints)
    TPSChem.add_cmf_operators!(cluster_ops, cluster_bases, ints, d1.a, d1.b)
    @printf(" full space: %d configurations\n", length(psi))
    # random start (orthonormalized) so that all symmetries are reached
    v = randn(length(psi), nroots); v = Matrix(qr(v).Q)
    TPSChem.set_vector!(psi, v)
    e, psi = TPSChem.tps_ci_direct(psi, cluster_ops, clustered_ham, conv_thresh=1e-10, max_iter=400)
else
    saved = load(src)
    psi = saved["v0a"]
    e = saved["e0a"]
    b = load(joinpath(dirname(src), "cluster_bases.jld2"))
    cluster_bases = b["cluster_bases"]
    t = @elapsed cluster_ops = compute_cluster_ops_1body(cluster_bases)   # one-body operators only (memory)
    @printf(" %d roots, %d configurations; cluster operators %.1f s\n", length(e), length(psi), t); flush(stdout)
end
R = length(e)
S2op = TPSChem.extract_S2(clusters)
t = @elapsed s2raw = (src != "full" && haskey(saved, "s2")) ? saved["s2"] :
                      TPSChem.compute_expectation_value_parallel(psi, cluster_ops, S2op)
@printf(" <S^2> (%.1f s)\n", t); flush(stdout)
s2 = real.(ndims(s2raw) == 2 ? diag(s2raw) : vec(s2raw))
S = [(-1 + sqrt(1 + 4 * max(x, 0))) / 2 for x in s2]
@printf(" roots: E %s\n <S^2> %s\n", round.(collect(e) .+ ints.h0, digits=8), round.(s2, digits=5)); flush(stdout)

t = @elapsed psi1 = splus(psi, cluster_ops)
# normalize the M_S = 1 components; S = 0 roots: zero
c1 = TPSChem.get_vector(psi1)
norm2 = [sum(abs2, c1[:, r]) for r in 1:R]
Mz = ms2_of(psi) / 2      # M_S of the states (0 for the dimer, 1/2 for the Cr-Ga fragment)
s2mat = c1' * c1 + Mz * (Mz + 1) * I   # <psi_k|S^2|psi_l>: spin contamination between roots
nn = [S[r] * (S[r] + 1) - Mz * (Mz + 1) for r in 1:R]   # |S+ |S, M>|^2
scale = [nn[r] > 0.25 ? 1 / sqrt(nn[r]) : 0.0 for r in 1:R]
TPSChem.set_vector!(psi1, c1 .* scale')
nrm = [nn[r] > 0.25 ? norm2[r] / nn[r] : 0.0 for r in 1:R]
@printf(" S+ psi: %d configurations (%.1f s); |S+ psi|^2 / S(S+1) = %s\n", length(psi1), t, round.(nrm, digits=8)); flush(stdout)

t = @elapsed (gaa, gbb) = TPSChem.compute_1rdm_threaded(psi, psi, cluster_ops)
@printf(" transition 1RDMs M_S = 0 (%.1f s)\n", t); flush(stdout)
t = @elapsed (gab, _) = TPSChem.compute_1rdm_sf_threaded(psi1, psi, cluster_ops)
@printf(" spin-flip transition 1RDMs M_S = 1 <- 0 (%.1f s)\n", t)
perm(g) = permutedims(g, (3, 4, 1, 2))
npzwrite(outfile, Dict("e" => collect(e) .+ ints.h0, "s2" => s2, "dsf" => perm(gaa .+ gbb), "tz" => perm(gaa .- gbb),
                       "x" => perm(gab), "splus_norm2" => nrm, "s2mat" => s2mat, "x_scale" => scale, "ms2" => [ms2_of(psi)]))
@printf(" wrote %s\n", outfile)
@printf(" peak memory %.2f GB\n", Sys.maxrss() / 2^30)
