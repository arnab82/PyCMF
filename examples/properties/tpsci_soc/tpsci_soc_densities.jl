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
#   x   (R, R, n, n)                  <I, M_S=1| a+_pa a_qb |J, M_S=0>
#   splus_norm2 (R,)                  |S+ psi_I|^2 / S(S+1): 1 when the cluster bases hold the spin partners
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

"""S+ psi with the cluster operators; roots with S = 0 give zero vectors."""
function splus(psi::TPSChem.TPSCIstate{T,N,R}, cluster_ops) where {T,N,R}
    out = TPSChem.TPSCIstate(psi.clusters; T=T, R=R)
    sp = [Dict{Any,Matrix{T}}() for i in 1:N]
    for (fock, configs) in psi.data
        for ci in psi.clusters
            i = ci.idx
            na, nb = fock[i]
            nb >= 1 && na < length(ci) || continue
            fnew = (Int16(na + 1), Int16(nb - 1))
            ftrans = (fnew, (Int16(na), Int16(nb)))
            haskey(cluster_ops[i], "Ab") && haskey(cluster_ops[i]["Ab"], ftrans) || continue
            if !haskey(sp[i], ftrans)
                Ab = cluster_ops[i]["Ab"][ftrans]
                ns, nt = size(Ab, ndims(Ab) - 1), size(Ab, ndims(Ab))
                Ab4 = reshape(Ab, length(ci), length(ci), ns, nt)
                sp[i][ftrans] = sum(Ab4[p, p, :, :] for p in 1:length(ci))
            end
            S = sp[i][ftrans]
            fock_new = TPSChem.replace(fock, [i], [fnew])
            haskey(out.data, fock_new) || (out.data[fock_new] = OrderedDict{TPSChem.ClusterConfig{N},MVector{R,T}}())
            dst = out.data[fock_new]
            for (config, coeff) in configs
                t = config[i]
                for s in 1:size(S, 1)
                    v = S[s, t]
                    abs(v) > 1e-14 || continue
                    cnew = TPSChem.replace(config, [i], [s])
                    if haskey(dst, cnew)
                        dst[cnew] .+= v .* coeff
                    else
                        dst[cnew] = MVector{R,T}(v .* coeff)
                    end
                end
            end
        end
    end
    return out
end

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
    t = @elapsed cluster_ops = TPSChem.compute_cluster_ops(cluster_bases, ints)
    TPSChem.add_cmf_operators!(cluster_ops, cluster_bases, ints, d1.a, d1.b)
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
scale = [S[r] > 0.5 ? 1 / sqrt(S[r] * (S[r] + 1)) : 0.0 for r in 1:R]
TPSChem.set_vector!(psi1, c1 .* scale')
nrm = [S[r] > 0.5 ? norm2[r] / (S[r] * (S[r] + 1)) : 0.0 for r in 1:R]
@printf(" S+ psi: %d configurations (%.1f s); |S+ psi|^2 / S(S+1) = %s\n", length(psi1), t, round.(nrm, digits=8)); flush(stdout)

t = @elapsed (gaa, gbb) = TPSChem.compute_1rdm_threaded(psi, psi, cluster_ops)
@printf(" transition 1RDMs M_S = 0 (%.1f s)\n", t); flush(stdout)
t = @elapsed (gab, _) = TPSChem.compute_1rdm_sf_threaded(psi1, psi, cluster_ops)
@printf(" spin-flip transition 1RDMs M_S = 1 <- 0 (%.1f s)\n", t)
perm(g) = permutedims(g, (3, 4, 1, 2))
npzwrite(outfile, Dict("e" => collect(e) .+ ints.h0, "s2" => s2, "dsf" => perm(gaa .+ gbb), "tz" => perm(gaa .- gbb),
                       "x" => perm(gab), "splus_norm2" => nrm))
@printf(" wrote %s\n", outfile)
