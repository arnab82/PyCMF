# PT1-cMF of the (32e, 38o) Cr2 problem in the basis of the M lowest cluster states per Fock sector, with the full
# spin-free RDMs of psi0 + psi1 for each spin state, in the format of tpsci_m.jl, so that tpsci_pdft.py gives
# PT1-cMF-PDFT J as a function of M. (pycmf.pt2.qdpt2 works with all determinants of each cluster: it is the
# M -> infinity limit of this.)
#
#   julia --project=/path/to/TPSChem.jl -t auto tps_pt1_m.jl svp/cmf_32e38o.npz svp/PT1_M50
#
# psi0: the lowest TPSPT1_NROOTS (4: S = 0..3) states of the spin-complete reference space (cluster ground states in
# the reference Fock sector and its spin-flip partners); psi1: their first-order corrections with the cMF H0, in the
# first-order interacting space of TPSChem with the reference space projected out (as tps_pt1_cluster_rdms.jl).
#
# Settings (environment variables): TPSPT1_M (50), TPSPT1_DELTA (3, as tpsci_m.jl), TPSPT1_THRESH_FOI (1e-5),
# TPSPT1_NBODY (4), TPSPT1_NROOTS (4), TPSPT1_SHIFT (0, level shift of the denominators), TPSPT1_BASES (cluster_bases.jld2
# of a tpsci_m.jl or tpsci_excited.jl run with the same M and delta: reused instead of rediagonalizing the clusters),
# TPSPT1_NEXC (0; > 0: excited states, reference space = spin-coupled sectors x products of the lowest NEXC states of
# the metal clusters, e.g. the ligand-field states of Cr), TPSPT1_MS (2M_S; default 0 or 1/2).
#
# Output in the directory (second argument): rdms_pt1.npz with energies (R,) = E(reference) + h0, e2a (R,) = E2,
# s2 (R,) of psi0 + psi1, dm1 (n, n, R), dm2 (n, n, n, n, R) spin-free of the normalized psi0 + psi1,
# G[p,q,r,s] = <p'q'sr>, M, thresh (= thresh_foi), ncfg (configurations of psi0 + psi1); summary.txt.
# Checkpoints psi1.jld2 and dm2_part_*.jld2 (TPSPT1_RDM_PARTS, 8) let a stopped run continue; they can be deleted
# once rdms_pt1.npz is written.
# In tpsci_pdft.py, j_tpsci_var is then J of the reference space and j_tpsci_pt2 J of reference + E2.
using TPSChem
using TPSChem.QCBase
using TPSChem.InCoreIntegrals
using TPSChem.RDM
using NPZ
using JLD2
using Printf
using LinearAlgebra
using StaticArrays
include(joinpath(@__DIR__, "..", "tpsci_rdm_tools.jl"))

infile, outdir = ARGS[1], ARGS[2]
mkpath(outdir)
M = parse(Int, get(ENV, "TPSPT1_M", "50"))
delta = parse(Int, get(ENV, "TPSPT1_DELTA", "3"))
thresh_foi = parse(Float64, get(ENV, "TPSPT1_THRESH_FOI", "1e-5"))
nbody = parse(Int, get(ENV, "TPSPT1_NBODY", "4"))
nroots = parse(Int, get(ENV, "TPSPT1_NROOTS", "4"))
shift = parse(Float64, get(ENV, "TPSPT1_SHIFT", "0.0"))
nexc = parse(Int, get(ENV, "TPSPT1_NEXC", "0"))      # > 0: excited states (ligand-field model space, see below)
ms2_env = get(ENV, "TPSPT1_MS", "")
const CM = 219474.6313705

d = npzread(infile)
ints = InCoreInts(first(d["h0"]), d["h1"], d["h2"])
nclus = maximum(d["cluster_index"])
clusters = [MOCluster(i, findall(==(i), d["cluster_index"])) for i in 1:nclus]
fs = [Tuple(d["fspace"][i, :]) for i in 1:nclus]
metals = [i for i in 1:nclus if fs[i][1] != fs[i][2]]
# total M_S: TPSPT1_MS (2M_S), default the lowest (0 or 1/2), by spin flips on the metal clusters (as tpsci_excited.jl)
ms2 = isempty(ms2_env) ? mod(sum(f[1] - f[2] for f in fs), 2) : parse(Int, ms2_env)
let cur = sum(f[1] - f[2] for f in fs)
    while cur != ms2
        if cur > ms2
            k = argmax([i in metals ? fs[i][1] - fs[i][2] : typemin(Int) for i in 1:nclus])
            fs[k] = (fs[k][1] - 1, fs[k][2] + 1); cur -= 2
        else
            k = argmax([i in metals ? fs[i][2] - fs[i][1] : typemin(Int) for i in 1:nclus])
            fs[k] = (fs[k][1] + 1, fs[k][2] - 1); cur += 2
        end
    end
end
init_fspace = FockConfig(fs)
d1 = RDM1(d["rdm1a"], d["rdm1b"])
n = n_orb(ints)
nel = sum(sum(f) for f in init_fspace.config)
@printf(" %d clusters %s, (%de, %do), reference %s\n M = %d, delta = %d, roots = %d, thresh_foi = %.1e, nbody = %d\n",
        nclus, [length(c) for c in clusters], nel, n, init_fspace, M, delta, nroots, thresh_foi, nbody)
flush(stdout)

# TPSPT1_BASES: cluster_bases.jld2 of a tpsci_m.jl run with the same M and delta, to skip the cluster diagonalizations
bases_file = get(ENV, "TPSPT1_BASES", "")
if !isempty(bases_file) && isfile(bases_file) && load(bases_file, "M") == M && load(bases_file, "delta") == delta
    cluster_bases = load(bases_file, "cluster_bases")
    @printf(" cluster bases from %s\n", bases_file)
else
    @time cluster_bases = TPSChem.compute_cluster_eigenbasis_spin(ints, clusters, d1, [delta for i in 1:nclus],
                                                                  init_fspace, max_roots=M, verbose=0)
end
clustered_ham = TPSChem.extract_ClusteredTerms(ints, clusters)
@time cluster_ops = TPSChem.compute_cluster_ops(cluster_bases, ints)
TPSChem.add_cmf_operators!(cluster_ops, cluster_bases, ints, d1.a, d1.b)
offsets = cumsum([0; [length(c) for c in clusters[1:end-1]]])
flush(stdout)

"""J of H = -2J S_A.S_B from E(S) = E0 - J S(S+1), S from <S^2> (lowest root of each S)"""
function fit_j(e, s2)
    S = round.(Int, (sqrt.(1 .+ 4 .* max.(s2, 0)) .- 1) ./ 2)
    levels = Dict{Int,Float64}()
    for (ei, si) in zip(e, S)
        levels[si] = min(get(levels, si, Inf), ei)
    end
    ss = sort(collect(keys(levels)))
    length(ss) < 2 && return NaN
    A = hcat(ones(length(ss)), -[s * (s + 1) for s in ss])
    return (A \ [levels[s] for s in ss])[2] * CM
end
diagvals(x) = [y isa Number ? y : 0.0 for y in (x isa AbstractMatrix ? diag(x) : x)]

# checkpoints, so that a run stopped by a time limit continues: psi1.jld2 (psi0 + psi1 and its energies), then the
# inter-cluster 2RDM in TPSPT1_RDM_PARTS parts (8) of the cluster combinations, dm2_part_k_of_K.jld2
ckpt = joinpath(outdir, "psi1.jld2")
rdm_parts = parse(Int, get(ENV, "TPSPT1_RDM_PARTS", "8"))
if isfile(ckpt)
    psi, e_ref, e2, s2, s2_0, nfois, nrm = (load(ckpt, k) for k in ("psi", "e_ref", "e2", "s2", "s2_0", "nfois", "nrm"))
    @printf(" psi0 + psi1 from %s\n", ckpt)
else
# reference space and psi0
ref = TPSChem.TPSCIstate(clusters, init_fspace, R=nroots)
ref = TPSChem.add_spin_focksectors(ref)
if nexc > 0
    # ligand-field model space: in each spin-coupled sector (bridges in their reference sector) the products of the
    # lowest nexc states of the metal clusters; psi0 = the lowest roots there, psi1 of each root as below
    for fock in collect(keys(ref.data))
        all(fock[k] == init_fspace[k] for k in 1:nclus if !(k in metals)) || continue
        for idx in Iterators.product([1:min(nexc, size(cluster_bases[m].basis[fock[m]], 2)) for m in metals]...)
            conf = ones(Int, nclus)
            conf[metals] .= collect(idx)
            ref.data[fock][TPSChem.ClusterConfig(conf)] = zeros(MVector{nroots,Float64})
        end
    end
end
TPSChem.eye!(ref)
e_ref, psi0 = TPSChem.tps_ci_direct(ref, cluster_ops, clustered_ham)
S2op = TPSChem.extract_S2(clusters)
s2_0 = diagvals(TPSChem.compute_expectation_value_parallel(psi0, cluster_ops, S2op))
@printf(" reference space: %d configurations, E %s, <S^2> %s\n", length(psi0), round.(collect(e_ref) .+ ints.h0, digits=8),
        round.(s2_0, digits=3))

# psi1 = sum_k |k> <k|H|psi0> / (E0 - E0_k), k in the first-order interacting space outside the reference space
@time sig = TPSChem.open_matvec_thread(psi0, cluster_ops, clustered_ham, nbody=nbody, thresh=thresh_foi)
TPSChem.project_out!(sig, ref)
clustered_ham_0 = TPSChem.extract_1body_operator(clustered_ham, op_string="Hcmf")
@time Hd = TPSChem.compute_diagonal(sig, cluster_ops, clustered_ham_0)
E0s = diagvals(TPSChem.compute_expectation_value_parallel(psi0, cluster_ops, clustered_ham_0))
SV = TPSChem.get_vector(sig)
V1 = zeros(size(SV))
e2 = zeros(nroots)
for r in 1:nroots
    den = E0s[r] .- Hd .- shift
    small = abs.(den) .< 1e-6
    V1[:, r] .= ifelse.(small, 0.0, SV[:, r] ./ ifelse.(small, 1.0, den))
    e2[r] = sum(SV[:, r] .* V1[:, r])
    any(small) && @printf(" root %d: %d first-order configurations within 1e-6 Eh of E0 skipped\n", r, count(small))
end
psi = deepcopy(sig)
TPSChem.set_vector!(psi, V1)
nfois = length(psi)
TPSChem.add!(psi, psi0)
nrm = TPSChem.norm(psi)
for r in 1:nroots
    TPSChem.scale!(psi, 1 / nrm[r], root=r)
end
s2 = diagvals(TPSChem.compute_expectation_value_parallel(psi, cluster_ops, S2op))
jldsave(ckpt; psi, e_ref=collect(e_ref), e2, s2, s2_0, nfois, nrm=collect(nrm))
end
j_ref, j_pt2 = fit_j(collect(e_ref), s2_0), fit_j(collect(e_ref) .+ e2, s2_0)
@printf(" first-order space: %d configurations; E2 %s; |psi0 + psi1| %s; <S^2> %s\n J(reference) = %.2f, J(reference + E2) = %.2f cm-1\n",
        nfois, round.(e2, digits=8), round.(collect(nrm[1:nroots]), digits=5), round.(s2, digits=3), j_ref, j_pt2)
flush(stdout)

ncombos = nclus^4 - nclus      # combinations of four clusters, not all the same (as intercluster_2rdm)
dm2 = nothing
for k in 1:rdm_parts
    global dm2
    f = joinpath(outdir, @sprintf("dm2_part_%d_of_%d.jld2", k, rdm_parts))
    if isfile(f)
        part = load(f, "dm2")
        @printf(" inter-cluster 2RDM part %d/%d from %s\n", k, rdm_parts, f)
    else
        @printf(" inter-cluster 2RDM part %d/%d\n", k, rdm_parts)
        @time part = intercluster_2rdm(psi, cluster_ops, offsets, subset=k:rdm_parts:ncombos)
        jldsave(f; dm2=part)
    end
    dm2 = dm2 === nothing ? part : dm2 .+ part
    flush(stdout)
end
@time oncluster_2rdm!(dm2, psi, cluster_bases, offsets)
dm1 = cat([sum(dm2[:, q, :, q, r] for q in 1:n) / (nel - 1) for r in 1:nroots]..., dims=3)
e_rdm = [ints.h0 + sum(ints.h1 .* dm1[:, :, r]) + 0.5 * sum(ints.h2 .* permutedims(dm2[:, :, :, :, r], (1, 3, 2, 4)))
         for r in 1:nroots]
for r in 1:nroots
    # <psi0 + psi1|H|psi0 + psi1> / norm: not E(ref) + E2 (that is the Hylleraas-free second-order energy)
    @printf("   root %d  E(ref) = %.10f  E(ref)+E2 = %.10f  <H>(psi0 + psi1) = %.10f  Tr(dm1) = %.6f\n", r,
            e_ref[r] + ints.h0, e_ref[r] + e2[r] + ints.h0, e_rdm[r], tr(dm1[:, :, r]))
end
@printf(" J(<H> of psi0 + psi1) = %.2f cm-1\n", fit_j(e_rdm, s2_0))
if get(ENV, "TPSPT1_CHECK", "0") == "1"           # <H> straight from TPSChem: checks the RDMs (one more sigma build)
    e_chk = diagvals(TPSChem.compute_expectation_value_parallel(psi, cluster_ops, clustered_ham)) .+ ints.h0
    @printf(" check: max |E(RDMs) - <H>(TPSChem)| = %.2e\n", maximum(abs.(e_rdm .- e_chk)))
end
npzwrite(joinpath(outdir, "rdms_pt1.npz"), Dict("energies" => collect(e_ref) .+ ints.h0, "e2a" => e2, "s2" => s2,
                                                "dm1" => dm1, "dm2" => dm2, "thresh" => [thresh_foi], "M" => [M],
                                                "ncfg" => [length(psi)], "e_rdm" => e_rdm))
open(joinpath(outdir, "summary.txt"), "a") do f
    @printf(f, "PT1 M %d delta %d thresh_foi %.1e nfois %d Eref %s E2 %s Erdm %s Jref %.3f Jpt2 %.3f Jrdm %.3f\n", M,
            delta, thresh_foi, nfois, join(@sprintf("%.10f", x + ints.h0) for x in e_ref), join(@sprintf("%.10f", x) for x in e2),
            join(@sprintf("%.10f", x) for x in e_rdm), j_ref, j_pt2, fit_j(e_rdm, s2_0))
end
@printf(" wrote %s\n", joinpath(outdir, "rdms_pt1.npz"))
