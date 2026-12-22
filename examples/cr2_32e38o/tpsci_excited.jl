# Excited-state TPSCI of the (32e, 38o) Cr2 problem (properties study, phase 2): ligand-field, spin-flip and
# charge-transfer pair states for the SI-SOC.
#
#   julia --project=/path/to/TPSChem.jl -t 4 tpsci_excited.jl svp/cmf_32e38o.npz svp/EXC_M25_R24
#
# Differences from tpsci_m.jl (ground ladder, 4 roots):
# - cluster bases built per M_s sector and spin complete (spin_complete_basis): each sector solves for its own lowest
#   states of S = M_s (M of them, TPSCI_M_HI for spins above the cluster's reference spin) and all are lowered into
#   the other M_s sectors, so a Cr cluster has M quartets (4A2, 4T2, 4T1, ...) and M doublets in every sector, not only
#   the S+ images of the lowest-|M_s| sector (compute_cluster_eigenbasis_spin: M = 10 gives two quartets);
# - start space in Fock space: the spin-coupled sectors of the reference, plus all one-electron transfers between
#   clusters (Cr-O, O-Cr, Cr-Cr; alpha and beta) from each of them; the spin-coupled sectors are filled with the
#   products of the lowest TPSCI_NEXC states of the two Cr clusters (bridges in their ground states), the transfer
#   sectors with the cluster ground states;
# - total M_S selectable (TPSCI_MS = 2 M_S, default 0): M_S = 1 runs give the M_S = 1 components directly.
#
# Settings: TPSCI_M (25), TPSCI_DELTA (3), TPSCI_NROOTS (24), TPSCI_NEXC (10), TPSCI_CT (1: add the transfer
# sectors), TPSCI_MS (2M_S, default 0 or 1), TPSCI_THRESHS (1e-3), TPSCI_MAX_MEM_CI (8 GB), TPSCI_PT2 (0), TPSCI_RDMS
# (0; 1: rdms_tNN.npz with the spin-free RDMs of every root, as tpsci_m.jl, for tpsci_pdft.py --all-roots).
# Output: cluster_bases.jld2 (reused on restart), tpsci_tNN.jld2 (v0a, e0a, e2a, s2: checkpoint per threshold),
# summary.txt (energies above the lowest root in cm-1 and <S^2> of every root).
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
include(joinpath(@__DIR__, "..", "tpsci_rdm_tools.jl"))

"""
Cluster basis built M_s sector by M_s sector and spin complete: for each electron count n (reference +- delta), go
from the highest M_s sector down; in each, solve for the lowest states, keep the new highest-weight ones (S = M_s:
up to `nkeep` if S <= the reference spin + 1/2 (high-spin charge-transfer states, e.g. Cr(II) S = 2, carry the kinetic exchange), else `nkeep_hi`), and lower them with S- into every M_s sector
down to -S. Every sector then holds its own lowest states of each kept spin and all their spin partners, so S+-
map the basis into itself (TPSCI spin completeness, S+ psi for SI-SOC).
"""
function spin_complete_basis(ints, ci, rdm1, ref, delta, nkeep, nkeep_hi)
    ints_i = TPSChem.subset(ints, ci, rdm1)
    no = length(ci)
    sref = abs(ref[1] - ref[2]) / 2
    basis = TPSChem.ClusterBasis(ci, T=Float64)
    vecs = Dict{Tuple{Int,Int},Matrix{Float64}}()
    n0 = ref[1] + ref[2]
    for n in max(0, n0 - delta):min(2 * no, n0 + delta)
        for na in min(n, no):-1:cld(n, 2)
            nb = n - na
            nb <= no || continue
            m = (na - nb) / 2
            ans = TPSChem.FCIAnsatz(no, na, nb)
            have = haskey(vecs, (na, nb)) ? size(vecs[(na, nb)], 2) : 0
            keep = m <= sref + 0.5 + 1e-9 ? nkeep : nkeep_hi   # charge transfer changes the spin by 1/2
            nr = min(ans.dim, have + keep + 5)
            if ans.dim < 500 || nr == ans.dim
                F = eigen(Symmetric(TPSChem.build_H_matrix(ints_i, ans)))
                sol = TPSChem.Solution(ans, F.values[1:nr], Matrix(F.vectors[:, 1:nr]))
            else
                sol = TPSChem.solve(ints_i, ans, TPSChem.SolverSettings(nroots=nr, package="arpack"))
            end
            s2 = TPSChem.compute_s2(sol)
            idx = [r for r in 1:length(s2) if abs(s2[r] - m * (m + 1)) < 1e-4][1:min(keep, count(r -> abs(s2[r] - m * (m + 1)) < 1e-4, 1:length(s2)))]
            isempty(idx) && continue
            v, a = Matrix(sol.vectors[:, idx]), ans
            while true
                sec = (a.na, a.nb)
                vecs[sec] = haskey(vecs, sec) ? hcat(vecs[sec], v) : v
                (a.na - a.nb) / 2 > -m + 1e-9 || break
                v, a = TPSChem.apply_sminus(v, a)
                size(v, 2) == 0 && break
            end
        end
    end
    for (sec, v) in vecs
        ans = TPSChem.FCIAnsatz(no, sec[1], sec[2])
        Hv = Matrix(TPSChem.LinearMap(ints_i, ans) * v)
        e = [dot(v[:, k], Hv[:, k]) for k in 1:size(v, 2)]
        o = sortperm(e)
        ovl = norm(v' * v - I)
        ovl < 1e-8 || @warn "cluster $(ci.idx) sector $sec: basis not orthonormal ($ovl)"
        basis[sec] = TPSChem.Solution(ans, e[o], v[:, o])
    end
    return basis
end

infile, outdir = ARGS[1], ARGS[2]
mkpath(outdir)
M = parse(Int, get(ENV, "TPSCI_M", "25"))
delta = parse(Int, get(ENV, "TPSCI_DELTA", "3"))
nroots = parse(Int, get(ENV, "TPSCI_NROOTS", "24"))
nexc = parse(Int, get(ENV, "TPSCI_NEXC", "10"))
add_ct = get(ENV, "TPSCI_CT", "1") == "1"
ms2_env = get(ENV, "TPSCI_MS", "")
threshs = parse.(Float64, split(get(ENV, "TPSCI_THRESHS", "1e-3"), ","))
max_mem_ci = parse(Float64, get(ENV, "TPSCI_MAX_MEM_CI", "8"))
do_pt2 = get(ENV, "TPSCI_PT2", "0") == "1"
do_rdms = get(ENV, "TPSCI_RDMS", "0") == "1"   # spin-free 1-, 2-RDMs of every root (rdms_tNN.npz, for tpsci_pdft.py)
M_hi = parse(Int, get(ENV, "TPSCI_M_HI", "3"))
const CM = 219474.6313705

d = npzread(infile)
ints = InCoreInts(first(d["h0"]), d["h1"], d["h2"])
nclus = maximum(d["cluster_index"])
clusters = [MOCluster(i, findall(==(i), d["cluster_index"])) for i in 1:nclus]
fs = [Tuple(d["fspace"][i, :]) for i in 1:nclus]
# metal clusters: the open-shell clusters of the reference (Cr A, Cr B in the dimer; the Cr of the Cr-Ga fragment)
metals = [i for i in 1:nclus if fs[i][1] != fs[i][2]]
# target M_S (2M_S = ms2): TPSCI_MS, default the lowest (0 or 1/2), reached by spin flips on the metal clusters
ms2 = isempty(ms2_env) ? mod(sum(f[1] - f[2] for f in fs), 2) : parse(Int, ms2_env)
cur = sum(f[1] - f[2] for f in fs)
while cur != ms2
    global cur
    if cur > ms2
        k = argmax([i in metals ? fs[i][1] - fs[i][2] : typemin(Int) for i in 1:nclus])
        fs[k] = (fs[k][1] - 1, fs[k][2] + 1); cur -= 2
    else
        k = argmax([i in metals ? fs[i][2] - fs[i][1] : typemin(Int) for i in 1:nclus])
        fs[k] = (fs[k][1] + 1, fs[k][2] - 1); cur += 2
    end
end
init_fspace = FockConfig(fs)
rdm1a, rdm1b = d["rdm1a"], d["rdm1b"]
@printf(" %d clusters %s, reference %s (2M_S = %d)\n M = %d per (na,nb) sector, delta = %d, roots = %d, nexc = %d, CT %s, thresholds %s\n",
        nclus, [length(c) for c in clusters], init_fspace, ms2, M, delta, nroots, nexc, add_ct, threshs)
flush(stdout)

bases_file = joinpath(outdir, "cluster_bases.jld2")
saved = isfile(bases_file) ? load(bases_file) : nothing
if saved !== nothing && saved["M"] == M && saved["delta"] == delta && get(saved, "kind", "") == "spin_sector2" && get(saved, "M_hi", -1) == M_hi
    cluster_bases = saved["cluster_bases"]
    @printf(" cluster bases from %s\n", bases_file)
else
    rdm1 = RDM1(rdm1a, rdm1b)
    @time cluster_bases = [spin_complete_basis(ints, ci, rdm1, (Int(d["fspace"][ci.idx, 1]), Int(d["fspace"][ci.idx, 2])),
                                               delta, M, M_hi) for ci in clusters]
    jldsave(bases_file; cluster_bases, clusters, init_fspace, ints, M, delta, kind="spin_sector2", M_hi)
end
for c in 1:2
    @printf(" Cr cluster %d: %d sectors; states in (5,2), (4,3), (3,4), (2,5): %s\n", c, length(cluster_bases[c].basis),
            [haskey(cluster_bases[c].basis, f) ? size(cluster_bases[c].basis[f], 2) : 0 for f in ((5, 2), (4, 3), (3, 4), (2, 5))])
end
clustered_ham = TPSChem.extract_ClusteredTerms(ints, clusters)
@time cluster_ops = TPSChem.compute_cluster_ops(cluster_bases, ints)
TPSChem.add_cmf_operators!(cluster_ops, cluster_bases, ints, rdm1a, rdm1b)
flush(stdout)

# ------------------------------------------------------------------ start space in Fock space
hasbasis(c, f) = haskey(cluster_bases[c].basis, (Int16(f[1]), Int16(f[2])))
nstates(c, f) = size(cluster_bases[c].basis[(Int16(f[1]), Int16(f[2]))], 2)
spin_focks = TPSChem.possible_spin_focksectors(clusters, init_fspace, verbose=0)
focks = OrderedDict{FockConfig{nclus},Symbol}(f => :spin for f in spin_focks)
if add_ct
    for f in spin_focks, i in 1:nclus, j in 1:nclus, s in 1:2
        i == j && continue
        fi, fj = collect(f[i]), collect(f[j])
        fi[s] -= 1; fj[s] += 1
        (minimum(fi) >= 0 && hasbasis(i, fi) && hasbasis(j, fj)) || continue
        g = TPSChem.replace(f, [i, j], [Tuple(fi), Tuple(fj)])
        haskey(focks, g) || (focks[g] = :ct)
    end
end
ci_vector = TPSChem.TPSCIstate(clusters, T=Float64, R=nroots)
for (f, kind) in focks
    all(hasbasis(c, f[c]) for c in 1:nclus) || continue
    TPSChem.add_fockconfig!(ci_vector, f)
    if kind == :spin
        all(f[k] == init_fspace[k] for k in 1:nclus if !(k in metals)) || continue
        for idx in Iterators.product([1:min(nexc, nstates(m, f[m])) for m in metals]...)
            conf = ones(Int, nclus)
            conf[metals] .= collect(idx)
            ci_vector.data[f][TPSChem.ClusterConfig(conf)] = zeros(MVector{nroots,Float64})
        end
    else
        ci_vector.data[f][TPSChem.ClusterConfig(ones(Int, nclus))] = zeros(MVector{nroots,Float64})
    end
end
@printf(" start space: %d Fock sectors (%d spin-coupled, %d one-electron transfers), %d configurations\n",
        length(ci_vector.data), count(==(:spin), values(focks)), count(==(:ct), values(focks)), length(ci_vector))
flush(stdout)
TPSChem.eye!(ci_vector)
@time eci, v0a = TPSChem.tps_ci_direct(ci_vector, cluster_ops, clustered_ham, conv_thresh=1e-6, max_iter=300)

S2op = TPSChem.extract_S2(clusters)
summary = open(joinpath(outdir, "summary.txt"), "a")
@printf(summary, "# M = %d (per sector), delta = %d, roots %d, nexc %d, CT %s, 2M_S %d\n", M, delta, nroots, nexc,
        add_ct, ms2)
for (k, thr) in enumerate(threshs)
    global v0a
    tag = @sprintf("t%02d", k - 1)
    fullfile = joinpath(outdir, "tpsci_$tag.jld2")
    if isfile(fullfile)
        f = load(fullfile)
        v0a, e0a, e2a, s2 = f["v0a"], f["e0a"], f["e2a"], f["s2"]
        @printf(" threshold %.1e from %s\n", thr, fullfile)
    else
        @time e0a, v0a = TPSChem.tpsci_ci(v0a, cluster_ops, clustered_ham, thresh_cipsi=thr, thresh_spin=thr,
                                          thresh_foi=thr / 10, ci_max_iter=200, ci_lindep_thresh=1e-12,
                                          conv_thresh=1e-6, max_iter=20, nbody=4, max_mem_ci=max_mem_ci)
        s2 = TPSChem.compute_expectation_value_parallel(v0a, cluster_ops, S2op)
        s2 = [x isa Number ? x : 0.0 for x in (s2 isa AbstractMatrix ? diag(s2) : s2)]
        e2a = do_pt2 ? TPSChem.compute_pt2_energy(v0a, cluster_ops, clustered_ham) : zeros(nroots)
        jldsave(fullfile; v0a, e0a, e2a, s2, thresh=thr, M, delta, ms2)
    end
    e = collect(e0a)
    @printf(" threshold %.1e: %d configurations\n  root  E - E0 (cm-1)   <S^2>\n", thr, length(v0a))
    for r in 1:nroots
        @printf("  %3d  %12.2f  %8.4f\n", r, (e[r] - minimum(e)) * CM, s2[r])
    end
    @printf(summary, "%s thresh %.1e ncfg %d E0 %.10f dE_cm %s S2 %s E2 %s\n", tag, thr, length(v0a),
            minimum(e) + ints.h0, join(@sprintf("%.3f", (x - minimum(e)) * CM) for x in e),
            join(@sprintf("%.4f", x) for x in s2), join(@sprintf("%.10f", x) for x in e2a))
    flush(summary); flush(stdout)
    if do_rdms && !isfile(joinpath(outdir, "rdms_$tag.npz"))
        offsets = cumsum([0; [length(c) for c in clusters[1:end-1]]])
        n = sum(length(c) for c in clusters)
        nel = sum(sum(f) for f in init_fspace.config)
        @time dm2 = intercluster_2rdm(v0a, cluster_ops, offsets)
        @time oncluster_2rdm!(dm2, v0a, cluster_bases, offsets)
        dm1 = cat([sum(dm2[:, q, :, q, r] for q in 1:n) / (nel - 1) for r in 1:nroots]..., dims=3)
        e_rdm = [ints.h0 + sum(ints.h1 .* dm1[:, :, r]) + 0.5 * sum(ints.h2 .* permutedims(dm2[:, :, :, :, r], (1, 3, 2, 4)))
                 for r in 1:nroots]
        @printf(" RDM energies - TPSCI energies: max %.1e\n", maximum(abs.(e_rdm .- e .- ints.h0)))
        npzwrite(joinpath(outdir, "rdms_$tag.npz"), Dict("energies" => e .+ ints.h0, "e2a" => collect(e2a), "s2" => s2,
                                                         "dm1" => dm1, "dm2" => dm2, "thresh" => [thr], "M" => [M],
                                                         "ncfg" => [length(v0a)]))
        @printf(" wrote %s\n", joinpath(outdir, "rdms_$tag.npz")); flush(stdout)
    end
end
close(summary)
