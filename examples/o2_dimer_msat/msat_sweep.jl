# (O2)2 M-saturation test, step 2: for each M, the full tensor-product-state CI in the cluster basis truncated to M
# states per electron-count sector (all Ms components of each kept multiplet), for the lowest S = 0, 1, 2 states, and
# their spin-free 1- and 2-RDMs for PDFT. No configuration selection: the truncation to M is the only approximation,
# and at full M (36 for the pi clusters of (O2)2: 4 electrons in 4 orbitals) TPS-CI equals CASCI in the same orbitals.
#
#   julia --project=/path/to/TPSChem.jl -t auto msat_sweep.jl cmf.npz outdir [Mmin Mmax]
#
# Writes outdir/M<M>.npz: energies (3,) with h0 for S = 0, 1, 2 (lowest root of the Ms = S sector with <S^2> = S(S+1)), s2 (3,), dim (3,)
# number of TPS configurations, dm1 (n, n, 3), dm2 (n, n, n, n, 3) in the TPSChem convention G[p,q,r,s] = <p'q'sr>,
# and the energy from the RDMs (e_rdm) as a check. Environment: MSAT_DELTA (default: all electron counts).
using TPSChem
using TPSChem.QCBase
using TPSChem.InCoreIntegrals
using TPSChem.RDM
using NPZ
using Printf
using LinearAlgebra
include(joinpath(@__DIR__, "..", "tpsci_rdm_tools.jl"))

infile, outdir = ARGS[1], ARGS[2]
Mmin = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 1
Mmax = length(ARGS) > 3 ? parse(Int, ARGS[4]) : 36
mkpath(outdir)

d = npzread(infile)
ints = InCoreInts(first(d["h0"]), d["h1"], d["h2"])
nclus = maximum(d["cluster_index"])
clusters = [MOCluster(i, findall(==(i), d["cluster_index"])) for i in 1:nclus]
ref = [Tuple(d["fspace"][i, :]) for i in 1:nclus]
d1 = RDM1(d["rdm1a"], d["rdm1b"])
n = n_orb(ints)
nel = sum(sum(f) for f in ref)
delta = haskey(ENV, "MSAT_DELTA") ? fill(parse(Int, ENV["MSAT_DELTA"]), nclus) : [2 * length(c) for c in clusters]
@printf(" %d clusters %s, (%de, %do), reference %s, delta %s\n", nclus, [length(c) for c in clusters], nel, n, ref, delta)

# Ms = S sectors: start from the high-spin reference (each O2 Ms = 1) and flip the pi cluster of the second O2 (the
# last cluster)
function fock_for_spin(S)
    f = collect(ref)
    na, nb = f[end]
    k = 2 - S                                    # electrons of that cluster moved from alpha to beta
    f[end] = (na - k, nb + k)
    return FockConfig(f)
end

clustered_ham = TPSChem.extract_ClusteredTerms(ints, clusters)
offsets = cumsum([0; [length(c) for c in clusters[1:end-1]]])
S2op = TPSChem.extract_S2(clusters)
for M in Mmin:Mmax
    t0 = time()
    bases = TPSChem.compute_cluster_eigenbasis_spin(ints, clusters, d1, delta, FockConfig(ref), max_roots=M, verbose=0)
    ops = TPSChem.compute_cluster_ops(bases, ints)
    TPSChem.add_cmf_operators!(ops, bases, ints, d1.a, d1.b)
    E, S2, dims = zeros(3), zeros(3), zeros(Int, 3)
    D = zeros(n, n, 3); G = zeros(n, n, n, n, 3); Erdm = zeros(3)
    for S in 0:2
        f = fock_for_spin(S)
        na, nb = sum(x[1] for x in f.config), sum(x[2] for x in f.config)
        R = 3 - S                                    # Ms = S holds S, S+1, ..., 2: take the root with <S^2> = S(S+1)
        ci = TPSChem.TPSCIstate(clusters, f, R=R)
        TPSChem.expand_to_full_space!(ci, bases, na, nb)
        dims[S+1] = length(ci)
        R = min(R, length(ci))
        R < 3 - S && (ci = TPSChem.TPSCIstate(ci, R=R))
        TPSChem.eye!(ci)
        e, v = TPSChem.tps_ci_direct(ci, ops, clustered_ham, conv_thresh=1e-13, max_iter=500, max_ss_vecs=40)
        s2 = TPSChem.compute_expectation_value_parallel(v, ops, S2op)
        s2 = s2 isa AbstractMatrix ? diag(s2) : (s2 isa Number ? [s2] : collect(s2))
        r = argmin(abs.(s2 .- S * (S + 1)))
        E[S+1], S2[S+1] = e[r] + ints.h0, s2[r]
        g = intercluster_2rdm(v, ops, offsets, progress=false, pairs=[(r, r)])
        oncluster_2rdm!(g, v, bases, offsets, progress=false, pairs=[(r, r)])
        G[:, :, :, :, S+1] .= g[:, :, :, :, 1]
        D[:, :, S+1] .= sum(G[:, q, :, q, S+1] for q in 1:n) ./ (nel - 1)
        Erdm[S+1] = ints.h0 + sum(ints.h1 .* D[:, :, S+1]) + 0.5 * sum(ints.h2 .* permutedims(G[:, :, :, :, S+1], (1, 3, 2, 4)))
    end
    j = (E[1] - E[2]) * 219474.6313705 / 2          # from the S = 0 / 1 gap, for the log only
    @printf(" M = %3d  dims %s  E %s  <S^2> %s  |E - E(RDM)| %.1e  J(0-1 gap) %.4f cm-1  (%.0f s)\n", M, dims,
            [@sprintf("%.10f", x) for x in E], [@sprintf("%.4f", x) for x in S2], maximum(abs.(E .- Erdm)), j, time() - t0)
    flush(stdout)
    npzwrite(joinpath(outdir, @sprintf("M%03d.npz", M)), Dict("energies" => E, "s2" => S2, "dim" => dims,
                                                             "dm1" => D, "dm2" => G, "e_rdm" => Erdm, "M" => [M]))
end
