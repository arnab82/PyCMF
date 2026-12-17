# RDMs of the spin-coupled cMF reference states (S = 0..3): the reference space of tps_pt1_m.jl (cluster ground
# states in the reference Fock sector plus its spin-flip partners), no first-order correction. Written in the
# rdms_tNN.npz format so tpsci_pdft.py gives cMF-PDFT energies, the zero line for "energy relative to cMF".
# usage: julia -t 4 cmf_ref_rdms.jl svp/cmf_32e38o.npz svp/M10/cluster_bases.jld2 svp/CMF_REF
using TPSChem, TPSChem.QCBase, TPSChem.InCoreIntegrals, TPSChem.RDM
using NPZ, JLD2, Printf, LinearAlgebra, StaticArrays
include(joinpath(@__DIR__, "..", "tpsci_rdm_tools.jl"))
infile, bases_file, outdir = ARGS
mkpath(outdir)
d = npzread(infile)
ints = InCoreInts(first(d["h0"]), d["h1"], d["h2"])
nclus = maximum(d["cluster_index"])
clusters = [MOCluster(i, findall(==(i), d["cluster_index"])) for i in 1:nclus]
init_fspace = FockConfig([Tuple(d["fspace"][i, :]) for i in 1:nclus])
d1 = RDM1(d["rdm1a"], d["rdm1b"])
n = n_orb(ints); nel = sum(sum(f) for f in init_fspace.config)
cluster_bases = load(bases_file, "cluster_bases")
clustered_ham = TPSChem.extract_ClusteredTerms(ints, clusters)
@time cluster_ops = TPSChem.compute_cluster_ops(cluster_bases, ints)
TPSChem.add_cmf_operators!(cluster_ops, cluster_bases, ints, d1.a, d1.b)
offsets = cumsum([0; [length(c) for c in clusters[1:end-1]]])
ref = TPSChem.TPSCIstate(clusters, init_fspace, R=4)
ref = TPSChem.add_spin_focksectors(ref)
TPSChem.eye!(ref)
e_ref, psi0 = TPSChem.tps_ci_direct(ref, cluster_ops, clustered_ham)
diagvals(x) = [y isa Number ? y : 0.0 for y in (x isa AbstractMatrix ? diag(x) : x)]
s2 = diagvals(TPSChem.compute_expectation_value_parallel(psi0, cluster_ops, TPSChem.extract_S2(clusters)))
@time dm2 = intercluster_2rdm(psi0, cluster_ops, offsets)
@time oncluster_2rdm!(dm2, psi0, cluster_bases, offsets)
R = size(dm2, 5)
dm1 = cat([sum(dm2[:, q, :, q, r] for q in 1:n) / (nel - 1) for r in 1:R]..., dims=3)
e_rdm = [ints.h0 + sum(ints.h1 .* dm1[:, :, r]) + 0.5 * sum(ints.h2 .* permutedims(dm2[:, :, :, :, r], (1, 3, 2, 4))) for r in 1:R]
for r in 1:R
    @printf(" root %d  E(cMF ref) = %.10f  E(RDMs) = %.10f  <S^2> = %.4f  Tr(dm1) = %.6f\n", r, e_ref[r] + ints.h0, e_rdm[r], s2[r], tr(dm1[:, :, r]))
end
npzwrite(joinpath(outdir, "rdms_cmf.npz"), Dict("energies" => collect(e_ref) .+ ints.h0, "s2" => collect(s2), "dm1" => dm1,
                                               "dm2" => dm2, "M" => [0], "thresh" => [0.0], "ncfg" => [length(psi0)]))
@printf(" wrote %s\n", joinpath(outdir, "rdms_cmf.npz"))
