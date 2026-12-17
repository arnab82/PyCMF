# <I|S^2|J> between the M_S = 0 roots of a saved TPSCI state (= <S+ I|S+ J>), for runs whose densities were written
# before tpsci_soc_densities.jl saved it: tpsci_si_soc.py --s2mat then rotates spin-mixed near-degenerate roots.
#
#   julia --project=$TPSCHEM tpsci_s2_matrix.jl ints.npz RUNDIR/tpsci_t00.jld2 out.npz
using NPZ, JLD2, Printf
using TPSChem.QCBase, TPSChem.InCoreIntegrals, TPSChem.RDM
include(joinpath(@__DIR__, "tpsci_soc_tools.jl"))
d = npzread(ARGS[1])
ints = InCoreInts(first(d["h0"]), d["h1"], d["h2"])
psi = load(ARGS[2], "v0a")
cluster_bases = load(joinpath(dirname(ARGS[2]), "cluster_bases.jld2"), "cluster_bases")
t = @elapsed cluster_ops = compute_cluster_ops_1body(cluster_bases)   # S+ needs the one-body operators only
@printf(" cluster operators %.1f s\n", t); flush(stdout)
s2mat, _ = s2_matrix(psi, cluster_ops)
npzwrite(ARGS[3], Dict("s2mat" => s2mat))
@printf(" <S^2> diagonal %s\n max off-diagonal %.2e\n wrote %s\n", round.(diag(s2mat), digits=4),
        maximum(abs.(s2mat - Diagonal(diag(s2mat)))), ARGS[3])
@printf(" peak memory %.2f GB\n", Sys.maxrss() / 2^30)
