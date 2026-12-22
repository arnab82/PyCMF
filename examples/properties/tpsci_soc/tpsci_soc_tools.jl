# Shared helpers for the TPSCI SI-SOC scripts (tpsci_soc_densities.jl, tpsci_s2_matrix.jl).
using TPSChem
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

"""2 M_S of a TPSCI state (all its Fock sectors share it)."""
ms2_of(psi) = (f = first(keys(psi.data)); Int(sum(x[1] - x[2] for x in f.config)))

"""<psi_k| S^2 |psi_l> (= <S+ psi_k | S+ psi_l> + M(M+1), since S^2 = S- S+ + S_z^2 + S_z) and the raw S+ psi."""
function s2_matrix(psi::TPSChem.TPSCIstate{T,N,R}, cluster_ops) where {T,N,R}
    psi1 = splus(psi, cluster_ops)
    c1 = TPSChem.get_vector(psi1)
    m = ms2_of(psi) / 2
    return c1' * c1 + m * (m + 1) * I, psi1
end

"""
Cluster operators for transition 1RDMs and S+ only (A, a, B, b, Aa, Bb, Ab, Ba; the keys compute_1rdm_threaded,
compute_1rdm_sf_threaded and splus use), in the (pq.., I, J) layout of TPSChem.compute_cluster_ops. The 2- and 3-body
operators the Hamiltonian needs (AAa, ABa, ...: norb^3 x states^2 per Fock transition) are not built, which is
most of the memory of compute_cluster_ops for large cluster bases.
"""
function compute_cluster_ops_1body(cluster_bases, ::Type{T}=Float64) where {T}
    out = Vector{TPSChem.ClusterOps{T}}(undef, length(cluster_bases))
    for cb in cluster_bases
        ci = cb.cluster
        ops = TPSChem.ClusterOps(ci, T=T)
        ops["A"], ops["a"] = TPSChem.tdm_A(cb, "alpha")
        ops["B"], ops["b"] = TPSChem.tdm_A(cb, "beta")
        ops["Aa"] = TPSChem.tdm_Aa(cb, "alpha")
        ops["Bb"] = TPSChem.tdm_Aa(cb, "beta")
        ops["Ab"], ops["Ba"] = TPSChem.tdm_Ab(cb)
        for opstring in collect(keys(ops))
            for ftrans in collect(keys(ops[opstring]))
                data = ops[opstring][ftrans]
                ops[opstring][ftrans] = copy(reshape(data, (prod(size(data)[1:end-2]), size(data, ndims(data) - 1),
                                                            size(data, ndims(data)))))
            end
        end
        out[ci.idx] = ops
        GC.gc(false)
    end
    return out
end
