# Root-diagonal RDMs of a TPSCI state with TPSChem.jl, used by tpsci_rdms_from_jld2.jl.
#
# intercluster_2rdm(v, cluster_ops, offsets): the spin-free 2RDM blocks whose four indices are not all on one cluster,
# G[p,q,r,s,root] = <p'q'sr>, for each root (no transition RDMs between roots). It is the loop of TPSChem's
# _accumulate_2rdm_intercluster_full!, with its local operators, signs and canonical operator strings, but
#   - the operator product of a pair of configurations is built once and added to all roots with their weights
#     c_r(bra) c_r(ket), instead of once per pair of roots (R^2 times),
#   - the cluster combinations (p,q,s,r on clusters I,J,K,L) are distributed over the Julia threads, each with its
#     own accumulator,
#   - a progress line is printed after each cluster combination (count, elapsed time, estimated time left).
# oncluster_2rdm!(G, v, cluster_bases, offsets): the blocks with all four indices on one cluster, from the cluster
# density matrices diagonalized into natural cluster states (an FCI 2RDM per natural state).
using TPSChem
using TPSChem.QCBase
using LinearAlgebra
using StaticArrays
using Printf

# leaf: G[root, p, q, r, s] += coeff * w[root], with (p, q, s, r) the orbitals of the roles 1..4 of p'q'sr
function _op_product_rec!(G::Array{T,5}, local_ops, role_lists, norbs, offs, s_active, t_active, role_orbs,
                          coeff::T, w::AbstractVector{T}, k::Int) where T
    if k > length(local_ops)
        p, q, s, r = role_orbs[1], role_orbs[2], role_orbs[3], role_orbs[4]
        @inbounds @simd for root in eachindex(w)
            G[root, p, q, r, s] += coeff * w[root]
        end
        return
    end
    opmat, roles, norb_i, off_i = local_ops[k], role_lists[k], norbs[k], offs[k]
    sk, tk = s_active[k], t_active[k]
    @inbounds for flat in 1:size(opmat, 1)
        opval = opmat[flat, sk, tk]
        iszero(opval) && continue
        x = flat - 1
        for i in eachindex(roles)
            role_orbs[roles[i]] = off_i + (x % norb_i) + 1
            x = div(x, norb_i)
        end
        _op_product_rec!(G, local_ops, role_lists, norbs, offs, s_active, t_active, role_orbs, coeff * opval, w, k + 1)
    end
    return
end

# the contributions of one cluster combination (cp, cq, cs, cr), all spin cases, to G[root, p, q, r, s]
function _combination_2rdm!(G::Array{T,5}, v::TPSChem.TPSCIstate{T,N,R}, cluster_ops, offsets,
                            term_clusters) where {T,N,R}
    roles0 = [1, 2, 3, 4]  # p, q, s, r
    perm, countswap = TPSChem.bubble_sort(term_clusters)
    sorted_clusters = term_clusters[perm]
    perm_sign = isodd(countswap) ? -1 : 1
    w = zeros(T, R)
    role_orbs = zeros(Int, 4)
    for (spin_ops0, fock_deltas0) in TPSChem._TPSCI_2RDM_SPIN_CASES
        spin_ops = collect(spin_ops0)[perm]
        fock_deltas = collect(fock_deltas0)[perm]
        sorted_roles = roles0[perm]
        active_clusters, active_indices, opstrings = MOCluster[], Int[], String[]
        cluster_deltas, role_lists = Tuple{Int,Int}[], Vector{Int}[]
        canonical_sign = 1
        pos = 1
        while pos <= 4
            ci = sorted_clusters[pos]
            opstring, da, db, roles = "", 0, 0, Int[]
            while pos <= 4 && sorted_clusters[pos].idx == ci.idx
                opstring *= spin_ops[pos]
                da += fock_deltas[pos][1]
                db += fock_deltas[pos][2]
                push!(roles, sorted_roles[pos])
                pos += 1
            end
            opstring, roles, local_sign = TPSChem._canonicalize_2rdm_opstring(opstring, roles)
            canonical_sign *= local_sign
            push!(active_clusters, ci); push!(active_indices, ci.idx); push!(opstrings, opstring)
            push!(cluster_deltas, (da, db)); push!(role_lists, roles)
        end
        inactive_indices = [idx for idx in 1:N if !(idx in active_indices)]
        parities = [isodd(length(o)) ? 1 : 0 for o in opstrings]
        norbs = [length(ci) for ci in active_clusters]
        offs = [offsets[ci.idx] for ci in active_clusters]

        for (fock_ket, configs_ket) in v.data
            new_focks = Vector{Tuple{Int,Int}}(undef, length(active_indices))
            valid = true
            for i in eachindex(active_indices)
                ci = active_clusters[i]
                fo = fock_ket[ci.idx]
                fn = (fo[1] + cluster_deltas[i][1], fo[2] + cluster_deltas[i][2])
                if !TPSChem._valid_2rdm_fock(fn, ci)
                    valid = false
                    break
                end
                new_focks[i] = fn
            end
            valid || continue
            fock_bra = TPSChem.replace(fock_ket, active_indices, new_focks)
            haskey(v.data, fock_bra) || continue
            configs_bra = v.data[fock_bra]
            local_ops = TPSChem._lookup_2rdm_local_ops(cluster_ops, active_clusters, opstrings, fock_bra, fock_ket)
            local_ops === nothing && continue

            groups(configs) = begin
                g = Dict{Vector{Int16},Vector{Tuple{Vector{Int16},MVector{R,T}}}}()
                for (config, coeff) in configs
                    push!(get!(g, [config[i] for i in inactive_indices], Tuple{Vector{Int16},MVector{R,T}}[]),
                          ([config[i] for i in active_indices], coeff))
                end
                g
            end
            bra_groups, ket_groups = groups(configs_bra), groups(configs_ket)
            term_sign = convert(T, perm_sign * canonical_sign *
                                   TPSChem._2rdm_state_sign(active_clusters, parities, fock_ket))
            for (key, bra_list) in bra_groups
                haskey(ket_groups, key) || continue
                ket_list = ket_groups[key]
                for (s_active, c_bra) in bra_list, (t_active, c_ket) in ket_list
                    nz = false
                    for r in 1:R
                        w[r] = c_bra[r] * c_ket[r]
                        nz |= !iszero(w[r])
                    end
                    nz || continue
                    _op_product_rec!(G, local_ops, role_lists, norbs, offs, s_active, t_active, role_orbs,
                                     term_sign, w, 1)
                end
            end
        end
    end
    return G
end

# encode the (bra, ket) cluster-state pairs of up to 3 clusters in an Int: pair index < 2^20 each
@inline _enc(acc::Int, p::Int) = (acc << 20) | p

"""
Same contributions as _combination_2rdm!, factorized: for each pair of Fock sectors, the configuration pairs
(weights w_r = c_r(bra) c_r(ket)) are folded into the local operators one cluster at a time, smallest operator first,
    Y_k[p_1..p_{k-1}](f_k, r)        += O_k[f_k, p_k] w_r                       (per configuration pair)
    Y_j[p_1..p_{j-1}](f_j, f_>j, r)  += O_j[f_j, p_j] Y_{j+1}[p_1..p_j](f_>j, r)  (per distinct p_1..p_j)
    block(f_1, f_>1, r)               = sum_p1 O_1[f_1, p_1] Y_2[p_1](f_>1, r)    (one BLAS product)
with p_a = (s_a, t_a) the bra and ket states of active cluster a and f_a the flattened orbital indices of its local
operator; the block is then scattered into G with the roles and signs of TPSChem's assembler. The cost per
configuration pair is n_k R instead of prod_a n_a for each root pair
"""
function _combination_2rdm_fast!(G::Array{T,5}, v::TPSChem.TPSCIstate{T,N,R}, cluster_ops, offsets,
                                 term_clusters; pairs=nothing) where {T,N,R}
    # channels: pairs (I, J) of roots, weight c_I(bra) c_J(ket) -> <I|p'q'sr|J>; default the roots themselves
    prs = pairs === nothing ? [(r, r) for r in 1:R] : pairs
    P = length(prs)
    roles0 = [1, 2, 3, 4]  # p, q, s, r
    perm, countswap = TPSChem.bubble_sort(term_clusters)
    sorted_clusters = term_clusters[perm]
    perm_sign = isodd(countswap) ? -1 : 1
    for (spin_ops0, fock_deltas0) in TPSChem._TPSCI_2RDM_SPIN_CASES
        spin_ops = collect(spin_ops0)[perm]
        fock_deltas = collect(fock_deltas0)[perm]
        sorted_roles = roles0[perm]
        active_clusters, active_indices, opstrings = MOCluster[], Int[], String[]
        cluster_deltas, role_lists = Tuple{Int,Int}[], Vector{Int}[]
        canonical_sign = 1
        pos = 1
        while pos <= 4
            ci = sorted_clusters[pos]
            opstring, da, db, roles = "", 0, 0, Int[]
            while pos <= 4 && sorted_clusters[pos].idx == ci.idx
                opstring *= spin_ops[pos]
                da += fock_deltas[pos][1]
                db += fock_deltas[pos][2]
                push!(roles, sorted_roles[pos])
                pos += 1
            end
            opstring, roles, local_sign = TPSChem._canonicalize_2rdm_opstring(opstring, roles)
            canonical_sign *= local_sign
            push!(active_clusters, ci); push!(active_indices, ci.idx); push!(opstrings, opstring)
            push!(cluster_deltas, (da, db)); push!(role_lists, roles)
        end
        k = length(active_clusters)
        inactive_indices = [idx for idx in 1:N if !(idx in active_indices)]
        parities = [isodd(length(o)) ? 1 : 0 for o in opstrings]

        for (fock_ket, configs_ket) in v.data
            new_focks = Vector{Tuple{Int,Int}}(undef, k)
            valid = true
            for i in 1:k
                ci = active_clusters[i]
                fo = fock_ket[ci.idx]
                fn = (fo[1] + cluster_deltas[i][1], fo[2] + cluster_deltas[i][2])
                if !TPSChem._valid_2rdm_fock(fn, ci)
                    valid = false
                    break
                end
                new_focks[i] = fn
            end
            valid || continue
            fock_bra = TPSChem.replace(fock_ket, active_indices, new_focks)
            haskey(v.data, fock_bra) || continue
            local_ops = TPSChem._lookup_2rdm_local_ops(cluster_ops, active_clusters, opstrings, fock_bra, fock_ket)
            local_ops === nothing && continue
            term_sign = convert(T, perm_sign * canonical_sign *
                                   TPSChem._2rdm_state_sign(active_clusters, parities, fock_ket))

            # processing order: largest operator first (it goes into the BLAS product), smallest last
            nf = [size(o, 1) for o in local_ops]
            order = sortperm(nf, rev=true)
            mb = [size(o, 2) for o in local_ops]
            ops = [reshape(o, size(o, 1), :) for o in local_ops]   # O_a[f, s + (t-1) m_bra]

            # configuration pairs, grouped by the states of the inactive clusters
            bra_groups = Dict{Vector{Int16},Vector{Tuple{Vector{Int16},MVector{R,T}}}}()
            for (config, coeff) in v.data[fock_bra]
                push!(get!(bra_groups, [config[i] for i in inactive_indices], Tuple{Vector{Int16},MVector{R,T}}[]),
                      ([config[i] for i in active_indices], coeff))
            end
            # level k: Y[p_order1..p_order(k-1)] (n_last * R)
            last = order[k]
            nl = nf[last]
            Olast = ops[last]
            Y = Dict{Int,Vector{T}}()
            for (config, c_ket) in configs_ket
                bl = get(bra_groups, [config[i] for i in inactive_indices], nothing)
                bl === nothing && continue
                t_act = [config[i] for i in active_indices]
                for (s_act, c_bra) in bl
                    key = 0
                    for j in 1:k-1
                        a = order[j]
                        key = _enc(key, s_act[a] + (t_act[a] - 1) * mb[a])
                    end
                    pl = s_act[last] + (t_act[last] - 1) * mb[last]
                    y = get!(() -> zeros(T, nl * P), Y, key)
                    @inbounds for (ch, (I, J)) in enumerate(prs)
                        w = c_bra[I] * c_ket[J]
                        iszero(w) && continue
                        o = (ch - 1) * nl
                        @simd for f in 1:nl
                            y[o+f] += Olast[f, pl] * w
                        end
                    end
                end
            end
            isempty(Y) && continue
            # levels k-1 .. 2: fold O_order(j) into Y, removing p_order(j) from the key
            L = nl * P          # length of the trailing (f_>j, channel) block
            for j in k-1:-1:2
                a = order[j]
                na, Oa = nf[a], ops[a]
                Ynew = Dict{Int,Vector{T}}()
                for (key, y) in Y
                    pa = key & (2^20 - 1)
                    z = get!(() -> zeros(T, na * L), Ynew, key >> 20)
                    # z (na, L) += O_a[:, pa] y'
                    BLAS.ger!(one(T), view(Oa, :, pa), y, reshape(z, na, L))
                end
                Y, L = Ynew, na * L
            end
            # level 1: block (n_first, L) = O_first[:, p] * Y[p]'
            first = order[1]
            keys_ = collect(keys(Y))
            Ymat = Matrix{T}(undef, length(keys_), L)
            for (i, key) in enumerate(keys_)
                Ymat[i, :] .= Y[key]
            end
            block = ops[first][:, keys_] * Ymat      # (n_first, L), L = (f_order2, ..., f_orderk, r)

            # scatter: G[root, p, q, r, s] with roles 1..4 = p, q, s, r
            dims = [nf[order[j]] for j in 1:k]
            role_orbs = zeros(Int, 4)
            fidx = zeros(Int, k)
            @inbounds for r in 1:P, lin in 1:prod(dims)
                val = block[(r - 1) * prod(dims) + lin]
                iszero(val) && continue
                x = lin - 1
                for j in 1:k
                    fidx[order[j]] = x % dims[j]
                    x = div(x, dims[j])
                end
                for a in 1:k
                    norb_a, off_a, y = length(active_clusters[a]), offsets[active_clusters[a].idx], fidx[a]
                    for role in role_lists[a]
                        role_orbs[role] = off_a + (y % norb_a) + 1
                        y = div(y, norb_a)
                    end
                end
                G[r, role_orbs[1], role_orbs[2], role_orbs[4], role_orbs[3]] += term_sign * val
            end
        end
    end
    return G
end

"""
    symmetrize_transition!(G)

(G + G') / 2 for transition 2RDM channels, G'[p,q,r,s] = G[r,s,p,q] (<J|p'q'sr|I> = <I|r's'qp|J> for real states)
"""
function symmetrize_transition!(G::AbstractArray{T,4}) where T
    G .= .5 .* (G .+ permutedims(G, (3, 4, 1, 2)))
    return G
end

"""
    intercluster_2rdm(v, cluster_ops, offsets; progress=true, pairs=nothing) -> G (n, n, n, n, P)

With `subset` (indices into the sorted list of cluster combinations, e.g. k:K:ncombos) only those combinations: the
sum over parts is the full result. With `pairs` = [(I, J), ...] the channels are the transition 2RDMs <I|p'q'sr|J> (not symmetrized; for real states
<J|p'q'sr|I> = G_IJ[r,s,p,q]); default: the 2RDM of each root.

Inter-cluster blocks of the spin-free 2RDM of each root, G[p,q,r,s,root] = <p'q'sr>, threaded over cluster
combinations, with a progress line per combination
"""
function intercluster_2rdm(v::TPSChem.TPSCIstate{T,N,R}, cluster_ops, offsets; progress=true,
                           kernel=_combination_2rdm_fast!, pairs=nothing, subset=nothing) where {T,N,R}
    P = pairs === nothing ? R : length(pairs)
    clusters = v.clusters
    n = sum(length(c) for c in clusters)
    combos = [[cp, cq, cs, cr] for cp in clusters, cq in clusters, cs in clusters, cr in clusters
              if length(unique([cp.idx, cq.idx, cs.idx, cr.idx])) > 1]
    # most expensive first (fewer distinct clusters = larger local operators), for a better load balance
    sort!(combos, by=c -> length(unique([x.idx for x in c])))
    # subset: indices into this sorted list (e.g. k:K:end), so that the RDM can be built and saved in parts
    subset === nothing || (combos = combos[subset])
    queue = Channel{Int}(length(combos))
    foreach(i -> put!(queue, i), eachindex(combos))
    close(queue)
    lk, done, t0 = ReentrantLock(), Ref(0), time()
    BLAS.set_num_threads(1)   # the threads run cluster combinations
    nw = Threads.nthreads()
    progress && @printf(" inter-cluster 2RDM: %d cluster combinations, %d channels, %d threads\n", length(combos), P, nw)
    tasks = map(1:nw) do _
        Threads.@spawn begin
            Gt = zeros(T, P, n, n, n, n)   # (not G: that would capture the G of the enclosing function)
            for i in queue
                ti = time()
                pairs === nothing ? kernel(Gt, v, cluster_ops, offsets, combos[i]) :
                                    kernel(Gt, v, cluster_ops, offsets, combos[i]; pairs=pairs)
                if progress
                    lock(lk) do
                        done[] += 1
                        el = time() - t0
                        @printf("  2RDM %4d/%d  clusters (%s)  %.1f s  elapsed %s  left ~%s\n", done[], length(combos),
                                join([c.idx for c in combos[i]], ","), time() - ti, _hms(el),
                                _hms(el / done[] * (length(combos) - done[])))
                        flush(stdout)
                    end
                end
            end
            Gt
        end
    end
    return permutedims(sum(fetch.(tasks)), (2, 3, 4, 5, 1))
end

_hms(t) = @sprintf("%d:%02d:%02d", floor(Int, t / 3600), floor(Int, t / 60) % 60, floor(Int, t) % 60)

# ---------------------------------------------------------------- on-cluster blocks
const _FCI = TPSChem.ActiveSpaceSolvers.FCI

# occupied-orbital lists of the strings of ne electrons in no orbitals, in TPSChem's order (an FCI vector is a
# (alpha string, beta string) matrix, alpha fastest)
function _strings(no, ne)
    ne == 0 && return [Int[]]
    d = _FCI.DeterminantString(no, ne)
    _FCI.reset!(d)
    out = Vector{Vector{Int}}()
    for i in 1:binomial(no, ne)
        push!(out, copy(d.config))
        _FCI.incr!(d)
    end
    return out
end

# a_r on each string I of ne electrons: the list of (r, J, sign), J the string of ne - 1 electrons
function _annihilations(no, ne)
    L = Dict(c => i for (i, c) in enumerate(_strings(no, ne - 1)))
    return [[(r, L[deleteat!(copy(c), k)], isodd(k - 1) ? -1 : 1) for (k, r) in enumerate(c)] for c in _strings(no, ne)]
end

"""
    cluster_2rdm_gram(no, na, nb, Φ, w) -> G (no, no, no, no)

Spin-free 2RDM sum_k w_k <phi_k|p'q'sr|phi_k> of the FCI vectors Φ[:, k] (no orbitals, na alpha and nb beta
electrons), from Gram matrices of the two-hole vectors X^{τσ}_{ab} = a_{aτ} a_{bσ} phi:
G[p,q,r,s] = sum_στ <X^{τσ}_{qp}|X^{τσ}_{sr}>, with X^{βα}_{qp} = -X^{αβ}_{pq}. (The constant signs from moving past
the other spin's operators cancel in each Gram matrix.) Two BLAS products per state instead of TPSChem's determinant
loops (compute_rdm1_rdm2: 26 s for a 10-orbital (5,4) vector)
"""
function cluster_2rdm_gram(no, na, nb, Φ::AbstractMatrix{T}, w::AbstractVector{T}) where T
    da, db, n2 = binomial(no, na), binomial(no, nb), no * no
    Mss, Mab = zeros(T, n2, n2), zeros(T, n2, n2)
    a1 = na >= 1 ? _annihilations(no, na) : nothing
    a2 = na >= 2 ? _annihilations(no, na - 1) : nothing
    b1 = nb >= 1 ? _annihilations(no, nb) : nothing
    b2 = nb >= 2 ? _annihilations(no, nb - 1) : nothing
    for k in axes(Φ, 2)
        wk = w[k]
        φ = reshape(view(Φ, :, k), da, db)
        if na >= 2          # αα: X_{qp} = a_q a_p φ on the alpha strings
            d2 = binomial(no, na - 2)
            X = zeros(T, d2, db, n2)
            @inbounds for I in 1:da, (p, J1, s1) in a1[I], (q, J2, s2) in a2[J1]
                c, s = q + (p - 1) * no, s1 * s2
                for Ib in 1:db
                    X[J2, Ib, c] += s * φ[I, Ib]
                end
            end
            X = reshape(X, :, n2)
            mul!(Mss, X', X, wk, one(T))
        end
        if nb >= 2          # ββ
            d2 = binomial(no, nb - 2)
            X = zeros(T, da, d2, n2)
            @inbounds for I in 1:db, (p, J1, s1) in b1[I], (q, J2, s2) in b2[J1]
                c, s = q + (p - 1) * no, s1 * s2
                for Ia in 1:da
                    X[Ia, J2, c] += s * φ[Ia, I]
                end
            end
            X = reshape(X, :, n2)
            mul!(Mss, X', X, wk, one(T))
        end
        if na >= 1 && nb >= 1   # αβ: X_{ab} = a_{aα} a_{bβ} φ
            X = zeros(T, binomial(no, na - 1), binomial(no, nb - 1), n2)
            @inbounds for Ib in 1:db, (b, Jb, sb) in b1[Ib], Ia in 1:da, (a, Ja, sa) in a1[Ia]
                X[Ja, Jb, a + (b - 1) * no] += sa * sb * φ[Ia, Ib]
            end
            X = reshape(X, :, n2)
            mul!(Mab, X', X, wk, one(T))
        end
    end
    G = zeros(T, no, no, no, no)
    @inbounds for s in 1:no, r in 1:no, q in 1:no, p in 1:no
        G[p, q, r, s] = Mss[q+(p-1)*no, s+(r-1)*no] + Mab[q+(p-1)*no, s+(r-1)*no] + Mab[p+(q-1)*no, r+(s-1)*no]
    end
    return G
end

"""
    oncluster_2rdm!(G, v, cluster_bases, offsets; wmin=1e-14, progress=true, pairs=nothing)

With `pairs` the channels of G are pairs of roots (I, J), and the on-cluster blocks added are those of the symmetrized
transition 2RDM (G_IJ + G_JI) / 2 (the symmetric part of the transition cluster density matrix, diagonalized into
natural states with weights of either sign).

Adds the on-cluster 2RDM blocks (all four indices on one cluster) of each root to G (n, n, n, n, R): the cluster
density matrix rho_uv of each Fock sector, diagonalized into natural cluster states phi_k with weights w_k,
sum_uv rho_uv <u|p'q'sr|v> = sum_k w_k <phi_k|p'q'sr|phi_k> (cluster_2rdm_gram), threaded over clusters, sectors and
roots
"""
function oncluster_2rdm!(G, v::TPSChem.TPSCIstate{T,N,R}, bases, offsets; wmin=1e-14, progress=true,
                         pairs=nothing) where {T,N,R}
    prs = pairs === nothing ? [(r, r) for r in 1:R] : pairs
    P = length(prs)
    jobs = Tuple{Int,Tuple{Int16,Int16},Int,Matrix{T}}[]     # (cluster, sector, root, rho)
    for ci in v.clusters
        I = ci.idx
        rho = Dict{Tuple{Int16,Int16},Array{T,3}}()
        for (fock, configs) in v.data
            m = size(bases[I][fock[I]].vectors, 2)
            ρ = get!(() -> zeros(T, m, m, P), rho, fock[I])
            groups = Dict{Vector{Int16},Vector{Pair{Int16,MVector{R,T}}}}()
            for (config, coeff) in configs
                key = [config[k] for k in 1:N if k != I]
                push!(get!(groups, key, Pair{Int16,MVector{R,T}}[]), config[I] => coeff)
            end
            for list in values(groups), (u, cu) in list, (w, cw) in list, (ch, (a, b)) in enumerate(prs)
                ρ[u, w, ch] += cu[a] * cw[b]
            end
        end
        for (sector, ρ) in rho, ch in 1:P
            # symmetric part: for a transition channel the on-cluster blocks of (G_IJ + G_JI) / 2
            push!(jobs, (I, sector, ch, .5 .* (ρ[:, :, ch] .+ ρ[:, :, ch]')))
        end
    end
    # largest FCI spaces first
    sort!(jobs, by=j -> -length(bases[j[1]][j[2]].vectors))
    lk, done, t0 = ReentrantLock(), Ref(0), time()
    BLAS.set_num_threads(1)
    progress && @printf(" on-cluster 2RDM: %d (cluster, sector, root) blocks, %d threads\n", length(jobs), Threads.nthreads())
    Threads.@threads :dynamic for (I, sector, r, ρ) in jobs
        ti = time()
        sol = bases[I][sector]
        F = eigen(Symmetric(ρ))
        keep = abs.(F.values) .>= wmin
        Φ = sol.vectors * F.vectors[:, keep]
        no = length(v.clusters[I])
        Gc = cluster_2rdm_gram(no, Int(sector[1]), Int(sector[2]), Φ, F.values[keep])
        off = offsets[I]
        lock(lk) do
            G[off+1:off+no, off+1:off+no, off+1:off+no, off+1:off+no, r] .+= Gc
            done[] += 1
            if progress && (done[] % 20 == 0 || done[] == length(jobs) || time() - ti > 30)
                @printf("  on-cluster %4d/%d  cluster %d sector %s root %d: %d states %.1f s  elapsed %s\n", done[],
                        length(jobs), I, sector, r, size(Φ, 2), time() - ti, _hms(time() - t0))
                flush(stdout)
            end
        end
    end
    return G
end

"""
    cluster_rdm12s_gram(no, na, nb, Φ, w) -> (d1a, d1b, d2ab)

Spin-resolved 1RDMs and the alpha-beta 2RDM, sum_k w_k <phi_k|...|phi_k>, in PySCF's conventions:
d1a[p,q] = <p_a' q_a> = <a_pa phi|a_qa phi>, d2ab[p,q,r,s] = <p_a' r_b' s_b q_a> = <X_pr|X_qs> with
X_ab = a_aa a_bb phi (the constant sign of moving past the alpha operators cancels in the Gram matrix)
"""
function cluster_rdm12s_gram(no, na, nb, Φ::AbstractMatrix{T}, w::AbstractVector{T}) where T
    da, db = binomial(no, na), binomial(no, nb)
    d1a, d1b, Mab = zeros(T, no, no), zeros(T, no, no), zeros(T, no * no, no * no)
    a1 = na >= 1 ? _annihilations(no, na) : nothing
    b1 = nb >= 1 ? _annihilations(no, nb) : nothing
    for k in axes(Φ, 2)
        wk = w[k]
        φ = reshape(view(Φ, :, k), da, db)
        if na >= 1
            X = zeros(T, binomial(no, na - 1), db, no)
            @inbounds for I in 1:da, (p, J, s) in a1[I], Ib in 1:db
                X[J, Ib, p] += s * φ[I, Ib]
            end
            X = reshape(X, :, no)
            mul!(d1a, X', X, wk, one(T))
        end
        if nb >= 1
            X = zeros(T, da, binomial(no, nb - 1), no)
            @inbounds for I in 1:db, (p, J, s) in b1[I], Ia in 1:da
                X[Ia, J, p] += s * φ[Ia, I]
            end
            X = reshape(X, :, no)
            mul!(d1b, X', X, wk, one(T))
        end
        if na >= 1 && nb >= 1
            X = zeros(T, binomial(no, na - 1), binomial(no, nb - 1), no * no)
            @inbounds for Ib in 1:db, (b, Jb, sb) in b1[Ib], Ia in 1:da, (a, Ja, sa) in a1[Ia]
                X[Ja, Jb, a + (b - 1) * no] += sa * sb * φ[Ia, Ib]
            end
            X = reshape(X, :, no * no)
            mul!(Mab, X', X, wk, one(T))
        end
    end
    d2ab = zeros(T, no, no, no, no)
    @inbounds for s in 1:no, r in 1:no, q in 1:no, p in 1:no
        d2ab[p, q, r, s] = Mab[p + (r - 1) * no, q + (s - 1) * no]
    end
    return d1a, d1b, d2ab
end

"""
    cluster_block_rdms(v, bases, root=1; wmin=1e-14) -> Vector of (d1a, d1b, d2ab)

The RDMs of each cluster's own orbitals for one root of a TPSCI state, from the cluster density matrices
(diagonalized into natural cluster states in each Fock sector) and `cluster_rdm12s_gram`
"""
function cluster_block_rdms(v::TPSChem.TPSCIstate{T,N,R}, bases, root=1; wmin=1e-14) where {T,N,R}
    out = []
    for ci in v.clusters
        I, no = ci.idx, length(ci)
        rho = Dict{Tuple{Int16,Int16},Matrix{T}}()
        for (fock, configs) in v.data
            m = size(bases[I][fock[I]].vectors, 2)
            ρ = get!(() -> zeros(T, m, m), rho, fock[I])
            groups = Dict{Vector{Int16},Vector{Pair{Int16,T}}}()
            for (config, coeff) in configs
                push!(get!(groups, [config[k] for k in 1:N if k != I], Pair{Int16,T}[]), config[I] => coeff[root])
            end
            for list in values(groups), (u, cu) in list, (w, cw) in list
                ρ[u, w] += cu * cw
            end
        end
        d1a, d1b, d2ab = zeros(T, no, no), zeros(T, no, no), zeros(T, no, no, no, no)
        for (sector, ρ) in rho
            F = eigen(Symmetric(ρ))
            keep = abs.(F.values) .>= wmin
            any(keep) || continue
            Φ = bases[I][sector].vectors * F.vectors[:, keep]
            a, b, ab = cluster_rdm12s_gram(no, Int(sector[1]), Int(sector[2]), Φ, F.values[keep])
            d1a .+= a; d1b .+= b; d2ab .+= ab
        end
        push!(out, (d1a, d1b, d2ab))
    end
    return out
end
