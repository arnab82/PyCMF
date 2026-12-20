# (O2)2 M-saturation test with selected TPSCI, as the Cr2 scan: thresholds TPSCI_THRESHS (1e-3,8e-4,6e-4,4e-4),
# fixed thresh_foi TPSCI_FOIS (1e-6), PT2 and RDMs at every threshold, for M = Mmin..Mmax in one Julia process
# (runs ../cr2_32e38o/tpsci_m.jl for each M). The input is cmf.npz of prepare.py with the reference Fock sector
# turned to Ms = 0 ((4,2),(2,4)), so that the 3 lowest roots are S = 0, 1, 2.
#
#   julia --project=TPSChem -t 4 selected_sweep.jl cmf_ms0.npz outdir [Mmin Mmax]
#
# A threshold scan at one M: TPSCI_THRESHS=1e-3,...,1e-7 julia ... selected_sweep.jl cmf_ms0.npz outdir 36 36
#
# Output: outdir/M<M>/ as tpsci_m.jl (summary.txt, rdms_tNN.npz); analyze_selected.py does the PDFT.
infile, outroot = ARGS[1], ARGS[2]
Mmin = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 1
Mmax = length(ARGS) > 3 ? parse(Int, ARGS[4]) : 36
get!(ENV, "TPSCI_THRESHS", "1e-3,8e-4,6e-4,4e-4")
get!(ENV, "TPSCI_FOIS", "1e-6")
get!(ENV, "TPSCI_DELTA", "8")           # all charge states of a 4-orbital cluster, as msat_sweep.jl
get!(ENV, "TPSCI_NROOTS", "3")
get!(ENV, "TPSCI_CONV", "1e-9")         # PDFT is linear in the wavefunction error
get!(ENV, "TPSCI_MAX_MEM_CI", "8")
ENV["TPSCI_PT2"] = "1"; ENV["TPSCI_PT2_LAST"] = "0"; ENV["TPSCI_RDMS"] = "all"
# MSAT_MLIST="10,25,75": these M instead of Mmin..Mmax
Ms = haskey(ENV, "MSAT_MLIST") ? parse.(Int, split(ENV["MSAT_MLIST"], ",")) : collect(Mmin:Mmax)
for M in Ms
    ENV["TPSCI_M"] = string(M)
    d = joinpath(outroot, "M" * lpad(M, 3, '0'))
    nthr = length(split(ENV["TPSCI_THRESHS"], ","))
    isfile(joinpath(d, "rdms_t" * lpad(nthr - 1, 2, '0') * ".npz")) && continue
    empty!(ARGS); push!(ARGS, infile, d)
    t = @elapsed include(joinpath(@__DIR__, "..", "cr2_32e38o", "tpsci_m.jl"))
    println("=== M = $M done in $(round(t, digits=1)) s"); flush(stdout)
end
