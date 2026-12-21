# Noise, random perturbations and Monte Carlo probes of the loss landscape (Sec. V-A).

"""
    seeded_rng(tags::Integer...)

Independent, reproducible RNG stream for a job identified by non-negative integer tags,
e.g. `seeded_rng(seed, p, q, realization)`. Independent of thread scheduling.
"""
seeded_rng(tags::Integer...) = Xoshiro(UInt64[tags...])

"""
    noise(rng, s, snr_db)

Gaussian noise w with ‖w‖ = ‖s‖·10^(−snr_db/20), i.e. SNR = 20 log₁₀(‖s‖/‖w‖) exactly, and
a uniformly random direction. `snr_db = Inf` gives w = 0.
"""
function noise(rng::AbstractRNG, s::AbstractVector, snr_db::Real)
    isinf(snr_db) && return zero(s)
    w = randn(rng, length(s))
    return w .* (norm(s) * 10^(-snr_db / 20) / norm(w))
end

"""
    Progress(n; label = "", dt)

Thread-safe progress meter over `n` units of work: call `tick!(pr, k = 1)` from any thread as units complete
(`tick!(nothing)` is a no-op). Prints `label: done/n (pct%), elapsed …, ETA … (clock time)` to stderr and flushes it:
in place on a terminal (at most every `dt = 1` s), one line every `dt = 30` s when stderr is a file or a pipe (Julia
block-buffers a redirected stderr, so without the flush a log stays empty), and once at the start and at completion.
The ETA extrapolates the rate over the last 10 minutes (not the mean since the start, so a suspended run recovers
within one print).
"""
mutable struct Progress
    n::Int
    label::String
    dt::Float64
    tty::Bool
    t0::Float64
    lock::ReentrantLock
    done::Threads.Atomic{Int}
    last::Threads.Atomic{Float64}    # time of the last print
    shown::Int                       # count at the last print (under `lock`)
    hist::Vector{Tuple{Float64,Int}} # (time, count) of recent prints, for the ETA rate (under `lock`)
end

function Progress(n::Integer; label::AbstractString = "", dt::Real = stderr isa Base.TTY ? 1.0 : 30.0)
    t = time()
    pr = Progress(n, label, dt, stderr isa Base.TTY, t, ReentrantLock(), Threads.Atomic{Int}(0), Threads.Atomic{Float64}(t), -1, Tuple{Float64,Int}[])
    n > 0 && lock(() -> report(pr, 0, t), pr.lock)
    return pr
end

tick!(::Nothing, k::Integer = 1) = nothing
function tick!(pr::Progress, k::Integer = 1)
    n = Threads.atomic_add!(pr.done, Int(k)) + Int(k)
    t = time()
    (n >= pr.n || t - pr.last[] >= pr.dt) && lock(() -> report(pr, n, t), pr.lock)
    return nothing
end

function report(pr::Progress, n, t)
    n > pr.shown || return                                        # a later count was already printed
    (n == 0 || n >= pr.n || t - pr.last[] >= pr.dt) || return
    pr.shown = n; pr.last[] = t
    push!(pr.hist, (t, n))
    while length(pr.hist) > 2 && t - pr.hist[1][1] > 600; popfirst!(pr.hist); end   # 10 min window, ≥ 2 prints
    (t1, n1) = pr.hist[1]
    el = t - pr.t0; eta = n > n1 ? (t - t1) * (pr.n - n) / (n - n1) : NaN
    msg = string(isempty(pr.label) ? "" : pr.label * ": ", n, "/", pr.n, " (", floor(Int, 100n / pr.n), "%), elapsed ", hms(el),
                 n >= pr.n ? ", done" : isfinite(eta) ? string(", ETA ", hms(eta), " (", Libc.strftime("%H:%M", t + eta), ")") : "")
    pr.tty ? print(stderr, "\r", msg, "\e[K", n >= pr.n ? "\n" : "") : println(stderr, Libc.strftime("%H:%M:%S ", t), msg)
    flush(stderr)
    return
end
hms(s) = (s = round(Int, s); (h, m) = divrem(s, 3600); (m, s) = divrem(m, 60);
          h > 0 ? string(h, "h", lpad(m, 2, '0'), "m") : m > 0 ? string(m, "m", lpad(s, 2, '0'), "s") : string(s, "s"))

"""
    tmap(f, xs; label = "")

Threaded `map` preserving order (start Julia with `-t auto`). Items are handed out one at a time (`:greedy` scheduler, so
expensive items do not pile up on one thread as with contiguous chunks) in a fixed shuffled order (the ETA is then not
biased by the ordering of `xs`). `f` must not depend on the execution order (every job draws from its own
`seeded_rng`). Shows a `Progress` meter if `label` is non-empty.
"""
function tmap(f, xs; label::AbstractString = "")
    xs = collect(xs)
    out = Vector{Any}(undef, length(xs))
    pr = isempty(label) ? nothing : Progress(length(xs); label)
    Threads.@threads :greedy for i in randperm(MersenneTwister(0), length(xs))
        out[i] = f(xs[i])
        tick!(pr)
    end
    return identity.(out)
end
