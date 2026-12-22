using StructuralIdentifiability, Random, Logging
Random.seed!(20261222)
@assert pkgversion(StructuralIdentifiability) == v"0.6.1"

function classify(model, queries)
    r = assess_identifiability(model; funcs_to_check=first.(queries),
                               prob_threshold=0.999, loglevel=Logging.Warn)
    for (f, expected) in queries
        println(f, " => ", r[f])
        @assert r[f] == expected
    end
end

forced = @ODEmodel(x'(t) = -k*x(t) + b^2*u(t), y(t) = x(t))
classify(forced, [x => :globally, k => :globally, b => :locally, b^2 => :globally])
scaled = @ODEmodel(z'(t) = -q*z(t), y(t) = a*z(t))
classify(scaled, [z => :nonidentifiable, q => :globally, a => :nonidentifiable, a*z => :globally])
anchored = @ODEmodel(z'(t) = -q*z(t), y(t) = a*z(t), w(t) = z(t))
classify(anchored, [z => :globally, q => :globally, a => :globally])
