# Self-describing CSV tables: `# key = value` lines recording the run configuration,
# then a header line and one line per row.

"""
    save_table(path, rows; meta = (;))

Write a vector of NamedTuples (identical keys) as CSV, preceded by one `# key = value`
comment line per entry of `meta` (typically the experiment configuration).
"""
function save_table(path::AbstractString, rows::AbstractVector{<:NamedTuple}; meta = (;))
    mkpath(dirname(path))
    open(path, "w") do io
        for (k, v) in pairs(meta)
            println(io, "# ", k, " = ", repr(v))
        end
        println(io, join(keys(first(rows)), ","))
        for r in rows
            println(io, join((v isa AbstractFloat ? repr(v) : string(v) for v in values(r)), ","))
        end
    end
    return path
end

"""
    load_table(path) -> (table, meta)

Read a file written by `save_table`. `table` is a NamedTuple of columns (Float64 when every
entry parses as a number, String otherwise); `meta` is a Dict of the `# key = value` lines.
"""
function load_table(path::AbstractString)
    meta = Dict{String,String}()
    lines = readlines(path)
    i = 1
    while startswith(lines[i], "#")
        k, v = split(lstrip(lines[i], ['#', ' ']), " = "; limit = 2)
        meta[k] = v
        i += 1
    end
    header = Symbol.(split(lines[i], ","))
    cells = [split(l, ",") for l in lines[(i+1):end] if !isempty(l)]
    cols = map(eachindex(header)) do c
        raw = [String(row[c]) for row in cells]
        num = tryparse.(Float64, raw)
        any(isnothing, num) ? raw : Float64.(num)
    end
    return NamedTuple{Tuple(header)}(Tuple(cols)), meta
end

"""
    select(table; kw...)

Rows of `table` whose columns equal the given values, e.g. `select(tab; p = 2, q = 1)`.
"""
function select(table::NamedTuple; kw...)
    keep = trues(length(first(table)))
    for (k, v) in kw
        keep .&= table[k] .== v
    end
    return map(col -> col[keep], table)
end
