# Libraries of host imports a program declares (`Config(import_libraries)`, src/foreigncall.jl):
# a `ccall` of one is a call of the Wasm import `lib.name` by the C ABI (src/clinkage.jl), which
# a host of the program's own provides; other libraries are C libraries as before
# (unsupported), and the names of WasmCodegen's own imports cannot be declared.

implib_add(x::Int32, y::Int64) = ccall((:add, "implib_test"), Int64, (Int32, Int64), x, y)
implib_note(x::UInt32) = (ccall((:note, "implib_test"), Cvoid, (UInt32,), x); x + UInt32(1))
implib_both(x::Int32) = implib_add(x, Int64(1)) + ccall((:twice, "implib_other"), UInt64, (UInt64,), UInt64(x))
implib_float(x::Float64) = ccall((:half, "implib_test"), Float64, (Float64,), x)
implib_i128(x::Int128) = ccall((:wide, "implib_test"), Cvoid, (Int128,), x)
implib_any(x) = ccall((:any, "implib_test"), Cvoid, (Any,), x)
# the library and the name as constants of the program (defined after WasmCodegen is loaded)
const IMPLIB_LIB = "implib_test"
const IMPLIB_NAME = :add
implib_const_lib(x::Int32, y::Int64) = ccall((:add, IMPLIB_LIB), Int64, (Int32, Int64), x, y)
implib_const_name(x::Int32, y::Int64) = ccall((IMPLIB_NAME, IMPLIB_LIB), Int64, (Int32, Int64), x, y)
# an import reached only through a case of the runtime: the `showerror` of an exception of the
# program's, which the host's error text calls by the exception's type
struct ImplibError <: Exception end
Base.showerror(io::IO, ::ImplibError) = (ccall((:note, "implib_test"), Cvoid, (UInt32,), UInt32(9)); print(io, "noted"))
implib_error_text(x::UInt32) = UInt32(length(WasmCodegen.Runtime.Host.error_text(ImplibError()))) + x

# an import called in a handler calls an export that throws, and catches it: the handler's
# exception is the current one still
struct ImplibOuter <: Exception end
implib_boom() = error("inner")
function implib_reentrant()
    try
        try
            throw(ImplibOuter())
        catch
            ccall((:callback, "implib_test"), Cvoid, ())
            rethrow()
        end
    catch e
        return e isa ImplibOuter ? 1 : 2
    end
end

import_list(c) = sort!([(f.imported[1], f.imported[2], f.params, f.results)
                        for f in c.cgm.mod.funcs if f.imported !== nothing &&
                            f.imported[1] != "wasi_snapshot_preview1"]; by = x -> (x[1], x[2]))

# run `fn(args...)` of a WASI module with Node, the declared libraries given as JavaScript
# (`libs`: the source of an object of import modules), WASI's functions as stubs that do
# nothing: (result as a string, the host's log)
function run_import_libraries(c, fn, libs, args...)
    dir = mktempdir()
    write(joinpath(dir, "m.wasm"), c.bytes)
    write(joinpath(dir, "run.mjs"), """
    import fs from 'node:fs';
    const log = [];
    const libs = $libs;
    const mod = new WebAssembly.Module(fs.readFileSync('$(joinpath(dir, "m.wasm"))'));
    const imports = { ...libs, wasi_snapshot_preview1: {} };
    for (const i of WebAssembly.Module.imports(mod))
      if (i.module === 'wasi_snapshot_preview1') imports.wasi_snapshot_preview1[i.name] = () => 0;
    const instance = await WebAssembly.instantiate(mod, imports);
    instance.exports._initialize?.();
    const r = instance.exports.$fn($(join((a isa Union{Int64,UInt64} ? "$(a)n" : string(a) for a in args), ", ")));
    process.stdout.write(JSON.stringify({ r: String(r), log }));
    """)
    resp = JSON.parse(read(`$(node_cmd()) $(joinpath(dir, "run.mjs"))`, String))
    return String(resp["r"]), String[x for x in resp["log"]]
end

# run the JavaScript `body` with js/julia.mjs: a module instantiated with the declared libraries
# given as JavaScript (`libs`: the source of a function of the host returning the import
# modules), its exports `e`, `host`, `log` (an array of strings, returned) and `call(f)` (a
# string of `f()`'s result, or `trap: ...` of what it throws): (the log, the module's output)
function run_host(c, libs, body)
    dir = mktempdir()
    write(joinpath(dir, "m.wasm"), c.bytes)
    write(joinpath(dir, "run.mjs"), """
    import fs from 'node:fs';
    import { instantiate } from $(repr(WasmCodegen.JS_HOST));
    const log = [], out = [];
    const b64 = (u8) => Buffer.from(u8).toString('base64');
    let e;
    const { instance, host } = await instantiate(fs.readFileSync($(repr(joinpath(dir, "m.wasm")))),
                                                 { imports: $libs, write: (fd, b) => out.push(...b) });
    e = instance.exports;
    const call = (f) => { try { return String(f()); } catch (err) { return 'trap: ' + String(err && err.message || err); } };
    $body
    process.stdout.write(JSON.stringify({ log, out: new TextDecoder().decode(new Uint8Array(out)) }));
    """)
    resp = JSON.parse(read(`$(node_cmd()) $(joinpath(dir, "run.mjs"))`, String))
    return String[x for x in resp["log"]], String(resp["out"])
end

# the calls `(fn, args)` of a module's exports with js/julia.mjs (`run_host`): their results as
# strings, and the log
function run_js_calls(c, libs, calls)
    js_arg(a) = a isa Union{Int64,UInt64} ? "$(a)n" : a isa AbstractFloat ? string(Float64(a)) : string(a)
    log, _ = run_host(c, libs, join(("log.push('r ' + call(() => e.$fn($(join(map(js_arg, args), ", ")))));"
                                     for (fn, args) in calls), "\n"))
    return [l[3:end] for l in log if startswith(l, "r ")], [l for l in log if !startswith(l, "r ")]
end

# pointers for the host: arrays, strings, out-parameters, structs by value and variadic
# arguments of a declared import, passed by the C ABI (its pointers addresses in the module's
# memory, of copies written back after the call)
jsp_pattern(n::Int) = UInt8[(i * 7 + 3) % 256 for i in 1:n]
jsp_send(n::Int) = (ccall((:send, "jsp_test"), Cvoid, (Ptr{UInt8}, Csize_t), jsp_pattern(n), n); n)
jsp_text(n::Int) = (s = repeat("αβc", n); ccall((:text, "jsp_test"), Int32, (Cstring, Csize_t), s, sizeof(s)))
# (a vector whose first byte is not its memory's: deleted at the front)
jsp_offset(n::Int) = (v = jsp_pattern(n + 3); deleteat!(v, 1:3); ccall((:send, "jsp_test"), Cvoid, (Ptr{UInt8}, Csize_t), v, n); n)
function jsp_mixed(n::Int)
    m = Memory{UInt8}(undef, 3)
    m[1] = 0x01; m[2] = 0x02; m[3] = 0xff
    return ccall((:mixed, "jsp_test"), Int64, (Int32, Ptr{UInt8}, Csize_t, Cstring, Int64, Ptr{UInt8}),
                 Int32(-7), jsp_pattern(n), n, "x", Int64(n), m)
end
# (of a library named as an Object's property; a string that starts with U+FEFF)
jsp_bom(n::Int) = (s = string('﻿', "ab", n); ccall((:text, "constructor"), Int32, (Cstring, Csize_t), s, sizeof(s)))
# arrays of other elements, read and written by the host (each written back)
function jsp_typed(n::Int)
    f = Float32[i / 4 for i in 1:n]
    d = [i * 1.5 for i in 1:n]
    h = Int16[i * 10 - 7 for i in 1:n]
    k = Int64[i^3 for i in 1:n]
    s = ccall((:typed, "jsp_test"), Float64, (Ptr{Float32}, Ptr{Float64}, Ptr{Int16}, Ptr{Int64}, Csize_t), f, d, h, k, n)
    ok = f == Float32[i / 2 for i in 1:n] && d == [i * 1.5 + 1 for i in 1:n] && h == Int16[7 - i * 10 for i in 1:n] &&
         k == Int64[i^3 + 1 for i in 1:n]
    return ok ? s : -1.0
end
# arrays and an out-parameter the host fills
function jsp_fill(n::Int)
    v = zeros(n)
    r = Ref{Int32}(0)
    ccall((:fill, "jsp_test"), Cvoid, (Ptr{Float64}, Csize_t, Ref{Int32}), v, n, r)
    return v == [i * 0.5 for i in 1:n] && r[] == n ? n : -1
end
# a pointer the host returns into an argument: into the object
function jsp_find(n::Int)
    v = collect(1.0:n)
    q = ccall((:find, "jsp_test"), Ptr{Float64}, (Ptr{Float64}, Csize_t, Float64), v, n, 3.0)
    return GC.@preserve v (unsafe_store!(q, -1.0); Int(q - pointer(v)) + 1000 * Int(v[3] == -1.0))
end
# structs by value: the address of a copy, and a result by sret
struct JspVec3
    x::Float64
    y::Float64
    z::Float64
end
jsp_cross(a::Float64) = ccall((:cross, "jsp_test"), JspVec3, (JspVec3, JspVec3), JspVec3(a, 0, 0), JspVec3(0, 1, 0))
jsp_vsum(a::Int32, b::Float64) = @ccall "jsp_test".vsum(2::Cint; a::Int32, b::Float64)::Float64
jsp_float(x::Float32) = ccall((:half, "jsp_test"), Float32, (Float32,), x)
# a call whose copies the module's memory cannot grow to hold: an OutOfMemoryError, as for the
# C module's heap
function jsp_oom(n::Int)
    v = fill(0x01, n)
    try
        ccall((:send, "jsp_test"), Cvoid, (Ptr{UInt8}, Csize_t), v, n)
        return 0
    catch e
        return e isa OutOfMemoryError ? 1 : 2
    end
end

const JSP_LIB = """(host) => {
  const n = (x) => Number(x);
  const f32 = (p, k) => new Float32Array(host.bytes(p, 4 * n(k)).buffer, n(p), n(k));
  const f64 = (p, k) => new Float64Array(host.bytes(p, 8 * n(k)).buffer, n(p), n(k));
  const cstr = (p) => { let k = 0; while (host.bytes(n(p) + k, 1)[0] !== 0) k++; return host.string(p, k); };
  return { jsp_test: {
    send: (p, k) => { log.push(`send \${n(p) % 16} \${k} ` + b64(host.bytes(p, k))); },
    text: (p, k) => { const s = host.string(p, k); log.push(`text \${k} ` + s); return s.length; },
    mixed: (a, p1, k1, p2, k, p3) => {
      log.push(`mixed \${a} \${k1} \${k} ` + [b64(host.bytes(p1, k1)), cstr(p2), b64(host.bytes(p3, 3))].join(' '));
      return BigInt(n(k1) + cstr(p2).length + 3) + k;
    },
    typed: (pf, pd, ph, pk, k) => {
      const f = f32(pf, k), d = f64(pd, k), h = new Int16Array(host.bytes(ph, 2 * n(k)).buffer, n(ph), n(k)),
            q = new BigInt64Array(host.bytes(pk, 8 * n(k)).buffer, n(pk), n(k));
      let s = 0;
      for (let i = 0; i < n(k); i++) {
        s += f[i] + d[i] + h[i] + Number(q[i]);
        f[i] *= 2; d[i] += 1; h[i] = -h[i]; q[i] += 1n;
      }
      return s;
    },
    fill: (p, k, r) => { const v = f64(p, k); for (let i = 0; i < n(k); i++) v[i] = (i + 1) * 0.5; new Int32Array(host.bytes(r, 4).buffer, n(r), 1)[0] = n(k); },
    find: (p, k, x) => { const v = f64(p, k); return p + 8n * BigInt(v.indexOf(x)); },
    cross: (ret, pa, pb) => {
      const a = f64(pa, 3), b = f64(pb, 3), r = f64(ret, 3);
      r[0] = a[1] * b[2] - a[2] * b[1]; r[1] = a[2] * b[0] - a[0] * b[2]; r[2] = a[0] * b[1] - a[1] * b[0];
    },
    vsum: (k, buf) => new Int32Array(host.bytes(buf, 4).buffer, n(buf), 1)[0] + f64(n(buf) + 8, 1)[0],
    half: (x) => x / 2,
  } };
}"""

# the calls logged by JSP_LIB: (name, the integers, the bytes or the text)
function jsp_log(line)
    w = split(line, ' ')
    name = w[1]
    name == "text" && return (name, parse.(Int, w[2:2]), join(w[3:end], ' '))
    name == "send" && return (name, parse.(Int, w[2:3]), [base64decode(w[4])])
    return (name, parse.(Int, w[2:4]), [base64decode(w[5]), Vector{UInt8}(w[6]), base64decode(w[7])])
end

# an import given a pointer calls exports making calls with pointers of their own, nested: each
# call's copies are its own (the inner one copies `JSP_SHARED` again, and the outer call's
# write-back is the last), and a call a Julia exception leaves releases its frame
const JSP_SHARED = zeros(4)
function jsp_inner(x::Float64)
    ccall((:scale, "jsp_test"), Cvoid, (Ptr{Float64}, Csize_t, Float64), JSP_SHARED, 4, x)
    return sum(JSP_SHARED)
end
jsp_boom() = error("inner")
jsp_inner_throw(x::Float64) = (ccall((:throwing, "jsp_test"), Cvoid, (Ptr{Float64}, Csize_t), JSP_SHARED, 4); x)
function jsp_outer(n::Int)
    JSP_SHARED .= 1.0:4.0
    v = collect(1.0:n)
    caught = try
        ccall((:outer, "jsp_test"), Cvoid, (Ptr{Float64}, Csize_t, Ptr{Float64}), v, n, JSP_SHARED)
        false
    catch
        true
    end
    return Int(caught) + 2 * Int(v == [100.0; 2.0:n]) + 4 * Int(JSP_SHARED == [7.0, 2.0, 3.0, 4.0])
end
const JSP_NESTED = """(host) => {
  const f64 = (p, k) => new Float64Array(host.bytes(p, 8 * Number(k)).buffer, Number(p), Number(k));
  return { jsp_test: {
    scale: (p, k, x) => { const v = f64(p, k); for (let i = 0; i < Number(k); i++) v[i] *= x; },
    throwing: (p, k) => { f64(p, k)[0] = -1; e.jsp_boom(); },
    outer: (pv, k, ps) => {
      const s = e.jsp_inner(10.0);
      try { e.jsp_inner_throw(1.0); } catch { log.push('caught'); }
      log.push(`inner \${s} \${f64(ps, 4).join(',')}`);
      f64(pv, k)[0] = s; f64(ps, 4)[0] = 7;
    },
    trap_outer: (p, k) => { log.push(call(() => e.jsp_trap_inner(1n))); f64(p, k)[0] = 1; },
  } };
}"""
# (a module where nothing catches: a call that traps leaves its frame open, under those of later
# calls; a call that returns to find a frame it did not open, its nested call having trapped and
# the host gone on, is an error)
function jsp_trap_inner(n::Int)
    v = Any[1.0]
    GC.@preserve v ccall((:scale, "jsp_test"), Cvoid, (Ptr{Float64}, Csize_t, Float64), Ptr{Float64}(pointer(v)), 0, 1.0)
    return n
end
jsp_trap_outer(n::Int) = (v = zeros(n); ccall((:trap_outer, "jsp_test"), Cvoid, (Ptr{Float64}, Csize_t), v, n); sum(v))
jsp_after(x::Float64) = (JSP_SHARED .= x; jsp_inner(2.0))

# arrays of isbits values the module stores as references (of more than `MAX_INLINE_LEAVES`
# leaves: a uniform tuple, a mixed struct with padding, a struct holding such a tuple), and such
# a struct by value and as a result: their copies laid out as natively, written back
struct JspBig
    a::NTuple{40,Float32}
    b::UInt8
    c::NTuple{30,UInt32}
    d::Bool
    e::Int16
    f::NTuple{33,Int8}
    g::Float64
end
struct JspHoldsBig
    t::NTuple{65,Float32}
    k::Int32
end
jsp_mkbig(k::Int) = JspBig(ntuple(i -> Float32(i) / 4, Val(40)), UInt8(k), ntuple(i -> UInt32(i * k), Val(30)), isodd(k),
                         Int16(-k), ntuple(i -> Int8(i - k), Val(33)), k / 3)
function jsp_big_tuple(n::Int)
    v = [ntuple(i -> Float32(i + k), Val(65)) for k in 1:n]
    s = ccall((:big_tuple, "jsp_test"), Float64, (Ptr{NTuple{65,Float32}}, Csize_t), v, n)
    return v == [ntuple(i -> 2 * Float32(i + k), Val(65)) for k in 1:n] ? s : -1.0
end
function jsp_big_mixed(n::Int)
    m = [jsp_mkbig(k) for k in 1:n]
    s = ccall((:big_mixed, "jsp_test"), Float64, (Ptr{JspBig}, Csize_t), m, n)
    ok = all(1:n) do k
        x, y = m[k], jsp_mkbig(k)
        x.a == y.a && x.b == y.b && x.c[1] == 7 && all(i -> x.c[i] == y.c[i], 2:30) && x.d == y.d && x.e == y.e &&
            x.f[1] == -5 && all(i -> x.f[i] == y.f[i], 2:33) && x.g == y.g + 1
    end
    return ok ? s : -1.0
end
function jsp_holds_big(n::Int)
    h = [JspHoldsBig(ntuple(i -> Float32(k * i), Val(65)), Int32(k)) for k in 1:n]
    s = ccall((:holds_big, "jsp_test"), Float64, (Ptr{JspHoldsBig}, Csize_t), h, n)
    ok = all(k -> h[k].k == k + 1 && h[k].t[1] == 100 && all(i -> h[k].t[i] == k * i, 2:65), 1:n)
    return ok ? s : -1.0
end
jsp_big_byval(k::Int) = (r = ccall((:big_byval, "jsp_test"), JspBig, (JspBig,), jsp_mkbig(k)); y = jsp_mkbig(k);
                         r.a == y.a && r.c == y.c && r.f == y.f && (r.b, r.d, r.e) == (y.b, y.d, y.e) ? r.g : -1.0)
const JSP_BIG_LIB = let o(k) = Int(fieldoffset(JspBig, k)), sz = sizeof(JspBig), ot = Int(fieldoffset(JspHoldsBig, 2))
    """(host) => {
  const dv = (p, n) => { const b = host.bytes(p, n); return new DataView(b.buffer, b.byteOffset, n); };
  return { jsp_test: {
    big_tuple: (p, k) => {
      const f = new Float32Array(host.bytes(p, 260 * Number(k)).buffer, Number(p), 65 * Number(k));
      let s = 0; for (let i = 0; i < f.length; i++) { s += f[i]; f[i] *= 2; } return s;
    },
    big_mixed: (p, k) => {
      let s = 0;
      for (let j = 0; j < Number(k); j++) {
        const d = dv(Number(p) + j * $sz, $sz);
        s += d.getFloat32($(o(1)) + 39 * 4, true) + d.getUint8($(o(2))) + d.getUint32($(o(3)) + 29 * 4, true) +
             d.getUint8($(o(4))) + d.getInt16($(o(5)), true) + d.getInt8($(o(6)) + 32) + d.getFloat64($(o(7)), true);
        d.setUint32($(o(3)), 7, true); d.setInt8($(o(6)), -5); d.setFloat64($(o(7)), d.getFloat64($(o(7)), true) + 1, true);
      }
      return s;
    },
    holds_big: (p, k) => {
      let s = 0;
      for (let j = 0; j < Number(k); j++) {
        const d = dv(Number(p) + j * $(sizeof(JspHoldsBig)), $(sizeof(JspHoldsBig)));
        s += d.getFloat32(64 * 4, true) + d.getInt32($ot, true);
        d.setInt32($ot, d.getInt32($ot, true) + 1, true);
        d.setFloat32(0, 100, true);
      }
      return s;
    },
    big_byval: (ret, pa) => {
      host.bytes(ret, $sz).set(host.bytes(pa, $sz));
      const d = dv(ret, $sz); d.setFloat64($(o(7)), 2 * d.getFloat64($(o(7)), true), true);
    },
  } };
}"""
end

jsp_unsupported(f, at; config) = try
    WasmCodegen.compile(f, at; config)
    nothing
catch e
    e isa WasmCodegen.UnsupportedConstructs ? sprint(showerror, e) : rethrow()
end

@testset "an export that throws, called in a handler" begin
    c = WasmCodegen.compile([(implib_reentrant, ()), (implib_boom, ())];
                            config = WasmCodegen.Config(host = :wasi, import_libraries = ["implib_test"]))
    libs = "{ implib_test: { callback: () => { try { instance.exports.implib_boom(); } catch { log.push('caught'); } } } }"
    @test run_import_libraries(c, "implib_reentrant", libs) == ("1", ["caught"])
end

@testset "pointers for the host" begin
    entries = [(jsp_send, (Int,)), (jsp_text, (Int,)), (jsp_offset, (Int,)), (jsp_mixed, (Int,)), (jsp_typed, (Int,)),
               (jsp_fill, (Int,)), (jsp_find, (Int,)), (jsp_cross, (Float64,)), (jsp_vsum, (Int32, Float64)),
               (jsp_float, (Float32,))]
    c = WasmCodegen.compile(entries; config = WasmCodegen.Config(import_libraries = ["jsp_test"]))
    @test filter(x -> x[1] == "jsp_test", import_list(c)) ==
          [("jsp_test", "cross", ValType[I64, I64, I64], ValType[]),
           ("jsp_test", "fill", ValType[I64, I64, I64], ValType[]),
           ("jsp_test", "find", ValType[I64, I64, F64], ValType[I64]),
           ("jsp_test", "half", ValType[F32], ValType[F32]),
           ("jsp_test", "mixed", ValType[I32, I64, I64, I64, I64, I64], ValType[I64]),
           ("jsp_test", "send", ValType[I64, I64], ValType[]),
           ("jsp_test", "text", ValType[I64, I64], ValType[I32]),
           ("jsp_test", "typed", ValType[I64, I64, I64, I64, I64], ValType[F64]),
           ("jsp_test", "vsum", ValType[I32, I64], ValType[F64])]
    # (the module's own memory, 64-bit, exported)
    mem = c.cgm.mod.memory
    @test mem.index64 && mem.imported === nothing && ("memory", mem) in c.cgm.mod.exports
    sizes = [0, 1, 7, 1024, 65536, 65537, 200_000]
    calls = vcat([("jsp_send", Any[n]) for n in sizes], [("jsp_text", Any[n]) for n in (0, 1, 3, 30_000)],
                 [("jsp_offset", Any[n]) for n in (0, 5, 70_000)], [("jsp_mixed", Any[n]) for n in (0, 9)])
    r, log = run_js_calls(c, JSP_LIB, calls)
    @test r == vcat(string.(sizes), [string(length(repeat("αβc", n))) for n in (0, 1, 3, 30_000)],
                    ["0", "5", "70000"], ["4", "22"])
    @test length(log) == length(calls)
    for ((fn, (n,)), line) in zip(calls, log)
        name, ints, b = jsp_log(line)
        if fn == "jsp_send"
            # exactly the bytes, of a copy aligned to 16
            @test name == "send" && ints == [0, n] && b == [jsp_pattern(n)]
        elseif fn == "jsp_offset"
            @test name == "send" && ints[2] == n && b == [jsp_pattern(n + 3)[4:end]]
        elseif fn == "jsp_text"
            s = repeat("αβc", n)
            @test name == "text" && ints == [sizeof(s)] && b == s
        else
            @test name == "mixed" && ints == [-7, n, n] && b == [jsp_pattern(n), Vector{UInt8}("x"), UInt8[0x01, 0x02, 0xff]]
        end
    end
    # arrays of other elements, out-parameters, a pointer returned, structs by value and by
    # sret, variadic arguments, floats
    n = 1000
    r, _ = run_js_calls(c, JSP_LIB, [("jsp_typed", Any[n]), ("jsp_fill", Any[n]), ("jsp_find", Any[8]),
                                     ("jsp_cross", Any[2.5]), ("jsp_vsum", Any[Int32(-3), 0.25]), ("jsp_float", Any[3.0f0])])
    @test parse(Float64, r[1]) == sum(Float64(i / 4) + i * 1.5 + (i * 10 - 7) + i^3 for i in 1:n)
    @test r[2:end] == [string(n), "1016", "0,0,2.5", "-2.75", "1.5"]
    # the space of the calls released: the memory as large after many calls as after one
    log, _ = run_host(c, JSP_LIB, """
        e.jsp_send(200000n); const m = e.memory.buffer.byteLength;
        for (let i = 0; i < 50; i++) { e.jsp_send(200000n); e.jsp_typed(1000n); e.jsp_cross(1.0); }
        log.push(String(e.memory.buffer.byteLength === m));""")
    @test log[end] == "true"

    # nested calls (the host's function calling exports), and a Julia exception leaving one
    c = WasmCodegen.compile([(jsp_outer, (Int,)), (jsp_inner, (Float64,)), (jsp_inner_throw, (Float64,)), (jsp_boom, ())];
                            config = WasmCodegen.Config(import_libraries = ["jsp_test"]))
    @test c.cgm.exceptions !== :none
    r, log = run_js_calls(c, JSP_NESTED, [("jsp_outer", Any[5]), ("jsp_outer", Any[3])])
    @test r == ["6", "6"]
    @test log == ["caught", "inner 100 1,2,3,4", "caught", "inner 100 1,2,3,4"]
    # after a trap (nothing catches): later calls are right; a call returning to a frame it did not open, an error
    c = WasmCodegen.compile([(jsp_trap_inner, (Int,)), (jsp_trap_outer, (Int,)), (jsp_after, (Float64,))];
                            config = WasmCodegen.Config(import_libraries = ["jsp_test"]))
    @test c.cgm.exceptions === :none
    log, out = run_host(c, JSP_NESTED, """
        for (const f of [() => e.jsp_trap_inner(1n), () => e.jsp_after(1.5), () => e.jsp_trap_inner(1n),
                         () => e.jsp_after(-0.25), () => e.jsp_trap_outer(3n), () => e.jsp_after(3.0)])
          log.push(call(f));""")
    @test startswith(log[1], "trap: ") && log[2] == "12" && startswith(log[3], "trap: ") && log[4] == "-2"
    # (the nested call's trap, logged by the host, then the outer call's error)
    @test startswith(log[5], "trap: ") && startswith(log[6], "trap: ") && log[7] == "24"
    @test occursin(WasmCodegen.Runtime.CLink.NOT_ADDRESSABLE, out) && occursin(WasmCodegen.Runtime.CLink.FRAME_ORDER, out)

    # a library named as an Object's property, and a string that starts with U+FEFF (not a
    # byte order mark: the string's)
    c = WasmCodegen.compile(jsp_bom, (Int,); config = WasmCodegen.Config(import_libraries = ["constructor"]))
    lib = "(host) => ({ constructor: { text: (p, k) => { const s = host.string(p, k); log.push(`text \${k} ` + s); return s.length; } } })"
    r, log = run_js_calls(c, lib, [("jsp_bom", Any[7])])
    @test r == ["4"] && jsp_log(log[1]) == ("text", [6], "﻿ab7")
    # entry points named as WASI's exports, which a host takes for them with the memory: refused
    for name in ("memory", "_initialize")
        @test_throws ArgumentError WasmCodegen.compile([Entry(jsp_send, (Int,); name)];
                                                       config = WasmCodegen.Config(import_libraries = ["jsp_test"]))
    end
    @test WasmCodegen.compile([Entry(identity, (Int,); name = "_initialize")]).bytes isa Vector{UInt8}
    # arrays of isbits values stored as references, and such a struct by value and by sret
    c = WasmCodegen.compile([(jsp_big_tuple, (Int,)), (jsp_big_mixed, (Int,)), (jsp_holds_big, (Int,)), (jsp_big_byval, (Int,))];
                            config = WasmCodegen.Config(import_libraries = ["jsp_test"]))
    @test filter(x -> x[1] == "jsp_test", import_list(c))[1] == ("jsp_test", "big_byval", ValType[I64, I64], ValType[])
    r, _ = run_js_calls(c, JSP_BIG_LIB, [("jsp_big_tuple", Any[3]), ("jsp_big_mixed", Any[3]), ("jsp_holds_big", Any[2]),
                                         ("jsp_big_byval", Any[5])])
    @test parse(Float64, r[1]) == sum(Float64(i + k) for i in 1:65, k in 1:3)
    @test parse(Float64, r[2]) ≈ sum(k -> 10 + k + 30k + isodd(k) - k + (33 - k) + k / 3, 1:3)
    @test parse(Float64, r[3]) == sum(k -> 65k + k, 1:2)
    @test parse(Float64, r[4]) == 2 * (5 / 3)
    # (the module's memory limited to 2 pages, in its bytes: a copy of 200 kB cannot be made; the
    # call's space released after)
    c = WasmCodegen.compile(jsp_oom, (Int,); config = WasmCodegen.Config(import_libraries = ["jsp_test"]))
    c.cgm.mod.memory.max = 2
    log, out = run_host((; bytes = to_bytes(c.cgm.mod)), JSP_LIB, """
        for (const n of [100000n, 200000n, 1000n]) log.push('r ' + call(() => e.jsp_oom(n)));""")
    @test filter(l -> startswith(l, "r "), log) == ["r 0", "r 1", "r 0"]
    @test occursin("the memory of C calls has no room for", out)
    # for WASI (whose memory is 32-bit): scalars only
    for (f, at) in ((jsp_send, (Int,)), (jsp_cross, (Float64,)), (jsp_vsum, (Int32, Float64)), (jsp_find, (Int,)))
        msg = jsp_unsupported(f, at; config = WasmCodegen.Config(host = :wasi, import_libraries = ["jsp_test"]))
        @test msg isa String && occursin("in a module for WASI (host = :wasi)", msg)
    end
end

@testset "import libraries" begin
    wasi(; kw...) = WasmCodegen.Config(; host = :wasi, kw...)
    # a ccall of a declared library: the import lib.name, of the ccall's Wasm types
    add = WasmCodegen.compile(implib_add, (Int32, Int64); config = wasi(import_libraries = ["implib_test"]))
    @test import_list(add) == [("implib_test", "add", ValType[I32, I64], ValType[I64])]
    lib = "{ implib_test: { add: (x, y) => { log.push(`add \${x} \${y}`); return BigInt(x) + y; } } }"
    @test run_import_libraries(add, "implib_add", lib, Int32(40), Int64(2)) == ("42", ["add 40 2"])
    # (the library and the name as constants of the program's)
    for f in (implib_const_lib, implib_const_name)
        c = WasmCodegen.compile(f, (Int32, Int64); config = wasi(import_libraries = ["implib_test"]))
        @test import_list(c) == [("implib_test", "add", ValType[I32, I64], ValType[I64])]
        @test run_import_libraries(c, string(f), lib, Int32(40), Int64(2)) == ("42", ["add 40 2"])
    end
    # no result (Cvoid), an unsigned argument
    note = WasmCodegen.compile(implib_note, (UInt32,); config = wasi(import_libraries = ["implib_test"]))
    @test import_list(note) == [("implib_test", "note", ValType[I32], ValType[])]
    lib = "{ implib_test: { note: (x) => { log.push(`note \${x >>> 0}`); } } }"
    @test run_import_libraries(note, "implib_note", lib, UInt32(7)) == ("8", ["note 7"])
    # several libraries, each its own import module
    both = WasmCodegen.compile(implib_both, (Int32,); config = wasi(import_libraries = ["implib_test", "implib_other"]))
    @test import_list(both) == [("implib_other", "twice", ValType[I64], ValType[I64]),
                                ("implib_test", "add", ValType[I32, I64], ValType[I64])]
    lib = "{ implib_test: { add: (x, y) => BigInt(x) + y }, implib_other: { twice: (x) => 2n * x } }"
    @test run_import_libraries(both, "implib_both", lib, Int32(5)) == ("16", String[])

    # through a case of the runtime (compiled with the program's options)
    err = WasmCodegen.compile(implib_error_text, (UInt32,); config = wasi(import_libraries = ["implib_test"]))
    @test import_list(err) == [("implib_test", "note", ValType[I32], ValType[])]
    lib = "{ implib_test: { note: (x) => { log.push(`note \${x >>> 0}`); } } }"
    @test run_import_libraries(err, "implib_error_text", lib, UInt32(1)) == ("6", ["note 9"])

    # a library not declared is a C library, as before: unsupported
    @test_throws WasmCodegen.UnsupportedConstructs WasmCodegen.compile(implib_add, (Int32, Int64); config = wasi())
    @test_throws WasmCodegen.UnsupportedConstructs WasmCodegen.compile(implib_add, (Int32, Int64);
                                                                       config = wasi(import_libraries = ["implib_other"]))
    # (with trim = :unsafe, a trap where it is, reported in the diagnostics)
    c = WasmCodegen.compile(implib_add, (Int32, Int64); config = wasi(trim = :unsafe, on_unsupported = :trap))
    @test isempty(import_list(c)) && length(c.cgm.diagnostics) == 1
    # floats, as the C ABI passes them; types it cannot pass
    fl = WasmCodegen.compile(implib_float, (Float64,); config = wasi(import_libraries = ["implib_test"]))
    @test import_list(fl) == [("implib_test", "half", ValType[F64], ValType[F64])]
    @test run_import_libraries(fl, "implib_float", "{ implib_test: { half: (x) => x / 2 } }", 3.0) == ("1.5", String[])
    for (f, at, what) in ((implib_i128, (Int128,), "the type Int128, which no scalar of the C ABI"),
                          (implib_any, (Int32,), "the type Any by value"))
        msg = jsp_unsupported(f, at; config = wasi(import_libraries = ["implib_test"]))
        @test msg isa String && occursin(what, msg)
    end

    # the names of WasmCodegen's own imports cannot be declared
    for name in ("wasi_snapshot_preview1", "julia", "julia_io", "julia_anything", "")
        @test_throws ArgumentError WasmCodegen.compile(implib_add, (Int32, Int64); config = wasi(import_libraries = [name]))
    end
    # (for JavaScript too: integers are numbers and BigInts, and the module has no memory)
    js = WasmCodegen.compile(implib_add, (Int32, Int64); config = WasmCodegen.Config(import_libraries = ["implib_test"]))
    @test import_list(js) == [("implib_test", "add", ValType[I32, I64], ValType[I64])]
    @test js.cgm.mod.memory === nothing
    lib = "{ implib_test: { add: (x, y) => { log.push(`add \${x} \${y}`); return BigInt(x) + y; } } }"
    @test run_js_calls(js, lib, [("implib_add", Any[Int32(40), Int64(2)])]) == (["42"], ["add 40 2"])
    # (an empty list changes nothing for either host)
    for host in (:js, :wasi)
        c = WasmCodegen.compile(implib_note, (UInt32,); config = WasmCodegen.Config(; host, trim = :unsafe, on_unsupported = :trap))
        @test isempty(import_list(c))
    end
end
