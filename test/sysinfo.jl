# `Base.Sys` in a module: of a JavaScript host, Julia's convention for JavaScript VMs (the host
# layer, `trim/host-js.jl`), `Sys.CPU_THREADS` the host's; of WASI, the build machine's. Each
# compilation sets the layer of its host, in one session, and the process keeps its own values.

module SysinfoTests

function sys_text(io::IO)
    println(io, Sys.KERNEL, " ", Sys.ARCH, " ", Sys.MACHINE, " ", Base.MACHINE, " ", Sys.WORD_SIZE, " ", Sys.CPU_THREADS)
    println(io, Sys.isunix(), " ", Sys.isjsvm(), " ", Sys.isapple(), " ", Sys.islinux(), " ", Sys.iswindows(), " ",
            Sys.isbsd(), " ", Sys.isfreebsd(), " ", Sys.isopenbsd(), " ", Sys.isnetbsd(), " ", Sys.isdragonfly())
end
sys_print() = (sys_text(Core.stdout); Int32(0))

# callers native evaluation would fold with the build machine's answers
@noinline on_apple() = Sys.isapple()
@noinline kernel_is(k::Symbol) = Sys.KERNEL === k
# a value whose printing has a default of the OS (as Unitful's exponents, fancy on Apple)
struct Exponent
    n::Int
end
Base.show(io::IO, e::Exponent) = print(io, "x", Sys.isapple() ? "^(" : "^", e.n, Sys.isapple() ? ")" : "")
callers_print() = (println(Core.stdout, on_apple(), " ", kernel_is(:Emscripten), " ", (Exponent(2), Exponent(3))); Int32(0))

# the process's own values
native_values() = (Sys.KERNEL, Sys.ARCH, Sys.MACHINE, Base.MACHINE, Sys.CPU_THREADS, Sys.isapple(), Sys.isunix(),
                   Sys.isjsvm(), Sys.islinux())

end # SysinfoTests

@testset "Base.Sys of the host" begin
    S = SysinfoTests
    native = S.native_values()
    imports(c) = [f.imported[2] for f in c.cgm.mod.funcs if f.imported !== nothing]
    hc = parse(Int, read(`$(node_cmd()) -e "console.log(navigator.hardwareConcurrency)"`, String))
    wasi_expected = sprint(S.sys_text)
    # (alternating hosts, in this worker's one session)
    for host in (:js, :wasi, :js, :wasi)
        c = WasmCodegen.compile(S.sys_print, (); config=WasmCodegen.Config(; host))
        @test Base.invokelatest(S.native_values) == native
        @test wasm_run(c, "sys_print"; rettype=Int32) == 0
        if host === :js
            @test LAST_OUTPUT[] == "Emscripten wasm64 wasm64-unknown-emscripten wasm64-unknown-emscripten 64 $hc\n" *
                                   "true true false false false false false false false false\n"
            @test "cpu_threads" in imports(c)
        else
            @test LAST_OUTPUT[] == wasi_expected
            @test !("cpu_threads" in imports(c))
        end
        c = WasmCodegen.compile(S.callers_print, (); config=WasmCodegen.Config(; host))
        @test Base.invokelatest(S.native_values) == native
        @test wasm_run(c, "callers_print"; rettype=Int32) == 0
        @test LAST_OUTPUT[] == (host === :js ? "false true (x^2, x^3)\n" : sprint(io -> println(io, S.on_apple(),
                                " ", S.kernel_is(:Emscripten), " ", (S.Exponent(2), S.Exponent(3)))))
    end
end
