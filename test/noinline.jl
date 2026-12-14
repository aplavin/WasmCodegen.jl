# A method declared `@noinline` keeps a function of its own in the optimized module, called
# where it is used, as natively: Binaryen inlines every function with one caller otherwise.
@noinline noinline_callee(x::Int) = x * x + 3x
noinline_caller(x::Int) = noinline_callee(x) + 1

@testset "noinline" begin
    c = WasmCodegen.compile(noinline_caller, (Int,); config = test_config(optimize = `-O3 -g`))
    text = mktemp() do path, io
        write(io, c.bytes)
        close(io)
        read(`$(WasmCodegen.Binaryen_jll.wasmdis()) $path`, String)
    end
    @test occursin(r"\(func \$noinline_callee_\d+\.noinline ", text)
    @test occursin(r"\(call \$noinline_callee_\d+\.noinline\n", text)
    @test wasm_run(c, "noinline_caller", 5; rettype = Int) == 41
end
