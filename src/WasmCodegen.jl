"""
    WasmCodegen

A compiler of Julia programs to WebAssembly (with the GC proposal), working like juliac:
from entry points, the closed world of code they run is collected with Julia's own
inference, structured (IRStructurizer.jl), compiled to Wasm (WasmBuilder.jl), and the
objects it refers to are serialized into the module.
"""
module WasmCodegen

using WasmBuilder
using WasmBuilder: Inst, Func, Global, WModule, TypeRef, RefType, ValType, StorageType,
                   PackedType, FieldType, StructType, ArrayType, SubType, Builder, emit!,
                   typedef, is_unreachable
import IRStructurizer
import Binaryen_jll
using IRStructurizer: StructuredIRCode

const CC = Base.Compiler

include("errors.jl")

"Functions the code generator calls for what Wasm lacks, compiled into the module on demand."
module Runtime
include("runtime/owner.jl")
include("runtime/int128.jl")
include("runtime/io.jl")
include("runtime/methods.jl")
include("runtime/staging.jl")
include("runtime/env.jl")
include("runtime/time.jl")
include("runtime/fs.jl")
include("runtime/showerror.jl")
include("runtime/event.jl")
include("runtime/tasks.jl")
include("runtime/pointers.jl")
include("runtime/clink.jl")
include("runtime/libc.jl")
include("runtime/reinterpret.jl")
include("runtime/hash.jl")
include("runtime/unicode.jl")
include("runtime/operators.jl")
include("runtime/floats.jl")
include("runtime/float16.jl")
include("runtime/errors.jl")
include("runtime/exprs.jl")
include("runtime/types.jl")
include("runtime/eqtable.jl")
include("runtime/jlapi.jl")
include("runtime/regex.jl")
include("runtime/blas.jl")
include("runtime/lapack.jl")
end
include("interpreter.jl")
include("collect.jl")
include("redundancy.jl")
include("prepare.jl")
include("layout.jl")
include("values.jl")
include("context.jl")
include("emit.jl")
include("exceptions.jl")
include("reflection.jl")
include("builtins.jl")
include("memory.jl")
include("outline.jl")
include("intrinsics.jl")
include("intrinsics128.jl")
include("foreigncall.jl")
include("cfunctions.jl")
include("clinkage.jl")
include("runtime_ccalls.jl")
include("pointers.jl")
include("simd128.jl")
include("image.jl")
include("overlays.jl")
include("host.jl")
include("types_runtime.jl")
include("patches.jl")
include("driver.jl")

export compile, Entry, Config, CLinkage, UnsupportedConstructs, install_trim_patches!

function __init__()
    COMPILER_WORLD[] = Base.get_world_counter()
    # (a system image's: by the worlds of the process that made it)
    empty!(RESIDENT_STANDINS)
    RESIDENT_PATCH_MODULE[] === nothing || (RESIDENT_WORLD[] = typemin(UInt))
    Runtime.BUILD_JLOPTIONS[] = Runtime.sanitized_jloptions()
end

end
