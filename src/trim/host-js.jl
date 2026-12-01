# The JavaScript host's layer (`HOST_LAYERS`, applied by each compilation for `Config(host = :js)`):
# the module reports Julia's convention for JavaScript VMs, as Julia's Emscripten build does
# (`Make.inc`: the OS `emscripten`; the triple, `emcc -m64 -dumpmachine`'s): the kernel
# `:Emscripten` (`Sys.isjsvm()` and `Sys.isunix()`, the others false), the architecture wasm64.
# `Sys.WORD_SIZE` stays 64 (`Int` is 64 bits). `Sys.CPU_THREADS` is the host's, read when the
# module starts (`HOST_GLOBAL_INITS`). Base's choices made when it was built (`@static if`, as
# packages' when they were loaded) stay the build machine's.

@eval Base begin
    const MACHINE = "wasm64-unknown-emscripten"
end

@eval Base.Sys begin
    const ARCH = :wasm64
    const KERNEL = :Emscripten
    const MACHINE = Base.MACHINE::String
end

# (as `sysinfo.jl` defines them: of the kernel)
for f in (:isunix, :islinux, :isbsd, :isapple, :iswindows, :isfreebsd, :isopenbsd, :isnetbsd, :isdragonfly, :isjsvm)
    Core.eval(Base.Sys, :($f() = $(getfield(Base.Sys, f)(Base.Sys.KERNEL))))
end
