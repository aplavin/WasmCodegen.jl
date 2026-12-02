# Julia Tasks on JSPI stacks (`Config(tasks = :jspi)`, `runtime/tasks.jl`, the `julia_task`
# imports of `js/julia_task.mjs`): `tasks_program.jl` compiled and run on Node through
# `tasks.mjs`. `main`'s stdout is compared with native Julia's; the Wasm-only exports check
# waits on the host's handles, deadlocks and the host's lifecycle. (Outside the session of
# patches of `runtests.jl`: the task patches make a session of their own.)

module TasksTests

using Test
import JSON
using ..Main: node_cmd, jspi_flags, WasmCodegen
using WasmCodegen: Entry

include("tasks_program.jl")
const P = TasksProgram

@testset "tasks on JSPI stacks" begin
    # the native output, with Base's scheduler, in a process of its own (one thread)
    prog = joinpath(@__DIR__, "tasks_program.jl")
    native_out = IOBuffer(); native_err = IOBuffer()
    run(pipeline(addenv(`$(Base.julia_cmd()) --startup-file=no --threads=1 --color=no --project=$(Base.active_project())
                         -e "include($(repr(prog))); TasksProgram.main()"`, "JULIA_NUM_THREADS" => "1");
                 stdout=native_out, stderr=native_err))
    native = String(take!(native_out))
    @test endswith(native, "\ndone\n")
    fns = [P.main_safe => (), P.pingpong => (Int32,), P.pingpong_busy => (Int32,),
           P.pingpong_channel => (Int32,), P.shared_handle => (), P.early_return => (),
           P.deadlock_child => (), P.deadlock_root => (), P.deadlock_exit => (), P.child_trap => (Int32,),
           P.root_trap => (Int32,), P.stress => (Int32, Int32), P.task_stats => (),
           P.discarded => (Int32,), P.sleep_then_print => ()]
    c = WasmCodegen.compile([Entry(f, T; name=string(nameof(f))) for (f, T) in fns];
                            config=WasmCodegen.Config(host=:wasi, host_extensions=[:julia_io], tasks=:jspi,
                                                      verify=:error))
    @test isempty(c.cgm.diagnostics)
    # none of the JavaScript host's imports (`julia`) in a module for WASI, the runtime's cases
    # included (`@sync`'s `wait` of the program's own type, `sync_own_wait`, reads the clock)
    @test !any(f -> f.imported !== nothing && f.imported[1] == "julia", c.cgm.mod.funcs)
    wasm = joinpath(mktempdir(), "tasks.wasm")
    write(wasm, c.bytes)
    calls = [Dict("fn" => "main_safe"),
             Dict("fn" => "pingpong", "args" => [10000], "jsTimer" => true),
             Dict("fn" => "pingpong_busy", "args" => [10000], "jsTimer" => true),
             Dict("fn" => "pingpong_channel", "args" => [10000]),
             Dict("fn" => "shared_handle"), Dict("fn" => "early_return"), Dict("fn" => "task_stats", "fresh" => false),
             Dict("fn" => "deadlock_child"), Dict("fn" => "deadlock_root"), Dict("fn" => "deadlock_exit"),
             Dict("fn" => "stress", "args" => [10, 100]), Dict("fn" => "task_stats", "fresh" => false),
             Dict("fn" => "stress", "args" => [1, 1000]),
             Dict("fn" => "child_trap", "args" => [10_000_000], "expectTrap" => true),
             Dict("fn" => "task_stats", "fresh" => false, "expectTrap" => true),
             Dict("fn" => "root_trap", "args" => [10_000_000], "expectTrap" => true),
             Dict("fn" => "discarded", "args" => [70000]),
             Dict("fn" => "pingpong_busy", "args" => [10_000_000], "shutdownAfter" => 20, "expectTrap" => true),
             Dict("fn" => "sleep_then_print", "shutdownAfter" => 20, "settleAfter" => 300, "expectTrap" => true),
             Dict("fn" => "main_safe", "jsHost" => true)]
    out = IOBuffer(); err = IOBuffer()
    cmd = `$(node_cmd()) --disable-warning=ExperimentalWarning $(jspi_flags()) $(joinpath(@__DIR__, "tasks.mjs")) $wasm $(JSON.json(calls))`
    proc = run(pipeline(ignorestatus(cmd); stdout=out, stderr=err))
    errs = String(take!(err))
    @test proc.exitcode == 0
    proc.exitcode == 0 || @info "tasks.mjs stderr" errs
    lines = split(errs, '\n'; keepempty=false)
    rs = [JSON.parse(l[4:end]) for l in lines if startswith(l, "@@ {\"fn\"")]
    downs = [JSON.parse(l[4:end])["shutdown"] for l in lines if startswith(l, "@@ {\"shutdown\"")]
    stdout_wasm = String(take!(out))
    @test length(rs) == length(calls)
    res(i) = (r = rs[i]; haskey(r, "trap") ? error("$(r["fn"]) trapped: $(r["trap"])") : r["result"])
    num(i) = (v = res(i); v isa AbstractString ? parse(Int64, v) : Int64(v))
    # `main`: the same stdout as natively; on stderr, the errors of `errormonitor` and of a
    # Timer's callback, as natively but for the backtraces (natively, `stderr` and
    # `Core.stderr` are not in order: the lines are compared)
    @test res(1) == 0
    @test stdout_wasm[1:something(findfirst("\ndone\n", stdout_wasm), 0:-1)[end]] == native
    error_lines(ls) = sort!([l for l in ls if !isempty(l) && l != "Stacktrace:" && !startswith(l, ' ') && !startswith(l, "@@ ")])
    native_errors = error_lines(split(String(take!(native_err)), '\n'))
    @test native_errors == ["Error in Timer:", "UNHANDLED TASK ERROR: MyError with code 7",
                            "UNHANDLED TASK ERROR: monitored", "in a callback"]
    # (`main` runs twice: on Node's WASI and on js/julia.mjs's)
    @test error_lines(lines) == sort!(repeat(native_errors, 2))
    # (the callback's error as natively without the backtrace: no line break after the text)
    @test occursin("Error in Timer:\nin a callback\n@@ ", errs)
    @test rs[1]["host"]["parked"] == 0 && rs[1]["open"] == 0
    # switches are microtasks without host work (a JavaScript timer does not run meanwhile);
    # with a timer open, the host's event loop turns at each wait (the JavaScript timer runs)
    @test num(2) > 0 && rs[2]["host"]["handoffs"] == 0
    @test num(3) > 0 && rs[3]["host"]["handoffs"] >= 20000 && rs[3]["jsTimerFired"] === true
    @test num(4) > 0
    # several waiters for one handle, one interrupted
    @test res(5) == 0 && occursin("shared 6 interrupted\n", stdout_wasm)
    # a root call that returns with a task parked; the next one runs; the host drops it
    @test res(6) == 0 && rs[6]["host"]["parked"] == 1
    @test num(7) & 0xffffffff == 1
    @test downs[6] == Dict("parked" => 1, "live" => 1)
    # deadlocks: the root call does not return, as the native program hangs (a task waits
    # forever; the root task; after the last task that could run ended)
    @test [get(rs[i], "deadlock", false) for i in 8:10] == [true, true, true]
    @test rs[8]["host"]["parked"] == 2 && rs[9]["host"]["parked"] == 1 && rs[10]["host"]["live"] == 0
    # task ids are reused; 1000 tasks alive at once
    @test num(11) == 10 * 5050 && num(12) & 0xffffffff == 0
    @test num(13) == 500500 && rs[13]["host"]["maxLive"] == 1000
    # a trap in a task or in the root fails the root call; the instance is then unusable
    @test occursin("call stack", rs[14]["trap"]) && rs[14]["terminal"]
    @test occursin("terminal", rs[15]["trap"])
    @test occursin("call stack", rs[16]["trap"]) && rs[16]["terminal"]
    # 70000 Tasks created and never run: they hold no task id
    @test num(17) == 7 << 32
    # the host shut down during a root call: the call fails
    @test occursin("shut down", rs[18]["trap"]) && rs[18]["terminal"]
    # ... while a task waits in the host's poll: it does not run any more
    @test occursin("shut down", rs[19]["trap"]) && !occursin("after the shutdown", stdout_wasm)
    # `main` on js/julia.mjs's WASI (hosts without one): the same stdout as natively
    @test res(20) == 0 && rs[20]["open"] == 0
    @test endswith(stdout_wasm, native)
end

@testset "Config(tasks)" begin
    # without tasks, a module imports and exports nothing of them
    c = WasmCodegen.compile([Entry(+, (Int, Int))])
    @test !occursin("julia_task", String(copy(c.bytes))) && !occursin("jl_task_entry", String(copy(c.bytes)))
    @test_throws ArgumentError WasmCodegen.compile([Entry(+, (Int, Int))]; config=WasmCodegen.Config(tasks=:jspi))
    @test_throws ArgumentError WasmCodegen.compile([Entry(+, (Int, Int))]; config=WasmCodegen.Config(tasks=:threads))
    # Threads.@threads in a program of one task: compiles (making its tasks throws)
    @test WasmCodegen.compile([Entry(P.threads_loops, ())]) isa WasmCodegen.Compilation
end

end # TasksTests
