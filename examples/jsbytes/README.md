# Bytes for JavaScript

A program giving bytes to JavaScript: a message built in Julia (as a dashboard's update, a
few hundred bytes of MsgPack, would be) given to a function of the page's own in one call.
`Config(import_libraries = ["page"])` makes `ccall((:message, "page"), Cvoid, (Ptr{UInt8},
Csize_t), msg, length(msg))` a call of the import `page.message(position, length)`, by the C ABI:
the position of a copy of the message's bytes in the module's memory, which
`host.bytes(position, length)` of `js/julia.mjs` gives as a `Uint8Array` (`model.jl`, `run.mjs`).
A `String` is passed the same way, as a `Cstring` (`host.string` decodes it).

```
julia +1.13 --project=. -e 'using Pkg; Pkg.instantiate()'
julia +1.13 --project=. build.jl    # jsbytes.wasm
node run.mjs                        # the message both ways, and their times
```

`run.mjs` also reads the message as a module without the import must, 4 bytes per call of
an export (`message_word`), checks that both give the same bytes, and times each for a
message of 1 KiB. In Node 24, giving it takes about 1.6 µs, reading it by 256 calls about
8 µs.
