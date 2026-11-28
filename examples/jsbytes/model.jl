# Bytes for JavaScript: a message the program builds (as a dashboard's update, a few hundred
# bytes of MsgPack, would be) given to a function of the page's own, `page.message`, in one
# call (`Config(import_libraries = ["page"])`); and, to compare, read by the page 4 bytes per
# call of an export, as a module without the import must.

# (a vector of the message's size: a call copies all of its memory)
const MESSAGE = Ref(UInt8[])

"Build a message of `n` bytes (a pattern the page can check); its length."
function build_message(n::Int32)
    MESSAGE[] = UInt8[(i * 7 + 3) % UInt8 for i in 1:n]
    return Int32(length(MESSAGE[]))
end

"Give the message to the page: `page.message(position, length)`, a copy of its bytes in the module's memory."
send_message() = (m = MESSAGE[]; ccall((:message, "page"), Cvoid, (Ptr{UInt8}, Csize_t), m, length(m)); nothing)

"Give the page a text: `page.log(position, length)`, its UTF-8 bytes."
send_text(n::Int32) = (s = string("a message of ", n, " bytes"); ccall((:log, "page"), Cvoid, (Cstring, Csize_t), s, sizeof(s)); nothing)

"The message's 4 bytes from `4i - 3`, little-endian (zeros past its end): reading it by calls."
function message_word(i::Int32)
    m = MESSAGE[]
    w = UInt32(0)
    for k in 0:3
        j = 4 * (Int(i) - 1) + k + 1
        j <= length(m) && (w |= UInt32(m[j]) << (8k))
    end
    return w % Int32
end

const ENTRIES = [(build_message, (Int32,)), (send_message, ()), (send_text, (Int32,)), (message_word, (Int32,))]
