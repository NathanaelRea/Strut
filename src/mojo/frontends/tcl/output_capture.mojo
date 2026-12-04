from std.memory.alloc import unsafe_alloc
from std.ffi import external_call
from std.sys._libc import FILE_ptr, fclose


struct OutputCapture:
    var target: Int32
    var saved: Int32
    var file: FILE_ptr
    var fd: Int32

    def __init__(out self, target: Int32) raises:
        var file = external_call["tmpfile", FILE_ptr]()
        if not file:
            raise Error("could not buffer Tcl output")
        var fd = external_call["fileno", Int32](file)
        var saved = external_call["dup", Int32](target)
        if saved < 0 or external_call["dup2", Int32](fd, target) < 0:
            if saved >= 0:
                _ = external_call["close", Int32](saved)
            _ = fclose(file)
            raise Error("could not redirect Tcl output")
        self.target = target
        self.saved = saved
        self.file = file
        self.fd = fd

    def restore(mut self, publish: Bool):
        if self.saved < 0:
            return
        _ = external_call["fflush", Int32](FILE_ptr())
        _ = external_call["dup2", Int32](self.saved, self.target)
        _ = external_call["close", Int32](self.saved)
        self.saved = -1
        if publish:
            _ = external_call["lseek", Int](self.fd, Int(0), Int32(0))
            var bytes = unsafe_alloc[UInt8](8192)
            while True:
                var count = external_call["read", Int](self.fd, bytes, Int(8192))
                if count <= 0:
                    break
                var offset = 0
                while offset < count:
                    var written = external_call["write", Int](
                        self.target, bytes.unsafe_offset(offset), count - offset
                    )
                    if written <= 0:
                        break
                    offset += written
            bytes.unsafe_free()
        _ = fclose(self.file)

    def __deinit__(deinit self):
        self.restore(True)
