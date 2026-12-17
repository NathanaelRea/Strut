"""Worker scheduling and bulk memory passes."""

# Memory and scheduling. Below these sizes the worker wakeup or system call
# costs more than the work it saves.
comptime BULK_MIN_ELEMENTS = 262_144
comptime BULK_ELEMENTS_PER_WORKER = 65_536

# Chunks per worker in an overlapped batch. The caller joins after its
# scatter, so workers claim chunks as they finish them; more chunks shorten
# the tail at the join.
comptime PIPELINE_CHUNKS_PER_WORKER = 8
