from solver.run_case.input_types import FiberPatchInput, FiberLayerInput, FiberInput


@fieldwise_init
struct FiberSectionState:
    var patches: List[FiberPatchInput]
    var layers: List[FiberLayerInput]
    var fibers: List[FiberInput]
    var horizontal: List[FiberInput]

    def __init__(out self):
        self.patches = []
        self.layers = []
        self.fibers = []
        self.horizontal = []


def insert_section_pool[
    T: ImplicitlyCopyable & Deinitable
](mut pool: List[T], values: List[T], offset: Int):
    var old_length = len(pool)
    var count = len(values)
    for value in values:
        pool.append(value)
    if count == 0 or offset == old_length:
        return
    for i in range(old_length - 1, offset - 1, -1):
        pool[i + count] = pool[i]
    for i in range(count):
        pool[offset + i] = values[i]
