from std.os import abort
from elements.pipe_kernel import PipeElementData, PipeVector, PipeBasicVector, pipe_uniform_load
from solver.run_case.input_types import ElementLoadInput, ElementLoadTypeTag


def pipe_member_loads(
    pipe: PipeElementData,
    loads: List[ElementLoadInput],
    offsets: List[Int],
    pool: List[Int],
    index: Int,
    scale: Float64,
    mut force: List[Float64],
) -> PipeBasicVector:
    if len(offsets) == 0 or offsets[index] == offsets[index + 1]:
        return PipeBasicVector(0)
    var total = PipeVector(0)
    for i in range(offsets[index], offsets[index + 1]):
        ref load = loads[pool[i]]
        if load.type_tag != ElementLoadTypeTag.BeamUniform:
            abort("Pipe supports only full-length uniform member loads")
        total += PipeVector(load.wx, load.wy, load.wz, 0) * scale
    return pipe_uniform_load(pipe, total, force)
