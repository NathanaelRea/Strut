from ..args import CommandArgs, require, expect, integers
from std.memory import ArcPointer
from std.collections import Array
from sections.parallel_frame import frame_rigidities
from engine_api.case_builder import CaseBuilder
from solver.run_case.input_types import SectionInput


def parallel_frame_section[
    A: CommandArgs
](builder: CaseBuilder, tag: Int, args: A) raises -> SectionInput:
    """Sum independent frame section stiffnesses in their common deformation basis."""
    expect(args.count() >= 5, "Parallel expects a tag and at least two section tags")
    var section = SectionInput(tag, "ElasticSection" + String(builder.dimension) + "d")
    # EA, EI, and GJ are independent rigidities in the parallel section.
    section.E = 1.0
    section.G = 1.0
    section.elastic_frame_form = "Parallel"
    var rigidities = Array[Float64, 6](fill=0.0)
    var composite = False
    for i in range(3, args.count()):
        var child_tag = args.integer(i)
        var found = False
        for child in builder.input.sections:
            if child.id != child_tag:
                continue
            if child.type == "AggregatorSection" + String(builder.dimension) + "d":
                composite = True
                found = True
                break
            require(child.type == section.type, "unsupported Parallel child " + child.type)
            var values = frame_rigidities(child)
            for mode in range(6):
                if child.elastic_frame_form == "Parallel" and values[mode] != 0.0:
                    rigidities[mode] = 2.0 * values[mode]
                else:
                    rigidities[mode] += values[mode]
            found = True
            break
        require(found, "Parallel section not found " + String(child_tag))
    if composite:
        section.type = "AggregatorSection" + String(builder.dimension) + "d"
        section.parallel_sections = ArcPointer(integers(args, 3, args.count()))
    else:
        section.A = rigidities[0]
        section.I = rigidities[1]
        section.Iz = rigidities[1]
        section.shear_rigidity_y = rigidities[2]
        section.Iy = rigidities[3]
        section.shear_rigidity_z = rigidities[4]
        section.J = rigidities[5]
    return section^
