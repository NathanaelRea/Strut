from std.math import isfinite
from solver.run_case.input_types import ElementInput, element_type_tag, geom_transf_tag
from engine_api.case_builder import CaseBuilder, require_builder


def add_truss(
    mut self: CaseBuilder,
    tag: Int,
    a: Int,
    b: Int,
    area: Float64,
    material: Int,
    kind: String = "truss",
) raises:
    require_builder(
        self.analysis_state.steps == 0
        and tag not in self.elements_state.element_tags
        and a in self.nodes
        and b in self.nodes
    )
    require_builder(material in self.materials_state.material_tags and isfinite(area))
    var element = ElementInput()
    element.id = tag
    element.type = kind
    element.type_tag = element_type_tag(element.type)
    element.geom_tag = geom_transf_tag(element.geom_transf)
    element.node_count = 2
    element.node_1 = a
    element.node_2 = b
    element.area = area
    element.material = material
    self.input.elements.append(element^)
    self.elements_state.element_tags.add(tag)
