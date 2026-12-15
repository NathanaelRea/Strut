from engine_api.builder.nodes import add_node
from engine_api.builder.materials import add_elastic_material
from engine_api.builder.sections import add_generated_elastic_section
from solver.run_case.input_types import SectionInput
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


def append_element(mut self: CaseBuilder, var element: ElementInput) raises:
    require_builder(self.analysis_state.steps == 0)
    require_builder(element.id not in self.elements_state.element_tags)
    element.type_tag = element_type_tag(element.type)
    element.geom_tag = geom_transf_tag(element.geom_transf)
    self.elements_state.element_tags.add(element.id)
    if element.type == "Joint2D" or element.type == "Joint3D":
        self.elements_state.joint_center_tags.add(element.joint_center)
    self.input.elements.append(element^)


def apply_beam_transform(self: CaseBuilder, mut element: ElementInput, transform: Int) raises:
    require_builder(transform in self.transforms)
    var offsets = self.transforms[transform].offsets
    require_builder(abs(offsets).reduce_add() == 0.0 or element.type == "componentElement2d")
    self.transforms[transform].apply(element)
    element.geom_transf_id = transform
    if self.dimension == 2:
        element.has_geom_vecxz = False
        element.geom_vecxz_1 = 0.0
        element.geom_vecxz_2 = 0.0
        element.geom_vecxz_3 = 0.0


def set_element_nodes(self: CaseBuilder, mut element: ElementInput, nodes: List[Int]) raises:
    for node in nodes:
        require_builder(node in self.nodes)
    element.node_count = len(nodes)
    element.node_1 = nodes[0]
    element.node_2 = nodes[1]
    if len(nodes) > 2:
        element.node_3 = nodes[2]
    if len(nodes) > 3:
        element.node_4 = nodes[3]
    if len(nodes) > 4:
        var extra: List[Int] = []
        for i in range(4, len(nodes)):
            extra.append(nodes[i])
        element.solid_extra_nodes = extra^


def generated_axial_material(mut self: CaseBuilder, modulus: Float64) raises -> Int:
    var matching_tag = Optional[Int]()
    for material in self.input.materials:
        if (
            material.type == "Elastic"
            and material.E == modulus
            and material.viscous_coefficient == 0.0
            and material.elastic_negative_modulus.or_else(modulus) == modulus
        ):
            matching_tag = material.id
    if matching_tag:
        return matching_tag.value()
    var tag = 0
    for existing in self.materials_state.material_tags:
        tag = max(tag, existing)
    tag += 1
    add_elastic_material(self, tag, modulus)
    self.materials_state.generated_elastic_moduli.append(modulus)
    return tag


def add_beam_section(mut self: CaseBuilder, var section: SectionInput) raises -> Int:
    var modulus = section.E
    if modulus not in self.materials_state.generated_elastic_moduli:
        _ = generated_axial_material(self, modulus)
        if modulus not in self.materials_state.generated_elastic_moduli:
            self.materials_state.generated_elastic_moduli.append(modulus)
    return add_generated_elastic_section(self, section^)


def add_section_truss(
    mut self: CaseBuilder, tag: Int, a: Int, b: Int, section_tag: Int, kind: String
) raises:
    if section_tag in self.elements_state.axial_section_materials:
        var cached = self.elements_state.axial_section_materials[section_tag]
        add_truss(self, tag, a, b, cached[0], cached[1], kind)
        self.input.elements[len(self.input.elements) - 1].section = section_tag
        return
    for i in range(len(self.input.sections)):
        ref section = self.input.sections[i]
        if section.id == section_tag:
            if section.parallel_sections:
                var truss = ElementInput()
                truss.id = tag
                truss.type = kind
                truss.area = 1.0
                truss.section = section_tag
                set_element_nodes(self, truss, [a, b])
                append_element(self, truss^)
                return
            if (
                section.type in ["AggregatorSection2d", "AggregatorSection3d"]
                and section.axial_material >= 0
                and section.flexural_material < 0
                and section.moment_y_material < 0
                and section.torsion_material < 0
                and section.shear_y_material < 0
                and section.shear_z_material < 0
                and section.base_section < 0
            ):
                add_truss(self, tag, a, b, 1.0, section.axial_material, kind)
                self.input.elements[len(self.input.elements) - 1].section = section_tag
                return
            if section.type not in ["ElasticSection2d", "ElasticSection3d"]:
                raise Error("unsupported " + kind + " section type " + section.type)
            var area = section.A
            var modulus = section.E
            var material = generated_axial_material(self, modulus)
            add_truss(self, tag, a, b, area, material, kind)
            self.input.elements[len(self.input.elements) - 1].section = section_tag
            self.elements_state.axial_section_materials[section_tag] = (area, material)
            return
    raise Error(kind + " section " + String(section_tag) + " not found")


def add_hinge_section(mut self: CaseBuilder, var section: SectionInput) raises -> Int:
    require_builder(self.analysis_state.steps == 0)
    var tag = 0
    for existing in self.input.sections:
        tag = max(tag, existing.id)
    section.id = tag + 1
    self.input.sections.append(section^)
    return tag + 1


comptime BlockPoint = Tuple[Int, Int, Int]


def block_geometry(spatial: Bool) -> List[BlockPoint]:
    if not spatial:
        return [
            (-1, -1, 0),
            (1, -1, 0),
            (1, 1, 0),
            (-1, 1, 0),
            (0, -1, 0),
            (1, 0, 0),
            (0, 1, 0),
            (-1, 0, 0),
            (0, 0, 0),
        ]
    return [
        (-1, -1, -1),
        (1, -1, -1),
        (1, 1, -1),
        (-1, 1, -1),
        (-1, -1, 1),
        (1, -1, 1),
        (1, 1, 1),
        (-1, 1, 1),
        (-1, -1, 0),
        (1, -1, 0),
        (1, 1, 0),
        (-1, 1, 0),
        (0, -1, -1),
        (1, 0, -1),
        (0, 1, -1),
        (-1, 0, -1),
        (0, 0, -1),
        (0, -1, 1),
        (1, 0, 1),
        (0, 1, 1),
        (-1, 0, 1),
        (0, 0, 1),
        (0, -1, 0),
        (1, 0, 0),
        (0, 1, 0),
        (-1, 0, 0),
        (0, 0, 0),
    ]


def complete_block_geometry(
    mut points: Dict[Int, List[Float64]], order: List[Int], dims: Int, spatial: Bool
) raises -> List[Int]:
    var corners = 8 if spatial else 4
    var geometry = block_geometry(spatial)
    for i in range(corners):
        if i not in points:
            raise Error("block requires all corner points")
    var traversal = order.copy() if spatial else List[Int]()
    for i in range(len(geometry)):
        if not spatial:
            traversal.append(i)
        if i in points:
            continue
        var coordinate: List[Float64] = []
        var point = geometry[i]
        for axis in range(dims):
            var total = 0.0
            var correction = 0.0
            var count = 0
            for j in range(corners):
                var corner = geometry[j]
                if (
                    (point[0] == 0 or point[0] == corner[0])
                    and (point[1] == 0 or point[1] == corner[1])
                    and (point[2] == 0 or point[2] == corner[2])
                ):
                    var value = points[j][axis]
                    var next = total + value
                    if spatial:
                        # Match Python's compensated sum when filling 3D geometry points.
                        correction += (total - next) + value if abs(total) >= abs(value) else (
                            value - next
                        ) + total
                    total = next
                    count += 1
            if correction != 0.0:
                total += correction
            coordinate.append(total / Float64(count))
        points[i] = coordinate^
        if spatial:
            traversal.append(i)
    return traversal^


def block_basis(q: Float64) -> Array[Float64, 3]:
    var basis = Array[Float64, 3](fill=0.0)
    basis[0] = 0.5 * q * (q - 1.0)
    basis[1] = 1.0 - q * q
    basis[2] = 0.5 * q * (q + 1.0)
    return basis^


def add_block(
    mut self: CaseBuilder,
    prototype: ElementInput,
    var points: Dict[Int, List[Float64]],
    order: List[Int],
    divisions: BlockPoint,
    first_node: Int,
    first_element: Int,
    count: Int,
    planar_element_divisor: Int = 1,
) raises:
    require_builder(self.analysis_state.steps == 0)
    var spatial = divisions[2] > 0
    var nx = divisions[0]
    var ny = divisions[1]
    var nz = divisions[2]
    var step = 2 if count in [8, 9] and not spatial or count == 27 else 1
    require_builder(nx > 0 and ny > 0 and nx % step == 0 and ny % step == 0 and nz % step == 0)
    var geometry = block_geometry(spatial)
    var traversal = complete_block_geometry(points, order, self.dimension, spatial)
    var width = nx + 1
    var plane = width * (ny + 1)
    for k in range(nz + 1):
        var bz = block_basis(2.0 * Float64(k) / Float64(nz) - 1.0) if spatial else block_basis(0.0)
        for j in range(ny + 1):
            var by = block_basis(2.0 * Float64(j) / Float64(ny) - 1.0)
            for i in range(nx + 1):
                if not spatial and count == 8 and i % 2 == 1 and j % 2 == 1:
                    continue
                var bx = block_basis(2.0 * Float64(i) / Float64(nx) - 1.0)
                var coords: List[Float64] = [0.0, 0.0]
                if self.dimension == 3:
                    coords.append(0.0)
                for p in traversal:
                    var point = geometry[p]
                    var weight = bx[point[0] + 1] * by[point[1] + 1] * bz[point[2] + 1]
                    for axis in range(self.dimension):
                        coords[axis] += weight * points[p][axis]
                add_node(self, first_node + i + width * j + plane * k, coords, self.dofs)
    var permutation = [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        17,
        18,
        19,
        20,
        22,
        23,
        24,
        25,
        16,
        21,
        26,
    ]
    var legacy = spatial and prototype.type.startswith("Brick")
    var tag = first_element
    for k in range(0, max(1, nz), step):
        for j in range(0, ny // planar_element_divisor, step):
            for i in range(0, nx // planar_element_divisor, step):
                var element = prototype.copy()
                element.id = tag
                var nodes: List[Int] = []
                for p in range(count):
                    var point = geometry[permutation[p] if count == 27 else p]
                    var x = i + (point[0] + 1) * step // 2
                    var y = j + ((-point[1] if legacy else point[1]) + 1) * step // 2
                    var z = (
                        k + ((-point[2] if legacy else point[2]) + 1) * step // 2 if spatial else 0
                    )
                    nodes.append(first_node + x + width * y + plane * z)
                set_element_nodes(self, element, nodes)
                append_element(self, element^)
                tag += 1
