from materials.uniaxial.catalogue import planar_initial_modulus
from std.math import atan2, cos, hypot, sin, sqrt
from engine_api.case_builder import CaseBuilder, require_builder
from solver.run_case.input_types import SectionInput
from solver.run_case.profile_ldlt import factor_profile_ldlt, solve_profile_ldlt
from solver.eigen import jacobi_symmetric_eigen


def zero_matrix(rows: Int, columns: Int) -> List[List[Float64]]:
    var matrix: List[List[Float64]] = []
    for _ in range(rows):
        var row: List[Float64] = []
        row.resize(columns, 0.0)
        matrix.append(row^)
    return matrix^


def multiply(a: List[List[Float64]], b: List[List[Float64]]) -> List[List[Float64]]:
    var result = zero_matrix(len(a), len(b[0]))
    for i in range(len(a)):
        for k in range(len(b)):
            if a[i][k] != 0.0:
                for j in range(len(b[0])):
                    result[i][j] += a[i][k] * b[k][j]
    return result^


def inverse(a: List[List[Float64]]) raises -> List[List[Float64]]:
    var n = len(a)
    var augmented = zero_matrix(n, 2 * n)
    for i in range(n):
        for j in range(n):
            augmented[i][j] = a[i][j]
        augmented[i][i + n] = 1.0
    for col in range(n):
        var pivot = col
        for i in range(col + 1, n):
            if abs(augmented[i][col]) > abs(augmented[pivot][col]):
                pivot = i
        if abs(augmented[pivot][col]) < 1.0e-14:
            raise Error("unsupported planar eigen singular massless stiffness")
        if pivot != col:
            var pivot_row = augmented[pivot].copy()
            augmented[pivot] = augmented[col].copy()
            augmented[col] = pivot_row^
        var divisor = augmented[col][col]
        for j in range(2 * n):
            augmented[col][j] /= divisor
        for i in range(n):
            if i != col:
                var factor = augmented[i][col]
                if factor != 0.0:
                    for j in range(2 * n):
                        augmented[i][j] -= factor * augmented[col][j]
    var result = zero_matrix(n, n)
    for i in range(n):
        for j in range(n):
            result[i][j] = augmented[i][j + n]
    return result^


def initial_modulus(self: CaseBuilder, tag: Int) raises -> Float64:
    for material in self.input.materials:
        if material.id == tag:
            return planar_initial_modulus(
                material.type,
                material.E,
                material.E0,
                material.fpc,
                material.epsc0,
                material.uniaxial_values,
                material.direct_uniaxial_def.p0,
            )
    raise Error("unsupported material for planar eigen stiffness")


def section_rigidity(self: CaseBuilder, section: SectionInput) raises -> Tuple[Float64, Float64]:
    if section.type == "ElasticSection2d":
        return (section.E * section.A, section.E * section.I)
    if section.type == "AggregatorSection2d" and section.base_section < 0:
        return (
            initial_modulus(self, section.axial_material),
            initial_modulus(self, section.flexural_material),
        )
    if section.type != "FiberSection2d":
        raise Error("unsupported planar eigen section " + section.type)
    var ea = 0.0
    var ei = 0.0
    for i in range(section.fiber_patch_count):
        var patch = self.input.fiber_patches[section.fiber_patch_offset + i]
        var modulus = initial_modulus(self, patch.material)
        var ny = max(1, patch.num_subdiv_y)
        var nz = max(1, patch.num_subdiv_z)
        if patch.type == "rect":
            var dy = (patch.y_j - patch.y_i) / Float64(ny)
            var dz = (patch.z_j - patch.z_i) / Float64(nz)
            var rigidity = modulus * abs(dy * dz)
            for j in range(ny):
                var y = patch.y_i + (Float64(j) + 0.5) * dy
                for _ in range(nz):
                    ea += rigidity
                    ei += rigidity * y * y
        else:
            require_builder(patch.type in ["quad", "quadr"])
            var ys = [patch.y_i, patch.y_j, patch.y_k, patch.y_l]
            var zs = [patch.z_i, patch.z_j, patch.z_k, patch.z_l]
            var area = 0.0
            for j in range(4):
                var next = (j + 1) % 4
                area += ys[j] * zs[next] - ys[next] * zs[j]
            var rigidity = modulus * (abs(0.5 * area) / Float64(ny * nz))
            for j in range(ny):
                var u = (Float64(j) + 0.5) / Float64(ny)
                for k in range(nz):
                    var v = (Float64(k) + 0.5) / Float64(nz)
                    var y = (
                        (1.0 - u) * (1.0 - v) * ys[0]
                        + u * (1.0 - v) * ys[1]
                        + u * v * ys[2]
                        + (1.0 - u) * v * ys[3]
                    )
                    ea += rigidity
                    ei += rigidity * y * y
    for i in range(section.fiber_layer_count):
        var layer = self.input.fiber_layers[section.fiber_layer_offset + i]
        require_builder(layer.type == "straight")
        var rigidity = initial_modulus(self, layer.material) * layer.bar_area
        var bars = max(1, layer.num_bars)
        for j in range(bars):
            var fraction = 0.5 if bars == 1 else Float64(j) / Float64(bars - 1)
            var y = layer.y_start + fraction * (layer.y_end - layer.y_start)
            ea += rigidity
            ei += rigidity * y * y
    return (ea, ei)


def find_section(self: CaseBuilder, tag: Int) raises -> SectionInput:
    for section in self.input.sections:
        if section.id == tag:
            return section
    raise Error("unsupported missing planar eigen section " + String(tag))


def hinge_stiffness(
    self: CaseBuilder, section: SectionInput, length: Float64, c: Float64, s: Float64
) raises -> List[List[Float64]]:
    var hinge = section.hinge_radau
    var hi = hinge.length_i
    var hj = hinge.length_j
    var alpha = 0.5 - 2.0 * (hi + hj) / length
    var beta = 0.5 + 2.0 * (hi - hj) / length
    var positions = [
        0.0,
        8.0 * hi / (3.0 * length),
        beta - alpha / sqrt(3.0),
        beta + alpha / sqrt(3.0),
        1.0 - 8.0 * hj / (3.0 * length),
        1.0,
    ]
    var weights = [hi, 3.0 * hi, alpha * length, alpha * length, 3.0 * hj, hj]
    var end_i = section_rigidity(self, find_section(self, hinge.section_i))
    var end_j = section_rigidity(self, find_section(self, hinge.section_j))
    var interior = (section.E * section.A, section.E * section.I)
    var flexibility = zero_matrix(3, 3)
    for i in range(6):
        var (ea, ei) = end_i if i == 0 else (end_j if i == 5 else interior)
        require_builder(ea != 0.0 and ei != 0.0)
        var a = positions[i] - 1.0
        var b = positions[i]
        var weight = weights[i]
        flexibility[0][0] += weight / ea
        flexibility[1][1] += weight * a * a / ei
        flexibility[1][2] += weight * a * b / ei
        flexibility[2][1] = flexibility[1][2]
        flexibility[2][2] += weight * b * b / ei
    var basic: List[List[Float64]] = [
        [-c, -s, 0.0, c, s, 0.0],
        [-s / length, c / length, 1.0, s / length, -c / length, 0.0],
        [-s / length, c / length, 0.0, s / length, -c / length, 1.0],
    ]
    var transpose = zero_matrix(6, 3)
    for i in range(6):
        for j in range(3):
            transpose[i][j] = basic[j][i]
    return multiply(multiply(transpose, inverse(flexibility)), basic)


def _lowest_planar_modes(
    stiffness: List[List[Float64]],
    mass: List[Float64],
    fixed: List[Bool],
    massful: List[Int],
    modes: Int,
) -> List[Float64]:
    # The default OpenSees eigen analysis applies K^-1 M with ProfileSPD.
    # Keep the massless equations in the factorization. Condensing them and
    # diagonalizing K directly loses the low modes of very stiff frames.
    var free: List[Int] = []
    var first: List[Int] = []
    var starts: List[Int] = []
    var packed: List[Float64] = []
    var active: List[Int] = []
    for i in range(len(fixed)):
        if fixed[i]:
            continue
        if mass[i] > 0.0:
            active.append(len(free))
        free.append(i)
        starts.append(len(packed))
        var top = 0
        while top + 1 < len(free) and stiffness[free[top]][i] == 0.0:
            top += 1
        first.append(top)
        for j in range(top, len(free)):
            packed.append(stiffness[free[j]][i])
    var diagonal: List[Float64] = []
    if not factor_profile_ldlt(first, starts, packed, diagonal):
        return []
    var n = len(active)
    var flexibility = zero_matrix(n, n)
    var rhs = List[Float64](length=len(free), fill=0.0)
    var column: List[Float64] = []
    var scale = 0.0
    for j in range(n):
        rhs[active[j]] = 1.0
        solve_profile_ldlt(first, starts, packed, diagonal, rhs, column)
        rhs[active[j]] = 0.0
        for i in range(j + 1):
            var value = column[active[i]] * sqrt(mass[massful[i]] * mass[massful[j]])
            flexibility[i][j] = value
            flexibility[j][i] = value
            scale = max(scale, abs(value))
    var values: List[Float64] = []
    var vectors: List[List[Float64]] = []
    jacobi_symmetric_eigen(flexibility, values, vectors, max(32, 16 * n * n), scale * 1.0e-15)
    sort(values)
    var result: List[Float64] = []
    for i in range(n - 1, n - modes - 1, -1):
        if values[i] <= scale * 1.0e-15:
            return []
        result.append(1.0 / values[i])
    return result^


def planar_modes(
    self: CaseBuilder, modes: Int, largest: Bool, arpack: Bool = True
) raises -> List[Float64]:
    var ndf = self.dofs
    require_builder(((self.dimension == 1 and ndf == 1) or (self.dimension == 2 and ndf in [2, 3])))
    var ids: List[Int] = []
    for id in self.nodes.keys():
        ids.append(id)
    sort(ids)
    var index: Dict[Int, Int] = {}
    var fixed: List[Bool] = []
    fixed.resize(len(ids) * ndf, False)
    for i in range(len(ids)):
        var node = self.nodes[ids[i]]
        index[ids[i]] = i * ndf
        var constraints = [node.constraint_1, node.constraint_2, node.constraint_3]
        for j in range(node.constraint_count):
            fixed[i * ndf + constraints[j] - 1] = True

    var stiffness = zero_matrix(len(fixed), len(fixed))
    for element in self.input.elements:
        if element.rho != 0.0:
            raise Error("unsupported planar eigen element mass on " + String(element.id))
        var a = index[element.node_1]
        var b = index[element.node_2]
        var directions = [
            element.dir_1,
            element.dir_2,
            element.dir_3,
            element.dir_4,
            element.dir_5,
            element.dir_6,
        ]
        var materials = [
            element.material_1,
            element.material_2,
            element.material_3,
            element.material_4,
            element.material_5,
            element.material_6,
        ]
        if element.type in ["linearElasticSpring", "inerter"]:
            require_builder(False)
        if element.type == "twoNodeLink":
            for i in range(element.material_count):
                require_builder(initial_modulus(self, materials[i]) == 0.0)
            continue
        if element.type == "zeroLength":
            var x1 = element.orient_x_1 if element.has_orient_x else 1.0
            var x2 = element.orient_x_2 if element.has_orient_x else 0.0
            var y1 = element.orient_y_1 if element.has_orient_y else 0.0
            var y2 = element.orient_y_2 if element.has_orient_y else 1.0
            var angle = atan2(x2, x1)
            var sign = 1.0 if x1 * y2 >= x2 * y1 else -1.0
            var c = cos(angle)
            var s = sin(angle)
            for i in range(element.material_count):
                var direction = directions[i]
                var axis = [0.0, 0.0, 0.0]
                if direction == 1:
                    axis[0] = c
                    axis[1] = s
                elif direction == 2 and ndf > 1:
                    axis[0] = -sign * s
                    axis[1] = sign * c
                elif direction == 6 and ndf == 3:
                    axis[2] = sign
                else:
                    continue
                var modulus = initial_modulus(self, materials[i])
                for row in range(ndf):
                    for col in range(ndf):
                        var value = modulus * axis[row] * axis[col]
                        stiffness[a + row][a + col] += value
                        stiffness[b + row][b + col] += value
                        stiffness[a + row][b + col] -= value
                        stiffness[b + row][a + col] -= value
            continue
        var node_i = self.nodes[element.node_1]
        var node_j = self.nodes[element.node_2]
        var dx = node_j.x - node_i.x
        var dy = node_j.y - node_i.y
        var length = hypot(dx, dy)
        if length <= 0.0:
            raise Error("unsupported planar eigen zero length on " + String(element.id))
        var c = dx / length
        var s = dy / length
        if element.type in ["truss", "corotTruss", "fTruss"]:
            var modulus = element.feap_modulus if element.type == "fTruss" else initial_modulus(
                self, element.material
            )
            var axial = modulus * element.area / length
            var direction: List[Float64] = [c, s, -c, -s]
            var dofs: List[Int] = [a, a + 1, b, b + 1]
            if self.dimension == 1:
                direction = [c, -c]
                dofs = [a, b]
            for i in range(len(dofs)):
                for j in range(len(dofs)):
                    stiffness[dofs[i]][dofs[j]] += axial * direction[i] * direction[j]
        else:
            require_builder(
                ndf == 3
                and element.type
                in [
                    "elasticBeamColumn2d",
                    "forceBeamColumn2d",
                    "dispBeamColumn2d",
                ]
            )
            var section = find_section(self, element.section)
            var dofs = [a, a + 1, a + 2, b, b + 1, b + 2]
            if section.type == "HingeRadauSection2d":
                var global_matrix = hinge_stiffness(self, section, length, c, s)
                for i in range(6):
                    for j in range(6):
                        stiffness[dofs[i]][dofs[j]] += global_matrix[i][j]
                continue
            var (ea, ei) = section_rigidity(self, section)
            var axial = ea / length
            var l2 = length * length
            var l3 = l2 * length
            var k = 12.0 * ei / l3
            var m = 6.0 * ei / l2
            var d = 4.0 * ei / length
            var o = 2.0 * ei / length
            var d_end = d
            var m_end = m
            if section.bending_z:
                var factors = section.bending_z.value()
                var rigidity = ei / length
                d = factors[0] * rigidity
                d_end = factors[1] * rigidity
                o = factors[2] * rigidity
                m = (d + o) / length
                m_end = (d_end + o) / length
                k = (m + m_end) / length
            var local: List[List[Float64]] = [
                [axial, 0.0, 0.0, -axial, 0.0, 0.0],
                [0.0, k, m, 0.0, -k, m_end],
                [0.0, m, d, 0.0, -m, o],
                [-axial, 0.0, 0.0, axial, 0.0, 0.0],
                [0.0, -k, -m, 0.0, k, -m_end],
                [0.0, m_end, o, 0.0, -m_end, d_end],
            ]
            var transform = zero_matrix(6, 6)
            var transpose = zero_matrix(6, 6)
            for i in [0, 3]:
                transform[i][i] = c
                transform[i][i + 1] = s
                transform[i + 1][i] = -s
                transform[i + 1][i + 1] = c
                transform[i + 2][i + 2] = 1.0
            for i in range(6):
                for j in range(6):
                    transpose[j][i] = transform[i][j]
            var global_matrix = multiply(multiply(transpose, local), transform)
            for i in range(6):
                for j in range(6):
                    stiffness[dofs[i]][dofs[j]] += global_matrix[i][j]

    var mass: List[Float64] = []
    mass.resize(len(fixed), 0.0)
    for entry in self.input.masses:
        mass[index[entry.node] + entry.dof - 1] += entry.value
    if len(self.input.mp_constraints) > 0:
        var aliases: Dict[Int, Int] = {}
        for constraint in self.input.mp_constraints:
            if constraint.type != "equalDOF":
                raise Error("unsupported planar eigen constraint " + constraint.type)
            var dofs = [
                constraint.dof_1,
                constraint.dof_2,
                constraint.dof_3,
                constraint.dof_4,
                constraint.dof_5,
                constraint.dof_6,
            ]
            for i in range(constraint.dof_count):
                var offset = dofs[i] - 1
                aliases[index[constraint.constrained_node] + offset] = (
                    index[constraint.retained_node] + offset
                )
        var roots: List[Int] = []
        var fixed_roots: List[Bool] = []
        fixed_roots.resize(len(fixed), False)
        for i in range(len(fixed)):
            var root = i
            var hops = 0
            while root in aliases:
                root = aliases[root]
                hops += 1
                require_builder(hops <= len(aliases))
            roots.append(root)
            fixed_roots[root] = fixed_roots[root] or fixed[i]
        var reduced = zero_matrix(len(fixed), len(fixed))
        var reduced_mass: List[Float64] = []
        reduced_mass.resize(len(fixed), 0.0)
        for i in range(len(fixed)):
            var row = roots[i]
            if not fixed_roots[row]:
                reduced_mass[row] += mass[i]
                for j in range(len(fixed)):
                    var col = roots[j]
                    if not fixed_roots[col]:
                        reduced[row][col] += stiffness[i][j]
        for i in range(len(fixed)):
            fixed[i] = fixed_roots[i] or roots[i] != i
        stiffness = reduced^
        mass = reduced_mass^

    var massful: List[Int] = []
    var massless: List[Int] = []
    for i in range(len(fixed)):
        if not fixed[i]:
            if mass[i] > 0.0:
                massful.append(i)
            else:
                massless.append(i)
    var n = len(massful)
    require_builder(n >= modes)
    if arpack and not largest and len(massless) > 0 and modes < n:
        var lowest = _lowest_planar_modes(stiffness, mass, fixed, massful, modes)
        if len(lowest) == modes:
            return lowest^
    var effective = zero_matrix(n, n)
    for i in range(n):
        for j in range(n):
            effective[i][j] = stiffness[massful[i]][massful[j]]
    var ns = len(massless)
    if ns > 0:
        var kss = zero_matrix(ns, ns)
        var kms = zero_matrix(n, ns)
        var ksm = zero_matrix(ns, n)
        for i in range(ns):
            for j in range(ns):
                kss[i][j] = stiffness[massless[i]][massless[j]]
            for j in range(n):
                kms[j][i] = stiffness[massful[j]][massless[i]]
                ksm[i][j] = stiffness[massless[i]][massful[j]]
        var correction = multiply(multiply(kms, inverse(kss)), ksm)
        for i in range(n):
            for j in range(n):
                effective[i][j] -= correction[i][j]
    for i in range(n):
        for j in range(n):
            effective[i][j] /= sqrt(mass[massful[i]] * mass[massful[j]])
    var values: List[Float64] = []
    var vectors: List[List[Float64]] = []
    jacobi_symmetric_eigen(effective, values, vectors, max(32, 16 * n * n), legacy=True)
    sort(values)
    var finite: List[Float64] = []
    for value in values:
        if value > 1.0e-12:
            finite.append(value)
    if len(finite) < modes:
        raise Error("unsupported planar eigen mode count " + String(len(finite)))
    var first = len(finite) - modes if largest else 0
    var selected: List[Float64] = []
    for i in range(first, first + modes):
        selected.append(finite[i])
    return selected^
