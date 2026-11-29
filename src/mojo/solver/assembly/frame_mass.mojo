from solver.sparse_pattern import SparseAssembler


struct FrameMass(Movable):
    var element: Int
    var uniform_excitation: Bool
    var rayleigh: Bool
    var dofs: List[Int]
    var matrix: List[Float64]
    var excitation: List[Float64]

    def __init__(
        out self,
        element: Int,
        var dofs: List[Int],
        var matrix: List[Float64],
        uniform_excitation: Bool = True,
        rayleigh: Bool = True,
    ):
        self.element = element
        self.uniform_excitation = uniform_excitation
        self.rayleigh = rayleigh
        self.excitation = []
        self.excitation.resize(len(dofs), 0.0)
        self.dofs = dofs^
        self.matrix = matrix^


def add_frame_mass_sparse(
    masses: List[FrameMass],
    mut assembler: SparseAssembler,
    mut values: List[Float64],
    rayleigh_only: Bool = False,
):
    if len(masses) == 0:
        return
    var unused_free_pool: List[Int] = []
    swap(assembler.values, values)
    for index in range(len(masses)):
        ref mass = masses[index]
        if rayleigh_only and not mass.rayleigh:
            continue
        assembler.add_element_matrix_flat(
            mass.element, unused_free_pool, 0, len(mass.dofs), mass.matrix
        )
    swap(assembler.values, values)


def add_frame_mass_reduced(
    masses: List[FrameMass],
    free_index: List[Int],
    offsets: List[Int],
    dofs: List[Int],
    coeffs: List[Float64],
    mut matrix: List[List[Float64]],
):
    for index in range(len(masses)):
        ref mass = masses[index]
        var count = len(mass.dofs)
        for i in range(count):
            var row = mass.dofs[i]
            for j in range(count):
                var value = mass.matrix[i * count + j]
                var col = mass.dofs[j]
                for a in range(offsets[row], offsets[row + 1]):
                    var free_a = free_index[dofs[a]]
                    if free_a < 0:
                        continue
                    for b in range(offsets[col], offsets[col + 1]):
                        var free_b = free_index[dofs[b]]
                        if free_b >= 0:
                            matrix[free_a][free_b] += value * coeffs[a] * coeffs[b]


def clear_frame_excitation(mut masses: List[FrameMass]):
    for i in range(len(masses)):
        for d in range(len(masses[i].excitation)):
            masses[i].excitation[d] = 0.0


def add_frame_excitation(
    mut masses: List[FrameMass],
    direction: Int,
    acceleration: Float64,
    scale: Float64,
    mut inertia: List[Float64],
):
    # OpenSees subtracts the stored excitation load twice in its inertia-inclusive
    # residual and once in its global resisting force recorder.
    for index in range(len(masses)):
        ref mass = masses[index]
        if not mass.uniform_excitation:
            continue
        var count = len(mass.dofs)
        var opposite = direction + count // 2
        for i in range(count):
            var load = acceleration * (
                mass.matrix[i * count + direction] + mass.matrix[i * count + opposite]
            )
            mass.excitation[i] += load
            inertia[mass.dofs[i]] -= scale * load


def add_frame_recorded_excitation(
    masses: List[FrameMass],
    element: Int,
    mut force: List[Float64],
):
    var first = 0
    var last = len(masses)
    while first < last:
        var middle = (first + last) // 2
        if masses[middle].element < element:
            first = middle + 1
        else:
            last = middle
    if first < len(masses) and masses[first].element == element:
        for i in range(len(force)):
            force[i] += masses[first].excitation[i]
