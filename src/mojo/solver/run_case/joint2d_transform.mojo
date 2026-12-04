from solver.sparse_pattern import ElementScatterMap
from std.math import hypot
from elements.joint3d import Joint3DArm


@fieldwise_init
struct Joint2DArm(Copyable, Movable):
    var arm: Int
    var center: Int
    var dx: Float64
    var dy: Float64
    var mode: Int
    var fixes_rotation: Bool


struct Joint2DStep(Movable):
    var offset: List[Float64]
    var previous: List[Float64]
    var spatial_arms: List[Joint3DArm]

    def __init__(out self):
        self.offset = []
        self.previous = []
        self.spatial_arms = []

    def begin(
        mut self,
        arms: List[Joint2DArm],
        committed: List[Float64],
        constrained: List[Bool],
        row_offsets: List[Int],
        dofs: List[Int],
        mut coefficients: List[Float64],
    ):
        if len(arms) == 0 and len(self.spatial_arms) == 0:
            return
        self.offset.resize(len(committed), 0.0)
        self.previous = committed.copy()
        for arm in arms:
            if arm.mode != 0:
                coefficients[row_offsets[arm.arm] + 2] = -(
                    committed[arm.arm + 1] + arm.dy - committed[arm.center + 1]
                )
                coefficients[row_offsets[arm.arm + 1] + 2] = (
                    committed[arm.arm] + arm.dx - committed[arm.center]
                )
            var resets = False
            for i in range(3 if arm.fixes_rotation else 2):
                var row = arm.arm + i
                for term in range(row_offsets[row], row_offsets[row + 1]):
                    resets = resets or constrained[dofs[term]]
            for i in range(3 if arm.fixes_rotation else 2):
                var row = arm.arm + i
                var value = 0.0 if resets else committed[row]
                for term in range(row_offsets[row], row_offsets[row + 1]):
                    var master = dofs[term]
                    if not resets or not constrained[master]:
                        value -= coefficients[term] * committed[master]
                self.offset[row] = value

        for arm in self.spatial_arms:
            if arm.mode != 0:
                var matrix = arm.matrix(committed)
                for i in range(6):
                    var base = row_offsets[arm.arm + i]
                    for j in range(8):
                        coefficients[base + j] = matrix[i][j]
            var resets = False
            for term in range(row_offsets[arm.arm], row_offsets[arm.arm + 6]):
                resets = resets or constrained[dofs[term]]
            for i in range(6):
                var row = arm.arm + i
                var value = 0.0 if resets else committed[row]
                for term in range(row_offsets[row], row_offsets[row + 1]):
                    var master = dofs[term]
                    if not resets or not constrained[master]:
                        value -= coefficients[term] * committed[master]
                self.offset[row] = value

    def restore(mut self, arms: List[Joint2DArm], mut displacement: List[Float64]):
        for arm in arms:
            for i in range(3 if arm.fixes_rotation else 2):
                var dof = arm.arm + i
                displacement[dof] += self.offset[dof]
        for arm in self.spatial_arms:
            for i in range(6):
                var dof = arm.arm + i
                displacement[dof] += self.offset[dof]
        for i in range(len(displacement)):
            self.previous[i] = displacement[i]

    def prepare_increment(
        mut self,
        arms: List[Joint2DArm],
        row_offsets: List[Int],
        dofs: List[Int],
        coefficients: List[Float64],
    ):
        for arm in arms:
            if arm.mode == 2:
                # TransformationDOF_Group obtains the transformation before
                # writing the increment. That lookup projects the old arm.
                _project_joint2d_arm(arm, self.previous)
                for i in range(2):
                    var row = arm.arm + i
                    var value = self.previous[row]
                    for term in range(row_offsets[row], row_offsets[row + 1]):
                        value -= coefficients[term] * self.previous[dofs[term]]
                    self.offset[row] = value

        for arm in self.spatial_arms:
            if arm.mode == 2:
                arm.project(self.previous)
                for i in range(3):
                    var row = arm.arm + i
                    var value = self.previous[row]
                    for term in range(row_offsets[row], row_offsets[row + 1]):
                        value -= coefficients[term] * self.previous[dofs[term]]
                    self.offset[row] = value

    def project_spatial_arms(self, mut displacement: List[Float64]):
        for arm in self.spatial_arms:
            if arm.mode == 2:
                arm.project(displacement)


def _project_joint2d_arm(arm: Joint2DArm, mut displacement: List[Float64]):
    var dx = displacement[arm.arm] + arm.dx - displacement[arm.center]
    var dy = displacement[arm.arm + 1] + arm.dy - displacement[arm.center + 1]
    var scale = hypot(arm.dx, arm.dy) / hypot(dx, dy)
    displacement[arm.arm] = dx * scale + displacement[arm.center] - arm.dx
    displacement[arm.arm + 1] = dy * scale + displacement[arm.center + 1] - arm.dy


def project_joint2d_arms(arms: List[Joint2DArm], mut displacement: List[Float64]):
    for arm in arms:
        if arm.mode == 2:
            _project_joint2d_arm(arm, displacement)


def refresh_joint2d_scatter(
    mut scatter: ElementScatterMap,
    element_dofs: List[Int],
    free_index: List[Int],
    row_offsets: List[Int],
    mpc_dofs: List[Int],
    coefficients: List[Float64],
):
    scatter.unit_terms = False
    for element in range(scatter.elem_count):
        var unit = True
        for i in range(scatter.elem_dof_start[element], scatter.elem_dof_start[element + 1]):
            var term = scatter.dof_term_start[i]
            var original = element_dofs[i]
            for slot in range(row_offsets[original], row_offsets[original + 1]):
                if free_index[mpc_dofs[slot]] >= 0:
                    scatter.term_coeff[term] = coefficients[slot]
                    unit = unit and coefficients[slot] == 1.0
                    term += 1
            unit = unit and term - scatter.dof_term_start[i] <= 1
        scatter.elem_unit_terms[element] = unit
