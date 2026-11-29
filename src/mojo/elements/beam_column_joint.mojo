from std.math import sqrt
from std.os import abort

from dense_linalg import lu_factorize_into, lu_solve_into
from elements.utils import _zero_matrix, _ensure_zero_vector
from materials import UniMaterialDef, UniMaterialState, uniaxial_commit, uniaxial_set_trial_strain
from solver.run_case.input_types import NodeInput


def _joint_compatibility(
    height: Float64,
    width: Float64,
    height_factor: Float64,
    width_factor: Float64,
) -> List[List[Float64]]:
    var B = _zero_matrix(13, 16)
    var hw = width * width_factor * 0.5
    var hh = height * height_factor * 0.5
    var wide = (1.0 + width_factor) * 0.5
    var narrow = (1.0 - width_factor) * 0.5
    var tall = (1.0 + height_factor) * 0.5
    var short = (1.0 - height_factor) * 0.5
    B[0][1] = -1.0
    B[0][2] = hw
    B[0][13] = narrow
    B[0][15] = wide
    B[1][1] = -1.0
    B[1][2] = -hw
    B[1][13] = wide
    B[1][15] = narrow
    B[2][0] = 1.0
    B[2][12] = -1.0
    B[3][3] = 1.0
    B[3][5] = hh
    B[3][12] = -tall
    B[3][14] = -short
    B[4][3] = 1.0
    B[4][5] = -hh
    B[4][12] = -short
    B[4][14] = -tall
    B[5][4] = 1.0
    B[5][13] = -1.0
    B[6][7] = 1.0
    B[6][8] = -hw
    B[6][13] = -narrow
    B[6][15] = -wide
    B[7][7] = 1.0
    B[7][8] = hw
    B[7][13] = -wide
    B[7][15] = -narrow
    B[8][6] = 1.0
    B[8][14] = -1.0
    B[9][9] = -1.0
    B[9][11] = -hh
    B[9][12] = tall
    B[9][14] = short
    B[10][9] = -1.0
    B[10][11] = hh
    B[10][12] = short
    B[10][14] = tall
    B[11][10] = 1.0
    B[11][15] = -1.0
    B[12][12] = -1.0 / height
    B[12][13] = 1.0 / width
    B[12][14] = 1.0 / height
    B[12][15] = -1.0 / width
    return B^


def _joint_axis(a: NodeInput, b: NodeInput) -> SIMD[DType.float64, 4]:
    return SIMD[DType.float64, 4](b.x - a.x, b.y - a.y, b.z - a.z, 0.0)


struct BeamColumnJoint(Copyable, Movable):
    var compatibility: List[List[Float64]]
    var definitions: List[UniMaterialDef]
    var states: List[UniMaterialState]
    var internal: List[Float64]
    var committed_internal: List[Float64]

    def __init__(
        out self,
        nodes: List[NodeInput],
        ndf: Int,
        height_factor: Float64,
        width_factor: Float64,
        var definitions: List[UniMaterialDef],
    ):
        var x = _joint_axis(nodes[3], nodes[1])
        var y = _joint_axis(nodes[0], nodes[2])
        var width = sqrt((x * x).reduce_add())
        var height = sqrt((y * y).reduce_add())
        var planar_height = height_factor if ndf == 3 else 1.0
        var planar_width = width_factor if ndf == 3 else 1.0
        if width * planar_width <= 1.0e-12 or height * planar_height <= 1.0e-12:
            abort("beamColumnJoint requires positive joint dimensions")
        var planar = _joint_compatibility(height, width, planar_height, planar_width)
        if ndf == 3:
            self.compatibility = planar^
        else:
            for row in [0, 1, 6, 7]:
                for col in range(16):
                    planar[row][col] *= width_factor
            for row in [3, 4, 9, 10]:
                for col in range(16):
                    planar[row][col] *= height_factor
            x /= width
            y /= height
            var z = SIMD[DType.float64, 4](
                x[1] * y[2] - y[1] * x[2],
                x[2] * y[0] - x[0] * y[2],
                x[0] * y[1] - y[0] * x[1],
                0.0,
            )
            var B = _zero_matrix(13, 28)
            for spring in range(13):
                for node in range(4):
                    for component in range(3):
                        B[spring][6 * node + component] = (
                            planar[spring][3 * node] * x[component]
                            + planar[spring][3 * node + 1] * y[component]
                        )
                        B[spring][6 * node + 3 + component] = (
                            planar[spring][3 * node + 2] * z[component]
                        )
                for d in range(4):
                    B[spring][24 + d] = planar[spring][12 + d]
            self.compatibility = B^
        self.states = []
        for i in range(len(definitions)):
            self.states.append(UniMaterialState(definitions[i]))
        self.definitions = definitions^
        self.internal = [0.0, 0.0, 0.0, 0.0]
        self.committed_internal = self.internal.copy()

    def commit(mut self):
        self.committed_internal = self.internal.copy()
        for i in range(len(self.states)):
            uniaxial_commit(self.states[i])

    def evaluate(
        mut self,
        u: List[Float64],
        form_tangent: Bool,
        mut stiffness: List[Float64],
    ) -> List[Float64]:
        var dofs = len(u)
        var b = self.committed_internal.copy()
        var pivot: List[Int] = []
        var work: List[Float64] = []
        var correction: List[Float64] = []
        var residual: List[Float64] = [0.0, 0.0, 0.0, 0.0]
        var interior = _zero_matrix(4, 4)
        for iteration in range(100):
            _ensure_zero_vector(residual, 4)
            for i in range(4):
                _ensure_zero_vector(interior[i], 4)
            for s in range(13):
                ref row = self.compatibility[s]
                var strain = 0.0
                for d in range(dofs):
                    strain += row[d] * u[d]
                for d in range(4):
                    strain += row[dofs + d] * b[d]
                ref state = self.states[s]
                uniaxial_set_trial_strain(self.definitions[s], state, strain)
                for i in range(4):
                    residual[i] += row[dofs + i] * state.sig_t
                    for j in range(4):
                        interior[i][j] += row[dofs + i] * state.tangent_t * row[dofs + j]
            var error = 0.0
            for r in residual:
                error += r * r
            if sqrt(error) <= 1.0e-12 or iteration == 99:
                break
            lu_factorize_into(interior, pivot)
            lu_solve_into(interior, pivot, residual, work, correction)
            for i in range(4):
                b[i] -= correction[i]
        self.internal = b^
        var force: List[Float64] = []
        force.resize(dofs, 0.0)
        for s in range(13):
            ref row = self.compatibility[s]
            for d in range(dofs):
                force[d] += row[d] * self.states[s].sig_t
        if not form_tangent:
            return force^

        _ensure_zero_vector(stiffness, dofs * dofs)
        var coupling = _zero_matrix(dofs, 4)
        for s in range(13):
            ref row = self.compatibility[s]
            var k = self.states[s].tangent_t
            for i in range(dofs):
                for j in range(dofs):
                    stiffness[i * dofs + j] += row[i] * k * row[j]
                for j in range(4):
                    coupling[i][j] += row[i] * k * row[dofs + j]
        lu_factorize_into(interior, pivot)
        for j in range(dofs):
            lu_solve_into(interior, pivot, coupling[j], work, correction)
            for i in range(dofs):
                for k in range(4):
                    stiffness[i * dofs + j] -= coupling[i][k] * correction[k]
        return force^
