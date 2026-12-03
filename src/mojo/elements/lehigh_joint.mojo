from std.collections import List
from materials.uniaxial.core import UniMaterialDef, UniMaterialState, uni_mat_initial_tangent
from materials.uniaxial.ops import uniaxial_set_trial_strain

comptime JointRow = Array[Float64, 12]
comptime JointProjection = Array[JointRow, 9]


struct LehighJointGeometry(Copyable, Movable):
    var c: Float64
    var s: Float64
    var width: Float64
    var height: Float64

    def __init__(out self, width: Float64, height: Float64, c: Float64, s: Float64):
        self.c = c
        self.s = s
        self.width = width
        self.height = height

    def rows(self, use_local: Bool = False) -> JointProjection:
        var local = JointProjection(fill=JointRow(fill=0.0))
        local[0][0] = -1.0
        local[0][6] = 1.0
        local[1][4] = -1.0
        local[1][10] = 1.0
        local[2][1] = -self.height / self.width
        local[2][3] = -1.0
        local[2][7] = self.height / self.width
        local[2][9] = 1.0
        local[3][2] = -1.0
        local[3][8] = 1.0
        local[4][5] = -1.0
        local[4][11] = 1.0
        local[5][2] = 1.0
        local[5][3] = -2.0 / self.height
        local[5][8] = 1.0
        local[5][9] = 2.0 / self.height
        local[6][1] = 2.0 / self.width
        local[6][5] = 1.0
        local[6][7] = -2.0 / self.width
        local[6][11] = 1.0
        local[7][0] = 1.0
        local[7][3] = -1.0
        local[7][6] = 1.0
        local[7][9] = -1.0
        local[8][1] = -1.0
        local[8][4] = 1.0
        local[8][7] = -1.0
        local[8][10] = 1.0
        if not use_local:
            for spring in range(9):
                for node in range(4):
                    var x = local[spring][3 * node]
                    var y = local[spring][3 * node + 1]
                    local[spring][3 * node] = self.c * x - self.s * y
                    local[spring][3 * node + 1] = self.s * x + self.c * y
        return local^

    def evaluate(
        self,
        u: List[Float64],
        offset: Int,
        state_ids: List[Int],
        definitions: List[UniMaterialDef],
        definition_ids: List[Int],
        mut states: List[UniMaterialState],
        form_tangent: Bool,
        initial: Bool,
    ) -> Tuple[List[Float64], List[Float64]]:
        var forces = List[Float64](length=12, fill=0.0)
        var tangent: List[Float64] = []
        if form_tangent:
            tangent.resize(144, 0.0)
        var projection = self.rows()
        for spring in range(9):
            ref row = projection[spring]
            var strain = 0.0
            for i in range(12):
                strain += row[i] * u[i]
            var id = state_ids[offset + spring]
            ref definition = definitions[definition_ids[id]]
            ref state = states[id]
            uniaxial_set_trial_strain(definition, state, strain)
            var modulus = uni_mat_initial_tangent(definition) if initial else state.tangent_t
            for i in range(12):
                forces[i] += row[i] * state.sig_t
                if form_tangent:
                    for j in range(12):
                        tangent[12 * i + j] += row[i] * modulus * row[j]
        return (forces^, tangent^)

    def record(
        self, response: String, offset: Int, state_ids: List[Int], states: List[UniMaterialState]
    ) -> List[Float64]:
        var result: List[Float64] = []
        if response in ["elementForces", "basicForces", "defo", "Deformation"]:
            for spring in range(9):
                ref state = states[state_ids[offset + spring]]
                result.append(
                    state.sig_t if response in ["elementForces", "basicForces"] else state.eps_t
                )
            return result^
        var projection = self.rows(response in ["localForce", "localForces", "loadedLocalForce"])
        result.resize(12, 0.0)
        for spring in range(9):
            var force = states[state_ids[offset + spring]].sig_t
            for i in range(12):
                result[i] += projection[spring][i] * force
        return result^
