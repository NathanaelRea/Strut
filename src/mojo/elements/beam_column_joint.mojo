from elements.joint_material_response import joint_uniaxial_response, joint_uniaxial_commit_energy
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


def _joint_dot(a: List[Float64], b: List[Float64]) -> Float64:
    var result = 0.0
    for i in range(len(a)):
        result += a[i] * b[i]
    return result


struct BeamColumnJoint(Copyable, Movable):
    var compatibility: List[List[Float64]]
    var recorder_compatibility: List[List[Float64]]
    var external_projection: List[List[Float64]]
    var height: Float64
    var width: Float64
    var external: List[Float64]
    var committed_external: List[Float64]
    var spring_energy: List[Float64]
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
        self.height = height * planar_height
        self.width = width * planar_width
        self.recorder_compatibility = planar.copy()
        self.external_projection = []
        self.external = []
        self.external.resize(4 * ndf, 0.0)
        self.committed_external = self.external.copy()
        self.spring_energy = []
        self.spring_energy.resize(len(definitions), 0.0)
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
            self.external_projection = _zero_matrix(12, 24)
            for node in range(4):
                for component in range(3):
                    self.external_projection[3 * node][6 * node + component] = x[component]
                    self.external_projection[3 * node + 1][6 * node + component] = y[component]
                    self.external_projection[3 * node + 2][6 * node + 3 + component] = z[component]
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
        self.committed_external = self.external.copy()
        self.committed_internal = self.internal.copy()
        for i in range(len(self.states)):
            self.spring_energy[i] += joint_uniaxial_commit_energy(
                self.definitions[i], self.states[i]
            )
            uniaxial_commit(self.states[i])

    def _spring_response(
        mut self,
        external: List[Float64],
        internal: List[Float64],
        mut forces: List[Float64],
        mut tangents: List[Float64],
        mut residual: List[Float64],
        mut jacobian: List[List[Float64]],
        form_jacobian: Bool,
    ):
        var dofs = len(external)
        _ensure_zero_vector(residual, 4)
        if form_jacobian:
            for i in range(4):
                _ensure_zero_vector(jacobian[i], 4)
        for s in range(13):
            ref row = self.compatibility[s]
            var strain = 0.0
            for d in range(dofs):
                strain += row[d] * external[d]
            for d in range(4):
                strain += row[dofs + d] * internal[d]
            ref state = self.states[s]
            uniaxial_set_trial_strain(self.definitions[s], state, strain)
            forces[s] = state.sig_t
            tangents[s] = state.tangent_t
            for i in range(4):
                residual[i] += row[dofs + i] * forces[s]
                if form_jacobian:
                    for j in range(4):
                        jacobian[i][j] += row[dofs + i] * tangents[s] * row[dofs + j]

    def _line_search_residual(
        mut self,
        external: List[Float64],
        internal: List[Float64],
        correction: List[Float64],
        increment: Float64,
    ) -> Float64:
        var candidate = internal.copy()
        for i in range(4):
            candidate[i] += increment * correction[i]
        var forces: List[Float64] = []
        forces.resize(13, 0.0)
        var tangents: List[Float64] = []
        tangents.resize(13, 0.0)
        var residual: List[Float64] = []
        var unused: List[List[Float64]] = []
        self._spring_response(external, candidate, forces, tangents, residual, unused, False)
        return -_joint_dot(correction, residual)

    def _line_search(
        mut self,
        external: List[Float64],
        internal: List[Float64],
        correction: List[Float64],
        previous_energy: Float64,
        energy: Float64,
    ) -> Float64:
        var start_ratio = 0.0
        if previous_energy != 0.0:
            start_ratio = abs(energy / previous_energy)
        if start_ratio <= 0.8 or energy == previous_energy:
            return 1.0
        var eta = 1.0
        var upper = 1.0
        var lower = 0.0
        var previous_eta = 1.0
        var upper_energy = energy
        var lower_energy = previous_energy
        var ratio = start_ratio
        while upper_energy * lower_energy > 0.0 and upper < 10.0:
            upper *= 2.0
            upper_energy = self._line_search_residual(
                external, internal, correction, upper - previous_eta
            )
            ratio = abs(upper_energy / previous_energy)
            if ratio < 0.8:
                return upper
            previous_eta = upper
        if upper_energy * lower_energy > 0.0:
            return 1.0
        for _ in range(20):
            if ratio <= 0.8:
                break
            eta = 0.5 * (upper + lower)
            if ratio > start_ratio:
                eta = 1.0
            var candidate_energy = self._line_search_residual(
                external, internal, correction, eta - previous_eta
            )
            ratio = abs(candidate_energy / previous_energy)
            previous_eta = eta
            var product = candidate_energy * upper_energy
            if product < 0.0:
                lower = eta
                lower_energy = candidate_energy
            elif product == 0.0:
                break
            else:
                upper = eta
                upper_energy = candidate_energy
            if lower_energy == upper_energy:
                break
        return eta

    def _update_internal(
        mut self,
        external: List[Float64],
        mut forces: List[Float64],
        mut tangents: List[Float64],
        mut jacobian: List[List[Float64]],
    ):
        var is_3d = len(external) == 24
        var old_internal = self.committed_internal.copy() if is_3d else self.internal.copy()
        var internal = old_internal.copy()
        var external_base = self.committed_external.copy()
        var external_increment = external.copy()
        for i in range(len(external)):
            external_increment[i] -= external_base[i]
        var trial_external = external.copy()
        var correction: List[Float64] = []
        correction.resize(4, 0.0)
        var residual: List[Float64] = []
        var previous_residual: List[Float64] = []
        previous_residual.resize(4, 0.0)
        var pivots: List[Int] = []
        var work: List[Float64] = []
        var load = 0.0
        var increment = 1.0
        var max_iterations = 20
        var iterations = 0
        var accepted_since_cutback = 0
        var line_search = False
        var tol = 1.0e-12
        var displacement_tolerance = max(tol, tol * sqrt(_joint_dot(internal, internal)))
        var correction_norm = displacement_tolerance
        var force_tolerance = tol
        var energy_tolerance = tol

        while load < 1.0 and iterations < 1000:
            for i in range(len(external)):
                trial_external[i] = external_base[i] + external_increment[i]
            var converged = False
            var accept_small_increment = False
            for count in range(1, max_iterations + 1):
                self._spring_response(
                    trial_external, internal, forces, tangents, residual, jacobian, True
                )
                iterations += 1
                var force_norm = sqrt(_joint_dot(residual, residual))
                var energy_norm = abs(_joint_dot(residual, correction))
                if iterations == 1:
                    force_tolerance = max(tol, tol * force_norm)
                elif iterations == 2:
                    energy_tolerance = max(tol, tol * energy_norm)
                var cutback_force = max(tol, force_tolerance * increment)
                var cutback_energy = max(tol, energy_tolerance * increment)
                var current_force = tol if is_3d else cutback_force
                var current_energy = tol if is_3d else cutback_energy
                if (
                    force_norm < current_force
                    or (energy_norm < current_energy and count > 1)
                    or correction_norm < displacement_tolerance
                    or increment < 1.0e-3
                ):
                    converged = True
                    load += increment
                    if abs(1.0 - load) < tol:
                        load = 1.0
                    accept_small_increment = is_3d and (
                        force_norm > cutback_force
                        or energy_norm > energy_tolerance
                        or correction_norm > displacement_tolerance
                    )
                    break

                var factored = jacobian.copy()
                lu_factorize_into(factored, pivots)
                lu_solve_into(factored, pivots, residual, work, correction)
                for i in range(4):
                    correction[i] = -correction[i]
                correction_norm = sqrt(_joint_dot(correction, correction))
                var multiplier = 1.0
                if line_search:
                    var previous_energy = _joint_dot(correction, previous_residual)
                    var energy = _joint_dot(correction, residual)
                    if abs(energy) > tol * previous_energy:
                        var eta = self._line_search(
                            trial_external, internal, correction, previous_energy, energy
                        )
                        if abs(eta) > 0.001:
                            multiplier = eta
                    previous_residual = residual.copy()
                for i in range(4):
                    internal[i] += multiplier * correction[i]

            if load >= 1.0:
                break
            if not converged:
                accepted_since_cutback = 0
                max_iterations = 25
                internal = old_internal.copy()
                _ensure_zero_vector(correction, 4)
                if line_search:
                    increment *= 0.1
                    for i in range(len(external_increment)):
                        external_increment[i] *= 0.1
                else:
                    line_search = True
                continue

            max_iterations = 10
            accepted_since_cutback += 1
            correction_norm = displacement_tolerance
            for i in range(len(external_base)):
                external_base[i] += external_increment[i]
            if accepted_since_cutback < max_iterations or accept_small_increment:
                if load + increment > 1.0:
                    var ratio = (1.0 - load) / increment
                    for i in range(len(external_increment)):
                        external_increment[i] *= ratio
                    increment = 1.0 - load
                    accepted_since_cutback = 9
            else:
                accepted_since_cutback = 0
                increment *= 10.0
                if load + increment > 1.0:
                    var ratio = (1.0 - load) / increment
                    for i in range(len(external_base)):
                        external_base[i] += external_increment[i] * ratio
                    increment = 1.0 - load
                    accepted_since_cutback = 9

        self.external = external.copy()
        self.internal = internal^

    def evaluate(
        mut self,
        u: List[Float64],
        form_tangent: Bool,
        mut stiffness: List[Float64],
    ) -> List[Float64]:
        var dofs = len(u)
        var pivot: List[Int] = []
        var work: List[Float64] = []
        var correction: List[Float64] = []
        var forces: List[Float64] = []
        forces.resize(13, 0.0)
        var tangents: List[Float64] = []
        tangents.resize(13, 0.0)
        var interior = _zero_matrix(4, 4)
        self._update_internal(u, forces, tangents, interior)
        var force: List[Float64] = []
        force.resize(dofs, 0.0)
        for s in range(13):
            ref row = self.compatibility[s]
            for d in range(dofs):
                force[d] += row[d] * forces[s]
        if not form_tangent:
            return force^

        _ensure_zero_vector(stiffness, dofs * dofs)
        var coupling = _zero_matrix(dofs, 4)
        for s in range(13):
            ref row = self.compatibility[s]
            var k = tangents[s]
            for i in range(dofs):
                for j in range(dofs):
                    stiffness[i * dofs + j] += row[i] * k * row[j]
                for j in range(4):
                    coupling[i][j] += row[i] * k * row[dofs + j]
        lu_factorize_into(interior, pivot)
        for i in range(dofs):
            lu_solve_into(interior, pivot, coupling[i], work, correction)
            for k in range(4):
                if abs(correction[k]) < 1.0e-15:
                    correction[k] = 0.0
            for j in range(dofs):
                var condensed = _joint_dot(correction, coupling[j])
                if abs(condensed) >= 1.0e-15:
                    stiffness[i * dofs + j] -= condensed
        return force^

    def record(
        self,
        response: String,
        spring: Int,
        material_response: String,
        mut accumulated_deformation: List[Float64],
    ) -> List[Float64]:
        if response == "externalDisplacement":
            # The 3D recorder allocates only 12 values, although OpenSees writes 24.
            var result: List[Float64] = []
            for i in range(12):
                result.append(self.external[i])
            return result^
        if response == "internalDisplacement":
            return self.internal.copy()
        if response == "deformation":
            var u: List[Float64] = []
            u.resize(16, 0.0)
            if len(self.external) == 12:
                for i in range(12):
                    u[i] = self.external[i]
            else:
                for i in range(12):
                    for j in range(24):
                        u[i] += self.external_projection[i][j] * self.external[j]
            for i in range(4):
                u[12 + i] = self.internal[i]
            if len(self.external) == 24:
                accumulated_deformation.resize(16, 0.0)
                for i in range(16):
                    accumulated_deformation[i] += u[i]
                    u[i] = accumulated_deformation[i]
            var strain: List[Float64] = []
            strain.resize(13, 0.0)
            for s in range(13):
                strain[s] = _joint_dot(self.recorder_compatibility[s], u)
            var slip = (abs(strain[0] - strain[1]) + abs(strain[7] - strain[6])) / self.width + (
                abs(strain[4] - strain[3]) + abs(strain[10] - strain[9])
            ) / self.height
            var interface = (strain[2] + strain[8]) / self.height + (
                strain[5] + strain[11]
            ) / self.width
            return [slip, interface, strain[12], slip + interface + strain[12]]
        if spring < 0 or spring >= len(self.states):
            abort("beamColumnJoint recorder spring index out of range")
        return joint_uniaxial_response(
            self.definitions[spring], self.states[spring], material_response
        )
