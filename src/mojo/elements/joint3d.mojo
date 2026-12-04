from std.math import sqrt
from elements.joint2d import Joint2DSpring
from elements.utils import _ensure_zero_vector
from materials import uni_mat_initial_tangent, uniaxial_commit, uniaxial_set_trial_strain

comptime JointVector = SIMD[DType.float64, 4]
comptime JointArmMatrix = Array[Array[Float64, 8], 6]


def joint_norm(vec: JointVector) -> Float64:
    return sqrt((vec * vec).reduce_add())


def joint_arm_matrix(
    delta: JointVector, rotation: JointVector, translation: JointVector, initial: Bool = True
) -> JointArmMatrix:
    var result = JointArmMatrix(fill=Array[Float64, 8](fill=0.0))
    for i in range(6):
        result[i][i] = 1.0
    result[0][4] = delta[2]
    result[0][5] = -delta[1]
    result[1][3] = -delta[2]
    result[1][5] = delta[0]
    result[2][3] = delta[1]
    result[2][4] = -delta[0]
    var r = rotation / joint_norm(rotation)
    var d = translation / joint_norm(translation)
    for i in range(3):
        result[i + 3][6] = r[i]
    result[0][7] = delta[2] * d[1] - delta[1] * d[2]
    var z = delta[1] * d[0] - delta[0] * d[1]
    if initial:
        # The constructor assigns both remaining terms to row 1.
        result[1][7] = z
    else:
        result[1][7] = delta[0] * d[2] - delta[2] * d[0]
        result[2][7] = z
    return result^


@fieldwise_init
struct Joint3D(Copyable, Movable):
    var springs: List[Joint2DSpring]
    var diameter_x: JointVector
    var diameter_y: JointVector
    var diameter_z: JointVector

    def commit(mut self):
        for i in range(3):
            uniaxial_commit(self.springs[i].state)

    def evaluate(
        mut self,
        u: List[Float64],
        form_tangent: Bool,
        mut stiffness: List[Float64],
    ) -> List[Float64]:
        var forces = List[Float64](length=45, fill=0.0)
        if form_tangent:
            _ensure_zero_vector(stiffness, 45 * 45)
        for i in range(3):
            ref spring = self.springs[i]
            var dof = 42 + i
            uniaxial_set_trial_strain(spring.definition, spring.state, u[dof])
            forces[dof] = spring.state.sig_t
            if form_tangent:
                stiffness[dof * 45 + dof] = spring.state.tangent_t
        return forces^

    def record(self, response: String, u: List[Float64]) -> List[Float64]:
        var values: List[Float64] = []
        if response == "internalNode":
            for i in range(36, 45):
                values.append(u[i])
        elif response == "jointSize":
            var diameters: Array[JointVector, 3] = [
                self.diameter_x,
                self.diameter_y,
                self.diameter_z,
            ]
            for i in range(3):
                var d = 12 * i
                var movement = JointVector(
                    u[d + 6] - u[d], u[d + 7] - u[d + 1], u[d + 8] - u[d + 2], 0.0
                )
                values.append(joint_norm(diameters[i] + movement))
        elif response == "stiffness":
            values.resize(45 * 45, 0.0)
            for i in range(3):
                values[(42 + i) * 46] = self.springs[i].state.tangent_t
        elif response == "global":
            values.resize(45, 0.0)
            for i in range(3):
                values[42 + i] = self.springs[i].state.sig_t
        elif response == "moment":
            for spring in self.springs:
                values.append(spring.state.sig_t)
        elif response == "plasticRotation":
            for spring in self.springs:
                var k = uni_mat_initial_tangent(spring.definition)
                values.append(spring.state.eps_t - spring.state.sig_t / k if k != 0.0 else 0.0)
        else:
            for spring in self.springs:
                values.append(spring.state.eps_t)
            if response == "deformationANDforce":
                for spring in self.springs:
                    values.append(spring.state.sig_t)
        return values^


@fieldwise_init
struct Joint3DArm(ImplicitlyCopyable, Movable):
    var arm: Int
    var center: Int
    var rotation: Int
    var translation: Int
    var offset: JointVector
    var rotation_offset: JointVector
    var translation_offset: JointVector
    var mode: Int

    def matrix(self, u: List[Float64]) -> JointArmMatrix:
        var center = joint_displacement(u, self.center)
        return joint_arm_matrix(
            self.offset + joint_displacement(u, self.arm) - center,
            self.rotation_offset + joint_displacement(u, self.rotation) - center,
            self.translation_offset + joint_displacement(u, self.translation) - center,
            False,
        )

    def project(self, mut displacement: List[Float64]):
        var center = joint_displacement(displacement, self.center)
        var delta = self.offset + joint_displacement(displacement, self.arm) - center
        var position = delta * (joint_norm(self.offset) / joint_norm(delta)) + center - self.offset
        for i in range(3):
            displacement[self.arm + i] = position[i]


def joint_displacement(u: List[Float64], dof: Int) -> JointVector:
    return JointVector(u[dof], u[dof + 1], u[dof + 2], 0.0)
