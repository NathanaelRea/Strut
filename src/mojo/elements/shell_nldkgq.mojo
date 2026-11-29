"""Updated-basis discrete Kirchhoff quadrilateral of OpenSees."""

from std.collections import Array, List

from elements.shell4 import SHELL4_DOFS, SHELL4_GEOMETRY_SIZE, shell4_layered_stiffness_and_residual
from elements.shell_discrete_kirchhoff import _dk_basis, discrete_kirchhoff_updated_geometry
from elements.shell_mass import _shell_quad_mass_projected
from materials import UniMaterialDef, UniMaterialState
from materials.concrete_s import ConcreteSState
from sections.shell_layered import ShellNDLayerState
from sections import LayeredShellSectionDef


comptime _Vector = Array[Float64, SHELL4_DOFS]
comptime _Strains = Array[Float64, 32]
comptime _Point = SIMD[DType.float64, 4]


struct ShellNLDKGQState(Copyable, Movable):
    var reference: Array[_Point, 4]
    var committed_u: _Vector
    var trial_u: _Vector
    var committed_e: _Strains
    var trial_e: _Strains
    var elastic_section: LayeredShellSectionDef
    var initial_stiffness: List[Float64]

    def __init__(out self, x: List[Float64], y: List[Float64], z: List[Float64]):
        self.reference = Array[_Point, 4](fill=_Point(0.0))
        for n in range(4):
            self.reference[n] = _Point(x[n], y[n], z[n], 0.0)
        self.committed_u = _Vector(fill=0.0)
        self.trial_u = _Vector(fill=0.0)
        self.committed_e = _Strains(fill=0.0)
        self.trial_e = _Strains(fill=0.0)
        self.elastic_section = LayeredShellSectionDef()
        self.initial_stiffness = []

    def __init__(out self, *, copy: Self):
        self.reference = copy.reference.copy()
        self.committed_u = copy.committed_u.copy()
        self.trial_u = copy.trial_u.copy()
        self.committed_e = copy.committed_e.copy()
        self.trial_e = copy.trial_e.copy()
        self.elastic_section = copy.elastic_section.copy()
        self.initial_stiffness = copy.initial_stiffness.copy()

    def commit(mut self):
        self.committed_u = self.trial_u.copy()
        self.committed_e = self.trial_e.copy()

    def revert(mut self):
        self.trial_u = self.committed_u.copy()
        self.trial_e = self.committed_e.copy()

    def mass_weights(
        self, u: List[Float64], dofs: Array[Int, 4], rho_area: Float64
    ) -> Array[Float64, 16]:
        # OpenSees integrates mass over the committed coordinates projected
        # onto the plane defined by the current trial displacement.
        var trial_positions = self.reference.copy()
        var x: List[Float64] = []
        var y: List[Float64] = []
        var z: List[Float64] = []
        for i in range(4):
            var dof = dofs[i]
            trial_positions[i] += _Point(u[dof], u[dof + 1], u[dof + 2], 0.0)
            x.append(self.reference[i][0] + self.committed_u[6 * i])
            y.append(self.reference[i][1] + self.committed_u[6 * i + 1])
            z.append(self.reference[i][2] + self.committed_u[6 * i + 2])
        var normal = _dk_basis(trial_positions, 4)[2]
        return _shell_quad_mass_projected(x, y, z, rho_area, normal[0], normal[1], normal[2])

    def evaluate[
        tangent: Bool,
        initial: Bool = False,
    ](
        mut self,
        sec_def: LayeredShellSectionDef,
        definitions: Pointer[UniMaterialDef, _],
        states: MutPointer[UniMaterialState, _],
        concrete_states: MutPointer[ConcreteSState, _],
        j2_states: MutPointer[ShellNDLayerState, _],
        u: Pointer[Float64, _],
        matrix: MutPointer[Float64, _],
        force: MutPointer[Float64, _],
        scratch: MutPointer[Float64, _],
        dt: Float64 = 0.0,
    ):
        var geometry = Array[Float64, SHELL4_GEOMETRY_SIZE](fill=0.0)
        var geometric = Array[Float64, 4 * 2 * SHELL4_DOFS](fill=0.0)
        var du = _Vector(fill=0.0)
        for i in range(SHELL4_DOFS):
            self.trial_u[i] = u[unsafe_offset=i]
            du[i] = u[unsafe_offset=i] - self.committed_u[i]
        discrete_kirchhoff_updated_geometry(
            self.reference,
            Pointer(to=self.committed_u[0]),
            u,
            Pointer(to=geometry[0]),
            Pointer(to=geometric[0]),
        )
        # OpenSees accumulates the linear displacement increment at each
        # integration point and zeros the quadratic strain increment. Its
        # tangent still includes the initial-stress contribution from BG.
        shell4_layered_stiffness_and_residual[tangent, True, not initial](
            sec_def,
            definitions,
            states,
            concrete_states,
            j2_states,
            Pointer(to=geometry[0]),
            Pointer(to=du[0]),
            matrix,
            force,
            scratch,
            Pointer(to=self.committed_e[0]),
            Pointer(to=self.trial_e[0]),
            Pointer(to=geometric[0]),
            dt,
        )
