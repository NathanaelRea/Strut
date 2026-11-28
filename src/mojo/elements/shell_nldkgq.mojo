"""Updated-basis discrete Kirchhoff quadrilateral of OpenSees."""

from std.collections import Array, List

from elements.shell4 import SHELL4_DOFS, SHELL4_GEOMETRY_SIZE, shell4_layered_stiffness_and_residual
from elements.shell_discrete_kirchhoff import discrete_kirchhoff_updated_geometry
from materials import UniMaterialDef, UniMaterialState
from materials.concrete_s import ConcreteSState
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

    def __init__(out self, x: List[Float64], y: List[Float64], z: List[Float64]):
        self.reference = Array[_Point, 4](fill=_Point(0.0))
        for n in range(4):
            self.reference[n] = _Point(x[n], y[n], z[n], 0.0)
        self.committed_u = _Vector(fill=0.0)
        self.trial_u = _Vector(fill=0.0)
        self.committed_e = _Strains(fill=0.0)
        self.trial_e = _Strains(fill=0.0)
        self.elastic_section = LayeredShellSectionDef()

    def __init__(out self, *, copy: Self):
        self.reference = copy.reference.copy()
        self.committed_u = copy.committed_u.copy()
        self.trial_u = copy.trial_u.copy()
        self.committed_e = copy.committed_e.copy()
        self.trial_e = copy.trial_e.copy()
        self.elastic_section = copy.elastic_section.copy()

    def commit(mut self):
        self.committed_u = self.trial_u.copy()
        self.committed_e = self.trial_e.copy()

    def revert(mut self):
        self.trial_u = self.committed_u.copy()
        self.trial_e = self.committed_e.copy()

    def evaluate[
        tangent: Bool
    ](
        mut self,
        sec_def: LayeredShellSectionDef,
        definitions: Pointer[UniMaterialDef, _],
        states: MutPointer[UniMaterialState, _],
        concrete_states: MutPointer[ConcreteSState, _],
        u: Pointer[Float64, _],
        matrix: MutPointer[Float64, _],
        force: MutPointer[Float64, _],
        scratch: MutPointer[Float64, _],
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
        shell4_layered_stiffness_and_residual[tangent, True](
            sec_def,
            definitions,
            states,
            concrete_states,
            Pointer(to=geometry[0]),
            Pointer(to=du[0]),
            matrix,
            force,
            scratch,
            Pointer(to=self.committed_e[0]),
            Pointer(to=self.trial_e[0]),
            Pointer(to=geometric[0]),
        )
