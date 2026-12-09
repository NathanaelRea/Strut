from sections.soil_footing import SoilFootingDefinition, SoilFootingPoint
from sections.orbison_yield_section import OrbisonSection, OrbisonSectionPoint
from std.collections import Array, List
from std.os import abort

from elements.link import link_orientation_matrix
from sections.bidirectional import BidirectionalHistory, bidirectional_trial
from sections.asd_coupled_hinge import HingeState, HingeDefinition
from sections.hinge_expression import HingeExpressionEvaluator
from sections.iso2spring import Iso2springDefinition, Iso2springState, iso2spring_trial
from sections.elliptical import EllipticalDefinition, EllipticalHistory, elliptical_trial
from sections.nd_fiber import NDSectionResponse, SectionVector, SectionMatrix
from solver.assembly.stiffness_internal_shared import _elem_dof
from solver.run_case.input_types import ElementInput, SectionInput
from tag_types import ElementTypeTag


@fieldwise_init
struct CoupledSectionElementResponse(Movable):
    var force: List[Float64]
    var tangent: List[Float64]


struct CoupledSectionElement(Movable):
    var dofs: List[Int]
    var map: Array[Float64, 72]
    var hinge: Optional[HingeDefinition]
    var hinge_state: Optional[HingeState]
    var elliptical: Optional[EllipticalDefinition]
    var orbison: Optional[OrbisonSection]
    var orbison_state: Optional[OrbisonSectionPoint]
    var soil_footing: Optional[SoilFootingDefinition]
    var soil_footing_state: Optional[SoilFootingPoint]
    var iso2spring: Optional[Iso2springDefinition]
    var bidirectional: Bool
    var bidi_committed: BidirectionalHistory
    var bidi_trial: BidirectionalHistory
    var iso_state: Iso2springState
    var order: Int
    var committed: EllipticalHistory
    var trial: EllipticalHistory
    var deformation: SectionVector
    var response: NDSectionResponse

    def __init__(out self, element: ElementInput, section: SectionInput):
        self.dofs = []
        for i in range(element.dof_count):
            self.dofs.append(_elem_dof(element, i))
        self.map = Array[Float64, 72](fill=0.0)
        self.hinge = section.hinge
        self.hinge_state = None
        if self.hinge:
            self.hinge_state = HingeState(self.hinge.value())
        self.elliptical = section.elliptical
        self.orbison = section.orbison
        self.orbison_state = None
        if self.orbison:
            self.orbison_state = OrbisonSectionPoint(self.orbison.value())

        self.soil_footing = section.soil_footing
        self.soil_footing_state = None
        if self.soil_footing:
            self.soil_footing_state = SoilFootingPoint(self.soil_footing.value())
        self.iso2spring = section.iso2spring
        self.bidirectional = section.type == "Bidirectional"
        self.bidi_committed = BidirectionalHistory(0.0, 0.0, 0.0, 0.0, 0.0)
        self.bidi_trial = self.bidi_committed
        self.iso_state = Iso2springState()
        self.order = 6 if self.hinge else 3 if self.iso2spring or self.soil_footing else 2
        self.committed = EllipticalHistory(0.0, 0.0, 0.0)
        self.trial = self.committed
        self.deformation = SectionVector(fill=0.0)
        self.response = NDSectionResponse()
        var ndf = element.dof_count // 2
        var rotation = link_orientation_matrix(
            2 if ndf == 3 and not element.has_orient_y else 3,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            element.has_orient_x,
            element.orient_x_1,
            element.orient_x_2,
            element.orient_x_3,
            ndf == 6 or element.has_orient_y,
            element.orient_y_1 if element.has_orient_y else 0.0,
            element.orient_y_2 if element.has_orient_y else 1.0,
            element.orient_y_3 if element.has_orient_y else 0.0,
            False,
        )
        var codes: List[Int] = [0, 1, 5]
        if self.hinge:
            codes = [0, 4, 5, 1, 2, 3]
        if self.orbison:
            codes = [0, 5]
        if self.elliptical:
            codes[0] = self.elliptical.value().code_1
            codes[1] = self.elliptical.value().code_2
        for mode in range(self.order):
            var code = codes[mode]
            var axis = code % 3
            if ndf == 6:
                var start = 3 if code >= 3 else 0
                for i in range(3):
                    self.map[12 * mode + start + i] = -rotation[axis][i]
                    self.map[12 * mode + ndf + start + i] = rotation[axis][i]
            elif code == 5:
                self.map[12 * mode + 2] = -rotation[2][2]
                self.map[12 * mode + 5] = rotation[2][2]
            elif code < 2:
                for i in range(2):
                    self.map[12 * mode + i] = -rotation[axis][i]
                    self.map[12 * mode + ndf + i] = rotation[axis][i]

    def evaluate(
        mut self, u: List[Float64], initial_tangent: Bool
    ) -> CoupledSectionElementResponse:
        var count = len(self.dofs)
        for mode in range(self.order):
            self.deformation[mode] = 0.0
            for i in range(count):
                self.deformation[mode] += self.map[12 * mode + i] * u[self.dofs[i]]
        var tangent: Array[Float64, 36]
        if self.hinge_state:
            ref definition = self.hinge.value()
            self.response = self.hinge_state.value().evaluate(definition, self.deformation)
            tangent = (
                definition.initial_tangent() if initial_tangent else self.response.tangent.copy()
            )
        elif self.soil_footing:
            self.response = self.soil_footing_state.value().evaluate(
                self.soil_footing.value(), self.deformation
            )
            tangent = SectionMatrix(fill=0.0) if initial_tangent else self.response.tangent.copy()
        elif self.orbison:
            ref definition = self.orbison.value()
            self.response = self.orbison_state.value().evaluate(definition, self.deformation)
            tangent = (
                definition.initial_tangent() if initial_tangent else self.response.tangent.copy()
            )
        elif self.elliptical:
            ref definition = self.elliptical.value()
            if self.bidirectional:
                self.response = bidirectional_trial(
                    definition, self.bidi_committed, self.deformation, self.bidi_trial
                )
            else:
                self.response = elliptical_trial(
                    definition, self.committed, self.deformation, self.trial
                )
            tangent = (
                definition.initial_tangent() if initial_tangent else self.response.tangent.copy()
            )
        else:
            ref definition = self.iso2spring.value()
            self.response = iso2spring_trial(definition, self.deformation, self.iso_state)
            tangent = (
                definition.initial_tangent() if initial_tangent else self.response.tangent.copy()
            )
        var force: List[Float64] = []
        var stiffness: List[Float64] = []
        for i in range(count):
            var force_i = 0.0
            for m in range(self.order):
                force_i += self.map[12 * m + i] * self.response.force[m]
            force.append(force_i)
            for j in range(count):
                var entry = 0.0
                for m in range(self.order):
                    for n in range(self.order):
                        entry += self.map[12 * m + i] * tangent[6 * m + n] * self.map[12 * n + j]
                stiffness.append(entry)
        return CoupledSectionElementResponse(force^, stiffness^)

    def commit(mut self, mut expressions: HingeExpressionEvaluator):
        self.committed = self.trial
        self.bidi_committed = self.bidi_trial
        self.iso_state.commit()
        if self.soil_footing:
            self.soil_footing_state.value().commit()
        if self.orbison:
            self.orbison_state.value().commit(self.orbison.value())
        if self.hinge_state:
            self.hinge_state.value().commit_response(self.hinge.value(), self.response, expressions)

    def record(self, want_deformation: Bool) -> List[Float64]:
        if want_deformation and (self.hinge or self.soil_footing):
            var deformation: List[Float64] = []
            for i in range(self.order):
                deformation.append(self.deformation[i])
            return deformation^
        if want_deformation:
            return [self.deformation[0], self.deformation[1]]
        var force: List[Float64] = []
        for i in range(self.order):
            force.append(self.response.force[i])
        return force^


struct CoupledSectionCache(Movable):
    var index_by_element: List[Int]
    var elements: List[CoupledSectionElement]
    # Evaluates the ASDCoupledHinge3D expressions of every hinge in this domain.
    var hinge_expressions: HingeExpressionEvaluator

    def __init__(out self):
        self.index_by_element = []
        self.elements = []
        self.hinge_expressions = HingeExpressionEvaluator()

    def prepare(mut self, elements: List[ElementInput], sections: List[SectionInput]):
        self.index_by_element.resize(len(elements), -1)
        for i in range(len(elements)):
            ref element = elements[i]
            if element.type_tag != ElementTypeTag.ZeroLengthSection:
                continue
            ref section = sections[element.section]
            if (
                section.elliptical
                or section.iso2spring
                or section.hinge
                or section.orbison
                or section.soil_footing
            ):
                self.index_by_element[i] = len(self.elements)
                self.elements.append(CoupledSectionElement(element, section))

    def contains(self, index: Int) -> Bool:
        return (
            index >= 0 and index < len(self.index_by_element) and self.index_by_element[index] >= 0
        )

    def commit(mut self):
        # Serial: every hinge expression runs on this thread, as the evaluator requires.
        for i in range(len(self.elements)):
            self.elements[i].commit(self.hinge_expressions)

    def record(self, index: Int, want_deformation: Bool) -> List[Float64]:
        if not self.contains(index):
            abort("coupled zeroLengthSection response not found")
        return self.elements[self.index_by_element[index]].record(want_deformation)
