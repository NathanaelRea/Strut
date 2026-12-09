"""State of a Tcl sectionTest model, in the active section's own response basis."""

from sections.soil_footing import SoilFootingPoint
from sections.orbison_yield_section import OrbisonSectionPoint

from dense_linalg import invert_section_matrix
from elements.shell4 import elastic_membrane_plate_tangent
from sections.bidirectional import BidirectionalHistory, bidirectional_trial
from sections.asd_coupled_hinge import HingeState
from sections.hinge_expression import HingeExpressionEvaluator
from sections.elliptical import EllipticalHistory, elliptical_trial
from sections.nd_fiber import SectionMatrix, SectionVector
from solver.run_case.input_types import SectionInput, CaseInput
from sections.nd_fiber import NDFiberSection
from sections.nd_fiber_input import asymmetric_fiber_section
from sections.fiber3d import collect_nd_fiber_geometry
from material_path import make_uniaxial_def
from materials.uniaxial.core import UniMaterialDef


def is_tester_command(name: String) -> Bool:
    return name == "sectionTest" or name.endswith("SectionTest")


def tester_commands() -> List[String]:
    return [
        "sectionTest",
        "strainSectionTest",
        "stressSectionTest",
        "tangSectionTest",
        "responseSectionTest",
    ]


struct SectionTester:
    var enabled: Bool
    var commit_interval: Int
    var count: Int
    var section: SectionInput
    var codes: List[Int]
    var strain: SectionVector
    var stress: SectionVector
    var tangent: SectionMatrix
    var hinge: Optional[HingeState]
    var hinge_expressions: HingeExpressionEvaluator
    var orbison: Optional[OrbisonSectionPoint]
    var soil_footing: Optional[SoilFootingPoint]
    var fiber: Optional[NDFiberSection]
    var elliptical: EllipticalHistory
    var bidirectional: BidirectionalHistory

    def __init__(out self):
        self.enabled = False
        self.commit_interval = 1
        self.count = 1
        self.section = SectionInput()
        self.codes = []
        self.strain = SectionVector(fill=0.0)
        self.stress = SectionVector(fill=0.0)
        self.tangent = SectionMatrix(fill=0.0)
        self.hinge = None
        self.hinge_expressions = HingeExpressionEvaluator()
        self.orbison = None
        self.soil_footing = None
        self.fiber = None
        self.elliptical = EllipticalHistory(0, 0, 0)
        self.bidirectional = BidirectionalHistory(0, 0, 0, 0, 0)

    def select(mut self, sec: SectionInput, input: CaseInput) raises:
        var interval = self.commit_interval
        self = SectionTester()
        self.enabled = True
        self.commit_interval = interval
        self.section = sec
        var diagonal: List[Float64] = []
        if sec.type == "ElasticPlateSection" or sec.type == "ElasticMembraneSection":
            var plate = sec.type == "ElasticPlateSection"
            var offset = 3 if plate else 0
            self.codes = [14, 15, 16, 17, 18] if plate else [11, 12, 13]
            var full = elastic_membrane_plate_tangent(sec.E, sec.nu, sec.h, 1.0)
            for i in range(len(self.codes)):
                for j in range(len(self.codes)):
                    self.tangent[6 * i + j] = full[8 * (offset + i) + offset + j]
        elif sec.type == "ElasticSection2d":
            self.codes = [2, 1]
            diagonal = [sec.E * sec.A, sec.E * sec.I]
            if sec.elastic_frame_form in ["Warping", "Shear"] or sec.shear_rigidity_y != 0.0:
                self.codes.append(3)
                diagonal.append(sec.shear_rigidity_y)
            if sec.elastic_frame_form == "Warping":
                self.codes.extend([7, 8])
                diagonal.extend([sec.warping_c * sec.G, sec.J * sec.E])
                self.tangent[15] = sec.G * sec.warping_b
                self.tangent[20] = self.tangent[15]
        elif sec.type == "ElasticSection3d":
            self.codes = [2, 1, 4, 6]
            diagonal = [sec.E * sec.A, sec.E * sec.Iz, sec.E * sec.Iy, sec.G * sec.J]
            if sec.elastic_frame_form == "Tube":
                self.codes.extend([3, 5])
                diagonal.extend([sec.shear_rigidity_y, sec.shear_rigidity_z])
            elif (
                sec.elastic_frame_form == "Shear"
                or sec.shear_rigidity_y != 0.0
                or sec.shear_rigidity_z != 0.0
            ):
                self.codes = [2, 1, 3, 4, 5, 6]
                diagonal = [
                    sec.E * sec.A,
                    sec.E * sec.Iz,
                    sec.shear_rigidity_y,
                    sec.E * sec.Iy,
                    sec.shear_rigidity_z,
                    sec.G * sec.J,
                ]
        elif sec.shear_center:
            var tag_index = Dict[Int, Int]()
            var tag_count = 0
            for i in range(len(input.materials)):
                var tag = input.materials[i].id
                tag_index[tag] = i
                tag_count = max(tag_count, tag + 1)
            var geometry = collect_nd_fiber_geometry(
                sec, input.fiber_patches, input.fiber_layers, input.fibers, tag_count
            )
            var definitions = List[UniMaterialDef]()
            var index_by_tag = List[Int]()
            index_by_tag.resize(tag_count, -1)
            for point in geometry[0]:
                var tag = point.def_index
                if tag not in tag_index:
                    raise Error("unknown FiberAsym material " + String(tag))
                if index_by_tag[tag] == -1:
                    index_by_tag[tag] = len(definitions)
                    definitions.append(make_uniaxial_def(input.materials[tag_index[tag]]))
            self.fiber = asymmetric_fiber_section(
                sec, geometry[0], geometry[1], geometry[2], index_by_tag, definitions
            )
            _ = self.fiber.value().allocate(1)
            self.codes = [2, 1, 4, 10, 6]
            self.tangent = self.fiber.value().initial_tangent.copy()
        elif sec.hinge:
            self.hinge = HingeState(sec.hinge.value())
            self.codes = [2, 4, 1, 3, 5, 6]
        elif sec.soil_footing:
            self.codes = [2, 3, 1]
            self.soil_footing = SoilFootingPoint(sec.soil_footing.value())
            self.tangent = sec.soil_footing.value().elastic_tangent()
        elif sec.orbison:
            self.codes = [2, 1]
            self.orbison = OrbisonSectionPoint(sec.orbison.value())
            self.tangent = sec.orbison.value().initial_tangent()
        elif sec.elliptical:
            var codes = [2, 3, 5, 6, 4, 1]
            ref law = sec.elliptical.value()
            self.codes = [codes[law.code_1], codes[law.code_2]]
            self.tangent = law.initial_tangent()
        else:
            raise Error("unsupported section test for " + sec.type)
        for i in range(len(diagonal)):
            self.tangent[7 * i] = diagonal[i]

    def set_strain(mut self, values: List[Float64]) raises:
        var n = len(self.codes)
        if n == 0:
            return
        if n != len(values):
            raise Error("strainSectionTest deformation count differs from section order")
        for i in range(n):
            self.strain[i] = values[i]
        if self.fiber:
            var response = self.fiber.value().evaluate(0, self.strain)
            self.stress = response.force.copy()
            self.tangent = response.tangent.copy()
            if self.count == self.commit_interval:
                self.fiber.value().commit()
                self.count = 1
            else:
                self.count += 1
        elif self.hinge:
            ref definition = self.section.hinge.value()
            var response = self.hinge.value().evaluate(definition, self.strain)
            if self.count == self.commit_interval:
                self.hinge.value().commit_response(definition, response, self.hinge_expressions)
                self.count = 1
            else:
                self.count += 1
            self.stress = response.force.copy()
            self.tangent = response.tangent.copy()
        elif self.soil_footing:
            var response = self.soil_footing.value().evaluate(
                self.section.soil_footing.value(), self.strain
            )
            self.stress = response.force.copy()
            self.tangent = response.tangent.copy()
            if self.count == self.commit_interval:
                self.soil_footing.value().commit()
                self.count = 1
            else:
                self.count += 1
        elif self.orbison:
            ref definition = self.section.orbison.value()
            var response = self.orbison.value().evaluate(definition, self.strain)
            self.stress = response.force.copy()
            self.tangent = response.tangent.copy()
            if self.count == self.commit_interval:
                self.orbison.value().commit(definition)
                self.count = 1
            else:
                self.count += 1
        elif self.section.elliptical:
            ref law = self.section.elliptical.value()
            var commit = self.count == self.commit_interval
            if self.section.type == "Bidirectional":
                var trial = self.bidirectional
                var response = bidirectional_trial(law, self.bidirectional, self.strain, trial)
                self.stress = response.force.copy()
                self.tangent = response.tangent.copy()
                if commit:
                    self.bidirectional = trial
            else:
                var trial = self.elliptical
                var response = elliptical_trial(law, self.elliptical, self.strain, trial)
                self.stress = response.force.copy()
                self.tangent = response.tangent.copy()
                if commit:
                    self.elliptical = trial
            self.count = 1 if commit else self.count + 1
        else:
            for i in range(n):
                self.stress[i] = 0.0
                for j in range(n):
                    self.stress[i] += self.tangent[6 * i + j] * self.strain[j]

    def response(self, name: String) raises -> List[Float64]:
        var n = len(self.codes)
        if n == 0:
            raise Error("no active section")
        var values = List[Float64]()
        if name in ["deformations", "deformation", "forceAndDeformation"]:
            for i in range(n):
                values.append(self.strain[i])
        if name in ["force", "forces", "forceAndDeformation"]:
            for i in range(n):
                values.append(self.stress[i])
        if len(values):
            return values^
        if name == "code":
            for code in self.codes:
                values.append(Float64(code))
        elif name in ["stiffness", "flexibility"]:
            var matrix = self.tangent.copy()
            if name == "flexibility":
                if self.soil_footing:
                    for _ in range(n * n):
                        values.append(0.0)
                    return values^
                if not invert_section_matrix(self.tangent, n, matrix):
                    raise Error("section flexibility is singular")
            for i in range(n):
                for j in range(n):
                    values.append(matrix[6 * i + j])
        else:
            raise Error("unsupported section response " + name)
        return values^
