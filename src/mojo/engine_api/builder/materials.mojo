from std.math import isfinite
from solver.run_case.input_types import MaterialInput
from materials.uniaxial.core import UniMaterialDef
from tag_types import UniMaterialTypeTag
from engine_api.case_builder import CaseBuilder, require_builder


def add_elastic_material(
    mut self: CaseBuilder,
    tag: Int,
    modulus: Float64,
    viscosity: Float64 = 0.0,
    negative_modulus: Optional[Float64] = None,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "Elastic"
    material.E = modulus
    material.viscous_coefficient = viscosity
    material.elastic_negative_modulus = negative_modulus
    add_material(self, material)


def add_elastic_pp_material(
    mut self: CaseBuilder,
    tag: Int,
    modulus: Float64,
    positive: Float64,
    negative: Float64,
    offset: Float64,
) raises:
    require_builder(isfinite(positive) and isfinite(negative) and isfinite(offset) and modulus > 0)
    var material = MaterialInput()
    material.id = tag
    material.type = "ElasticPP"
    material.E = modulus
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.ElasticPP, modulus, abs(positive), -abs(negative), offset
    )
    add_material(self, material)


def add_material(mut self: CaseBuilder, material: MaterialInput) raises:
    require_builder(
        self.dimension > 0
        and self.analysis_state.steps == 0
        and material.id not in self.materials_state.material_tags
    )
    require_builder(isfinite(material.E))
    self.input.materials.append(material)
    self.materials_state.material_tags.add(material.id)
