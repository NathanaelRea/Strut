from materials.stress_density import stress_density_parameters
from materials.pm4sand import pm4sand_definition, pm4silt_definition, stress_density_definition
from materials.sanisand_ms import sanisand_parameters
from materials.sand_tensors import manzari_parameters, manzari_ro_parameters
from .nd_materials_state import insert_soil_definition
from engine_api.case_builder import CaseBuilder
from engine_api.builder.materials import add_material
from materials.pressure_depend_multi_yield import PressureDependMultiYieldDef
from materials.pressure_independ_multi_yield import PressureIndependMultiYieldDef
from solver.run_case.input_types import (
    MaterialInput,
    NDMaterialParameterUpdate,
    SoilParameterUpdate,
)


def add_nd_material(mut builder: CaseBuilder, var material: MaterialInput) raises:
    material.nd_material = True
    # add_material keeps builder.input.materials sorted by tag.
    add_material(builder, material)


def add_fluid_solid_porous(mut builder: CaseBuilder, material: MaterialInput) raises:
    add_nd_material(builder, material)
    for index in range(len(builder.input.materials)):
        ref existing = builder.input.materials[index]
        if existing.type == "FluidSolidPorous":
            existing.porous_atmospheric = material.porous_atmospheric


def add_pressure_independent_material(
    mut builder: CaseBuilder,
    var material: MaterialInput,
    var definition: PressureIndependMultiYieldDef,
) raises:
    var index = len(builder.input.pimy_definitions)
    for existing in builder.input.materials:
        if existing.pimy_index >= 0 and existing.id > material.id:
            index = min(index, existing.pimy_index)
    material.pimy_index = index
    add_nd_material(builder, material)
    for i in range(len(builder.input.materials)):
        ref existing = builder.input.materials[i]
        if existing.pimy_index >= 0 and existing.id > material.id:
            existing.pimy_index += 1
    insert_soil_definition(builder.input.pimy_definitions, definition^, index)


def add_pressure_dependent_material(
    mut builder: CaseBuilder,
    var material: MaterialInput,
    var definition: PressureDependMultiYieldDef,
) raises:
    var index = len(builder.input.pdmy_definitions)
    for existing in builder.input.materials:
        if existing.pdmy_index >= 0 and existing.id > material.id:
            index = min(index, existing.pdmy_index)
    material.pdmy_index = index
    add_nd_material(builder, material)
    for i in range(len(builder.input.materials)):
        ref existing = builder.input.materials[i]
        if existing.pdmy_index >= 0 and existing.id > material.id:
            existing.pdmy_index += 1
    insert_soil_definition(builder.input.pdmy_definitions, definition^, index)


def add_initial_state_wrapper(
    mut builder: CaseBuilder, tag: Int, base: Int, dimensions: Int
) raises:
    for existing in builder.input.materials:
        if existing.id == base and dimensions == 2 and existing.soil_dimensions == 2:
            if existing.pimy_index >= 0 or existing.pdmy_index >= 0:
                var material = MaterialInput()
                material.id = tag
                material.type = "InitialStateAnalysisWrapper"
                material.base_material = base
                material.soil_dimensions = dimensions
                add_nd_material(builder, material)
                return
    raise Error("InitialStateAnalysisWrapper requires a 2D multi-yield soil material")


def add_sanisand_ms(
    mut builder: CaseBuilder, var material: MaterialInput, parameters: List[Float64]
) raises:
    var count = len(parameters)
    var values = Array[Float64, 24](fill=0.0)
    values[19] = 3.0
    values[20] = 2.0
    values[21] = 1.0
    values[22] = 1e-7
    values[23] = 1e-7
    for j in range(min(count, 22)):
        values[j] = parameters[j]
    if count == 24:
        values[22] = parameters[22]
    material.manzari = sanisand_parameters(values)
    material.soil_dimensions = 2
    material.rho = values[18]
    add_nd_material(builder, material)


def add_manzari_dafalias(
    mut builder: CaseBuilder, var material: MaterialInput, parameters: List[Float64]
) raises:
    var count = len(parameters)
    if material.type == "ManzariDafaliasRO":
        material.manzari = manzari_ro_parameters(parameters)
        material.soil_dimensions = 2
        material.rho = parameters[20]
        add_nd_material(builder, material)
        return
    var values = Array[Float64, 23](fill=0.0)
    values[18] = 1.0
    values[20] = 1.0
    values[21] = 1e-7
    values[22] = 1e-7
    for j in range(count):
        values[j] = parameters[j]
    material.manzari = manzari_parameters(values)
    material.soil_dimensions = 2
    material.rho = values[17]
    add_nd_material(builder, material)


def add_stress_density(
    mut builder: CaseBuilder, var material: MaterialInput, parameters: List[Float64]
) raises:
    var count = len(parameters)
    var defaults: List[Float64] = [
        0.877,
        0.877,
        0.873,
        0.870,
        0.860,
        0.850,
        0.833,
        0.895,
        1.0,
    ]
    var values = Array[Float64, 26](fill=0.0)
    for j in range(9):
        values[j + 17] = defaults[j]
    for j in range(count):
        values[j] = parameters[j]
    material.pm4sand = stress_density_definition(stress_density_parameters(values))
    material.rho = values[0]
    material.soil_dimensions = 2
    material.type = "stressDensity"
    add_nd_material(builder, material)


def add_pm4silt(
    mut builder: CaseBuilder, var material: MaterialInput, parameters: List[Float64]
) raises:
    var count = len(parameters)
    var defaults: List[Float64] = [
        1.0,
        101.3,
        0.3,
        0.75,
        0.5,
        0.9,
        0.06,
        32.0,
        0.8,
        0.5,
        0.3,
        0.8,
        -1.0,
        -1.0,
        100.0,
        -1.0,
        3.0,
        4.0,
        0.01,
        2.0,
        5.0,
        0.0,
        1e-7,
        1e-10,
    ]
    var values = Array[Float64, 29](fill=0.0)
    for j in range(24):
        values[j + 5] = defaults[j]
    for j in range(count):
        values[j] = parameters[j]
    material.pm4sand = pm4silt_definition(values)
    material.rho = values[4]
    material.soil_dimensions = 2
    add_nd_material(builder, material)


def add_pm4sand(
    mut builder: CaseBuilder, var material: MaterialInput, parameters: List[Float64]
) raises:
    var count = len(parameters)
    var defaults: List[Float64] = [
        101.3,
        -1.0,
        0.8,
        0.5,
        0.5,
        0.1,
        -1.0,
        -1.0,
        250.0,
        -1.0,
        33.0,
        0.3,
        2.0,
        -1.0,
        -1.0,
        10.0,
        1.5,
        0.01,
        -1.0,
        -1.0,
        5.0,
        0.0,
        1e-8,
        1e-8,
    ]
    var values = Array[Float64, 28](fill=0.0)
    for j in range(24):
        values[j + 4] = defaults[j]
    for j in range(count):
        values[j] = parameters[j]
    material.pm4sand = pm4sand_definition(values)
    material.rho = values[3]
    material.soil_dimensions = 2
    add_nd_material(builder, material)


def material_has_persistent_stage(kind: String) -> Bool:
    return kind in [
        "PressureIndependMultiYield",
        "PressureDependMultiYield",
        "PressureDependMultiYield02",
        "PressureDependMultiYield03",
        "InitialStateAnalysisWrapper",
        "FluidSolidPorous",
        "PyLiq1",
        "TzLiq1",
        "QzLiq1",
        "stressDensity",
    ]


def update_nd_material_stage(mut builder: CaseBuilder, tag: Int, stage: Int) raises -> Bool:
    var point_materials = [
        "PM4Sand",
        "PM4Silt",
        "ManzariDafalias",
        "ManzariDafaliasRO",
        "SAniSandMS",
    ]
    var material_kinds: Dict[Int, String] = {}
    var has_stress_density = False
    for material in builder.input.materials:
        material_kinds[material.id] = material.type
        has_stress_density = has_stress_density or material.type == "stressDensity"

    ref updates = builder.analysis_state.nd_material_stages
    if has_stress_density:
        # OpenSees stops at the first element that accepts the update.
        var first: Optional[Int] = None
        var density_material = -1
        for element in builder.input.elements:
            if (
                (first and element.id >= first.value())
                or element.id in builder.analysis_state.removed_elements
                or element.material not in material_kinds
            ):
                continue
            var kind = material_kinds[element.material]
            if kind == "stressDensity":
                first = element.id
                density_material = element.material
            elif element.material == tag and (
                material_has_persistent_stage(kind) or kind in point_materials
            ):
                first = element.id
                density_material = -1
        if density_material >= 0:
            updates.pending.append(
                NDMaterialParameterUpdate(
                    first.value(), density_material, -1, "updateMaterialStage", Float64(stage)
                )
            )
            return True

    if tag not in material_kinds:
        return True
    var kind = material_kinds[tag]
    if kind in point_materials:
        for element in builder.input.elements:
            if (
                element.material == tag
                and element.id not in builder.analysis_state.removed_elements
            ):
                updates.pending.append(
                    NDMaterialParameterUpdate(-1, tag, -1, "updateMaterialStage", Float64(stage))
                )
                break
    elif kind in ["CycLiqCP", "CycLiqCPSP", "J2CyclicBoundingSurface"]:
        for element in builder.input.elements:
            if element.material != tag or element.type not in [
                "tri6n",
                "FourNodeTetrahedron",
                "TenNodeTetrahedron",
                "stdBrick",
                "bbarBrick",
                "SSPbrick",
                "SSPquad",
                "enhancedQuad",
                "bbarQuad",
                "quad8n",
                "quad9n",
                "quad3d",
                "fourNodeQuad",
                "quadUP",
                "bbarQuadUP",
                "SSPquadUP",
                "9_4_QuadUP",
                "SSPbrickUP",
                "brickUP",
                "bbarBrickUP",
                "20_8_BrickUP",
            ]:
                continue
            if kind == "CycLiqCP":
                updates.cyc_liq_cp = stage
            elif kind == "CycLiqCPSP":
                updates.cyc_liq_cpsp = stage
            else:
                updates.j2_cyclic_bounding_surface = stage
            break
    else:
        return kind in ["MultiYieldSurfaceClay", "BoundingCamClay", "MultiaxialCyclicPlasticity"]
    return True


def set_soil_parameter(
    mut builder: CaseBuilder,
    ids: List[Int],
    point: Int,
    tag: Optional[Int],
    name: String,
    value: Float64,
) raises -> Optional[Int]:
    var kinds: Dict[Int, String] = {}
    var bases: Dict[Int, Int] = {}
    for material in builder.input.materials:
        kinds[material.id] = material.type
        bases[material.id] = material.base_material
    var material_tag = tag.or_else(-1)
    var target_kind = kinds[material_tag] if material_tag in kinds else ""
    var nd_kind = target_kind in [
        "PM4Sand",
        "PM4Silt",
        "ManzariDafalias",
        "ManzariDafaliasRO",
        "SAniSandMS",
        "PressureDependMultiYield03",
        "stressDensity",
    ]
    var ggmax_parameter = name in [
        "updateStride",
        "updateOnDemand",
        "requestUpdate",
        "debugUpdate",
        "strideByStep",
        "updateStrideByStep",
        "gammaScale",
        "equivLinearFactor",
        "chi",
        "dampingCoeff",
        "dampUseInitial",
        "dampingUseInitial",
    ]
    var initial_nd_parameter = name in [
        "eps0",
        "eps0_11",
        "eps0_22",
        "eps0_33",
        "eps0_12",
        "eps0_23",
        "eps0_13",
    ]
    var density_parameter = name in ["materialState", "poissonRatio"]
    var soil_parameter = name in [
        "G",
        "K",
        "E",
        "nu",
        "v",
        "rho",
        "combinedBulkModulus",
        "updateMaterialStage",
    ] or (name == "cohesion" and not tag)
    var pdmy_parameter = name in ["shearModulus", "bulkModulus", "frictionAngle", "cohesion"]
    if tag and not nd_kind and not soil_parameter and not density_parameter:
        raise Error("unsupported nD material parameter " + name)
    if (
        (target_kind in ["PM4Sand", "PM4Silt"] and name in ["Jacobian", "stressCorrection"])
        or (
            target_kind in ["ManzariDafalias", "ManzariDafaliasRO", "SAniSandMS"]
            and name in ["FirstCall", "PostShake"]
        )
        or (target_kind == "PressureDependMultiYield03" and not pdmy_parameter)
        or (nd_kind and target_kind != "PressureDependMultiYield03" and pdmy_parameter)
    ):
        return Optional(0)

    ref updates = builder.analysis_state.nd_material_stages
    for element in builder.input.elements:
        if element.id not in ids or element.material not in kinds:
            continue
        var kind = kinds[element.material]
        var base = bases[element.material]
        var base_kind = kinds[base] if kind == "FluidSolidPorous" and base in kinds else kind
        var can_select_point = element.type not in ["SSPquad", "SSPbrickUP"]
        if name == "updateMaterialStage" and element.material == material_tag:
            # setParameter populates the double slot, while CycLiq reads the int slot.
            if kind == "CycLiqCP":
                updates.cyc_liq_cp = 0
            elif kind == "CycLiqCPSP":
                updates.cyc_liq_cpsp = 0
        elif name == "materialState" and (
            point > 0 or element.type not in ["fourNodeQuad", "stdBrick"]
        ):
            if base_kind == "BoundingCamClay":
                updates.bounding_cam_clay = Int(value)
            elif base_kind == "J2CyclicBoundingSurface" and element.material == material_tag:
                updates.j2_cyclic_bounding_surface = Int(value)
        if point < 0 or (point > 0 and not can_select_point):
            continue
        if (
            (
                kind == "FluidSolidPorous"
                and element.material == material_tag
                and name == "combinedBulkModulus"
            )
            or (base_kind == "MultiYieldSurfaceClay" and name in ["G", "K", "cohesion"])
            or (base_kind == "PressureDependentElastic3D" and name in ["E", "nu", "v", "rho"])
            or (base_kind == "LinearElasticGGmax" and ggmax_parameter)
            or (
                initial_nd_parameter
                and (
                    kind == "InitStrain"
                    or (
                        kind == "InitStressNDMaterial"
                        and base in kinds
                        and kinds[base] == "InitStrain"
                    )
                )
            )
        ):
            updates.soil.append(SoilParameterUpdate(element.id, point, name, value))
        elif (kind == "stressDensity" and density_parameter) or (
            nd_kind and element.material == material_tag
        ):
            if (
                name == "materialState"
                and point == 0
                and element.type in ["fourNodeQuad", "stdBrick"]
            ):
                continue
            updates.pending.append(
                NDMaterialParameterUpdate(
                    element.id,
                    element.material,
                    point - 1,
                    name,
                    Float64(Int(value)) if name == "materialState" else value,
                )
            )
            if name == "materialState" and kind in ["PM4Sand", "PM4Silt"]:
                break

    if (
        soil_parameter
        or ggmax_parameter
        or initial_nd_parameter
        or (name == "materialState" and target_kind == "J2CyclicBoundingSurface")
    ):
        return None
    return Optional(0)
