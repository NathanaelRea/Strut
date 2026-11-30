from materials.stress_density import stress_density_parameters
from materials.pm4sand import pm4sand_definition, pm4silt_definition, stress_density_definition
from materials.sanisand_ms import sanisand_parameters
from materials.sand_tensors import manzari_parameters
from .nd_materials_state import insert_soil_definition
from engine_api.case_builder import CaseBuilder
from engine_api.builder.materials import add_material
from materials.pressure_depend_multi_yield import PressureDependMultiYieldDef
from materials.pressure_independ_multi_yield import PressureIndependMultiYieldDef
from solver.run_case.input_types import MaterialInput


def add_nd_material(mut builder: CaseBuilder, material: MaterialInput) raises:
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
