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
