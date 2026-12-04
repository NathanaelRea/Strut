from std.os import abort

from materials.initial_nd_state import InitialNDMaterialInput
from solver.run_case.input_types import MaterialInput


def initial_nd_chain(
    var tag: Int, materials: List[MaterialInput]
) -> Tuple[Int, List[InitialNDMaterialInput]]:
    var chain: List[InitialNDMaterialInput] = []
    while materials[tag].initial_nd:
        if len(chain) >= len(materials):
            abort("cyclic initial nD material reference")
        ref wrapper = materials[tag]
        if wrapper.base_material < 0 or wrapper.base_material >= len(materials):
            abort("initial nD base material not found")
        ref initial = wrapper.initial_nd.value()
        ref base = materials[wrapper.base_material]
        if initial.stress and not (
            base.isotropic_3d
            or base.type
            in [
                "IncrementalElasticIsotropic3D",
                "PressureDependentElastic3D",
                "PlasticDamageConcrete3d",
                "ASDConcrete3D",
                "LinearElasticGGmax",
                "InitStrain",
            ]
        ):
            abort("InitStress requires a supported concrete 3D material copy")
        chain.append(initial)
        tag = wrapper.base_material
    if materials[tag].composite_3d:
        for definition in chain:
            if definition.stress:
                abort("InitStress is unsupported around a composite 3D material")
    return (tag, chain^)
