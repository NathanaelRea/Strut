from std.memory import ArcPointer
from std.os import abort

from materials.uniaxial.core import (
    ParallelComponent,
    UniMaterialDef,
    UniMaterialLeafDef,
    uni_mat_initial_tangent,
)
from materials.uniaxial.min_max import StrainLimits
from tag_types import UniMaterialTypeTag


def make_parallel_def(children: List[UniMaterialDef], factors: List[Float64]) -> UniMaterialDef:
    if len(children) == 0 or len(children) != len(factors):
        abort("Parallel requires one factor per component")
    var components = List[ParallelComponent](capacity=len(children))
    var tangent = 0.0
    for i in range(len(children)):
        ref child = children[i]
        var factor = factors[i]
        tangent += factor * uni_mat_initial_tangent(child)
        if child.mat_type == UniMaterialTypeTag.Parallel and not child.strain_limits:
            # Flatten nested sums while giving every occurrence its own state.
            ref nested = child.components.value()[]
            var next_child = 0
            for j in range(len(nested)):
                var component = nested[j]
                if j == next_child:
                    component.factor *= factor
                    next_child += component.descendants + 1
                components.append(component^)
        else:
            if (
                child.mat_type == UniMaterialTypeTag.ViscousDamper
                or child.mat_type == UniMaterialTypeTag.Viscous
            ):
                abort("Parallel does not support rate-dependent viscous components")
            append_component(components, child, factor)
    var result = UniMaterialDef(UniMaterialTypeTag.Parallel, tangent, 0.0, 0.0, 0.0)
    result.components = ArcPointer(components^)
    return result^


def append_component(
    mut components: List[ParallelComponent], child: UniMaterialDef, factor: Float64 = 1.0
):
    var leaf = UniMaterialLeafDef(
        child.mat_type,
        child.p0,
        child.p1,
        child.p2,
        child.p3,
        child.p4,
        child.p5,
        child.p6,
        child.p7,
        child.p8,
        child.p9,
        child.p10,
        child.p11,
    )
    leaf.bilin = child.bilin
    leaf.imk_peak = child.imk_peak
    leaf.hysteretic = child.hysteretic
    leaf.fatigue = child.fatigue
    leaf.strain_limits = child.strain_limits
    var descendants = len(child.components.value()[]) if child.components else 0
    components.append(ParallelComponent(leaf, factor, descendants))
    if child.components:
        ref nested = child.components.value()[]
        for i in range(descendants):
            components.append(nested[i])


def make_series_def(
    children: List[UniMaterialDef], iterations: Int, tolerance: Float64
) -> UniMaterialDef:
    var components = List[ParallelComponent]()
    var tangent = uni_mat_initial_tangent(children[0])
    for i in range(len(children)):
        if children[i].mat_type == UniMaterialTypeTag.Viscous:
            abort("Series does not support Viscous components")
        append_component(components, children[i])
        if i > 0:
            var stiffness = uni_mat_initial_tangent(children[i])
            var total = tangent + stiffness
            tangent = tangent * stiffness / total if total != 0.0 else 0.0
    var result = UniMaterialDef(
        UniMaterialTypeTag.Series, tangent, Float64(iterations), tolerance, 0.0
    )
    result.components = ArcPointer(components^)
    return result^


def make_single_child_def(
    material_type: Int, child: UniMaterialDef, offset: Float64 = 0.0
) -> UniMaterialDef:
    if child.mat_type == UniMaterialTypeTag.Viscous:
        abort("uniaxial wrapper does not support Viscous components")
    var components = List[ParallelComponent](capacity=1)
    append_component(components, child)
    var definition = UniMaterialDef(material_type, uni_mat_initial_tangent(child), offset, 0.0, 0.0)
    definition.components = ArcPointer(components^)
    return definition^


def add_strain_limits(mut limits: Optional[StrainLimits], new_limits: StrainLimits):
    if limits:
        limits = limits.value().intersect(new_limits)
    else:
        limits = new_limits


def make_initial_offset_def(
    material_type: Int, child: UniMaterialDef, offset: Float64
) -> UniMaterialDef:
    if child.mat_type == UniMaterialTypeTag.Viscous:
        abort("initial strain wrapper does not support Viscous components")
    var components = List[ParallelComponent](capacity=1)
    append_component(components, child)
    var definition = UniMaterialDef(material_type, uni_mat_initial_tangent(child), offset, 0.0, 0.0)
    definition.components = ArcPointer(components^)
    return definition^
