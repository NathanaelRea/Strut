def planar_beam_response(element_type: String, name: String) -> Optional[String]:
    """Resolve the common force and deformation responses of planar beam-columns.

    An empty string represents a rejected spelling. None leaves dispatch to
    the caller for responses outside this group.
    """
    if element_type not in ["elasticBeamColumn2d", "forceBeamColumn2d", "dispBeamColumn2d"]:
        return None
    if name in ["force", "forces", "globalForce", "globalForces"]:
        return String("force")
    if name in ["localForce", "localForces"]:
        return String("localForce")
    if name in ["basicForce", "basicForces"]:
        return String("basicForce")
    if name in ["basicDeformation", "chordRotation", "chordDeformation"]:
        return String("basicDeformation")
    if name in ["basicDeformations", "deformatons"]:
        return String("basicDeformation") if element_type == "elasticBeamColumn2d" else String("")
    if name in ["axialForce", "deformation", "deformations", "basicDisp", "basicDisplacement"]:
        return String("")
    return None


def beam_geometry_response(
    element_type: String, name: String, option: String = ""
) -> Optional[String]:
    if name == "sectionDisplacements" and element_type in [
        "forceBeamColumn2d",
        "forceBeamColumn3d",
    ]:
        return String(
            "sectionDisplacements local" if element_type == "forceBeamColumn3d"
            and option == "local" else "sectionDisplacements"
        )
    if element_type not in [
        "elasticBeamColumn2d",
        "elasticBeamColumn3d",
        "forceBeamColumn2d",
        "forceBeamColumn3d",
        "dispBeamColumn2d",
        "dispBeamColumn3d",
    ]:
        return None
    if element_type == "dispBeamColumn2d" and name in ["dcurvdh", "dvdh"]:
        return String("beamGeometry " + name)
    if name == "cbdiDisplacements" and element_type in ["forceBeamColumn2d", "forceBeamColumn3d"]:
        return String("beamGeometry cbdiDisplacements")
    if name in ["xaxis", "xlocal"]:
        return String("beamGeometry x")
    if name in ["yaxis", "ylocal"]:
        return String("beamGeometry y")
    if name in ["zaxis", "zlocal"]:
        return String("beamGeometry z")
    if name in ["offsets", "rigidOffsets"]:
        return String("beamGeometry offsets")
    if not element_type.startswith("elastic") and name in [
        "integrationPoints",
        "integrationWeights",
        "sectionTags",
    ]:
        return String("beamGeometry " + name)
    return None


def beam_local_response(element_type: String, name: String) -> Optional[String]:
    if name == "energy" and element_type in [
        "forceBeamColumn2d",
        "forceBeamColumn3d",
        "dispBeamColumn2d",
        "dispBeamColumn3d",
    ]:
        return String("beamLocal energy")
    if name == "basicStiffness" and element_type in [
        "elasticBeamColumn2d",
        "elasticBeamColumn3d",
        "forceBeamColumn2d",
        "forceBeamColumn3d",
        "dispBeamColumn2d",
        "dispBeamColumn3d",
    ]:
        return String("beamLocal basicStiffness")
    if name in ["plasticRotation", "plasticDeformation"] and element_type in [
        "forceBeamColumn2d",
        "forceBeamColumn3d",
        "dispBeamColumn2d",
        "dispBeamColumn3d",
    ]:
        return String("beamLocal plasticDeformation")
    if name in ["inflectionPoint", "tangentDrift"] and element_type in [
        "forceBeamColumn2d",
        "forceBeamColumn3d",
    ]:
        return String("beamLocal " + name)
    if element_type in ["elasticBeamColumn3d", "forceBeamColumn3d", "dispBeamColumn3d"]:
        if name in ["basicForce", "basicForces"]:
            return String("beamLocal basicForce")
        if name == "axialForce":
            return String("")
    return None


def spatial_beam_deformation_response(element_type: String, name: String) -> Optional[String]:
    if element_type not in ["elasticBeamColumn3d", "forceBeamColumn3d", "dispBeamColumn3d"]:
        return None
    if name in [
        "deformation",
        "basicDisp",
        "basicDisplacement",
        "basicDisplacements",
        "deformatons",
    ]:
        return String("")
    if name in ["deformations", "basicDeformations"]:
        return String(
            "beamSpatialDeformation"
        ) if element_type == "elasticBeamColumn3d" else String("")
    if name in ["basicDeformation", "chordRotation", "chordDeformation"]:
        return String("") if element_type == "elasticBeamColumn3d" else String(
            "beamSpatialDeformation"
        )
    return None


def beam_dynamic_response(element_type: String, name: String) -> Optional[String]:
    if element_type in [
        "elasticBeamColumn2d",
        "forceBeamColumn2d",
        "forceBeamColumn3d",
        "dispBeamColumn2d",
        "dispBeamColumn3d",
    ] and name in ["RayleighForces", "rayleighForces"]:
        return String("beamDynamic damping")
    if element_type in ["forceBeamColumn2d", "dispBeamColumn2d"] and name == "dampingForces":
        return String("beamDynamic damping")
    if element_type == "dispBeamColumn2d":
        if name == "dampingForce":
            return String("beamDynamic damping")
        if name in ["dynamicForce", "dynamicForces"]:
            return String("beamDynamic total")
        if name in ["inertialForce", "inertialForces"]:
            return String("beamDynamic inertia")
    return None


def beam_fiber_material_response(name: String) -> String:
    if name in ["stressANDstrain", "stressAndStrain"]:
        return String("stressStrain")
    if name == "stressANDstrainANDtangent":
        return String("stressStrainTangent")
    if name in ["energy", "Energy"]:
        return String("energy")
    if name == "tempANDelong":
        return String("TempElong")
    if name in [
        "stress",
        "strain",
        "stressStrain",
        "tangent",
        "stressStrainTangent",
        "plasticStrain",
        "TempElong",
    ]:
        return name
    return String("")


def fiber_section_quantity(name: String) -> String:
    if name in ["numFailedFiber", "numFiberFailed"]:
        return String("numFailedFiber")
    if name in ["hasFailed", "hasSectionFailed", "sectionFailed"]:
        return String("hasFailed")
    if name in ["energy", "Energy"]:
        return String("energy")
    if name in [
        "code",
        "centroid",
        "fiberData",
        "fiberData2",
        "stiffness",
        "flexibility",
        "forceAndDeformation",
    ]:
        return name
    return String("")


def composite_fiber_section_quantity(name: String) -> String:
    if name in ["force", "forces"]:
        return String("force")
    if name in ["deformation", "deformations"]:
        return String("deformation")
    var quantity = fiber_section_quantity(name)
    if quantity in ["stiffness", "flexibility"]:
        return String("")
    return quantity^
