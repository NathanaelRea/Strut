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


def planar_fiber_section_quantity(name: String) -> String:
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
    var quantity = planar_fiber_section_quantity(name)
    if quantity in ["stiffness", "flexibility"]:
        return String("")
    return quantity^
