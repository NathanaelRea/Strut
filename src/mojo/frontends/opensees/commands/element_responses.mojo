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


def truss_material_output(name: String) -> String:
    if name in ["energy", "Energy"]:
        return "energy"
    if name in ["TempElong", "tempANDelong"]:
        return "TempElong"
    return ""


def zero_length_rayleigh_response_name(name: String) -> Bool:
    return name in ["rayleighForces", "dampingForces"]


def zero_length_metadata(name: String) -> Bool:
    return name in ["xaxis", "yaxis", "zaxis", "directions", "materials"]


def corot_truss_response(name: String) -> String:
    if name in ["force", "forces", "globalForce", "globalForces"]:
        return "force"
    if name in ["axialForce", "basicForce", "basicForces", "localForces"]:
        return "basicForce"
    if name in [
        "defo",
        "deformation",
        "deformations",
        "basicDefo",
        "basicDeformation",
        "basicDeformations",
    ]:
        return "basicDeformation"
    return ""


def section_truss_response(name: String, corotational: Bool) -> String:
    if name in ["localForce", "localForces"]:
        return "" if corotational else "localForce"
    if name == "basicStiffness":
        return "" if corotational else "truss section basicStiffness"
    var response = corot_truss_response(name)
    return "axialForce" if response == "basicForce" else response


def section_truss_nested_response(name: String) -> String:
    if name in ["force", "forces"]:
        return "truss section force"
    if name in ["deformation", "deformations"]:
        return "truss section deformation"
    if name in ["code", "forceAndDeformation", "stiffness", "flexibility"]:
        return "truss section " + name
    return ""
