from materials.uniaxial.hysteretic_sm import hysteretic_sm_response_name


def shared_element_responses(element_type: String) -> Bool:
    return element_type in [
        "elasticBeamColumn2d",
        "elasticBeamColumn3d",
        "forceBeamColumn2d",
        "forceBeamColumn3d",
        "dispBeamColumn2d",
        "dispBeamColumn3d",
        "truss",
        "corotTruss",
        "truss2",
        "corotTruss2",
        "trussSection",
        "corotTrussSection",
        "zeroLength",
        "zeroLengthSection",
        "zeroLengthND",
        "CoupledZeroLength",
        "twoNodeLink",
        "InertiaTruss",
        "N4BiaxialTruss",
        "ZeroLengthVG_HG",
        "zeroLengthRocking",
        "zeroLengthContactASDimplex",
        "zeroLengthContact2D",
        "zeroLengthContact3D",
        "zeroLengthContactNTS2D",
        "zeroLengthInterface2D",
        "zeroLengthImpact3D",
    ]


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


def truss_or_zero_length_response(element_type: String, name: String) -> Optional[String]:
    if element_type in ["truss", "corotTruss"]:
        if name in ["localForce", "localForces"] and element_type == "truss":
            return String("localForce")
        var response = corot_truss_response(name)
        if (
            response != ""
            or element_type == "corotTruss"
            or name in ["basicDisp", "basicDisplacement"]
        ):
            return response^
    elif element_type == "zeroLength":
        if name in ["force", "forces", "globalForces", "globalforces"]:
            return String("force")
        if name in ["basicForce", "basicForces", "localForce", "localForces"]:
            return String("basicForce")
        if name in ["defo", "deformation", "deformations", "basicDeformation"]:
            return String("basicDeformation")
        if name in [
            "globalForce",
            "axialForce",
            "basicDeformations",
            "basicDefo",
            "basicDisp",
            "basicDisplacement",
            "basicDisplacements",
        ]:
            return String("")
    return None


def canonical_uniaxial_response(name: String) -> String:
    var lower = name.lower()
    if "beta" in name:
        return "beta"
    if lower in ["damage", "damages"]:
        return "damage"
    if lower in ["stiff", "stiffness"]:
        return "stiffness"
    if lower in ["unloading", "unloadingstiffness", "unloadingstiff"]:
        return "unloading"
    if name == "plasticStrain":
        return name
    if lower in ["plastic", "plasticdefo", "plasticdeformation", "plasticstrain"]:
        return "plastic"
    return name


def uniaxial_query_response(name: String) -> String:
    if name == "stress":
        return "material_stress"
    if name == "strain":
        return "material_strain"
    if name == "tangent":
        return "material_tangent"
    if name in ["stressStrain", "stressANDstrain", "stressAndStrain"]:
        return "material_stress_strain"
    if name in ["stressStrainTangent", "stressANDstrainANDtangent"]:
        return "material_stress_strain_tangent"
    if name == "plasticStrain":
        return "material_plastic_strain"
    var canonical = canonical_uniaxial_response(name)
    if canonical in [
        "beta",
        "demand",
        "ratchetCount",
        "damage",
        "failure",
        "vgm",
        "mvc",
        "stiffness",
        "unloading",
        "plastic",
    ] or hysteretic_sm_response_name(canonical):
        return canonical^
    return ""


def section_truss_response(name: String, corotational: Bool) -> String:
    if name in ["localForce", "localForces"]:
        return "" if corotational else "localForce"
    if name == "basicStiffness":
        return "" if corotational else "truss section basicStiffness"
    var response = corot_truss_response(name)
    return "axialForce" if response == "basicForce" else response


def section_response_quantity(name: String) -> String:
    if name in ["force", "forces"]:
        return "force"
    if name in ["deformation", "deformations"]:
        return "deformation"
    if name in ["code", "forceAndDeformation", "stiffness", "flexibility"]:
        return name
    return ""


def section_truss_nested_response(name: String) -> String:
    var quantity = section_response_quantity(name)
    return "" if quantity == "" else "truss section " + quantity


def zero_length_section_response(name: String) -> String:
    if name in ["force", "forces", "globalForces", "globalforces"]:
        return "force"
    if name in ["basicForce", "basicForces", "localForce", "localForces"]:
        return "zeroLengthSection force"
    if name in ["defo", "deformations", "deformation", "basicDeformation"]:
        return "zeroLengthSection deformation"
    if name == "basicStiffness":
        return "zeroLengthSection stiffness"
    if name in ["xaxis", "yaxis", "zaxis"]:
        return "zeroLengthSection " + name
    return ""


def zero_length_section_nested_response(name: String) -> String:
    var quantity = section_response_quantity(name)
    if quantity == "deformation":
        return "zeroLengthSection section deformation"
    return "" if quantity == "" else "zeroLengthSection " + quantity


def two_node_link_response(name: String) -> String:
    if name in ["force", "forces", "globalForce", "globalForces"]:
        return "force"
    if name in ["localForce", "localForces"]:
        return "localForce"
    if name in ["basicForce", "basicForces"]:
        return "basicForce"
    if name in [
        "deformation",
        "deformations",
        "basicDeformation",
        "basicDeformations",
        "basicDisplacement",
        "basicDisplacements",
    ]:
        return "basicDeformation"
    if name in ["localDisplacement", "localDisplacements"]:
        return "twoNodeLink localDisplacement"
    if name in ["defoANDforce", "deformationANDforce", "deformationsANDforces"]:
        return "twoNodeLink deformationAndForce"
    if zero_length_metadata(name):
        return "zeroLength metadata " + name
    return ""


def link_material_response(name: String) -> String:
    var special = truss_material_output(name)
    if special != "":
        return special^
    if name in [
        "stress",
        "strain",
        "tangent",
        "plasticStrain",
        "stressStrain",
        "stressANDstrain",
        "stressAndStrain",
        "stressStrainTangent",
        "stressANDstrainANDtangent",
    ]:
        return name
    return ""


def coupled_zero_length_response(name: String) -> String:
    if name in ["force", "forces", "globalForces", "globalforces"]:
        return "force"
    return ""


def zero_length_nd_response(name: String) -> String:
    if coupled_zero_length_response(name) == "force":
        return "force"
    if name in ["basicForce", "basicForces"]:
        return "zeroLengthND basicForce"
    if name in ["defo", "deformations", "deformation"]:
        return "zeroLengthND deformation"
    return ""


def zero_length_nd_material_response(name: String) -> String:
    if name in ["stress", "stresses"]:
        return "stress"
    if name in ["strain", "strains"]:
        return "strain"
    if name in ["tangent", "Tangent"]:
        return "tangent"
    if name == "TempAndElong":
        return name
    return link_material_response(name)


def auxiliary_truss_response(name: String, corotational: Bool) -> String:
    if name == "localForce":
        return "" if corotational else "axialForce"
    if name == "localForces":
        return ""
    var response = corot_truss_response(name)
    return "axialForce" if response == "basicForce" else response


def inertia_truss_response(name: String) -> String:
    if name in ["relativeAcceleration", "acceleration", "accel", "relAccel"]:
        return "relativeAcceleration"
    if name in ["axialForce", "basicForce", "basicForces"]:
        return "axialForce"
    return ""


def n4_material_response_name(name: String) -> String:
    if "beta" in name:
        return "beta"
    return link_material_response(name)


def feap_truss_response(name: String) -> String:
    if name in ["force", "forces", "globalForce", "globalForces", "dynamicForce", "dynamicForces"]:
        return "force"
    if name in ["dampingForce", "dampingForces"]:
        return "fTruss damping"
    if name in ["inertialForce", "inertialForces"]:
        return "fTruss inertia"
    return ""


def zero_length_contact_response(name: String, has_pressure_and_gap: Bool) -> String:
    if name in ["stiff", "stiffness"]:
        return "contact stiffness"
    if has_pressure_and_gap and name in ["pressure", "gap"]:
        return "contact " + name
    var response = feap_truss_response(name)
    if response.startswith("fTruss "):
        return "contact " + String(response[byte=7:])
    return response^


def asd_zero_length_contact_response(name: String) -> String:
    if name in ["force", "forces"]:
        return "force"
    if name in ["localForce", "localForces"]:
        return "localForce"
    if name in ["localForceImplex", "localForcesImplex"]:
        return "localForceImplex"
    if name in ["displacement", "dispJump"]:
        return "displacement"
    if name in ["localDisplacement", "localDispJump"]:
        return "localDisplacement"
    if name in ["slip", "slipMultiplier"]:
        return "slip"
    if name in ["normalContactForce", "NormalContactForce"]:
        return "normalContactForce"
    if name in ["tangentialContactForce", "TangentialContactForce"]:
        return "tangentialContactForce"
    return "cres" if name == "cres" else ""


def zero_length_rocking_response(name: String) -> String:
    if name in ["force", "forces"]:
        return "force"
    if name in ["defo", "deformation", "deformations", "basicDeformation"]:
        return "basicDeformation"
    return ""


def gated_zero_length_response(name: String) -> String:
    if name in ["force", "forces", "globalForces", "globalforces"]:
        return "force"
    if name in ["basicForce", "basicForces", "localForce", "localForces"]:
        return "basicForce"
    if name in ["defo", "deformations", "deformation", "basicDeformation"]:
        return "basicDeformation"
    if name == "basicStiffness":
        return name
    if name in ["defoANDforce", "deformationANDforces", "deformationsANDforces"]:
        return "defoANDforce"
    if zero_length_rayleigh_response_name(name):
        return "zeroLength rayleigh"
    return ""
