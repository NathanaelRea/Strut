from engine_api.case_builder import CaseBuilder
from ..args import CommandArgs, expect
from ..reply import Reply


def section_class_name(builder: CaseBuilder, tag: Int, kind: String) -> String:
    if kind == "Pipe":
        return "PipeSection"
    var spatial = builder.dimension == 3
    var suffix = "3d" if spatial else "2d"
    if kind in [
        "FiberThermal",
        "Fiber",
        "fiberSec",
        "UCFiber",
        "RCTBeamSectionUniMat2d",
        "RCSection2d",
        "RCCircularSection",
        "RCTunnelSection",
    ]:
        return "FiberSection" + suffix + ("Thermal" if kind == "FiberThermal" else "")
    if kind == "MVLEM":
        return "FiberSection2d"
    if kind in ["SFIMVLEM", "SFI_MVLEM"]:
        return "NDFiberSection2d"
    if kind == "Isolator2spring":
        return "UnknownMovableObject"
    if kind in ["FiberAsym", "fiberSecAsym"]:
        return "FiberSectionAsym3d" if spatial else ""
    if kind == "FiberWarping":
        return "FiberSectionWarping3d"
    if kind == "NDFiberWarping":
        return "" if spatial else "NDFiberSectionWarping2d"
    if kind == "NDFiber":
        return "NDFiberSection" + suffix
    if kind in ["Parallel", "RCTBeamSection2d"]:
        return "ParallelSection"
    if kind in ["Aggregator", "AddDeformation", "Uniaxial", "Generic1D", "Generic1d"]:
        return "SectionAggregator"
    if kind == "ElasticWarpingShear":
        return "ElasticWarpingShearSection2d"
    if kind == "ElasticBD":
        return "ElasticBDShearSection2d"
    if kind == "ElasticTube":
        return "ElasticTubeSection3d"
    if kind == "ElasticMembranePlateSection":
        return "ElasticMembranePlate"
    if kind == "PlateFiber":
        return "MembranePlateFiberSection"
    if kind == "PlateFiberThermal":
        return "MembranePlateFiberSectionThermal"
    if kind == "DoublePlateFiber":
        return "DoubleMembranePlateFiberSection"
    if kind == "LayeredShell":
        return "LayeredShellFiberSection"
    if kind == "LayeredShellThermal":
        return "LayeredShellFiberSectionThermal"
    if kind in ["LayeredMembraneSection", "LMS"]:
        return "LayeredMembraneSection"
    if kind in ["ReinforcedConcreteLayeredMembraneSection", "RCLayeredMembraneSection", "RCLMS"]:
        return "ReinforcedConcreteLayeredMembraneSection"
    if kind in ["Bidirectional", "ASDCoupledHinge3D", "ElasticMembraneSection"]:
        return kind.copy()
    if kind in ["Elliptical", "Elliptical2"]:
        return "Elliptical2"
    if kind in [
        "ElasticPlateSection",
        "Iso2spring",
        "SoilFootingSection2d",
        "soilFootingSection2d",
        "FiberInt",
        "YS_Section2D01",
        "YS_Section2D02",
        "YS_Section2d01",
        "YS_Section2d02",
    ]:
        return "UnknownMovableObject"
    for section in builder.input.sections:
        if section.id != tag:
            continue
        if kind == "Elastic":
            var shear = section.elastic_frame_form == "Shear"
            return ("ElasticShearSection" if shear else "ElasticSection") + suffix
        if kind in ["WFSection2d", "WSection2d", "HSS", "Tube"]:
            return ("NDFiberSection" if section.nd_fiber else "FiberSection") + suffix
        break
    return ""


def register_object_class[
    A: CommandArgs
](
    builder: CaseBuilder,
    mut classes: Dict[Tuple[String, Int], String],
    family: String,
    args: A,
) raises:
    var tag = args.integer(2)
    var kind = args.word(1)
    var label: String
    if family == "uniaxialMaterial":
        label = uniaxial_class_name(kind)
    elif family == "section":
        label = section_class_name(builder, tag, kind)
    elif family == "nDMaterial":
        label = (
            "ElasticIsotropicMaterial" if kind
            in ["ElasticIsotropic", "ElasticIsotropic3D"] else kind.copy()
        )
    elif kind == "URD":
        label = "URDDamping"
    elif kind == "URDbeta":
        label = "URDDampingbeta"
    elif kind == "Uniform":
        label = "UniformDamping"
    else:
        label = "SecStifDamping"
    if label != "":
        classes[(family.copy(), tag)] = label^


def object_class_type[
    A: CommandArgs
](classes: Dict[Tuple[String, Int], String], args: A) raises -> Reply:
    expect(args.count() >= 3, "classType expects an object type and tag")
    var family = args.word(1)
    var tag = args.integer(2)
    if family not in ["uniaxialMaterial", "section", "damping"]:
        return Reply()
    var key = (family.copy(), tag)
    expect(key in classes, "classType " + family + " tag not found")
    return Reply(classes[key].copy())


def uniaxial_class_name(kind: String) -> String:
    if kind == "Pipe":
        return "PipeMaterial"
    # Names returned by the upstream getClassType implementations.
    if kind in [
        "ASD_SMA_3K",
        "AxialSp",
        "AxialSpHD",
        "BWBN",
        "Bilin",
        "Bilin02",
        "Bilinear",
        "BilinearOilDamper",
        "Bond_SP01",
        "BoucWenInfill",
        "BoucWenOriginal",
        "Cast",
        "Clough",
        "CloughDamage",
        "CloughHenry",
        "Concrete01",
        "Concrete01WithSITC",
        "Concrete02",
        "Concrete02IS",
        "Concrete02Thermal",
        "Concrete04",
        "Concrete06",
        "Concrete07",
        "ConcreteCM",
        "ConcreteD",
        "ConcreteECThermal",
        "ConcreteSakaiKawashima",
        "ConcretewBeta",
        "ConfinedConcrete01",
        "DamperMaterial",
        "DoddRestr",
        "DowelType",
        "DuctileFracture",
        "ElasticBilin",
        "ElasticMultiLinear",
        "ElasticPowerFunc",
        "FRPConfinedConcrete02",
        "GMG_CyclicReinforcedConcrete",
        "Hertzdamp",
        "HookGap",
        "HyperbolicGapMaterial",
        "HystereticAsym",
        "HystereticPoly",
        "HystereticSmooth",
        "IMKBilin",
        "IMKPeakOriented",
        "IMKPinching",
        "ImpactMaterial",
        "InitStrainMaterial",
        "InitStressMaterial",
        "JankowskiImpact",
        "KikuchiAikenHDR",
        "KikuchiAikenLRB",
        "Maxwell",
        "MinMaxMaterial",
        "ModIMKPeakOriented",
        "ModIMKPinching",
        "MultiLinear",
        "OriginCentered",
        "Pinching",
        "PinchingDamage",
        "PyLiq1",
        "PySimple1",
        "PySimple2",
        "PySimple3",
        "QzLiq1",
        "QzSimple1",
        "QzSimple2",
        "Ratchet",
        "ReinforcingSteel",
        "ResilienceLow",
        "ResilienceMaterialHR",
        "SAWSMaterial",
        "SLModel",
        "SPSW02",
        "SimpleFractureMaterial",
        "StainlessECThermal",
        "Steel01",
        "Steel01Thermal",
        "Steel02",
        "Steel02Fatigue",
        "Steel02Thermal",
        "Steel03",
        "Steel2",
        "Steel4",
        "SteelDRC",
        "SteelECThermal",
        "SteelFractureDI",
        "SteelMPF",
        "TDConcrete",
        "TDConcreteEXP",
        "TDConcreteMC10",
        "TDConcreteMC10NL",
        "TDConcreteNL",
        "Trilinwp",
        "Trilinwp2",
        "TzLiq1",
        "TzSandCPT",
        "TzSimple1",
        "TzSimple2",
        "UVCuniaxial",
        "UniaxialJ2Plasticity",
        "ViscoelasticGap",
        "ViscousDamper",
        "pyUCLA",
    ]:
        return kind.copy()
    if kind == "ASDConcrete1D":
        return "ASDConcrete1DMaterial"
    if kind == "ASDSteel1D":
        return "ASDSteel1DMaterial"
    if kind == "Backbone":
        return "BackboneMaterial"
    if kind == "BarSlip":
        return "BarSlipMaterial"
    if kind == "BilinMaterial":
        return "Bilin"
    if kind == "Bond":
        return "Bond_SP01"
    if kind in ["BoucWen", "DegradingPinchedBW"]:
        return "BoucWenMaterial"
    if kind == "Cable":
        return "CableMaterial"
    if kind == "CastFuse":
        return "Cast"
    if kind == "ConfinedConcrete":
        return "ConfinedConcrete01"
    if kind == "Continuum":
        return "ContinuumUniaxial"
    if kind == "CoulombDamper":
        return "CoulombDamperMaterial"
    if kind == "Damper":
        return "DamperMaterial"
    if kind == "ENT":
        return "ENTMaterial"
    if kind == "ElasticPPGap":
        return "EPPGapMaterial"
    if kind == "ElasticBilinear":
        return "ElasticBilin"
    if kind == "Elastic":
        return "ElasticMaterial"
    if kind == "ElasticThermal":
        return "ElasticMaterialThermal"
    if kind == "ElasticPP":
        return "ElasticPPMaterial"
    if kind == "Fatigue":
        return "FatigueMaterial"
    if kind == "FlagShape":
        return "FlagShapeMaterial"
    if kind == "GNG":
        return "GNGMaterial"
    if kind in ["Hardening", "Hardening2"]:
        return "HardeningMaterial"
    if kind == "Hysteretic":
        return "HystereticMaterial"
    if kind == "HystereticSM":
        return "HystereticSMMaterial"
    if kind == "Impact":
        return "ImpactMaterial"
    if kind == "InitStrain":
        return "InitStrainMaterial"
    if kind == "InitStress":
        return "InitStressMaterial"
    if kind == "LimitState":
        return "LimitStateMaterial"
    if kind == "MaxwellMaterial":
        return "Maxwell"
    if kind == "MinMax":
        return "MinMaxMaterial"
    if kind == "Multiplier":
        return "MultiplierMaterial"
    if kind == "OOHysteretic":
        return "OOHystereticMaterial"
    if kind == "Parallel":
        return "ParallelMaterial"
    if kind == "PathIndependent":
        return "PathIndependentMaterial"
    if kind == "Pinching4":
        return "Pinching4Material"
    if kind == "SAWS":
        return "SAWSMaterial"
    if kind == "SelfCentering":
        return "SelfCenteringMaterial"
    if kind == "Series":
        return "SeriesMaterial"
    if kind == "SimpleFracture":
        return "SimpleFractureMaterial"
    if kind == "TensionOnly":
        return "TensionOnlyMaterial"
    if kind in [
        "ConcreteL01",
        "ConcreteL01Material",
        "ConcreteZ01",
        "ConcreteZ01Material",
        "ConcreteZBH_fitted",
        "ConcreteZBH_original",
        "ConcreteZBH_smoothed",
        "DoddRestrepo",
        "Dodd_Restrepo",
        "ECC01",
        "Elastic2",
        "FRCC",
        "Hardening02",
        "Masonry",
        "Masonryt",
        "PinchingLimitState",
        "PinchingLimitStateMaterial",
        "QbSandCPT",
        "Restrepo",
        "SMA",
        "ShearPanel",
        "SmoothPSConcrete",
        "SteelBRB",
        "SteelMP",
        "SteelZ01",
        "SteelZ01Material",
        "TendonL01",
        "TendonL01Material",
    ]:
        return "UnknownMovableObject"
    if kind == "Viscous":
        return "ViscousMaterial"
    if kind == "PYUCLA":
        return "pyUCLA"
    return ""
