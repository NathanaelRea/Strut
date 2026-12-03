from std.collections import List
from std.os import abort

from json_native import JsonDocument, JsonValueTag
from solver.time_series import TimeSeriesInput, waveform_tag
from solver.run_case.input_types import (
    analysis_type_tag,
    AnalysisInput,
    CaseInput,
    ElementLoadInput,
    PatternInput,
    beam_integration_tag,
    canonical_analysis_system_name,
    constraint_handler_tag,
    element_load_type_tag,
    element_type_tag,
    force_beam_mode_tag,
    geom_transf_tag,
    integrator_type_tag,
    numberer_tag,
    pattern_type_tag,
    recorder_type_tag,
)
from tag_types import (
    AnalysisTypeTag,
    ConstraintHandlerTag,
    ElementTypeTag,
    IntegratorTypeTag,
    NumbererTag,
    PatternTypeTag,
    RecorderTypeTag,
    TimeSeriesTypeTag,
)


def _json_has_value(doc: JsonDocument, node_index: Int) -> Bool:
    return node_index >= 0 and doc.node_tag(node_index) != JsonValueTag.Null


def _json_key(doc: JsonDocument, object_index: Int, key: StringSpan) raises -> Int:
    if object_index < 0:
        return -1
    if doc.node_tag(object_index) != JsonValueTag.Object:
        return -1
    return doc.object_find(object_index, key)


def _json_string_key(
    doc: JsonDocument, object_index: Int, key: StringSpan, default: String
) raises -> String:
    var node_index = _json_key(doc, object_index, key)
    if node_index < 0 or doc.node_tag(node_index) != JsonValueTag.String:
        return default
    return doc.node_text(node_index)


def _json_int_key(
    doc: JsonDocument, object_index: Int, key: StringSpan, default: Int
) raises -> Int:
    var node_index = _json_key(doc, object_index, key)
    if node_index < 0 or doc.node_tag(node_index) != JsonValueTag.Number:
        return default
    return Int(doc.node_number(node_index))


def _is_supported_material_type(type_name: String) -> Bool:
    return (
        type_name == "FSAM"
        or _is_supported_uniaxial_material(type_name)
        or type_name == "ElasticIsotropic"
        or type_name == "ElasticIsotropic3D"
        or type_name == "InitStrain"
        or type_name == "InitStressNDMaterial"
        or type_name == "Parallel3D"
        or type_name == "Series3D"
        or type_name == "MinMaxND"
        or type_name == "Orthotropic"
        or type_name == "ElasticIsotropicThermal"
        or type_name == "ElasticIsotropic3DThermal"
        or type_name == "PlateFiberMaterialThermal"
        or type_name == "PlateFiberThermal"
        or type_name == "IncrementalElasticIsotropic3D"
        or type_name == "ElasticOrthotropic"
        or type_name == "ElasticPlaneStress"
        or type_name == "ElasticOrthotropicPlaneStress"
        or type_name == "J2Plasticity"
        or type_name == "J2PlasticityThermal"
        or type_name == "J2BeamFiber"
        or type_name == "J2PlateFibre"
        or type_name == "Simplified3DJ2"
        or type_name == "PlaneStressSimplifiedJ2"
        or type_name == "PlasticDamageConcrete3d"
        or type_name == "ASDConcrete3D"
        or type_name == "PlasticDamageConcretePlaneStress"
        or type_name == "DruckerPrager"
        or type_name == "DruckerPragerThermal"
        or type_name == "PressureIndependMultiYield"
        or type_name == "MultiYieldSurfaceClay"
        or type_name == "BoundingCamClay"
        or type_name == "J2CyclicBoundingSurface"
        or type_name == "LinearElasticGGmax"
        or type_name == "TruncatedDP"
        or type_name == "CapPlasticity"
        or type_name == "ASDPlasticMaterial3D"
        or type_name == "ASDPlasticMaterial"
        or type_name in ["MultiaxialCyclicPlasticity", "MCP"]
        or type_name == "ReinforcedConcretePlaneStress"
        or type_name == "FAReinforcedConcretePlaneStress"
        or type_name == "RAFourSteelRCPlaneStress"
        or type_name == "FAFourSteelRCPlaneStress"
        or type_name == "PrestressedConcretePlaneStress"
        or type_name == "FAPrestressedConcretePlaneStress"
        or type_name == "RAFourSteelPCPlaneStress"
        or type_name == "FAFourSteelPCPlaneStress"
        or type_name == "VonPapaDamage"
        or type_name == "ConcreteMcftNonLinear5"
        or type_name == "ConcreteMcftNonLinear7"
        or type_name == "UVCmultiaxial"
        or type_name == "UVCplanestress"
        or type_name == "OrthotropicRAConcrete"
        or type_name == "SmearedSteelDoubleLayer"
        or type_name == "PlaneStressLayeredMaterial"
        or type_name == "PlaneStressRebarMaterial"
        or type_name == "PressureDependentElastic3D"
        or type_name == "CycLiqCP"
        or type_name == "CycLiqCPSP"
        or type_name == "FluidSolidPorous"
        or type_name == "PressureDependMultiYield"
        or type_name == "PressureDependMultiYield02"
        or type_name == "PressureDependMultiYield03"
        or type_name == "PM4Sand"
        or type_name == "PM4Silt"
        or type_name == "stressDensity"
        or type_name == "StressDensity"
        or type_name == "ManzariDafalias"
        or type_name == "ManzariDafaliasRO"
        or type_name == "SAniSandMS"
        or type_name == "InitialStateAnalysisWrapper"
        or type_name == "FluidSolidPorous"
        or type_name == "ContactMaterial2D"
        or type_name == "ContactMaterial3D"
        or type_name == "AcousticMedium"
        or type_name == "Viscous"
        or type_name == "BeamFiber"
        or type_name == "BeamFiber2d"
        or type_name == "BeamFiber2dPS"
        or type_name == "PlaneStrain"
        or type_name == "PlaneStress"
        or type_name == "PlateFromPlaneStress"
        or type_name == "PlateFiber"
        or type_name == "PlateRebar"
        or type_name == "PlateRebarThermal"
        or type_name == "PlateRebarMaterialThermal"
        or type_name == "PlateFromPlaneStressThermal"
        or type_name == "ConcreteS"
    )


def _is_supported_section_type(type_name: String) -> Bool:
    return (
        type_name == "ElasticSection2d"
        or type_name == "ElasticSection3d"
        or type_name == "FiberSection2dInt"
        or type_name == "FiberSection2d"
        or type_name == "FiberSection3d"
        or type_name == "Bidirectional"
        or type_name == "Elliptical2"
        or type_name == "YS_Section2D01"
        or type_name == "YS_Section2D02"
        or type_name == "SoilFootingSection2d"
        or type_name == "ASDCoupledHinge3D"
        or type_name == "Iso2spring"
        or type_name == "WFSection2d"
        or type_name == "RCSection2d"
        or type_name == "NDFiberSection2d"
        or type_name == "NDFiberSection3d"
        or type_name == "AggregatorSection2d"
        or type_name == "AggregatorSection3d"
        or type_name == "HingeRadauSection2d"
        or type_name == "ElasticPlateSection"
        or type_name == "ElasticMembraneSection"
        or type_name == "LayeredMembraneSection"
        or type_name == "ReinforcedConcreteLayeredMembraneSection"
        or type_name == "PlateFiberThermal"
        or type_name == "LayeredShellThermal"
        or type_name == "DoublePlateFiber"
        or type_name == "ElasticMembranePlateSection"
        or type_name == "PlateFiber"
        or type_name == "LayeredShellSection"
    )


def _is_supported_uniaxial_material(type_name: String) -> Bool:
    return (
        type_name == "Elastic"
        or type_name == "ElasticPP"
        or type_name == "ElasticBilin"
        or type_name == "MinMax"
        or type_name == "Ratchet"
        or type_name in ["Hardening", "Hardening02"]
        or type_name == "Steel01"
        or type_name == "Steel01Thermal"
        or type_name == "Concrete01"
        or type_name == "Steel02"
        or type_name == "Concrete02"
        or type_name == "Bilin"
        or type_name == "ModIMKPeakOriented"
        or type_name == "Hysteretic"
        or type_name == "PySimple1"
        or type_name == "PySimple2"
        or type_name == "PySimple3"
        or type_name == "PyLiq1"
        or type_name == "TzLiq1"
        or type_name == "QzLiq1"
        or type_name == "QbSandCPT"
        or type_name == "TzSandCPT"
        or type_name == "TzSimple1"
        or type_name == "TzSimple2"
        or type_name == "QzSimple1"
        or type_name == "QzSimple2"
        or type_name == "Damper"
        or type_name == "DamperMaterial"
        or type_name == "ViscousDamper"
        or type_name == "Fatigue"
        or type_name == "HystereticSmooth"
        or type_name == "HystereticAsym"
        or type_name == "ENT"
        or type_name == "Parallel"
        or type_name == "ConcreteCM"
        or type_name == "SteelMPF"
        or type_name == "Series"
        or type_name == "TensionOnly"
        or type_name == "Multiplier"
        or type_name == "Creep"
        or type_name == "CreepShrinkageACI209"
        or type_name == "Penalty"
        or type_name == "PathIndependent"
        or type_name == "SimpleFracture"
        or type_name == "DuctileFracture"
        or type_name == "SimpleFractureMaterial"
        or type_name == "InitStrainMaterial"
        or type_name == "InitStressMaterial"
        or type_name == "ElasticMultiLinear"
        or type_name == "MultiLinear"
        or type_name == "ElasticPPGap"
        or type_name == "HookGap"
        or type_name == "HystereticPoly"
        or type_name == "UniaxialJ2Plasticity"
        or type_name == "Continuum"
        or type_name == "Concrete01WithSITC"
        or type_name == "GNG"
        or type_name == "ElasticThermal"
        or type_name == "Concrete02IS"
        or type_name == "ConcreteECThermal"
        or type_name == "Concrete02Thermal"
        or type_name == "Steel02Thermal"
        or type_name == "SteelECThermal"
        or type_name == "StainlessECThermal"
        or type_name == "HyperbolicGapMaterial"
        or type_name == "FlagShape"
        or type_name == "OriginCentered"
        or type_name == "Cable"
        or type_name == "Elastic2"
        or type_name == "JankowskiImpact"
        or type_name == "ElasticPowerFunc"
        or type_name == "ImpactMaterial"
        or type_name == "Impact"
        or type_name == "Pinching4"
        or type_name == "ShearPanel"
        or type_name == "ReinforcingSteel"
        or type_name == "Concrete04"
        or type_name == "Concrete06"
        or type_name == "Steel4"
        or type_name == "ModIMKPinching"
        or type_name == "Bilin02"
        or type_name == "BilinearOilDamper"
        or type_name == "CoulombDamper"
        or type_name == "Hertzdamp"
        or type_name == "Maxwell"
        or type_name == "MaxwellMaterial"
        or type_name == "HertzDamp"
        or type_name == "ViscoelasticGap"
        or type_name == "BarSlip"
        or type_name == "Concrete07"
        or type_name == "ConfinedConcrete01"
        or type_name == "Steel02Fatigue"
        or type_name == "SteelBRB"
        or type_name == "SteelMP"
        or type_name == "BoucWen"
        or type_name == "BoucWenOriginal"
        or type_name == "BWBN"
        or type_name == "ConcreteD"
        or type_name == "ConcretewBeta"
        or type_name
        in [
            "Trilinwp",
            "Trilinwp2",
            "AxialSp",
            "AxialSpHD",
            "UVCuniaxial",
            "KikuchiAikenHDR",
            "KikuchiAikenLRB",
            "ECC01",
            "Cast",
            "CastFuse",
            "SPSW02",
            "ConcreteSakaiKawashima",
            "FRCC",
            "ASDConcrete1D",
            "LimitState",
            "PinchingLimitState",
            "ASDSteel1D",
            "GMG_CyclicReinforcedConcrete",
            "OOHysteretic",
            "SLModel",
            "Masonry",
            "Masonryt",
            "FRPConfinedConcrete02",
            "DoddRestr",
            "SteelDRC",
            "DowelType",
            "Dodd_Restrepo",
            "DoddRestrepo",
            "Restrepo",
            "Bilinear",
            "Clough",
            "clough",
            "CloughHenry",
            "CloughDamage",
            "Clough_Damage",
            "Pinching",
            "pinching",
            "PinchingDamage",
            "Pinching_Damage",
            "pinchingDamage",
            "pinching_Damage",
            "SmoothPSConcrete",
            "SAWS",
            "SAWSMaterial",
            "Bond_SP01",
            "Bond",
            "SteelFractureDI",
            "SMA",
            "ASD_SMA_3K",
            "ResilienceMaterialHR",
            "ResilienceLow",
            "pyUCLA",
            "PYUCLA",
            "Steel2",
            "Steel03",
            "SteelZ01",
            "SteelZ01Material",
            "ConcreteZ01",
            "ConcreteZ01Material",
            "ConcreteL01",
            "ConcreteL01Material",
            "TendonL01",
            "TendonL01Material",
            "BoucWenInfill",
            "TDConcrete",
            "TDConcreteEXP",
            "TDConcreteNL",
            "TDConcreteMC10",
            "TDConcreteMC10NL",
            "ConcreteZBH_original",
            "ConcreteZBH_smoothed",
            "ConcreteZBH_fitted",
        ]
        or type_name == "DegradingPinchedBW"
        or type_name == "Backbone"
        or type_name == "SelfCentering"
        or type_name == "HystereticSM"
        or type_name == "IMKBilin"
        or type_name == "IMKPinching"
        or type_name == "IMKPeakOriented"
    )


def _precheck_abort(message: String) -> None:
    abort("[precheck-fail] " + message)


def _precheck_rigid_diaphragm(
    doc: JsonDocument,
    root_index: Int,
    constraint_index: Int,
) raises:
    var model_index = _json_key(doc, root_index, "model")
    var ndm = _json_int_key(doc, model_index, "ndm", 0)
    var ndf = _json_int_key(doc, model_index, "ndf", 0)
    if not ((ndm == 3 and ndf == 6) or (ndm == 2 and ndf == 3)):
        _precheck_abort("rigidDiaphragm requires a 3D/6DOF or 2D/3DOF model")
    var perp_dirn = _json_int_key(doc, constraint_index, "perp_dirn", 0)
    if perp_dirn < 1 or perp_dirn > 3:
        _precheck_abort("rigidDiaphragm perp_dirn must be in 1..3")
    return


def _precheck_analysis(doc: JsonDocument, analysis_index: Int) raises:
    if not _json_has_value(doc, analysis_index):
        return

    var analysis_type = _json_string_key(doc, analysis_index, "type", "static_linear")
    if analysis_type_tag(analysis_type) == AnalysisTypeTag.Unknown:
        _precheck_abort("unsupported analysis type: " + analysis_type)

    var constraints = _json_string_key(doc, analysis_index, "constraints", "Plain")
    if constraint_handler_tag(constraints) == ConstraintHandlerTag.Unknown:
        _precheck_abort("unsupported constraints handler: " + constraints)

    var numberer = _json_string_key(doc, analysis_index, "numberer", "")
    if numberer.byte_length() > 0 and numberer_tag(numberer) == NumbererTag.Unknown:
        _precheck_abort("unsupported analysis numberer: " + numberer)

    var force_beam_mode = _json_string_key(doc, analysis_index, "force_beam_mode", "auto")
    if force_beam_mode.byte_length() > 0 and force_beam_mode_tag(force_beam_mode) == 0:
        _precheck_abort("unsupported force_beam_mode: " + force_beam_mode)

    var system_name = ""
    var system_index = _json_key(doc, analysis_index, "system")
    if system_index >= 0:
        system_name = _json_string_key(doc, analysis_index, "system", "")
    else:
        var solver_index = _json_key(doc, analysis_index, "solver")
        if solver_index >= 0:
            system_name = _json_string_key(doc, analysis_index, "solver", "")
    _ = canonical_analysis_system_name(system_name)

    var integrator_index = _json_key(doc, analysis_index, "integrator")
    var integrator_type = ""
    if analysis_type == "static_nonlinear":
        integrator_type = "LoadControl"
    elif analysis_type == "transient_linear" or analysis_type == "transient_nonlinear":
        integrator_type = "Newmark"
    integrator_type = _json_string_key(doc, integrator_index, "type", integrator_type)
    if (
        integrator_type.byte_length() > 0
        and integrator_type_tag(integrator_type) == IntegratorTypeTag.Unknown
    ):
        _precheck_abort("unsupported analysis integrator: " + integrator_type)

    if analysis_type == "staged":
        var stages_index = _json_key(doc, analysis_index, "stages")
        if stages_index < 0:
            return
        if doc.node_tag(stages_index) != JsonValueTag.Array:
            return
        for i in range(doc.node_len(stages_index)):
            var stage_index = doc.array_item(stages_index, i)
            var stage_analysis_index = _json_key(doc, stage_index, "analysis")
            if stage_analysis_index < 0:
                stage_analysis_index = stage_index
            _precheck_analysis(doc, stage_analysis_index)
            _precheck_pattern(doc, stage_index)
            _precheck_time_series(doc, stage_index)
            _precheck_element_loads(doc, stage_index)


def _precheck_pattern(doc: JsonDocument, owner_index: Int) raises:
    var pattern_index = _json_key(doc, owner_index, "pattern")
    if not _json_has_value(doc, pattern_index):
        return
    var pattern_type = _json_string_key(doc, pattern_index, "type", "Plain")
    if pattern_type_tag(pattern_type) == PatternTypeTag.Unknown:
        _precheck_abort("unsupported pattern type: " + pattern_type)


def _precheck_time_series_entry(doc: JsonDocument, ts_index: Int) raises:
    var typ = _json_string_key(doc, ts_index, "type", "")
    if typ == "PathFile":
        typ = "Path"
    if typ not in ["Constant", "Linear", "Path"] and waveform_tag(typ) == TimeSeriesTypeTag.Unknown:
        _precheck_abort("unsupported time_series type: " + typ)


def _precheck_time_series(doc: JsonDocument, owner_index: Int) raises:
    var ts_index = _json_key(doc, owner_index, "time_series")
    if not _json_has_value(doc, ts_index):
        return
    if doc.node_tag(ts_index) == JsonValueTag.Array:
        for i in range(doc.node_len(ts_index)):
            _precheck_time_series_entry(doc, doc.array_item(ts_index, i))
        return
    if doc.node_tag(ts_index) == JsonValueTag.Object:
        _precheck_time_series_entry(doc, ts_index)


def _precheck_element_loads(doc: JsonDocument, owner_index: Int) raises:
    var loads_index = _json_key(doc, owner_index, "element_loads")
    if loads_index < 0:
        return
    if doc.node_tag(loads_index) != JsonValueTag.Array:
        return
    for i in range(doc.node_len(loads_index)):
        var load_index = doc.array_item(loads_index, i)
        var load_type = _json_string_key(doc, load_index, "type", "")
        if element_load_type_tag(load_type) == 0:
            _precheck_abort("unsupported element load type")


def _precheck_dampings(doc: JsonDocument, root_index: Int) raises:
    var dampings_index = _json_key(doc, root_index, "dampings")
    if not _json_has_value(doc, dampings_index):
        return

    if doc.node_tag(dampings_index) == JsonValueTag.Object:
        var damping_type = _json_string_key(doc, dampings_index, "type", "")
        if damping_type == "SecStiff":
            damping_type = "SecStif"
        if damping_type != "SecStif":
            _precheck_abort("unsupported damping type: " + damping_type)
        return

    if doc.node_tag(dampings_index) != JsonValueTag.Array:
        return

    for i in range(doc.node_len(dampings_index)):
        var damping_index = doc.array_item(dampings_index, i)
        var damping_type = _json_string_key(doc, damping_index, "type", "")
        if damping_type == "SecStiff":
            damping_type = "SecStif"
        if damping_type != "SecStif":
            _precheck_abort("unsupported damping type: " + damping_type)


def _build_material_maps(
    doc: JsonDocument,
    root_index: Int,
    mut material_types_by_id: List[String],
    mut material_base_by_id: List[Int],
) raises:
    var materials_index = _json_key(doc, root_index, "materials")
    if materials_index < 0:
        return
    if doc.node_tag(materials_index) != JsonValueTag.Array:
        return

    # Size the id tables once. Ids are sparse and can reach tens of millions;
    # growing by one id at a time moves the whole table on every new material.
    var max_material_id = -1
    for i in range(doc.node_len(materials_index)):
        var scanned_id = _json_int_key(doc, doc.array_item(materials_index, i), "id", -1)
        if scanned_id > max_material_id:
            max_material_id = scanned_id
    if max_material_id >= len(material_types_by_id):
        material_types_by_id.resize(max_material_id + 1, "")
        material_base_by_id.resize(max_material_id + 1, -1)

    for i in range(doc.node_len(materials_index)):
        var material_index = doc.array_item(materials_index, i)
        var material_id = _json_int_key(doc, material_index, "id", -1)
        if material_id < 0:
            continue
        var material_type = _json_string_key(doc, material_index, "type", "")
        material_types_by_id[material_id] = material_type
        var params_index = _json_key(doc, material_index, "params")
        material_base_by_id[material_id] = _json_int_key(doc, params_index, "material", -1)
    return


def _precheck_layered_shell_sections(
    doc: JsonDocument,
    root_index: Int,
    material_types_by_id: List[String],
    material_base_by_id: List[Int],
) raises:
    var sections_index = _json_key(doc, root_index, "sections")
    if sections_index < 0:
        return
    if doc.node_tag(sections_index) != JsonValueTag.Array:
        return

    for i in range(doc.node_len(sections_index)):
        var section_index = doc.array_item(sections_index, i)
        if _json_string_key(doc, section_index, "type", "") != "LayeredShellSection":
            continue
        var params_index = _json_key(doc, section_index, "params")
        var layers_index = _json_key(doc, params_index, "layers")
        if layers_index < 0:
            continue
        if doc.node_tag(layers_index) != JsonValueTag.Array:
            continue
        for j in range(doc.node_len(layers_index)):
            var layer_index = doc.array_item(layers_index, j)
            var material_id = _json_int_key(doc, layer_index, "material", -1)
            if material_id < 0 or material_id >= len(material_types_by_id):
                continue
            var base_id = material_base_by_id[material_id]
            var base_type = ""
            if 0 <= base_id < len(material_types_by_id):
                base_type = material_types_by_id[base_id]
            _precheck_layer_material(
                material_types_by_id[material_id],
                base_type,
                0 <= base_id < len(material_types_by_id),
            )


def _precheck_layer_material(material_type: String, base_type: String, has_base: Bool):
    if material_type == "PlateFromPlaneStress":
        if not has_base:
            return
        if (
            base_type != "ElasticIsotropic"
            and base_type != "ConcreteS"
            and base_type != "PlasticDamageConcretePlaneStress"
            and base_type != "PlaneStress"
        ):
            _precheck_abort(
                "LayeredShellSection currently supports PlateFromPlaneStress only over"
                " ElasticIsotropic, ConcreteS or PlaneStress"
            )
    elif material_type == "PlateFromPlaneStressThermal":
        if has_base and base_type != "ElasticIsotropic":
            _precheck_abort(
                "PlateFromPlaneStressThermal requires an elastic plane stress constituent"
            )
    elif material_type in ["PlateRebar", "PlateRebarThermal", "PlateRebarMaterialThermal"]:
        if has_base and not _is_supported_uniaxial_material(base_type):
            _precheck_abort("PlateRebar base material must be a supported uniaxial material")
    elif material_type not in [
        "",
        "ElasticIsotropic",
        "PlateFiber",
        "PlateFiberMaterialThermal",
        "PlateFiberThermal",
        "J2Plasticity",
        "J2PlateFibre",
    ]:
        _precheck_abort("unsupported LayeredShellSection material: " + material_type)


def precheck_case_input_native(doc: JsonDocument, include_recorders: Bool) raises:
    var root_index = doc.root_index
    if root_index < 0 or doc.node_tag(root_index) != JsonValueTag.Object:
        return

    var material_types_by_id: List[String] = []
    var material_base_by_id: List[Int] = []

    var materials_index = _json_key(doc, root_index, "materials")
    if materials_index >= 0 and doc.node_tag(materials_index) == JsonValueTag.Array:
        for i in range(doc.node_len(materials_index)):
            var material_index = doc.array_item(materials_index, i)
            var material_type = _json_string_key(doc, material_index, "type", "")
            if material_type.byte_length() > 0 and not _is_supported_material_type(material_type):
                _precheck_abort("unsupported material type: " + material_type)
        _build_material_maps(
            doc,
            root_index,
            material_types_by_id,
            material_base_by_id,
        )

    var sections_index = _json_key(doc, root_index, "sections")
    if sections_index >= 0 and doc.node_tag(sections_index) == JsonValueTag.Array:
        for i in range(doc.node_len(sections_index)):
            var section_index = doc.array_item(sections_index, i)
            var section_type = _json_string_key(doc, section_index, "type", "")
            if section_type.byte_length() > 0 and not _is_supported_section_type(section_type):
                _precheck_abort("unsupported section type: " + section_type)
        _precheck_layered_shell_sections(
            doc,
            root_index,
            material_types_by_id,
            material_base_by_id,
        )

    var elements_index = _json_key(doc, root_index, "elements")
    if elements_index >= 0 and doc.node_tag(elements_index) == JsonValueTag.Array:
        for i in range(doc.node_len(elements_index)):
            var element_index = doc.array_item(elements_index, i)
            var element_type = _json_string_key(doc, element_index, "type", "")
            if element_type_tag(element_type) == ElementTypeTag.Unknown:
                _precheck_abort("unsupported element type: " + element_type)
            var geom_name = _json_string_key(doc, element_index, "geomTransf", "")
            if geom_name.byte_length() > 0 and geom_transf_tag(geom_name) == 0:
                _precheck_abort("unsupported geomTransf: " + geom_name)
            var integration_name = _json_string_key(doc, element_index, "integration", "")
            if integration_name.byte_length() > 0 and beam_integration_tag(integration_name) == 0:
                _precheck_abort("unsupported beam integration: " + integration_name)

    _precheck_analysis(doc, _json_key(doc, root_index, "analysis"))
    _precheck_pattern(doc, root_index)
    _precheck_time_series(doc, root_index)
    _precheck_element_loads(doc, root_index)
    _precheck_dampings(doc, root_index)

    var analysis_index = _json_key(doc, root_index, "analysis")
    var constraints = _json_string_key(doc, analysis_index, "constraints", "Plain")
    var constraints_tag = constraint_handler_tag(constraints)
    var mpc_index = _json_key(doc, root_index, "mp_constraints")
    if mpc_index >= 0 and doc.node_tag(mpc_index) == JsonValueTag.Array:
        if (
            constraints_tag != ConstraintHandlerTag.Transformation
            and constraints_tag != ConstraintHandlerTag.Lagrange
            and constraints_tag != ConstraintHandlerTag.Auto
            and constraints_tag != ConstraintHandlerTag.Penalty
        ):
            _precheck_abort(
                "mp_constraints require analysis.constraints=Transformation, Lagrange, or Penalty"
            )
        for i in range(doc.node_len(mpc_index)):
            var constraint_index = doc.array_item(mpc_index, i)
            var constraint_type = _json_string_key(doc, constraint_index, "type", "")
            if constraint_type in ["equalDOF", "equalDOF_Mixed"]:
                continue
            if constraint_type == "rigidDiaphragm":
                _precheck_rigid_diaphragm(doc, root_index, constraint_index)
                continue
            else:
                _precheck_abort("unsupported mp constraint type: " + constraint_type)

    if not include_recorders:
        return

    var recorders_index = _json_key(doc, root_index, "recorders")
    if recorders_index < 0:
        return
    if doc.node_tag(recorders_index) != JsonValueTag.Array:
        return
    for i in range(doc.node_len(recorders_index)):
        var recorder_index = doc.array_item(recorders_index, i)
        var recorder_type = _json_string_key(doc, recorder_index, "type", "")
        if recorder_type_tag(recorder_type) == RecorderTypeTag.Unknown:
            _precheck_abort("unsupported recorder type")


def _precheck_typed_analysis(analysis: AnalysisInput):
    if analysis_type_tag(analysis.type) == AnalysisTypeTag.Unknown:
        _precheck_abort("unsupported analysis type: " + analysis.type)
    if constraint_handler_tag(analysis.constraints) == ConstraintHandlerTag.Unknown:
        _precheck_abort("unsupported constraints handler: " + analysis.constraints)
    if analysis.force_beam_mode != "" and force_beam_mode_tag(analysis.force_beam_mode) == 0:
        _precheck_abort("unsupported force_beam_mode: " + analysis.force_beam_mode)
    if (
        analysis.integrator_type != ""
        and integrator_type_tag(analysis.integrator_type) == IntegratorTypeTag.Unknown
    ):
        _precheck_abort("unsupported analysis integrator: " + analysis.integrator_type)


def _precheck_typed_loading(
    pattern: PatternInput, series: List[TimeSeriesInput], loads: List[ElementLoadInput]
):
    if pattern.has_pattern and pattern_type_tag(pattern.type) == PatternTypeTag.Unknown:
        _precheck_abort("unsupported pattern type: " + pattern.type)
    for entry in series:
        if entry.type_tag == TimeSeriesTypeTag.Unknown:
            _precheck_abort("unsupported time_series type: ")
    for load in loads:
        if element_load_type_tag(load.type) == 0:
            _precheck_abort("unsupported element load type")


def _precheck_typed_layers(input: CaseInput) raises:
    if len(input.shell_layers) == 0:
        return
    var materials: Dict[Int, Tuple[String, Int]] = {}
    for material in input.materials:
        if material.id >= 0:
            materials[material.id] = (material.type, material.base_material)
    for section in input.sections:
        if section.type != "LayeredShellSection":
            continue
        for i in range(section.shell_layer_count):
            var layer = input.shell_layers[section.shell_layer_offset + i]
            if layer.material not in materials:
                continue
            var (kind, base_id) = materials[layer.material]
            var has_base = base_id in materials
            var base_type = ""
            if has_base:
                var (base_kind, _) = materials[base_id]
                base_type = base_kind
            _precheck_layer_material(kind, base_type, has_base)


def precheck_typed_case(input: CaseInput, include_recorders: Bool) raises:
    for material in input.materials:
        if material.type != "" and not _is_supported_material_type(material.type):
            _precheck_abort("unsupported material type: " + material.type)
    for section in input.sections:
        if section.type != "" and not _is_supported_section_type(section.type):
            _precheck_abort("unsupported section type: " + section.type)
    _precheck_typed_layers(input)
    for element in input.elements:
        if element_type_tag(element.type) == ElementTypeTag.Unknown:
            _precheck_abort("unsupported element type: " + element.type)
        if element.geom_transf != "" and geom_transf_tag(element.geom_transf) == 0:
            _precheck_abort("unsupported geomTransf: " + element.geom_transf)
        if element.integration != "" and beam_integration_tag(element.integration) == 0:
            _precheck_abort("unsupported beam integration: " + element.integration)

    _precheck_typed_analysis(input.analysis)
    _precheck_typed_loading(input.pattern, input.time_series, input.element_loads)
    for stage in input.stages:
        _precheck_typed_analysis(stage.analysis)
        _precheck_typed_loading(stage.pattern, stage.time_series, stage.element_loads)

    for damping in input.dampings:
        if damping.type not in ["SecStif", "SecStiff", "URDbeta", "Uniform", "URD"]:
            _precheck_abort("unsupported damping type: " + damping.type)

    for constraint in input.mp_constraints:
        if input.analysis.constraints_tag not in [
            ConstraintHandlerTag.Transformation,
            ConstraintHandlerTag.Lagrange,
            ConstraintHandlerTag.Auto,
            ConstraintHandlerTag.Penalty,
        ]:
            _precheck_abort(
                "mp_constraints require analysis.constraints=Transformation, Lagrange, or Penalty"
            )
        if constraint.type == "rigidDiaphragm":
            var ndm = input.model.ndm
            var ndf = input.model.ndf
            if not ((ndm == 3 and ndf == 6) or (ndm == 2 and ndf == 3)):
                _precheck_abort("rigidDiaphragm requires a 3D/6DOF or 2D/3DOF model")
            if not 1 <= constraint.rigid_perp_dirn <= 3:
                _precheck_abort("rigidDiaphragm perp_dirn must be in 1..3")
        elif constraint.type not in ["equalDOF", "equalDOF_Mixed"]:
            _precheck_abort("unsupported mp constraint type: " + constraint.type)

    if include_recorders:
        for recorder in input.recorders:
            if recorder.type_tag == RecorderTypeTag.Unknown:
                _precheck_abort("unsupported recorder type")
