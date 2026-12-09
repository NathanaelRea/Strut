from std.pathlib import Path
from solver.run_case.input_types import (
    AnalysisInput,
    CaseInput,
    MaterialInput,
    NodalLoadInput,
    PatternInput,
    SolverAttemptInput,
    StageInput,
)
from solver.time_series import TimeSeriesInput, waveform_tag
from tag_types import AnalysisAlgorithmTag, NumbererTag, TimeSeriesTypeTag
from .recorder_metadata import json_string, json_ids, geometry_nodes, recorder_json, RecorderSource


def finish_item(mut out: String, i: Int):
    if i != 0:
        out += ",\n"


def emit_loads(loads: List[NodalLoadInput]) -> String:
    var out = String("[")
    for i in range(len(loads)):
        finish_item(out, i)
        ref load = loads[i]
        out += String('{"node":', load.node, ',"dof":', load.dof, ',"value":', load.value, "}")
    return out + "]"


def pattern_json(pattern: PatternInput) raises -> String:
    if pattern.type == "Plain":
        return String(
            '{"type":"Plain","tag":',
            pattern.time_series,
            ',"time_series":',
            pattern.time_series,
            "}",
        )
    if pattern.type == "UniformExcitation" and len(pattern.excitations) == 1:
        ref excitation = pattern.excitations[0]
        return String(
            '{"type":"UniformExcitation","tag":1001,"direction":',
            excitation.direction,
            ',"accel":',
            excitation.accel,
            ',"vel0":',
            excitation.initial_velocity,
            ',"factor":',
            excitation.factor,
            "}",
        )
    raise Error("JSON export does not support pattern " + pattern.type)


def time_series_json(series: List[TimeSeriesInput], values: List[Float64]) raises -> String:
    var out = String("[")
    for i in range(len(series)):
        finish_item(out, i)
        ref item = series[i]
        var kind: String
        if item.type_tag == TimeSeriesTypeTag.Linear:
            kind = "Linear"
        elif item.type_tag == TimeSeriesTypeTag.Constant:
            kind = "Constant"
        elif item.type_tag == TimeSeriesTypeTag.Path and item.has_dt and item.time_count == 0:
            kind = "Path"
        else:
            kind = ""
            for candidate in ["Trig", "Triangle", "Pulse", "Rectangular", "Ramp", "MPAcc"]:
                if item.type_tag == waveform_tag(candidate):
                    kind = candidate
                    break
            if kind == "":
                raise Error("unsupported time series in JSON export")
        out += String('{"type":', json_string(kind), ',"tag":', item.tag, ',"factor":', item.factor)
        if item.pattern_scale != 1.0:
            out += String(',"pattern_scale":', item.pattern_scale)
        if kind == "Path":
            out += String(',"dt":', item.dt, ',"start_time":', item.start_time, ',"values":[')
            for j in range(item.values_count):
                if j != 0:
                    out += ","
                out += String(values[item.values_offset + j])
            out += "]"
            if item.use_last:
                out += ',"use_last":true'
        elif waveform_tag(kind) != TimeSeriesTypeTag.Unknown:
            out += String(',"t_start":', item.t_start)
            if kind == "Ramp":
                out += String(
                    ',"ramp_duration":',
                    item.ramp_duration,
                    ',"smoothness":',
                    item.smoothness,
                    ',"zero_shift":',
                    item.zero_shift,
                )
            else:
                out += String(',"t_finish":', item.t_finish)
            if kind not in ["Ramp", "Rectangular"]:
                out += String(',"period":', item.period)
            if kind in ["Trig", "Triangle", "Pulse"]:
                out += String(
                    ',"phase_shift":', item.phase_shift, ',"zero_shift":', item.zero_shift
                )
            if kind == "Pulse":
                out += String(',"pulse_width":', item.pulse_width)
            if kind == "MPAcc":
                out += String(',"gamma_mp":', item.gamma_mp, ',"nu_mp":', item.nu_mp)
        out += "}"
    return out + "]"


def analysis_json(stage: StageInput) raises -> String:
    ref analysis = stage.analysis
    var numberer = "RCM" if analysis.numberer_tag == NumbererTag.RCM else "Plain"
    var out = String(
        '{"type":',
        json_string(analysis.type),
        ',"constraints":',
        json_string(analysis.constraints),
        ',"steps":',
        analysis.steps,
        ',"numberer":',
        json_string(numberer),
        ',"system":',
        json_string(analysis.system),
        ',"algorithm":',
        json_string(analysis.algorithm),
        ',"test_type":',
        json_string(analysis.test_type),
        ',"tol":',
        analysis.tol,
        ',"max_iters":',
        analysis.max_iters,
        ',"test_print_flag":',
        analysis.test_options.print_flag,
    )
    if analysis.constraints == "Auto":
        ref options = analysis.auto_constraints
        out += String(
            ',"auto_constraints":{"orders_of_magnitude":',
            options.orders_of_magnitude,
            ',"verbose":',
            "true" if options.verbose else "false",
        )
        if options.user_penalty:
            out += String(',"user_penalty":', options.user_penalty.value())
        out += "}"
    if analysis.constraints == "Lagrange":
        out += String(
            ',"lagrange_sp":', analysis.lagrange_sp, ',"lagrange_mp":', analysis.lagrange_mp
        )
    if analysis.has_start_time:
        out += String(',"start_time":', analysis.start_time)
    if analysis.variable_time_step:
        ref step = analysis.variable_time_step.value()
        out += String(
            ',"variable_time_step":{"minimum":',
            step.minimum,
            ',"maximum":',
            step.maximum,
            ',"desired_iterations":',
            step.desired_iterations,
            "}",
        )
    if analysis.integrator_type == "LoadControl":
        out += String(',"integrator":{"type":"LoadControl","step":', analysis.integrator_step, "}")
    elif analysis.integrator_type == "Newmark":
        out += String(
            ',"dt":',
            analysis.dt,
            ',"integrator":{"type":"Newmark","gamma":',
            analysis.integrator_gamma,
            ',"beta":',
            analysis.integrator_beta,
            "}",
        )
    elif analysis.integrator_type in ["HHTGeneralizedExplicit", "HHTGeneralizedExplicit_TP"]:
        out += String(
            ',"dt":',
            analysis.dt,
            ',"integrator":{"type":',
            json_string(analysis.integrator_type),
            ',"alpha_m":',
            analysis.integrator_alpha_m,
            ',"alpha_f":',
            analysis.integrator_alpha_f,
            ',"gamma":',
            analysis.integrator_gamma,
            ',"beta":',
            analysis.integrator_beta,
            ',"update_element_disp":',
            "true" if analysis.integrator_update_element_disp else "false",
            "}",
        )
    else:
        raise Error("JSON export does not support integrator " + analysis.integrator_type)
    if analysis.solver_chain_count > 0:
        ref first = stage.analysis_solver_chain_pool[analysis.solver_chain_offset]
        if analysis.algorithm == "NewtonLineSearch":
            out += String(',"algorithm_options":{"alpha":', first.line_search.tol, "}")
        else:
            out += emit_modified_newton_options(first)
    if analysis.solver_chain_count > 1:
        out += ',"solver_chain":['
        for i in range(analysis.solver_chain_count):
            finish_item(out, i)
            ref attempt = stage.analysis_solver_chain_pool[analysis.solver_chain_offset + i]
            out += String(
                '{"algorithm":',
                json_string(attempt.algorithm),
                ',"test_type":',
                json_string(attempt.test_type),
                ',"tol":',
                attempt.tol,
                ',"max_iters":',
                attempt.max_iters,
                ',"test_print_flag":',
                attempt.test_options.print_flag,
            )
            if attempt.algorithm == "NewtonLineSearch":
                out += String(',"algorithm_options":{"alpha":', attempt.line_search.tol, "}")
            elif attempt.algorithm == "Broyden" and attempt.broyden_count > 0:
                out += String(',"algorithm_options":{"count":', attempt.broyden_count, "}")
            else:
                out += emit_modified_newton_options(attempt)
            out += "}"
        out += "]"
    return out + "}"


def emit_modified_newton_options(attempt: SolverAttemptInput) -> String:
    if (
        attempt.algorithm_tag == AnalysisAlgorithmTag.ModifiedNewton
        and attempt.acceleration.factor_once
    ):
        return ',"algorithm_options":{"factorOnce":true}'
    if attempt.algorithm_tag == AnalysisAlgorithmTag.ModifiedNewtonSecant:
        return ',"algorithm_options":{"tangent":"secant"}'
    if attempt.algorithm_tag == AnalysisAlgorithmTag.ModifiedNewtonHall:
        return String(
            ',"algorithm_options":{"tangent":"hall","initialFactor":',
            attempt.acceleration.initial_weight,
            ',"currentFactor":',
            attempt.acceleration.current_weight,
            "}",
        )
    return ""


def stages_json(input: CaseInput) raises -> String:
    var out = String(
        '{"type":"staged","constraints":', json_string(input.analysis.constraints), ',"stages":['
    )
    for i in range(len(input.stages)):
        finish_item(out, i)
        ref stage = input.stages[i]
        if (
            len(stage.element_loads)
            or len(stage.material_stages)
            or len(stage.removed_elements)
            or len(stage.removed_nodes)
        ):
            raise Error(
                "JSON export does not support stage element loads, updates, or topology changes"
            )
        out += '{"analysis":' + analysis_json(stage) + ',"pattern":' + pattern_json(stage.pattern)
        if stage.resume_modified_newton:
            out += ',"resume_modified_newton":true'
        if stage.reset_modified_newton_system:
            out += ',"reset_modified_newton_system":true'
        if len(stage.loads):
            out += ',"loads":' + emit_loads(stage.loads)
        if len(stage.additional_plain_patterns):
            out += ',"additional_plain_patterns":['
            for j in range(len(stage.additional_plain_patterns)):
                finish_item(out, j)
                ref pattern = stage.additional_plain_patterns[j]
                out += String(
                    '{"time_series":',
                    pattern.time_series,
                    ',"tag":',
                    pattern.time_series,
                    ',"loads":',
                    emit_loads(pattern.loads),
                    "}",
                )
            out += "]"
        if stage.rayleigh.has_rayleigh:
            ref damping = stage.rayleigh
            out += String(
                ',"rayleigh":{"alphaM":',
                damping.alpha_m,
                ',"betaK":',
                damping.beta_k,
                ',"betaKInit":',
                damping.beta_k_init,
                ',"betaKComm":',
                damping.beta_k_comm,
                "}",
            )
        if stage.has_load_const:
            out += String(',"load_const":{"time":', stage.load_const_time, "}")
        out += "}"
    return out + "]}"


def material_params(material: MaterialInput) raises -> String:
    var kind = material.type
    if kind in ["Hardening", "Hardening02"]:
        ref definition = material.direct_uniaxial_def
        var params = String(
            '{"E":',
            definition.p0,
            ',"sigmaY":',
            definition.p1,
            ',"Hiso":',
            definition.p2,
            ',"Hkin":',
            definition.p3,
        )
        if kind == "Hardening":
            params += String(',"eta":', definition.p4)
        return params + "}"
    if kind == "Concrete01":
        return String(
            '{"fpc":',
            material.fpc,
            ',"epsc0":',
            material.epsc0,
            ',"fpcu":',
            material.fpcu,
            ',"epscu":',
            material.epscu,
            "}",
        )
    if kind == "Steel02":
        return String(
            '{"E0":',
            material.E0,
            ',"Fy":',
            material.Fy,
            ',"b":',
            material.b,
            ',"R0":',
            material.R0,
            ',"cR1":',
            material.cR1,
            ',"cR2":',
            material.cR2,
            "}",
        )
    if kind == "Elastic":
        return String('{"E":', material.E, "}")
    if kind == "Penalty":
        ref definition = material.direct_uniaxial_def
        return String(
            '{"material":',
            material.base_material,
            ',"penalty":',
            definition.p1,
            ',"noStress":',
            "true" if definition.p2 == 0.0 else "false",
            "}",
        )
    if kind in ["Creep", "CreepShrinkageACI209"]:
        ref definition = material.direct_uniaxial_def
        var result = String('{"material":', material.base_material, ',"creep":[')
        ref values = definition.parameters.value()[]
        for i in range(len(values)):
            if i > 0:
                result += ","
            result += String(values[i])
        return result + String(
            '],"E":',
            definition.p4,
            ',"fc":',
            definition.p5,
            ',"fcu":',
            definition.p6,
            ',"epscu":',
            definition.p7,
            "}",
        )
    if kind == "Continuum":
        return String('{"material":', material.base_material, "}")
    if kind == "ElasticIsotropic":
        return String('{"E":', material.E, ',"nu":', material.nu, ',"rho":', material.rho, "}")
    if kind == "ElasticOrthotropic":
        var names = ["Ex", "Ey", "Ez", "vxy", "vyz", "vzx", "Gxy", "Gyz", "Gzx"]
        var result = String("{")
        for i in range(9):
            result += String(json_string(names[i]), ":", material.orthotropic[i], ",")
        return result + String('"rho":', material.rho, "}")
    if kind == "J2Plasticity":
        ref model = material.j2.value()
        return String(
            '{"K":',
            model.bulk,
            ',"G":',
            model.shear,
            ',"sig0":',
            model.sig0,
            ',"sigInf":',
            model.sig_inf,
            ',"delta":',
            model.delta,
            ',"H":',
            model.hardening,
            ',"eta":',
            model.eta,
            "}",
        )
    if kind == "Simplified3DJ2":
        ref model = material.j2.value()
        return String(
            '{"K":',
            model.bulk,
            ',"G":',
            model.shear,
            ',"sig0":',
            model.sig0,
            ',"H_kin":',
            model.kinematic.value(),
            ',"H_iso":',
            model.hardening,
            "}",
        )
    if kind == "ConcreteS":
        return String(
            '{"E":',
            material.E,
            ',"nu":',
            material.nu,
            ',"fc":',
            material.fc,
            ',"ft":',
            material.ft,
            ',"Es":',
            material.Es,
            "}",
        )
    if kind == "PlateRebar":
        return String('{"material":', material.base_material, ',"angle":', material.angle, "}")
    if kind == "PlateFromPlaneStress":
        return String('{"material":', material.base_material, ',"gmod":', material.gmod, "}")
    raise Error("JSON export does not support material " + kind)


def sections_json(input: CaseInput) raises -> String:
    var out = String("[")
    for i in range(len(input.sections)):
        finish_item(out, i)
        ref section = input.sections[i]
        out += String('{"id":', section.id, ',"type":', json_string(section.type), ',"params":{')
        if section.type == "ElasticSection3d":
            out += String(
                '"E":',
                section.E,
                ',"A":',
                section.A,
                ',"Iy":',
                section.Iy,
                ',"Iz":',
                section.Iz,
                ',"G":',
                section.G,
                ',"J":',
                section.J,
            )
        elif section.type == "LayeredShellSection":
            out += '"layers":['
            for j in range(section.shell_layer_count):
                finish_item(out, j)
                ref layer = input.shell_layers[section.shell_layer_offset + j]
                out += String('{"material":', layer.material, ',"thickness":', layer.thickness, "}")
            out += "]"
        elif section.type == "FiberSection3d":
            out += String(
                '"G":',
                section.G,
                ',"J":',
                section.J,
                ',"base_torsional_rigidity":',
                section.base_torsional_rigidity,
                ',"added_torsional_rigidity":',
                section.added_torsional_rigidity,
                ',"patches":[',
            )
            for j in range(section.fiber_patch_count):
                finish_item(out, j)
                ref patch = input.fiber_patches[section.fiber_patch_offset + j]
                out += String('{"type":', json_string(patch.type), ',"material":', patch.material)
                if patch.type == "circ":
                    out += String(
                        ',"num_subdiv_circ":',
                        patch.num_subdiv_circ,
                        ',"num_subdiv_rad":',
                        patch.num_subdiv_rad,
                        ',"y_center":',
                        patch.y_center,
                        ',"z_center":',
                        patch.z_center,
                        ',"int_rad":',
                        patch.int_rad,
                        ',"ext_rad":',
                        patch.ext_rad,
                        ',"start_ang":',
                        patch.start_ang,
                        ',"end_ang":',
                        patch.end_ang,
                    )
                else:
                    out += String(
                        ',"num_subdiv_y":',
                        patch.num_subdiv_y,
                        ',"num_subdiv_z":',
                        patch.num_subdiv_z,
                        ',"y_i":',
                        patch.y_i,
                        ',"z_i":',
                        patch.z_i,
                        ',"y_j":',
                        patch.y_j,
                        ',"z_j":',
                        patch.z_j,
                    )
                    if patch.type == "quadr":
                        out += String(
                            ',"y_k":',
                            patch.y_k,
                            ',"z_k":',
                            patch.z_k,
                            ',"y_l":',
                            patch.y_l,
                            ',"z_l":',
                            patch.z_l,
                        )
                out += "}"
            out += '],"layers":['
            for j in range(section.fiber_layer_count):
                finish_item(out, j)
                ref layer = input.fiber_layers[section.fiber_layer_offset + j]
                out += String(
                    '{"type":',
                    json_string(layer.type),
                    ',"material":',
                    layer.material,
                    ',"num_bars":',
                    layer.num_bars,
                    ',"bar_area":',
                    layer.bar_area,
                )
                if layer.type == "circ":
                    out += String(
                        ',"y_center":',
                        layer.y_center,
                        ',"z_center":',
                        layer.z_center,
                        ',"radius":',
                        layer.radius,
                    )
                    if layer.has_angles:
                        out += String(
                            ',"start_ang":', layer.start_ang, ',"end_ang":', layer.end_ang
                        )
                else:
                    out += String(
                        ',"y_start":',
                        layer.y_start,
                        ',"z_start":',
                        layer.z_start,
                        ',"y_end":',
                        layer.y_end,
                        ',"z_end":',
                        layer.z_end,
                    )
                out += "}"
            out += '],"fibers":['
            for j in range(section.fiber_count):
                finish_item(out, j)
                ref fiber = input.fibers[section.fiber_offset + j]
                out += String(
                    '{"y":',
                    fiber.y,
                    ',"z":',
                    fiber.z,
                    ',"area":',
                    fiber.area,
                    ',"material":',
                    fiber.material,
                    "}",
                )
            out += "]"
        else:
            raise Error("JSON export does not support section " + section.type)
        out += "}}"
    return out + "]"


def elements_json(input: CaseInput) raises -> String:
    var out = String("[")
    for i in range(len(input.elements)):
        finish_item(out, i)
        ref element = input.elements[i]
        var nodes: List[Int] = [element.node_1, element.node_2, element.node_3, element.node_4]
        out += String(
            '{"id":',
            element.id,
            ',"type":',
            json_string(element.type),
            ',"nodes":',
            json_ids(nodes, 0, element.node_count),
        )
        if element.type == "fTruss":
            out += String(',"area":', element.area, ',"E":', element.feap_modulus)
        elif element.type == "truss":
            out += String(',"area":', element.area, ',"material":', element.material)
        elif element.type in ["elasticBeamColumn3d", "dispBeamColumn3d", "shell"]:
            out += String(',"section":', element.section)
            if element.type.endswith("BeamColumn3d"):
                out += String(
                    ',"geomTransf":',
                    json_string(element.geom_transf),
                    ',"vecxz":[',
                    element.geom_vecxz_1,
                    ",",
                    element.geom_vecxz_2,
                    ",",
                    element.geom_vecxz_3,
                    "]",
                )
            if element.type == "dispBeamColumn3d":
                out += String(
                    ',"num_int_pts":',
                    element.num_int_pts,
                    ',"integration":',
                    json_string(element.integration),
                )
        else:
            raise Error("JSON export does not support element " + element.type)
        if element.rho != 0.0:
            out += String(',"rho":', element.rho)
        out += "}"
    return out + "]"


def constraints_json(input: CaseInput) raises -> String:
    var out = String("[")
    for i in range(len(input.mp_constraints)):
        finish_item(out, i)
        ref tie = input.mp_constraints[i]
        if tie.type in ["equalDOF", "equalDOF_Mixed"]:
            var constrained: List[Int] = [
                tie.dof_1,
                tie.dof_2,
                tie.dof_3,
                tie.dof_4,
                tie.dof_5,
                tie.dof_6,
            ]
            out += String(
                '{"type":',
                json_string(tie.type),
                ',"retained_node":',
                tie.retained_node,
                ',"constrained_node":',
                tie.constrained_node,
                ',"dofs":',
                json_ids(constrained, 0, tie.dof_count),
            )
            if tie.type == "equalDOF_Mixed":
                var retained: List[Int] = []
                for j in range(tie.dof_count):
                    retained.append(tie.retained_dofs[j])
                out += String(',"retained_dofs":', json_ids(retained, 0, tie.dof_count))
            out += "}"
            continue
        if tie.type != "rigidDiaphragm":
            raise Error("JSON export does not support constraint " + tie.type)
        var constrained: List[Int] = [
            tie.rigid_constrained_dof_1,
            tie.rigid_constrained_dof_2,
            tie.rigid_constrained_dof_3,
        ]
        var retained: List[Int] = [
            tie.rigid_retained_dof_1,
            tie.rigid_retained_dof_2,
            tie.rigid_retained_dof_3,
        ]
        out += String(
            '{"type":"rigidDiaphragm","retained_node":',
            tie.retained_node,
            ',"constrained_node":',
            tie.constrained_node,
            ',"perp_dirn":',
            tie.rigid_perp_dirn,
            ',"constrained_dofs":',
            json_ids(constrained, 0, tie.rigid_constrained_dof_count),
            ',"retained_dofs":',
            json_ids(retained, 0, tie.rigid_retained_dof_count),
            ',"matrix":[[',
            tie.rigid_matrix_11,
            ",",
            tie.rigid_matrix_12,
            ",",
            tie.rigid_matrix_13,
            "],[",
            tie.rigid_matrix_21,
            ",",
            tie.rigid_matrix_22,
            ",",
            tie.rigid_matrix_23,
            "],[",
            tie.rigid_matrix_31,
            ",",
            tie.rigid_matrix_32,
            ",",
            tie.rigid_matrix_33,
            ']],"dx":',
            tie.rigid_dx,
            ',"dy":',
            tie.rigid_dy,
            ',"dz":',
            tie.rigid_dz,
            "}",
        )
    return out + "]"


def write_case_json(
    path: String, input: CaseInput, sources: List[RecorderSource], tags: List[Int]
) raises:
    if input.model.ndm != 3 or input.model.ndf != 6:
        raise Error("JSON export requires a 3D frame model")
    var out = '{"schema_version":"1.0","model":{"ndm":3,"ndf":6},"nodes":' + geometry_nodes(input)
    out += ',"elements":' + elements_json(input)
    out += ',"sections":' + sections_json(input)
    out += ',"materials":['
    for i in range(len(input.materials)):
        finish_item(out, i)
        ref material = input.materials[i]
        out += String(
            '{"id":',
            material.id,
            ',"type":',
            json_string(material.type),
            ',"params":',
            material_params(material),
            "}",
        )
    out += '],"masses":['
    for i in range(len(input.masses)):
        finish_item(out, i)
        ref mass = input.masses[i]
        out += String('{"node":', mass.node, ',"dof":', mass.dof, ',"value":', mass.value, "}")
    out += '],"analysis":' + stages_json(input)
    out += ',"pattern":' + pattern_json(input.pattern)
    out += ',"loads":' + emit_loads(input.loads)
    out += ',"mp_constraints":' + constraints_json(input)
    out += ',"time_series":' + time_series_json(input.time_series, input.time_series_values)
    out += ',"recorders":' + recorder_json(input, sources, tags)
    Path(path).write_text(out + "}\n")
