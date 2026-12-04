from frontends.opensees.commands.element_responses import (
    truss_material_output,
    link_material_response,
)
from solver.stochastic_process import StochasticDefinitions
from frontends.opensees.commands.pipe_commands import pipe_temperature_updates
from solver.run_case.session import SessionCommand
from std.python import Python, PythonObject
from frontends.opensees.commands.form import FormSettings, form_selectors, run_form, run_sorm
from frontends.opensees.commands.fosm import FosmHost, run_fosm, save_importance_samples
from frontends.opensees.commands.process_timer import PythonProcessTimer
from materials.uniaxial.hysteretic_sm import hysteretic_sm_response_name
from frontends.opensees.commands.random_variables import (
    ReliabilityTransformation,
    RandomVariable,
    random_variable_command,
    reliability_definition_commands,
    reliability_start_point,
    reliability_random_generator,
    rv_commands,
)
from frontends.opensees.commands.units import default_units
from solver.threads import solver_thread_count
from std.tempfile import mkdtemp
from std.tempfile.tempfile import _rmtree
from std.pathlib import Path

from engine_api.builder.model import declare_model
from engine_api.builder.patterns import freeze_element_load_queries, add_series, next_series_tag
from frontends.opensees.args import expect, optional_integer, require
from frontends.opensees.commands.domain_queries import external_nodes
from frontends.opensees.commands.parameters import handle as parameters
from frontends.opensees.host import CommandHost
from frontends.opensees.reply import Reply
from frontends.opensees.session import OpenSeesSession
from frontends.opensees.value_args import CommandValue, ValueArgs
from solver.time_series import TimeSeriesInput
from strut_io import CaseSourceInfo
from tag_types import PatternTypeTag, TimeSeriesTypeTag
from .recorders import FileRecorder
from .nd_test import NDTestPoint, nd_test
from .print_model import print_model
from frontends.opensees.commands.model_print import ModelMetadata
from .meshes import MeshMembership, create_mesh, mesh_tags, remesh


@fieldwise_init
struct PythonHost(CommandHost):
    def write_diagnostic(self, message: String) raises:
        _ = Python.import_module("strut.opensees")._write_diagnostic(PythonObject(message))

    def python_semantics(self) -> Bool:
        return True


def path_args(args: ValueArgs) raises -> ValueArgs:
    var values: List[CommandValue] = []
    var i = 0
    while i < args.count():
        values.append(args.values[i].copy())
        var option = args.token(i)
        i += 1
        if option not in ["-values", "-time"] or i == args.count():
            continue
        if args.values[i].value.isa[List[CommandValue]]():
            values.append(args.values[i].copy())
            i += 1
            continue
        var samples: List[CommandValue] = []
        while i < args.count():
            ref item = args.values[i]
            if not item.value.isa[Int]() and not item.value.isa[Float64]():
                break
            samples.append(item.copy())
            i += 1
        expect(len(samples) > 0, option + " expects numeric samples")
        values.append(CommandValue(samples^))
    return ValueArgs(values^)


struct PythonSession(Movable):
    var session: OpenSeesSession
    var transformation: ReliabilityTransformation
    var random_variables: Dict[Int, RandomVariable]
    var random_parameters: List[Tuple[Int, Int]]
    var evaluator_configured: Bool
    var evaluator_script: String
    var finite_difference: Bool
    var active_expression: String
    var random_seed: UInt32
    var form: FormSettings
    var commit_tag: Int
    var process_timer: PythonProcessTimer
    var nd_test_points: Dict[Int, NDTestPoint]
    var metadata: ModelMetadata
    var recorders: Dict[Int, FileRecorder]
    var meshes: Dict[Int, MeshMembership]
    var mesh_start_node_tag: Int
    var scratch: String

    def __init__(out self):
        self.session = OpenSeesSession(CaseSourceInfo(), ".")
        self.random_variables = {}
        self.random_parameters = []
        self.evaluator_configured = False
        self.evaluator_script = ""
        self.finite_difference = False
        self.active_expression = ""
        self.random_seed = 0
        self.form = FormSettings()
        self.transformation = ReliabilityTransformation()
        self.commit_tag = 0
        self.process_timer = PythonProcessTimer()
        self.nd_test_points = {}
        self.metadata = ModelMetadata()
        self.recorders = {}
        self.meshes = {}
        self.mesh_start_node_tag = 1
        self.scratch = ""

    def close(mut self) raises:
        self.session.close_domain()
        self.publish_recorders(finalize=True)
        self.recorders.clear()
        if self.scratch != "":
            _rmtree(self.scratch)
            self.scratch = ""

    def publish_recorders(mut self, finalize: Bool = False) raises:
        var tags: List[Int] = []
        for tag in self.recorders.keys():
            tags.append(tag)
        for tag in tags:
            self.recorders[tag].publish(self.scratch, finalize)

    def prepare_solver_output(mut self) raises:
        if self.scratch == "":
            self.scratch = mkdtemp(prefix="strut-python-")
            self.session.output = self.scratch

    def add_recorder(mut self, args: ValueArgs) raises -> Reply:
        var recorder = FileRecorder(args, self.session.builder.dimension)
        var tag = self.session.recorder_tag
        var first = len(self.session.builder.input.recorders)
        var recorder_changed = self.session.recorder_changed
        var settings_changed = self.session.settings_changed
        var reply = self.session.dispatch("recorder", args, PythonHost())
        try:
            recorder.track(self.session.builder.input, args, first, tag, self.session.builder.nodes)
        except error:
            while len(self.session.builder.input.recorders) > first:
                _ = self.session.builder.input.recorders.pop()
            self.session.recorder_tag = tag
            self.session.recorder_changed = recorder_changed
            self.session.settings_changed = settings_changed
            raise error
        if not recorder.xml:
            Path(recorder.path).write_text("")
        self.recorders[tag] = recorder^
        return reply^

    def remove_recorder(mut self, args: ValueArgs) raises:
        var tag = args.integer(2)
        expect(tag in self.recorders, "unknown recorder tag")
        if self.session.opened:
            self.session.solver.flush_recorders()
        self.recorders[tag].publish(self.scratch, finalize=True)
        var prefix = "recorder_" + String(tag) + "_"
        ref recorders = self.session.builder.input.recorders
        for i in range(len(recorders) - 1, -1, -1):
            if recorders[i].output.startswith(prefix):
                _ = recorders.pop(i)
        self.session.recorder_changed = True
        self.session.settings_changed = True
        if self.session.opened:
            self.session.refresh_recorders()
        _ = self.recorders.pop(tag)

    def remove_recorders(mut self, args: ValueArgs) raises:
        if self.session.opened:
            self.session.solver.flush_recorders()
        self.publish_recorders(finalize=True)
        _ = self.session.dispatch("remove", args)
        self.recorders.clear()

    def freeze_pending_plain_loads(mut self) raises:
        # A Plain pattern has a factor of zero before its first application.
        # Use an internal zero series so subsequent loads on it stay frozen.
        ref builder = self.session.builder
        var has_active_plain = (
            builder.input.pattern.has_pattern
            and builder.input.pattern.type_tag == PatternTypeTag.Plain
        )
        if not has_active_plain and not len(builder.patterns_state.earlier_plain):
            return
        var series = TimeSeriesInput()
        series.tag = next_series_tag(builder)
        series.type_tag = TimeSeriesTypeTag.Constant
        series.factor = 0.0
        add_series(builder, series, generated=True)
        if has_active_plain:
            builder.input.pattern.time_series = series.tag
        for i in range(len(builder.patterns_state.earlier_plain)):
            builder.patterns_state.earlier_plain[i].pattern.time_series = series.tag

    def random_parameter(self, parameter: Int) -> Optional[Int]:
        for binding in self.random_parameters:
            if binding[0] == parameter:
                return binding[1]
        return None

    def define_random_parameter(mut self, args: ValueArgs, index: Int) raises -> Reply:
        var parameter = args.integer(1)
        var rv = args.integer(index + 1)
        expect(rv in self.random_variables, "unknown random variable")
        var values: List[CommandValue] = [args.values[0].copy(), args.values[1].copy()]
        for i in range(2, args.count()):
            if i != index and i != index + 1:
                values.append(args.values[i].copy())
        if len(values) == 2:
            values.append(CommandValue(self.random_variables[rv].value))
        var reply = parameters(self.session.builder, "parameter", ValueArgs(values^), True)
        self.random_parameters.append((parameter, rv))
        return reply^

    def dispatch(mut self, command: String, args: ValueArgs) raises -> Reply:
        if command == "parameter":
            for i in range(2, args.count()):
                if args.token(i) == "randomVariable":
                    return self.define_random_parameter(args, i)
        if command == "getRVParamTag":
            var rv = args.integer(1)
            expect(rv in self.random_variables, "unknown random variable")
            for i in range(len(self.random_parameters) - 1, -1, -1):
                if self.random_parameters[i][1] == rv:
                    return Reply(self.random_parameters[i][0])
            raise Error("random variable has no parameter")
        if command in ["getParamValue", "updateParameter"] and args.count() >= 2:
            var rv = self.random_parameter(args.integer(1))
            if rv:
                var tag = rv.value()
                if command == "getParamValue":
                    return Reply(self.random_variables[tag].value)
                var reply = self.session.dispatch(command, args, PythonHost())
                self.random_variables[tag].value = args.number(2)
                return reply^
        if command == "remove" and args.count() == 3 and args.token(1) == "parameter":
            var tag = args.integer(2)
            var reply = self.session.dispatch(command, args, PythonHost())
            for i in range(len(self.random_parameters)):
                if self.random_parameters[i][0] == tag:
                    _ = self.random_parameters.pop(i)
                    break
            return reply^
        if command == "setStartNodeTag":
            expect(args.count() >= 2, "setStartNodeTag expects a tag")
            self.mesh_start_node_tag = args.integer(1)
            return Reply()
        if command == "remesh":
            return remesh(self.session, self.meshes, self.mesh_start_node_tag, args)
        if command == "IGA" or (
            command in ["eleResponse", "eleForce"]
            and args.count() >= 2
            and len(self.session.iga_patches)
            and args.integer(1) in self.session.iga_patches
        ):
            return self.session.dispatch(command, args, PythonHost())
        if command == "mesh":
            return create_mesh(self.session, self.meshes, self.mesh_start_node_tag, args)
        if command in ["getNodeTags", "getEleTags"] and args.count() > 1:
            return mesh_tags(self.meshes, command, args)
        if command == "remove" and args.token(1) == "mesh":
            PythonHost().write_diagnostic("WARNING remove mesh not supported\n")
            return Reply()
        if command == "start":
            self.process_timer.start()
            return Reply()
        if command == "stop":
            PythonHost().write_diagnostic(self.process_timer.report())
            return Reply()
        if command == "startPoint":
            reliability_start_point(self.random_variables, args, True)
            return Reply()
        if command == "randomNumberGenerator":
            self.random_seed = reliability_random_generator(args)
            return Reply()
        if command == "functionEvaluator":
            expect(
                args.count() >= 2 and args.token(1) == "Python",
                "expected Python function evaluator",
            )
            var index = 3 if args.token(2) == "-file" and args.count() > 3 else 2
            self.evaluator_script = args.word(index) if index < args.count() else ""
            self.evaluator_configured = True
            self.finite_difference = False
            self.active_expression = ""
            return Reply()
        if command == "gradientEvaluator":
            expect(
                self.evaluator_configured, "configure functionEvaluator before gradientEvaluator"
            )
            expect(
                args.token(1) == "FiniteDifference", "expected FiniteDifference gradient evaluator"
            )
            var i = 2
            while i < args.count():
                if args.token(i) == "-pert" and i + 1 < args.count():
                    i += 1
                    _ = args.number(i)
                i += 1
            self.finite_difference = True
            return Reply()
        if command in form_selectors():
            self.form.configure(command, args, self.evaluator_configured, self.finite_difference)
            return Reply()
        if command == "runSORMAnalysis":
            var host = PythonFosmHost(
                Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](), self.evaluator_script
            )
            run_sorm(host, args, self.form)
            return Reply()
        if command in ["runFOSMAnalysis", "runImportanceSamplingAnalysis", "runFORMAnalysis"]:
            expect(self.evaluator_configured, "configure the function evaluator first")
            if command == "runFOSMAnalysis":
                expect(args.count() >= 2, "runFOSMAnalysis expects an output file")
                expect(self.finite_difference, "FOSM requires FiniteDifference")
            var bindings = Dict[Int, Int]()
            for binding in self.random_parameters:
                bindings[binding[1]] = binding[0]
            var variables = self.random_variables.copy()
            var transformation = ReliabilityTransformation()
            transformation.correlations = self.transformation.correlations.copy()
            transformation.cholesky = self.transformation.cholesky.copy()
            transformation.limit_states = self.transformation.limit_states.copy()
            var host = PythonFosmHost(
                Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin](), self.evaluator_script
            )
            if command == "runFORMAnalysis":
                self.active_expression = run_form(
                    host, args, variables, bindings, transformation, self.form
                )
            elif command == "runFOSMAnalysis":
                self.active_expression = run_fosm(
                    host, args.word(1), variables, bindings, transformation
                )
            else:
                self.active_expression = save_importance_samples(
                    host, args, variables, bindings, transformation
                )
            return Reply()
        if command == "performanceFunction" and self.evaluator_configured:
            expect(args.count() == 2, "define performance functions before functionEvaluator")
            expect(self.active_expression != "", "function evaluator has no active expression")
            return Reply(_eval_python_lsf(self.active_expression))
        if command in reliability_definition_commands():
            return self.transformation.define(command, args)
        if command == "probabilityTransformation":
            self.transformation.configure(args, self.random_variables)
            return Reply()
        if command == "transformUtoX":
            return self.transformation.apply(self.random_variables, args, True)
        if command == "wipeReliability":
            self.transformation = ReliabilityTransformation()
            self.random_variables.clear()
            self.random_parameters.clear()
            self.evaluator_configured = False
            self.evaluator_script = ""
            self.finite_difference = False
            self.active_expression = ""
            self.random_seed = 0
            self.form = FormSettings()
            self.session.reliability_enabled = False
            self.session.builder.stochastic.clear_definitions()
            return Reply()
        if command == "randomVariable" or (
            command.startswith("get") and (command == "getRVValue" or command in rv_commands())
        ):
            return random_variable_command(self.random_variables, command, args)
        if command == "metaData":
            self.metadata.update(args)
            return Reply()
        if command == "printModel":
            print_model(self.session, self.metadata, args)
            return Reply()
        if command == "defaultUnits":
            var reply = default_units(args, True)
            self.metadata.set_units(args)
            return reply^
        if command == "getNumThreads":
            return Reply(solver_thread_count())
        if command == "domainCommitTag":
            if args.count() > 1:
                self.commit_tag = args.integer(1)
            return Reply(self.commit_tag)
        if command == "NDTest":
            return nd_test(self.session.builder, self.nd_test_points, args)
        if command == "testUniaxialMaterial":
            expect(args.count() == 2, command + " expects one material tag")
            self.session.commands.uniaxial_tester.select(
                args.integer(1), self.session.builder.input.materials, keep=True
            )
            return Reply()
        if command == "setStrain":
            expect(args.count() >= 2, command + " expects strain and optional strain rate")
            expect(
                Bool(self.session.commands.uniaxial_tester.selected), "no active uniaxial material"
            )
            self.session.commands.uniaxial_tester.strain(
                args.number(1), args.number(2) if args.count() > 2 else 0.0
            )
            return Reply()
        if command in ["getStrain", "getStress", "getTangent", "getDampTangent"]:
            return Reply(self.session.commands.uniaxial_tester.response(command))
        if command == "getTime":
            return self.session.dispatch(command, args)
        if command == "analyze":
            self.prepare_solver_output()
            var reply = self.session.dispatch(command, args)
            if self.session.last_steps > 0:
                self.commit_tag += self.session.last_steps
            if self.session.opened and len(self.recorders):
                self.session.solver.flush_recorders()
                self.publish_recorders()
            return reply^
        if command in ["initialize", "record"]:
            var initialize = command == "initialize"
            if initialize and not (
                self.session.builder.analysis_state.static_analysis
                or self.session.builder.analysis_state.transient_analysis
            ):
                return Reply()
            self.prepare_solver_output()
            self.session.record_python(initialize)
            self.commit_tag += 1
            self.publish_recorders()
            return Reply()
        var n = args.count()
        if command == "wipe":
            var ndm = self.session.builder.dimension
            var ndf = self.session.builder.dofs
            var recorder_tag = self.session.recorder_tag
            var commit_tag = self.commit_tag
            var timer_baseline = self.process_timer.baseline_ns
            var mesh_start = self.mesh_start_node_tag
            self.close()
            var transformation = ReliabilityTransformation()
            swap(transformation, self.transformation)
            var variables = Dict[Int, RandomVariable]()
            swap(variables, self.random_variables)
            var metadata = ModelMetadata()
            swap(metadata, self.metadata)
            var stochastic = StochasticDefinitions()
            swap(stochastic, self.session.builder.stochastic)
            stochastic.parameters.clear()
            self = PythonSession()
            self.session.builder.stochastic = stochastic^
            self.metadata = metadata^
            self.random_variables = variables^
            self.transformation = transformation^
            declare_model(self.session.builder, ndm, ndf)
            self.session.recorder_tag = recorder_tag
            self.commit_tag = commit_tag
            self.process_timer.baseline_ns = timer_baseline
            self.mesh_start_node_tag = mesh_start
            return Reply()
        if command == "recorder":
            return self.add_recorder(args)
        if command == "remove" and args.token(1) == "recorder":
            self.remove_recorder(args)
            return Reply()
        if command == "remove" and args.token(1) == "recorders":
            self.remove_recorders(args)
            return Reply()
        if command in ["nodeEigenvector", "modalProperties"]:
            self.prepare_solver_output()
        if command == "responseSpectrumAnalysis":
            var reply = self.session.dispatch(command, args, PythonHost())
            self.session.solver.flush_recorders()
            self.publish_recorders()
            return reply^
        if command in ["getNodeTemperature", "setNodeTemperature"]:
            var setting = command == "setNodeTemperature"
            expect(n >= (3 if setting else 2), "missing nodal temperature arguments")
            var tag = args.integer(1)
            ref builder = self.session.builder
            expect(
                tag in builder.nodes and tag not in builder.analysis_state.removed_nodes,
                "unknown node",
            )
            if setting:
                var temperature = args.number(2)
                var updated = pipe_temperature_updates(builder, tag, temperature)
                if len(updated) and self.session.opened:
                    var update = SessionCommand("updatePipeTemperatures")
                    update.pipe_updates = updated.copy()
                    _ = self.session.solver.request(update^)
                    self.session.settings_changed = True
                for i in range(len(builder.input.elements)):
                    ref element = builder.input.elements[i]
                    if element.id in updated:
                        element.pipe = updated[element.id].copy()
                builder.nodes[tag].temperature = temperature
                return Reply()
            return Reply(builder.nodes[tag].temperature)
        if command in ["getNDM", "getNDF"]:
            return self.node_query(command, args)
        if command == "loadConst":
            var reply: Reply
            if self.session.opened:
                reply = self.session.dispatch(command, args)
            else:
                expect(n == 1 or (n == 3 and args.word(1) == "-time"), "loadConst arguments")
                if n == 3:
                    self.session.set_time(args.number(2))
                self.freeze_pending_plain_loads()
                freeze_element_load_queries(self.session.builder)
                reply = Reply()
            return reply^
        if command == "timeSeries" and args.token(1) in ["Path", "Series"]:
            return self.session.dispatch(command, path_args(args))
        if command == "analysis":
            return self.configure_analysis(args)
        if command == "algorithm" and args.token(1) == "KrylovNewton":
            # OpenSees consumes unknown flags one token at a time. In particular,
            # the published Example3b's "-initial" does not set either tangent.
            var values: List[CommandValue] = []
            var i = 0
            while i < n:
                if i < 2 or args.token(i) != "-initial":
                    values.append(args.values[i].copy())
                if i >= 2 and args.token(i) in ["-iterate", "-increment", "-maxDim"] and i + 1 < n:
                    i += 1
                    values.append(args.values[i].copy())
                i += 1
            return self.session.dispatch(command, ValueArgs(values^))
        if command == "eleLoad" and self.session.builder.dimension == 2:
            return self.element_load_2d(args)
        if command == "eleResponse":
            return self.element_response(args)
        if command == "eleForce" and n >= 2:
            var tag = args.integer(1)
            for element in self.session.builder.input.elements:
                if element.id == tag:
                    if self.session.opened or self.session.restored_database:
                        return self.session.dispatch(command, args)
                    var count = 0
                    for node in external_nodes(self.session.builder, tag):
                        count += self.session.builder.nodes[node].ndf
                    var dof = optional_integer(args, n, 2, 0)
                    expect(dof <= count, "eleForce DOF out of range")
                    if dof > 0:
                        return Reply(Float64(0.0))
                    return Reply(List[Float64](length=count, fill=0.0))
            return Reply()
        return self.session.dispatch(command, args, PythonHost())

    def configure_analysis(mut self, args: ValueArgs) raises -> Reply:
        var reply = self.session.dispatch("analysis", args)
        var static = args.word(1) == "Static"
        if not self.session.builder.analysis_state.integrator:
            var values: List[CommandValue] = [CommandValue("integrator")]
            if static:
                values.extend([CommandValue("LoadControl"), CommandValue(1.0)])
            else:
                values.extend([CommandValue("Newmark"), CommandValue(0.5), CommandValue(0.25)])
            _ = self.session.dispatch("integrator", ValueArgs(values^))
        if not self.session.builder.analysis_state.has_system:
            _ = self.session.dispatch(
                "system", ValueArgs([CommandValue("system"), CommandValue("ProfileSPD")])
            )
        if self.session.builder.analysis_state.numberer == "":
            _ = self.session.dispatch(
                "numberer", ValueArgs([CommandValue("numberer"), CommandValue("RCM")])
            )
        return reply^

    def element_load_2d(mut self, args: ValueArgs) raises -> Reply:
        for i in range(2, args.count() - 1):
            if args.token(i) == "-type" and args.token(i + 1) == "-beamUniform":
                var count = args.count() - i - 2
                # OpenSees constructs the ordinary uniform load for aL <= 0 and
                # bL >= 1 when there are no separate loads at the second end.
                if (
                    count in [3, 4]
                    and args.number(i + 4) <= 0.0
                    and (count == 3 or args.number(i + 5) >= 1.0)
                ):
                    var values: List[CommandValue] = []
                    for j in range(i + 4):
                        values.append(args.values[j].copy())
                    return self.session.dispatch("eleLoad", ValueArgs(values^))
                break
        return self.session.dispatch("eleLoad", args)

    def node_query(self, command: String, args: ValueArgs) raises -> Reply:
        var n = args.count()
        ref builder = self.session.builder
        if n == 1 and command == "getNDM":
            return Reply(
                List[Int](
                    length=1,
                    fill=0 if self.session.recovered_builder_dimensions else builder.dimension,
                )
            )
        if n == 1 and command == "getNDF":
            return Reply(
                List[Int](
                    length=1, fill=0 if self.session.recovered_builder_dimensions else builder.dofs
                )
            )
        var tag = args.integer(1)
        expect(tag in builder.nodes, "unknown node " + String(tag))
        var node = builder.nodes[tag]
        return Reply(
            List[Int](length=1, fill=node.coordinate_count if command == "getNDM" else node.ndf)
        )

    def element_response(mut self, args: ValueArgs) raises -> Reply:
        var tag = args.integer(1)
        var kind = args.word(2)
        if (
            self.session.opened
            and tag in self.session.elements
            and self.session.elements[tag] == "SSPquadUP"
            and kind in ["stress", "stresses", "stress2D3", "strain", "strains", "strain2D3"]
        ):
            return self.session.dispatch("eleResponse", args)
        if self.session.has_quad_field_response(tag, kind) or (
            not self.session.opened and kind in ["sectionTags", "sectionDisplacements"]
        ):
            return self.session.dispatch("eleResponse", args)
        if (
            tag in self.session.elements
            and self.session.elements[tag] == "elastic2dGNL"
            and kind != "nodeTags"
        ):
            return Reply(List[Float64]())
        if (
            tag in self.session.elements
            and self.session.elements[tag] == "pyMacro2D"
            and kind != "nodeTags"
        ):
            if kind == "S":
                return Reply(List[Float64]())
            return Reply(List[Float64](length=1, fill=0.0))
        if (
            self.session.opened
            and tag in self.session.elements
            and self.session.elements[tag]
            in [
                "TPB1D",
                "N4BiaxialTruss",
                "fTruss",
                "zeroLengthContact2D",
                "zeroLengthContact3D",
                "zeroLengthContactNTS2D",
                "zeroLengthInterface2D",
                "zeroLengthImpact3D",
                "zeroLengthRocking",
                "zeroLengthContactASDimplex",
                "LehighJoint2D",
                "elastomericBearingBoucWenMod",
                "componentElement2d",
                "BeamContact3D",
                "BeamContact3Dp",
                "quadWithSensitivity",
                "bbarBrickWithSensitivity",
                "KikuchiBearing",
                "actuator",
                "corotActuator",
                "adapter",
                "genericClient",
            ]
            and kind != "nodeTags"
        ):
            return self.session.dispatch("eleResponse", args)
        if (
            kind != "nodeTags"
            and self.session.opened
            and tag in self.session.elements
            and (
                self.session.elements[tag]
                in ["zeroLengthSection", "CoupledZeroLength", "zeroLengthND", "InertiaTruss"]
                or (
                    self.session.elements[tag] == "twoNodeLink"
                    and (
                        kind != "material"
                        or link_material_response(args.word(args.count() - 1)) != ""
                    )
                )
                or self.session.response_element_type(tag)
                in [
                    "trussSection",
                    "corotTrussSection",
                    "truss2",
                    "corotTruss2",
                ]
            )
        ):
            return self.session.dispatch("eleResponse", args)
        if kind in ["material", "-material"]:
            if (
                tag in self.session.elements
                and self.session.elements[tag] in ["truss", "corotTruss", "zeroLength"]
                and truss_material_output(args.word(args.count() - 1)) != ""
            ):
                return self.session.dispatch("eleResponse", args)
            if (
                kind == "-material"
                and tag in self.session.elements
                and self.session.elements[tag] == "zeroLength"
            ):
                return Reply(List[Float64]())
            return self.material_response(tag, args)
        if kind == "nodeTags":
            var tags = external_nodes(self.session.builder, tag)
            var values: List[Float64] = []
            for node in tags:
                values.append(Float64(node))
            return Reply(values^)
        if self.session.opened and tag in self.session.elements:
            var element_type = self.session.elements[tag]
            if element_type == "corotTruss":
                return self.session.dispatch("eleResponse", args)
            if element_type in [
                "elasticBeamColumn2d",
                "forceBeamColumn2d",
                "dispBeamColumn2d",
                "elasticBeamColumn3d",
                "forceBeamColumn3d",
                "dispBeamColumn3d",
                "zeroLength",
                "truss",
            ] and kind not in ["localForce", "localForces"]:
                return self.session.dispatch("eleResponse", args)
        if (
            kind in ["localForce", "localForces"]
            and self.session.opened
            and tag in self.session.elements
        ):
            return Reply(self.session.solver.element_response(tag, "element_loaded_local_force"))
        if (
            kind
            in [
                "localDisplacement",
                "localDisplacements",
                "deformation",
                "deformations",
                "basicDisplacements",
            ]
            and self.session.opened
            and tag in self.session.elements
            and self.session.elements[tag]
            in ["YamamotoBiaxialHDR", "multipleShearSpring", "multipleNormalSpring"]
        ):
            return self.session.dispatch("eleResponse", args)
        if (
            kind
            in [
                "force",
                "forces",
                "globalForce",
                "globalForces",
                "axialForce",
                "basicForce",
                "basicForces",
                "basicDeformation",
                "basicDeformations",
                "basicDisp",
                "basicDisplacement",
                "section",
                "sectionX",
            ]
            and self.session.opened
            and tag in self.session.elements
        ):
            return self.session.dispatch("eleResponse", args)
        return Reply(List[Float64]())

    def material_response(mut self, tag: Int, args: ValueArgs) raises -> Reply:
        var material = 1
        if args.count() < 4:
            return Reply(List[Float64]())
        if args.count() >= 5:
            try:
                material = Int(args.token(3))
            except:
                return Reply(List[Float64]())
        var result = args.word(3 if args.count() == 4 else 4)
        var kind: String
        if result == "stress":
            kind = "material_stress"
        elif result == "strain":
            kind = "material_strain"
        elif result == "tangent":
            kind = "material_tangent"
        elif result in ["stressStrain", "stressANDstrain", "stressAndStrain"]:
            kind = "material_stress_strain"
        elif result in ["stressStrainTangent", "stressANDstrainANDtangent"]:
            kind = "material_stress_strain_tangent"
        elif result == "plasticStrain":
            kind = "material_plastic_strain"
        elif "beta" in result:
            kind = "beta"
        elif result in [
            "demand",
            "ratchetCount",
            "damage",
            "failure",
            "vgm",
            "mvc",
        ] or hysteretic_sm_response_name(result):
            kind = result
        else:
            return Reply(List[Float64]())
        for element in self.session.builder.input.elements:
            if element.id != tag:
                continue
            if (element.type in ["truss", "corotTruss"] and material == 1) or (
                (
                    element.type == "zeroLength"
                    or (
                        element.type == "twoNodeLink"
                        and (
                            kind
                            in ["demand", "ratchetCount", "damage", "failure", "vgm", "mvc", "beta"]
                            or hysteretic_sm_response_name(kind)
                        )
                    )
                )
                and args.count() >= 5
                and 1 <= material <= element.material_count
            ):
                if self.session.opened:
                    return Reply(self.session.solver.element_response(tag, kind, material))
                if hysteretic_sm_response_name(kind):
                    return Reply(List[Float64]())
                if kind == "beta":
                    return Reply(List[Float64](length=1, fill=1.0))
                if kind != "material_tangent":
                    return Reply(
                        List[Float64](length=2 if kind == "material_stress_strain" else 1, fill=0.0)
                    )
                raise Error("unsupported in strut: material tangent before analyze")
            break
        return Reply(List[Float64]())


def _python_fosm_scope() raises -> PythonObject:
    var builtins = Python.import_module("builtins")
    var module = Python.import_module("strut.opensees")
    var main_module = Python.import_module("__main__")
    var scope = builtins.vars(main_module)
    _ = builtins.setattr(main_module, "ops", module)
    _ = builtins.setattr(main_module, "opensees", module)
    _ = builtins.setattr(main_module, "par", module.OpenSeesParameter)
    _ = builtins.exec("from math import *\nimport math", scope, scope)
    return scope^


def _eval_python_lsf(expression: String) raises -> Float64:
    var builtins = Python.import_module("builtins")
    var scope = _python_fosm_scope()
    var response = builtins.eval(expression, scope, scope)
    var py = Python()
    ref cpy = py.cpython()
    if cpy.PyFloat_Check(response._obj_ptr) or cpy.PyLong_Check(response._obj_ptr):
        return Float64(cpy.PyFloat_AsDouble(response._obj_ptr))
    return 0.0


@fieldwise_init
struct PythonFosmHost(FosmHost):
    var session: Pointer[PythonSession, MutUntrackedOrigin]
    var script: String

    def set_parameter(mut self, tag: Int, value: Float64) raises:
        _ = self.session[].dispatch(
            "updateParameter",
            ValueArgs([CommandValue("updateParameter"), CommandValue(tag), CommandValue(value)]),
        )

    def _set_namespace(self) raises:
        var params = Python.import_module("strut.opensees").OpenSeesParameter
        _ = params.clear()
        ref values = self.session[].session.builder.analysis_state.parameter_values
        for tag in values.keys():
            params[PythonObject(tag)] = PythonObject(values[tag])

    def run_evaluator(mut self) raises:
        self._set_namespace()
        self.run_evaluator_preserving_namespace()

    def run_evaluator_preserving_namespace(mut self) raises:
        self.session[].session.reset()
        if self.script != "":
            var builtins = Python.import_module("builtins")
            var scope = _python_fosm_scope()
            _ = builtins.exec(self.script, scope, scope)
            self._set_namespace()

    def evaluate(mut self, expression: String) raises -> Float64:
        return _eval_python_lsf(expression)

    def set_response(
        mut self, name: String, lsf: Int, variable: Optional[Int], value: Float64
    ) raises:
        var builtins = Python.import_module("builtins")
        var module = Python.import_module("strut.opensees")
        var responses = builtins.getattr(module, name, builtins.dict())
        var key = PythonObject(lsf)
        if variable:
            var tags: List[PythonObject] = [key, PythonObject(variable.value())]
            key = builtins.tuple(Python.list(tags))
        responses[key] = PythonObject(value)
        _ = builtins.setattr(module, name, responses)
