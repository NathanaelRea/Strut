from std.tempfile import mkdtemp
from std.tempfile.tempfile import _rmtree
from std.pathlib import Path

from engine_api.builder.model import declare_model
from engine_api.builder.patterns import add_series, next_series_tag
from frontends.opensees.args import expect, optional_integer, require
from frontends.opensees.host import CommandHost
from frontends.opensees.reply import Reply, numeric_reply
from frontends.opensees.session import OpenSeesSession
from frontends.opensees.value_args import CommandValue, ValueArgs
from solver.time_series import TimeSeriesInput, eval_time_series_input
from strut_io import CaseSourceInfo
from tag_types import PatternTypeTag, TimeSeriesTypeTag
from .recorders import FileRecorder


@fieldwise_init
struct PythonHost(CommandHost):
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


@fieldwise_init
struct LoadPattern(ImplicitlyCopyable, Movable):
    var series: Int
    var added_at_step: Int
    var uniform: Bool
    var frozen: Optional[Float64]


struct PythonSession(Movable):
    var session: OpenSeesSession
    var patterns: Dict[Int, LoadPattern]
    var completed_steps: Int
    var last_load_time: Float64
    var recorders: Dict[Int, FileRecorder]
    var scratch: String

    def __init__(out self):
        self.session = OpenSeesSession(CaseSourceInfo(), ".")
        self.patterns = {}
        self.completed_steps = 0
        self.last_load_time = 0.0
        self.recorders = {}
        self.scratch = ""

    def close(mut self) raises:
        self.session.close_domain()
        self.publish_recorders()
        self.recorders.clear()
        if self.scratch != "":
            _rmtree(self.scratch)
            self.scratch = ""

    def publish_recorders(self) raises:
        for tag in self.recorders.keys():
            ref recorder = self.recorders[tag]
            recorder.publish(self.scratch)

    def prepare_solver_output(mut self) raises:
        if self.scratch == "":
            self.scratch = mkdtemp(prefix="strut-python-")
            self.session.output = self.scratch

    def add_recorder(mut self, args: ValueArgs) raises -> Reply:
        var recorder = FileRecorder(args, self.session.builder.dimension)
        var tag = self.session.recorder_tag
        var first = len(self.session.builder.input.recorders)
        var reply = self.session.dispatch("recorder", args, PythonHost())
        recorder.track(self.session.builder.input, args, first, tag)
        Path(recorder.path).write_text("")
        self.recorders[tag] = recorder^
        return reply^

    def remove_recorders(mut self, args: ValueArgs) raises:
        if self.session.opened:
            self.session.solver.flush_recorders()
        self.publish_recorders()
        _ = self.session.dispatch("remove", args)
        self.recorders.clear()

    def load_factor(self, tag: Int) raises -> Float64:
        expect(tag in self.patterns, "unknown load pattern " + String(tag))
        ref pattern = self.patterns[tag]
        if pattern.series < 0:
            return 0.0
        if pattern.frozen:
            return pattern.frozen.unsafe_value()
        if not pattern.uniform and pattern.added_at_step == self.completed_steps:
            return 0.0
        ref series = self.session.builder.patterns_state.series[pattern.series]
        var input = series.input
        input.values_count = len(series.values)
        var times: List[Float64] = []
        if series.times:
            times = series.times.value().copy()
            input.time_count = len(times)
        return eval_time_series_input(
            input,
            self.session.time if pattern.uniform else self.last_load_time,
            series.values,
            times,
        )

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

    def dispatch(mut self, command: String, args: ValueArgs) raises -> Reply:
        if command == "getTime":
            return self.session.dispatch(command, args)
        if command == "analyze":
            self.prepare_solver_output()
            var reply = self.session.dispatch(command, args)
            if self.session.last_steps > 0:
                self.completed_steps += self.session.last_steps
                self.last_load_time = self.session.time
            return reply^
        var n = args.count()
        if command == "wipe":
            var ndm = self.session.builder.dimension
            var ndf = self.session.builder.dofs
            var recorder_tag = self.session.recorder_tag
            self.close()
            self = PythonSession()
            declare_model(self.session.builder, ndm, ndf)
            self.session.recorder_tag = recorder_tag
            return Reply()
        if command == "recorder":
            return self.add_recorder(args)
        if command == "remove" and args.token(1) == "recorders":
            self.remove_recorders(args)
            return Reply()
        if command == "nodeEigenvector":
            self.prepare_solver_output()
        if command in ["getNDM", "getNDF", "nodeCoord", "nodeMass"]:
            return self.node_query(command, args)
        if command in ["getEleTags", "eleNodes", "getNumElements"]:
            return self.element_query(command, args)
        if command == "getNodeTags":
            var tags: List[Int] = []
            for tag in self.session.builder.nodes.keys():
                tags.append(tag)
            sort(tags)
            return Reply(tags^)
        if command == "getLoadFactor":
            return Reply(self.load_factor(args.integer(1)))
        if command == "loadConst":
            # Before the first solve the load factor of each Plain pattern is zero.
            var frozen: Dict[Int, Float64] = {}
            for tag in self.patterns.keys():
                if not self.patterns[tag].uniform:
                    frozen[tag] = self.load_factor(tag)
            var reply: Reply
            if self.session.opened:
                reply = self.session.dispatch(command, args)
            else:
                expect(n == 1 or (n == 3 and args.word(1) == "-time"), "loadConst arguments")
                if n == 3:
                    self.session.set_time(args.number(2))
                self.freeze_pending_plain_loads()
                reply = Reply()
            for tag in frozen.keys():
                self.patterns[tag].frozen = frozen[tag]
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
        if command == "element" and n > 7 and args.token(1).lower() in ["truss", "corottruss"]:
            return self.add_truss(args)
        if command == "eleResponse":
            return self.element_response(args)
        if command == "eleForce" and n >= 2:
            var tag = args.integer(1)
            for element in self.session.builder.input.elements:
                if element.id == tag:
                    if self.session.opened:
                        return self.session.dispatch(command, args)
                    var count = 0
                    for node in self.element_nodes(tag):
                        count += self.session.builder.nodes[node].ndf
                    var dof = optional_integer(args, n, 2, 0)
                    expect(dof <= count, "eleForce DOF out of range")
                    if dof > 0:
                        return Reply(Float64(0.0))
                    return Reply(List[Float64](length=count, fill=0.0))
            return Reply()
        var reply = self.session.dispatch(command, args)
        if command == "pattern":
            var kind = args.word(1)
            var tag = args.integer(2)
            var series = -1
            if kind == "Plain":
                series = self.session.builder.input.pattern.time_series
            elif kind == "UniformExcitation":
                ref excitations = self.session.builder.input.pattern.excitations
                series = excitations[len(excitations) - 1].accel
            self.patterns[tag] = LoadPattern(
                series, self.completed_steps, kind == "UniformExcitation", None
            )
        elif command == "remove" and args.word(1) == "loadPattern":
            var tag = args.integer(2)
            if tag in self.patterns:
                _ = self.patterns.pop(tag)
        return reply^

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

    def add_truss(mut self, args: ValueArgs) raises -> Reply:
        var n = args.count()
        var rayleigh = False
        expect((n - 7) % 2 == 0, "truss option expects a value")
        for i in range(7, n, 2):
            var option = args.word(i)
            require(option == "-doRayleigh", "truss option " + option)
            rayleigh = args.integer(i + 1) != 0
        var base: List[CommandValue] = []
        for i in range(7):
            base.append(args.values[i].copy())
        var reply = self.session.dispatch("element", ValueArgs(base^))
        ref elements = self.session.builder.input.elements
        elements[len(elements) - 1].do_rayleigh = rayleigh
        return reply^

    def node_query(self, command: String, args: ValueArgs) raises -> Reply:
        var n = args.count()
        ref builder = self.session.builder
        if n == 1 and command == "getNDM":
            return Reply(List[Int](length=1, fill=builder.dimension))
        if n == 1 and command == "getNDF":
            return Reply(List[Int](length=1, fill=builder.dofs))
        var tag = args.integer(1)
        expect(tag in builder.nodes, "unknown node " + String(tag))
        var node = builder.nodes[tag]
        var dimension = 3 if node.has_z else builder.dimension
        if command == "getNDM":
            return Reply(List[Int](length=1, fill=dimension))
        if command == "getNDF":
            return Reply(List[Int](length=1, fill=node.ndf))
        var values: List[Float64] = []
        var component = 0
        if command == "nodeCoord":
            values = [node.x, node.y, node.z]
            values.resize(dimension, 0.0)
            if n > 2:
                var axis = args.token(2).lower()
                if axis == "x":
                    component = 1
                elif axis == "y":
                    component = 2
                elif axis == "z":
                    component = 3
                else:
                    component = args.integer(2)
        else:
            values.resize(node.ndf, 0.0)
            for mass in builder.input.masses:
                if mass.node == tag:
                    values[mass.dof - 1] = mass.value
            component = optional_integer(args, n, 2, 0)
        expect(component <= len(values), command + " component out of range")
        return numeric_reply(
            values, component - 1 if component > 0 else 0, len(values), component > 0
        )

    def element_nodes(self, tag: Int) -> List[Int]:
        for element in self.session.builder.input.elements:
            if element.id == tag:
                var nodes: List[Int] = [
                    element.node_1,
                    element.node_2,
                    element.node_3,
                    element.node_4,
                ]
                nodes.resize(min(element.node_count, 4), 0)
                if element.solid_extra_nodes:
                    for node in element.solid_extra_nodes.unsafe_value():
                        nodes.append(node)
                else:
                    for i in range(element.node_count - 4):
                        nodes.append(element.extra_nodes[i])
                return nodes^
        return []

    def element_query(self, command: String, args: ValueArgs) raises -> Reply:
        if command == "eleNodes":
            return Reply(self.element_nodes(args.integer(1)))
        if command == "getNumElements":
            return Reply(List[Int](length=1, fill=len(self.session.builder.input.elements)))
        var tags: List[Int] = []
        for element in self.session.builder.input.elements:
            tags.append(element.id)
        sort(tags)
        return Reply(tags^)

    def element_response(mut self, args: ValueArgs) raises -> Reply:
        var tag = args.integer(1)
        var kind = args.word(2)
        if kind in ["material", "-material"]:
            return self.material_response(tag, args)
        if kind == "nodeTags":
            var tags = self.element_nodes(tag)
            var values: List[Float64] = []
            for node in tags:
                values.append(Float64(node))
            return Reply(values^)
        if (
            kind in ["localForce", "localForces"]
            and self.session.opened
            and tag in self.session.elements
        ):
            return Reply(self.session.solver.element_response(tag, "element_loaded_local_force"))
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
        else:
            return Reply(List[Float64]())
        for element in self.session.builder.input.elements:
            if element.id != tag:
                continue
            if (element.type in ["truss", "corotTruss"] and material == 1) or (
                element.type == "zeroLength"
                and args.count() >= 5
                and 1 <= material <= element.material_count
            ):
                if self.session.opened:
                    return Reply(self.session.solver.element_response(tag, kind, material))
                if kind != "material_tangent":
                    return Reply(
                        List[Float64](length=2 if kind == "material_stress_strain" else 1, fill=0.0)
                    )
                raise Error("unsupported in strut: material tangent before analyze")
            break
        return Reply(List[Float64]())
