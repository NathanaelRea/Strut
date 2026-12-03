from frontends.opensees.args import expect
from frontends.opensees.commands.random_variables import (
    ReliabilityTransformation,
    RandomVariable,
    exp,
)
from frontends.opensees.commands.fosm import _format
from frontends.opensees.commands.log_file import write_diagnostic
from .arguments import Raw, TclArgs, eval, result, result_string


def _add_tag(mut slots: List[Optional[Int]], tag: Int):
    if 0 <= tag < len(slots) and not slots[tag]:
        slots[tag] = tag
        return
    for i in range(len(slots)):
        if not slots[i]:
            slots[i] = tag
            return


struct Cutsets:
    var components: Dict[Int, List[Int]]
    var slots: List[Optional[Int]]
    var insertion_order: List[Int]

    def __init__(out self):
        self.components = {}
        self.slots = List[Optional[Int]](length=256, fill=None)
        self.insertion_order = []

    def apply(
        mut self,
        interp: Raw,
        command: String,
        args: TclArgs,
        transformation: ReliabilityTransformation,
    ) raises:
        if command != "getCutsetTags":
            expect(args.count() >= 2, command + " expects a tag")
        var text = String()
        if command == "cutset":
            var tag = args.integer(1)
            expect(tag not in self.components, "duplicate cutset")
            var entries: List[Int] = []
            for i in range(2, args.count()):
                var entry = args.integer(i)
                expect(abs(entry) in transformation.limit_states, "unknown limit state function")
                entries.append(entry)
            if len(self.components) == len(self.slots):
                var grown = List[Optional[Int]](length=2 * len(self.slots), fill=None)
                for slot in self.slots:
                    if slot:
                        _add_tag(grown, slot.value())
                self.slots = grown^
            _add_tag(self.slots, tag)
            self.components[tag] = entries^
            self.insertion_order.append(tag)
        elif command == "getCutsetTags":
            for slot in self.slots:
                if slot:
                    text += String(slot.value(), " ")
        else:
            var tag = args.integer(1)
            expect(tag in self.components, "unknown cutset")
            for entry in self.components[tag]:
                text += String(entry, " ")
        result(interp, text)

    def remove(mut self, args: TclArgs) raises:
        expect(args.count() >= 3, "remove cutset expects a tag")
        var tag = args.integer(2)
        if tag in self.components:
            _ = self.components.pop(tag)
            for i in range(len(self.insertion_order)):
                if self.insertion_order[i] == tag:
                    _ = self.insertion_order.pop(i)
                    break
            for i in range(len(self.slots)):
                if self.slots[i] and self.slots[i].value() == tag:
                    self.slots[i] = None
                    break


def correlate_tcl_group(interp: Raw, command: String, args: TclArgs) raises:
    var structured = command == "correlationStructure"
    var offset = 1 if structured else 0
    expect(args.count() >= 4 + offset, command + " expects variable bounds and a coefficient")
    var kind = args.word(1) if structured else ""
    var first = args.integer(1 + offset)
    var last = args.integer(2 + offset)
    var parameter = args.number(3 + offset)
    if kind == "vectorProduct":
        raise Error("correlationStructure vectorProduct cannot read correlationVector.txt")
    expect(
        not structured or kind in ["homogeneous1", "homogeneous2", "homogeneous3", "homogeneous4"],
        "unknown correlation structure",
    )
    for i in range(first, last + 1):
        for j in range(i + 1, last + 1):
            var distance = Float64(j - i)
            var value = parameter
            if kind == "homogeneous1":
                value = exp(-distance / parameter)
            elif kind == "homogeneous2":
                var scaled = distance / parameter
                value = exp(-scaled * scaled)
            elif kind == "homogeneous3":
                value = 1.0 / (parameter * distance * distance)
            elif kind == "homogeneous4":
                if distance >= parameter:
                    continue
                value = 1.0 - distance / parameter
            # The reference evaluates the Tcl correlate command with five decimal places.
            _ = eval(interp, String("correlate ", i, " ", j, " ", _format(value, "%.5f", 0)))


def _print_rv(tag: Int, rv: RandomVariable) raises -> String:
    var name = String(rv.kind[byte=:1]).upper() + String(rv.kind[byte=1:])
    var row = String(name, " RV #", tag, "\n")
    var a = _format(rv.a, "%.6g", 0)
    var b = _format(rv.b, "%.6g", 0)
    if rv.kind == "normal":
        return String("Normal RV # ", tag, "\n\tmean = ", a, "\n\tst.dev. = ", b, "\n")
    if rv.kind == "beta":
        return row + String(
            "\ta = ",
            a,
            ", b = ",
            b,
            "\n\tq = ",
            _format(rv.beta_shape[0], "%.6g", 0),
            ", r = ",
            _format(rv.beta_shape[1], "%.6g", 0),
            "\n",
        )
    if rv.kind == "type3SmallestValue":
        return row + String(
            "\tepsilon = ",
            _format(rv.location, "%.6g", 0),
            "\n\tu = ",
            _format(rv.a + rv.location, "%.6g", 0),
            "\n\tk = ",
            b,
            "\n",
        )
    var labels = Dict[String, Tuple[String, String]]()
    labels["chiSquare"] = ("nu", "")
    labels["exponential"] = ("lambda", "")
    labels["gamma"] = ("k", "lambda")
    labels["gumbel"] = ("u", "alpha")
    labels["laplace"] = ("alpha", "beta")
    labels["lognormal"] = ("lambda", "zeta")
    labels["pareto"] = ("k", "u")
    labels["rayleigh"] = ("u", "")
    labels["shiftedExponential"] = ("lambda", "x0")
    labels["shiftedRayleigh"] = ("u", "x0")
    labels["type1LargestValue"] = ("u", "alpha")
    labels["type1SmallestValue"] = ("u", "alpha")
    labels["type2LargestValue"] = ("u", "k")
    labels["uniform"] = ("a", "b")
    labels["weibull"] = ("u", "k")
    if rv.kind not in labels:
        return row^
    var (first, second) = labels[rv.kind]
    row += String("\t", first, " = ", a, "\n")
    if second != "":
        row += String("\t", second, " = ", b, "\n")
    return row^


def _ordered_slots(tags: List[Optional[Int]]) -> List[Optional[Int]]:
    var size = 256
    while size < len(tags):
        size *= 2
    var slots = List[Optional[Int]](length=size, fill=None)
    for tag in tags:
        if tag:
            _add_tag(slots, tag.value())
    return slots^


def print_reliability(
    variables: Dict[Int, RandomVariable], transformation: ReliabilityTransformation, verbose: Bool
) raises:
    var text = String(
        "Current Reliability Domain Information\n", len(variables), " random variables\n"
    )
    if verbose:
        var tags = List[Optional[Int]](length=len(variables), fill=None)
        for tag in variables.keys():
            tags[variables[tag].index] = tag
        for slot in _ordered_slots(tags):
            if slot:
                var tag = slot.value()
                text += _print_rv(tag, variables[tag])
    text += String(len(transformation.correlations), " correlation coefficients\n")
    if verbose:
        for i in range(len(transformation.correlations)):
            ref correlation = transformation.correlations[i]
            text += String(
                "Correlation Coefficient, tag: ",
                i + 1,
                "\n\ttag, RV i: ",
                correlation.first,
                "\n\ttag, RV j: ",
                correlation.second,
                "\n\tcorrelation: ",
                _format(correlation.coefficient, "%.6g", 0),
                "\n",
            )
    text += String(len(transformation.limit_states), " limit state functions\n")
    if verbose:
        var tags = List[Optional[Int]](length=len(transformation.limit_states), fill=None)
        for tag in transformation.limit_states.keys():
            tags[transformation.limit_states[tag].index] = tag
        for slot in _ordered_slots(tags):
            if slot:
                var tag = slot.value()
                text += String(
                    "Limit State Function #",
                    tag,
                    "\nExpression: ",
                    transformation.limit_states[tag].expression,
                    "\n\n",
                )
    write_diagnostic(text)
