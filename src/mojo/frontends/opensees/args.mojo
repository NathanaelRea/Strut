from std.ffi import c_int, external_call


trait CommandArgs(Copyable & Deinitable):
    """Argument view with OpenSees command positions. Index 0 is the command name."""

    def count(self) -> Int:
        ...

    def word(self, i: Int) raises -> String:
        ...

    # Inspect the spelling of a possible option. This can also land on a
    # numeric argument. Use word() for required strings.
    def token(self, i: Int) -> String:
        ...

    def integer(self, i: Int) raises -> Int:
        ...

    def number(self, i: Int) raises -> Float64:
        ...

    def list(self, i: Int) raises -> Self:
        ...

    # A few existing element grammars accept a scalar or an explicit list.
    def list_or_scalar(self, i: Int) raises -> Self:
        return self.list(i)

    # Some existing command grammars parse text directly rather than using the
    # interpreter's numeric converter. Tcl overrides these for those positions.
    def integer_token(self, i: Int) raises -> Int:
        return self.integer(i)

    def number_token(self, i: Int) raises -> Float64:
        return self.number(i)


def require(supported: Bool, form: String = "arguments or command order") raises:
    if not supported:
        raise Error("unsupported " + form)


def expect(valid: Bool, usage: String) raises:
    if not valid:
        raise Error(usage)


def flag[A: CommandArgs](a: A, count: Int, index: Int, name: String) -> Bool:
    return index < count and a.token(index) == name


def doubles[A: CommandArgs](a: A, start: Int, stop: Int) raises -> List[Float64]:
    var values: List[Float64] = []
    for index in range(start, stop):
        values.append(a.number(index))
    return values^


def integers[A: CommandArgs](a: A, start: Int, stop: Int) raises -> List[Int]:
    var values: List[Int] = []
    for index in range(start, stop):
        values.append(a.integer(index))
    return values^


def element_response_index[A: CommandArgs](args: A, position: Int) -> Int:
    # Element::setResponse and element parameter selectors receive char**,
    # including when OpenSeesPy supplies a number or a numeric string.
    var token = args.token(position)
    return Int(external_call["atoi", c_int](token.as_c_string_span().ptr()))


def element_response_coordinate[A: CommandArgs](args: A, position: Int) -> Float64:
    var token = args.token(position)
    return external_call["atof", Float64](token.as_c_string_span().ptr())


def optional_integer[A: CommandArgs](a: A, count: Int, index: Int, default: Int) raises -> Int:
    return a.integer(index) if index < count else default


def optional_number[
    A: CommandArgs
](a: A, count: Int, index: Int, default: Float64) raises -> Float64:
    return a.number(index) if index < count else default


def number_option[A: CommandArgs](a: A, count: Int, index: Int, name: String) raises -> Float64:
    expect(flag(a, count, index, name) and index + 1 < count, name + " expects a numeric value")
    return a.number(index + 1)


def list_words[A: CommandArgs](a: A, index: Int) raises -> List[String]:
    var items = a.list(index)
    var values: List[String] = []
    for i in range(items.count()):
        values.append(items.word(i))
    return values^
