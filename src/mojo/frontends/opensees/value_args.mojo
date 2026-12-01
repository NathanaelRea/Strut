from std.utils import Variant
from .args import CommandArgs, expect


@fieldwise_init
struct CommandValue(Copyable):
    var value: Variant[Int, Float64, String, List[Self]]

    def __copy__(self) -> Self:
        return Self(self.value.copy())

    def __deinit__(deinit self):
        pass

    def __init__(out self, value: Int):
        self.value = value

    def __init__(out self, value: Float64):
        self.value = value

    def __init__(out self, var value: String):
        self.value = value^

    def __init__(out self, var value: List[Self]):
        self.value = value^


struct ValueArgs(CommandArgs, Copyable):
    """Owned arguments for a body-free command. Put its name at index zero.

    OpenSees SRC/interpreter/PythonModule.cpp getInt calls PyLong_AsLong and
    stores into C int. CPython rejects floats there, even integral ones.
    getDouble uses PyFloat_AsDouble on an int, float or bool. Neither numeric
    reader accepts strings. A Python bridge can pass bools as Int(0) or Int(1)
    and should reject Python integers outside the host Int range before boxing.
    getString accepts Unicode and trims surrounding C whitespace. getDoubleList
    accepts lists and tuples, represented here by the same nested value type.
    """

    var values: List[CommandValue]

    def __init__(out self, var values: List[CommandValue]):
        self.values = values^

    def count(self) -> Int:
        return len(self.values)

    def word(self, i: Int) raises -> String:
        expect(0 <= i < self.count(), "missing string argument")
        ref value = self.values[i].value
        expect(value.isa[String](), "expected a string argument")
        return String(value[String].strip())

    def token(self, i: Int) -> String:
        if 0 <= i < self.count():
            ref value = self.values[i].value
            if value.isa[String]():
                return String(value[String].strip())
            if value.isa[Int]():
                return String(value[Int])
            if value.isa[Float64]():
                return String(value[Float64])
        return ""

    def integer(self, i: Int) raises -> Int:
        expect(0 <= i < self.count(), "missing integer argument")
        ref value = self.values[i].value
        expect(value.isa[Int](), "expected an integer argument")
        return Int(Int32(value[Int]))

    def number(self, i: Int) raises -> Float64:
        expect(0 <= i < self.count(), "missing numeric argument")
        ref value = self.values[i].value
        if value.isa[Int]():
            return Float64(value[Int])
        expect(value.isa[Float64](), "expected a numeric argument")
        return value[Float64]

    def list(self, i: Int) raises -> Self:
        expect(0 <= i < self.count(), "missing list argument")
        ref value = self.values[i].value
        expect(value.isa[List[CommandValue]](), "expected a list argument")
        return Self(value[List[CommandValue]].copy())

    def list_or_scalar(self, i: Int) raises -> Self:
        expect(0 <= i < self.count(), "missing argument")
        if self.values[i].value.isa[List[CommandValue]]():
            return self.list(i)
        return Self([self.values[i].copy()])
