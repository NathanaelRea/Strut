"""Build-time CPU settings for the optional local native solver."""

from std.sys.defines import get_defined_int


comptime NATIVE_CPU_TUNING = get_defined_int["STRUT_NATIVE", 0]() == 1


@always_inline
def native_hint[name: StaticString, lower: Int, upper: Int, fallback: Int]() -> Int:
    comptime value = get_defined_int[name, fallback]()
    comptime if lower <= value <= upper:
        return value
    else:
        return fallback
