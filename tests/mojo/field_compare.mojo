"""Field-by-field comparison of two values of one struct type, for tests."""

from std.memory import bitcast


def collect_field_differences[
    T: AnyType
](a: T, b: T, prefix: String, mut differences: List[String]):
    """Append the name of every field that differs between `a` and `b`.

    Floats compare bit for bit, so -0.0 differs from 0.0. Lists compare by
    length and optionals by presence. Other structs are compared field by
    field.
    """
    comptime names = reflect[T].field_names()
    comptime types = reflect[T].field_types()
    comptime for index in range(reflect[T].field_count()):
        comptime FieldType = types[index]
        var name = prefix + String(materialize[names[index]]())
        ref x = reflect[T].field_ref[index](a)
        ref y = reflect[T].field_ref[index](b)
        comptime if reflect[FieldType].name() == reflect[Float64].name():
            if bitcast[DType.uint64](rebind[Float64](x)) != bitcast[DType.uint64](
                rebind[Float64](y)
            ):
                differences.append(name)
        elif reflect[FieldType].name() == reflect[Int].name():
            if rebind[Int](x) != rebind[Int](y):
                differences.append(name)
        elif reflect[FieldType].name() == reflect[Bool].name():
            if rebind[Bool](x) != rebind[Bool](y):
                differences.append(name)
        elif conforms_to(FieldType, Sized):
            if len(x) != len(y):
                differences.append(name)
        elif conforms_to(FieldType, Boolable):
            if Bool(x) != Bool(y):
                differences.append(name)
        else:
            collect_field_differences(x, y, name + ".", differences)


def field_differences[T: AnyType](a: T, b: T) -> List[String]:
    var differences = List[String]()
    collect_field_differences(a, b, "", differences)
    return differences^


def assert_no_field_differences[T: AnyType](a: T, b: T, label: String) raises:
    var differences = field_differences(a, b)
    if len(differences) != 0:
        var message = label + ": fields differ:"
        for name in differences:
            message += " " + name
        raise Error(message)
