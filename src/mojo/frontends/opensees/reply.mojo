from std.utils import Variant


@fieldwise_init
struct EmptyReply(TrivialRegisterPassable):
    # Explicit empty results replace any result produced by a host callback.
    var clear: Bool


@fieldwise_init
struct ModalDictionary(Movable):
    var entries: List[Tuple[String, List[Float64]]]


@fieldwise_init
struct Reply(Movable):
    var value: Variant[
        EmptyReply, Int, Float64, String, List[Float64], List[Int], List[String], ModalDictionary
    ]

    def __init__(out self, *, clear: Bool = False):
        self.value = EmptyReply(clear)

    def __init__(out self, var value: ModalDictionary):
        self.value = value^

    def __init__(out self, value: Int):
        self.value = value

    def __init__(out self, value: Float64):
        self.value = value

    def __init__(out self, var value: String):
        self.value = value^

    def __init__(out self, var value: List[Float64]):
        self.value = value^

    def __init__(out self, var value: List[Int]):
        self.value = value^

    def __init__(out self, var value: List[String]):
        self.value = value^


def numeric_reply(values: List[Float64], start: Int, count: Int, scalar: Bool) -> Reply:
    if scalar:
        return Reply(values[start])
    var selected: List[Float64] = []
    for i in range(count):
        selected.append(values[start + i])
    return Reply(selected^)
