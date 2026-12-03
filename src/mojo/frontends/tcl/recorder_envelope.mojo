from frontends.opensees.args import expect


def envelope_rows(
    text: String,
    time_text: String,
    include_time: Bool,
    envelope_start: Int,
    envelope_reset: Optional[Int],
) raises -> List[List[Float64]]:
    var result = List[List[Float64]](length=3, fill=[])
    if text.strip() == "":
        return result^
    var lines = text.strip().split("\n")
    var start = envelope_start
    if envelope_reset and envelope_reset.value() < len(lines):
        start = envelope_reset.value()
    var times: List[Float64] = []
    if include_time:
        for token in time_text.split():
            times.append(Float64(token))
        expect(len(times) == len(lines), "inconsistent envelope sample times")
    for i in range(start, len(lines)):
        var fields = lines[i].split()
        for j in range(len(fields)):
            var value = Float64(fields[j])
            var column = 2 * j + 1 if include_time else j
            if i == start:
                for row in range(3):
                    if include_time:
                        result[row].append(times[i])
                    result[row].append(abs(value) if row == 2 else value)
                continue
            if value < result[0][column]:
                result[0][column] = value
                if include_time:
                    result[0][column - 1] = times[i]
            elif value > result[1][column]:
                result[1][column] = value
                if include_time:
                    result[1][column - 1] = times[i]
            if abs(value) > result[2][column]:
                result[2][column] = abs(value)
                if include_time:
                    result[2][column - 1] = times[i]
    return result^
