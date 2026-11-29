def adapt_static_increment(
    previous: Float64,
    desired_updates: Int,
    previous_updates: Int,
    minimum: Float64,
    maximum: Float64,
) -> Float64:
    var factor = Float64(desired_updates) / Float64(previous_updates)
    var increment = previous * factor
    if increment < minimum:
        return minimum
    if increment > maximum:
        return maximum
    return increment
