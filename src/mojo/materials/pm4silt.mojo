from std.math import exp, log, pow


@fieldwise_init
struct PM4SiltProperties(ImplicitlyCopyable, Movable):
    var strength: Float64
    var strength_ratio: Float64
    var strength_factor: Float64
    var pressure_exponent: Float64
    var compression_index: Float64
    var loose_bounding_exponent: Float64
    var maximum_ru: Float64
    var reconsolidation: Float64
    var critical_void_ratio: Float64
    var critical_pressure: Float64
    var bounding_constant: Float64

    def state_parameter(
        self, void_ratio: Float64, pressure: Float64, atmosphere: Float64
    ) -> Float64:
        return (
            void_ratio
            - self.critical_void_ratio
            + self.compression_index * log(101.3 * pressure / (atmosphere * self.strength_factor))
        )

    def surface_ratios(
        self,
        state: Float64,
        pressure: Float64,
        critical_ratio: Float64,
        dense_exponent: Float64,
        dilation_exponent: Float64,
    ) -> Tuple[Float64, Float64]:
        var bounding: Float64
        if state < 0.0:
            var c = self.bounding_constant
            bounding = critical_ratio * pow(
                (1.0 + c) / (pressure / self.critical_pressure + c), dense_exponent
            )
        else:
            bounding = critical_ratio * exp(
                -self.loose_bounding_exponent * state / self.compression_index
            )
        var dilation = min(
            1.4142136, critical_ratio * exp(dilation_exponent * state / self.compression_index)
        )
        return (bounding, dilation)
