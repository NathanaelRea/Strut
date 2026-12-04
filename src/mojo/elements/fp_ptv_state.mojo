from std.collections import List


@fieldwise_init
struct FPPTVParameters(ImplicitlyCopyable, Movable):
    var mu: Float64
    var pressure: Bool
    var reference_pressure: Float64
    var thermal: Bool
    var diffusivity: Float64
    var conductivity: Float64
    var velocity: Bool
    var rate: Float64
    var contact_radius: Float64
    var unit: Int


struct FPPTVHistory(Copyable, Movable):
    var time: List[Float64]
    var flux: List[Float64]
    var last_shear: SIMD[DType.float64, 2]
    var sample_count: Int
    var has_update: Bool
    var temperature: Float64
    var factors: SIMD[DType.float64, 4]
    var friction: Float64
    var heat_flux: Float64

    def __init__(out self, mu: Float64):
        self.time = []
        self.flux = []
        self.last_shear = SIMD[DType.float64, 2](0.0)
        self.sample_count = 0
        self.has_update = False
        self.temperature = 0.0
        self.factors = SIMD[DType.float64, 4](1.0)
        self.friction = mu
        self.heat_flux = 0.0


def fp_ptv_response_name(response: String) -> String:
    if response in ["Temperature", "temperature", "Temp", "temp"]:
        return "temperature"
    if response in ["MuFactors", "mufactors", "mufactor", "FrictionFactors"]:
        return "factors"
    if response in ["MuAdj", "muadj", "MuAdjusted", "muadjusted"]:
        return "mu"
    if response in ["HeatFlux", "heatflux", "heatFlux", "Heatflux"]:
        return "heatFlux"
    return ""


def fp_ptv_response(history: FPPTVHistory, response: String) -> List[Float64]:
    if response == "temperature":
        return [history.temperature]
    if response == "factors":
        if history.has_update:
            return [history.factors[0], history.factors[1], history.factors[2]]
        return [0.0, 0.0, 0.0]
    if response == "mu":
        return [history.friction if history.has_update else 0.0]
    return [history.heat_flux]
