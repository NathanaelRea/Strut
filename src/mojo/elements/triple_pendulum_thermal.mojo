from std.ffi import external_call
from std.math import exp, pow, sqrt

comptime SurfaceValues = Array[Float64, 3]
comptime SurfaceMotion = Array[Array[Float64, 2], 3]


@fieldwise_init
struct SlidingSurfaceParameters(Copyable, Movable):
    var pressure_dependent: Bool
    var temperature_dependent: Bool
    var velocity_dependent: Bool
    var half_space: Bool
    var diameters: SurfaceValues
    var thickness: SurfaceValues
    var reference_pressure: SurfaceValues
    var diffusivity: Float64
    var conductivity: Float64
    var ambient: Float64
    var rate: Float64
    var temperature_model: Float64
    var units: Int


def initial_factor(p: SlidingSurfaceParameters) -> Float64:
    var factor = 0.5 if p.velocity_dependent else 1.0
    if p.temperature_dependent:
        factor *= 0.789 * (external_call["pow", Float64](Float64(0.7), p.ambient / 50.0) + 0.4)
    return factor


def _finite_kernel(
    p: SlidingSurfaceParameters, thickness: Float64, depth: Float64, tau: Float64
) -> Float64:
    # Keep both terms of the finite-slab heat kernel. Their erfc terms
    # cancel analytically but affect the friction history in finite precision.
    var root = sqrt(p.diffusivity * tau)
    var decay = external_call["pow", Float64](tau, Float64(-1.5))
    var scale = 2.0 * root
    var inv_pi = 1.0 / sqrt(3.14159)
    var total = 0.0
    for n in range(101):
        var z1 = 2.0 * Float64(n) * thickness + depth
        var z2 = 2.0 * Float64(n + 1) * thickness - depth
        var c1 = external_call["erfc", Float64](z1 / scale)
        var c2 = external_call["erfc", Float64](z2 / scale)
        var e1 = external_call["exp", Float64](-z1 / scale * z1 / scale)
        var e2 = external_call["exp", Float64](-z2 / scale * z2 / scale)
        var previous = total
        total += sqrt(p.diffusivity) / (p.conductivity * sqrt(tau)) * (
            inv_pi * e1 - z1 / scale * c1 + inv_pi * e2 - z2 / scale * c2
        ) + scale / p.conductivity * (
            c1 * z1 / (4.0 * sqrt(p.diffusivity)) * decay
            + c2 * z2 / (4.0 * sqrt(p.diffusivity)) * decay
        )
        if previous > 0.0 and (total - previous) / previous * 100.0 <= 0.1:
            break
        if total == 0.0:
            break
    return total


@fieldwise_init
struct ThermalKernel(Copyable, Movable):
    var surface: Float64
    var depth: Float64


struct SlidingSurfaceHistory(Copyable, Movable):
    var time: List[Float64]
    var flux: List[SurfaceValues]
    var kernels: Array[List[ThermalKernel], 3]
    var temperature: SurfaceValues
    var depth_temperature: SurfaceValues
    var coefficient: SurfaceValues
    var previous_coefficient: SurfaceValues
    var old_coefficient: SurfaceValues
    var motion_scale: SurfaceValues
    var position: SurfaceMotion
    var position_trial: SurfaceMotion
    var oldest_position: SurfaceMotion
    var velocity: SurfaceValues
    var velocity_components: SurfaceMotion
    var factors: Array[SurfaceValues, 3]
    var trial_dt: Float64
    var outer_velocity_updated: Bool

    def __init__(out self):
        self.time = []
        self.flux = []
        self.kernels = [List[ThermalKernel](), List[ThermalKernel](), List[ThermalKernel]()]
        self.temperature = SurfaceValues(fill=0.0)
        self.depth_temperature = SurfaceValues(fill=0.0)
        self.coefficient = SurfaceValues(fill=0.0)
        self.previous_coefficient = SurfaceValues(fill=0.0)
        self.old_coefficient = SurfaceValues(fill=0.0)
        self.motion_scale = SurfaceValues(fill=1.0)
        self.position = SurfaceMotion(fill=[0.0, 0.0])
        self.position_trial = self.position.copy()
        self.oldest_position = self.position.copy()
        self.velocity = SurfaceValues(fill=0.0)
        self.velocity_components = self.position.copy()
        self.factors = Array[SurfaceValues, 3](fill=SurfaceValues(fill=1.0))
        self.trial_dt = 0.0
        self.outer_velocity_updated = False

    def commit(mut self):
        for i in range(3):
            if self.trial_dt != 0.0 and (i == 0 or self.outer_velocity_updated):
                var dx = self.position_trial[i][0] - self.oldest_position[i][0]
                var dy = self.position_trial[i][1] - self.oldest_position[i][1]
                # The three-point difference acts on segment motion before
                # the radii convert it to sliding-surface motion.
                var rate = 1.0 / (2.0 * self.trial_dt)
                var vx = dx * rate
                var vy = dy * rate
                self.velocity_components[i] = [vx * self.motion_scale[i], vy * self.motion_scale[i]]
                self.velocity[i] = self.motion_scale[i] * sqrt(vx * vx + vy * vy)
        self.oldest_position = self.position.copy()
        self.position = self.position_trial.copy()
        self.old_coefficient = self.previous_coefficient.copy()
        self.previous_coefficient = self.coefficient.copy()

    def update(
        mut self,
        p: SlidingSurfaceParameters,
        normal: Float64,
        time: Float64,
        reference: SurfaceValues,
    ):
        var n = len(self.time)
        if n and time < self.time[n - 1]:
            # OpenSees rewrites the first time sample on a rewind and resets
            # the factors. The first stored flux remains in the convolution.
            self.time.resize(1, time)
            self.time[0] = time
            self.flux.resize(1, SurfaceValues(fill=0.0))
            for i in range(3):
                self.kernels[i].clear()
            self.factors = Array[SurfaceValues, 3](fill=SurfaceValues(fill=1.0))
            self.coefficient = reference.copy()
            return
        if n == 0:
            self.coefficient = reference.copy()
            self.temperature = SurfaceValues(fill=p.ambient)
            self.depth_temperature = SurfaceValues(fill=p.ambient)
        if time <= (self.time[n - 1] if n else 0.0):
            return
        self.time.append(time)
        self.flux.append(SurfaceValues(fill=0.0))
        var dt = self.time[n] - (self.time[n - 1] if n else 0.0)
        var pressure_units: Array[Float64, 8] = [
            1e-6,
            0.001,
            1.0,
            1000.0,
            0.006894,
            6.894,
            0.00004788,
            0.04788,
        ]
        var velocity_units: Array[Float64, 8] = [
            1.0,
            1.0,
            0.001,
            0.001,
            0.0254,
            0.0254,
            0.3048,
            0.3048,
        ]
        for i in range(3):
            var radius = p.diameters[i] / 2.0
            var pressure = normal / (3.14159 * (radius * radius))
            var movement = self.motion_scale[i] * sqrt(
                self.position[i][0] ** 2 + self.position[i][1] ** 2
            )
            if movement < radius * sqrt(22.0 / 28.0):
                self.flux[n][i] = self.old_coefficient[i] * pressure * self.velocity[i]
            var surface = 0.0
            var depth = 0.0
            if n > 1 and movement > 1e-11:
                var half_space = i == 0 or p.half_space
                var thickness = p.thickness[i]
                ref kernels = self.kernels[i]
                # The convolution uses stored absolute times as tau. Only
                # the current step width and the flux index change each step.
                for j in range(len(kernels), n + 1):
                    var tau = self.time[j]
                    if tau <= 0.0:
                        kernels.append(ThermalKernel(0.0, 0.0))
                        continue
                    if half_space:
                        kernels.append(
                            ThermalKernel(
                                p.conductivity * sqrt(tau),
                                exp(-(thickness**2) / (4.0 * p.diffusivity * tau)),
                            )
                        )
                    else:
                        kernels.append(
                            ThermalKernel(
                                _finite_kernel(p, thickness, 0.0, tau),
                                _finite_kernel(p, thickness, thickness, tau),
                            )
                        )
                for j in range(n + 1):
                    if self.time[j] <= 0.0:
                        continue
                    ref kernel = kernels[j]
                    var flux = self.flux[n - j][i]
                    if half_space:
                        var increment = (
                            sqrt(p.diffusivity * 7.0 / 22.0) * flux * dt / kernel.surface
                        )
                        surface += increment
                        depth += increment * kernel.depth
                    else:
                        surface += flux * kernel.surface * dt
                        depth += flux * kernel.depth * dt
            surface += p.ambient
            self.temperature[i] = surface
            self.depth_temperature[i] = p.ambient + depth
            if p.pressure_dependent:
                self.factors[0][i] = pow(
                    0.7, 0.02 * pressure_units[p.units - 1] * (pressure - p.reference_pressure[i])
                )
            if p.velocity_dependent:
                self.factors[2][i] = 1.0 - 0.5 * external_call["exp", Float64](
                    -p.rate * velocity_units[p.units - 1] * self.velocity[i]
                )
            if p.temperature_dependent:
                if p.temperature_model == 1.0:
                    self.factors[1][i] = 0.789 * (
                        external_call["pow", Float64](Float64(0.7), surface / 50.0) + 0.4
                    )
                elif p.temperature_model == 2.0:
                    self.factors[1][i] = 0.9696 * pow(0.7, surface * 0.0289) + 0.2099
                elif p.temperature_model == 3.0:
                    self.factors[1][i] = 0.8383 * pow(0.7, surface * 0.00851) + 0.2099
            self.coefficient[i] = (
                reference[i] * self.factors[0][i] * self.factors[1][i] * self.factors[2][i]
            )

    def response(self, kind: String) -> List[Float64]:
        var values: List[Float64] = []
        if kind == "compDisplacement":
            for component in range(2):
                for i in range(3):
                    values.append(self.position_trial[i][component] * self.motion_scale[i])
            for component in range(2):
                for i in range(3):
                    values.append(self.velocity_components[i][component])
        else:
            for temperature in self.temperature:
                values.append(temperature)
            values.append(self.depth_temperature[1])
            values.append(self.depth_temperature[2])
            for mu in self.coefficient:
                values.append(mu)
            for i in range(3):
                values.append(self.flux[len(self.flux) - 1][i] if len(self.flux) else 0.0)
            for group in range(3):
                for i in range(3):
                    values.append(self.factors[group][i])
        return values^


def sliding_response_name(kind: String) -> String:
    if kind in ["compDeformation", "compDeformations", "compDisplacement", "compDisplacements"]:
        return "compDisplacement"
    if kind in ["param", "Param", "parameters", "Parameters"]:
        return "parameters"
    return ""
