from std.math import sqrt
from std.memory import ArcPointer
from sections.nd_fiber import NDSectionResponse, SectionMatrix, SectionVector

comptime _Point = SIMD[DType.float64, 2]
comptime _Plastic = SIMD[DType.float64, 4]


@fieldwise_init
struct PlasticStiffnessPoint(ImplicitlyCopyable):
    var strain: Float64
    var stiffness: Float64


@fieldwise_init
struct OrbisonEvolution(ImplicitlyCopyable):
    var scale: _Point
    var minimum: Float64
    var hardening_x: Optional[ArcPointer[List[PlasticStiffnessPoint]]]
    var hardening_y: Optional[ArcPointer[List[PlasticStiffnessPoint]]]


@fieldwise_init
struct OrbisonSurface(ImplicitlyCopyable):
    var capacity: _Point
    var evolution: OrbisonEvolution


@fieldwise_init
struct OrbisonSection(ImplicitlyCopyable):
    var surface: OrbisonSurface
    var ea: Float64
    var ei: Float64
    var max_plastic_rotation: Float64
    var reduced_tangent: Bool

    def initial_tangent(self) -> SectionMatrix:
        var tangent = SectionMatrix(fill=0.0)
        tangent[0] = self.ea
        tangent[7] = self.ei
        return tangent^


def _norm(point: _Point) -> Float64:
    return sqrt(point[0] * point[0] + point[1] * point[1])


def _surface_drift(point: _Point) -> Float64:
    var x2 = point[0] * point[0]
    var y2 = point[1] * point[1]
    return 1.15 * y2 - 0.15 * y2 * y2 * y2 + x2 + 3.67 * y2 * x2 - 1.0


def _radial_segment_root(inner: _Point, step: _Point) -> Float64:
    var low = 0.0
    var high = 1.0
    var f_low = _surface_drift(inner)
    var f_high = _surface_drift(inner + step)
    for _ in range(1000):
        var result = high - f_high * (low - high) / (f_low - f_high)
        var drift = _surface_drift(inner + result * step)
        if abs(drift) <= 1.0e-7:
            return result
        if drift < 0.0:
            low = result
            f_low = drift
        else:
            high = result
            f_high = drift
    return 1.0


def _drift(point: _Point) -> Float64:
    # The inner polygon is the diamond with extent 1 - offset = .99.
    # Beyond it, OpenSees checks for the first radial intersection.
    var extent = abs(point[0]) + abs(point[1])
    if extent < 0.99:
        return _surface_drift(point)
    var radius = _norm(point)
    var step = (0.022 / radius) * point
    var inner = (0.99 / extent) * point
    for _ in range(101):
        if radius < _norm(inner):
            return _surface_drift(point)
        if _surface_drift(inner + step) > 0.0:
            return radius - _norm(inner + _radial_segment_root(inner, step) * step)
        inner += step
    return _surface_drift(point)


def _location(drift: Float64) -> Int:
    if drift <= -1.0e-7:
        return -1
    return 1 if drift > 1.0e-5 else 0


def _intersect(var inside: _Point, outside: _Point) -> _Point:
    if abs(outside[1]) > 1.0:
        inside = _Point(0.0)
    var low = 0.0
    var high = 1.0
    var f_low = _drift(inside)
    var f_high = _drift(outside)
    if f_low > 0.0:
        return inside
    if f_high < 0.0:
        return outside if abs(f_high) < 1.0e-7 else inside
    var step = outside - inside
    for _ in range(1000):
        var t = high - f_high * (low - high) / (f_low - f_high)
        var point = inside + t * step
        var drift = _drift(point)
        if abs(drift) <= 1.0e-7:
            return point
        if drift < 0.0:
            low = t
            f_low = drift
        else:
            high = t
            f_high = drift
    return outside


def _gradient(point: _Point, capacity: _Point) -> _Point:
    var x = point[0]
    var y = point[1]
    var y2 = y * y
    return _Point(
        -(2.3 * y - 0.9 * y2 * y2 * y + 7.34 * x * x * y) / capacity[1],
        (2.0 * x + 7.34 * y2 * x) / capacity[0],
    )


def _local(force: _Point, capacity: _Point, scale: _Point, shift: _Point) -> _Point:
    return (_Point(force[1], -force[0]) / capacity - shift) / scale


def _section_force(point: _Point, capacity: _Point, scale: _Point, shift: _Point) -> _Point:
    var value = (point * scale + shift) * capacity
    return _Point(-value[1], value[0])


def _plastic_stiffness(
    curve: Optional[ArcPointer[List[PlasticStiffnessPoint]]], deformation: Float64
) -> Float64:
    if not curve:
        return 0.0
    ref points = curve.value()[]
    for i in range(1, len(points)):
        if deformation < points[i].strain:
            var fraction = (deformation - points[i - 1].strain) / (
                points[i].strain - points[i - 1].strain
            )
            return points[i - 1].stiffness + fraction * (
                points[i].stiffness - points[i - 1].stiffness
            )
    return points[len(points) - 1].stiffness


struct OrbisonSectionPoint(ImplicitlyCopyable):
    var committed_strain: _Point
    var committed_force: _Point
    var committed_local: _Point
    var committed_location: Int
    var committed_gradient: _Point
    var committed_scale: _Point
    var dimensional_scale: _Point
    var committed_shift: _Point
    var committed_plastic: _Plastic
    var strain: _Point
    var force: _Point
    var scale: _Point
    var shift: _Point
    var plastic: _Plastic
    var positive_x: Bool
    var positive_y: Bool
    var frozen: Bool
    var split: Bool
    var peak_rotation: Float64
    var factor: Float64

    def __init__(out self, definition: OrbisonSection):
        self.committed_strain = _Point(0.0)
        self.committed_force = _Point(0.0)
        self.committed_local = _Point(0.0)
        self.committed_location = -1
        self.committed_gradient = _Point(0.0)
        self.committed_scale = definition.surface.evolution.scale
        self.dimensional_scale = _Point(1.0)
        self.committed_shift = _Point(0.0)
        self.committed_plastic = _Plastic(0.0)
        self.strain = _Point(0.0)
        self.force = _Point(0.0)
        self.scale = self.committed_scale
        self.shift = self.committed_shift
        self.plastic = self.committed_plastic
        self.positive_x = True
        self.positive_y = True
        self.frozen = False
        self.split = False
        self.peak_rotation = 0.0
        self.factor = 1.0

    def _hardening(self, evolution: OrbisonEvolution) -> _Point:
        return _Point(
            _plastic_stiffness(evolution.hardening_x, self.plastic[0 if self.positive_x else 1]),
            _plastic_stiffness(evolution.hardening_y, self.plastic[2 if self.positive_y else 3]),
        )

    def _evolve(
        mut self, surface: OrbisonSurface, multiplier: Float64, gradient: _Point, point: _Point
    ):
        ref evolution = surface.evolution
        if not evolution.hardening_x and not evolution.hardening_y:
            return
        var increment = multiplier * _Point(gradient[1], -gradient[0])
        self.positive_x = increment[0] >= 0.0
        self.positive_y = increment[1] >= 0.0
        for i in range(2):
            self.plastic[2 * i] = max(0.0, self.committed_plastic[2 * i] + increment[i])
            self.plastic[2 * i + 1] = max(0.0, self.committed_plastic[2 * i + 1] - increment[i])
        if self.frozen:
            return
        var hardening = self._hardening(evolution)
        var growth = increment * hardening / surface.capacity
        var next = point + growth / self.scale
        var expanding = _drift(next) >= 0.0
        if not expanding and ((point[0] < 0.0) != (next[0] < 0.0)):
            self.frozen = True
            return
        var deformable = self.committed_local[1] > 0.85
        var delta = _Point(_norm(growth) if expanding else -_norm(growth))
        if deformable:
            for i in range(2):
                delta[i] = abs(growth[i]) if hardening[i] >= 0.0 else -abs(growth[i])
        for i in range(2):
            if self.scale[i] + delta[i] <= evolution.minimum:
                self.frozen = True
                if not deformable:
                    return
                delta[i] = 0.0
        var drift = _drift(point)
        var radius = _norm(point)
        if radius > 0.0 and drift != 0.0:
            var ratio = min(1.0, 5.0 * abs(drift) / radius)
            var inner = (1.0 - ratio) * point
            var outer = (1.0 + ratio) * point
            var translated = _intersect(inner, point) if drift > 0.0 else _intersect(point, outer)
            self.shift += (point - translated) * self.scale
        self.scale += delta

    def evaluate(
        mut self, definition: OrbisonSection, deformation: SectionVector
    ) -> NDSectionResponse:
        ref surface = definition.surface
        self.strain = _Point(deformation[0], deformation[1])
        self.scale = self.committed_scale
        self.shift = self.committed_shift
        var elastic = _Point(definition.ea, definition.ei * self.factor)
        var increment = self.strain - self.committed_strain
        self.force = self.committed_force + elastic * increment
        var tangent = definition.initial_tangent()
        tangent[7] = elastic[1]
        var point = _local(self.force, surface.capacity, self.scale, self.shift)
        if _location(_drift(point)) > 0:
            var active = self.committed_local
            var gradient = self.committed_gradient
            var use_reduced = definition.reduced_tangent
            if self.committed_location < 0:
                self.split = True
                use_reduced = False
                active = _intersect(self.committed_local, point)
                gradient = _gradient(active, surface.capacity * self.dimensional_scale)
            var on_surface = _section_force(active, surface.capacity, self.scale, self.shift)
            var h = self._hardening(surface.evolution) if not self.frozen else _Point(0.0)
            var numerator = gradient * (self.force - on_surface)
            var terms = (elastic + _Point(h[1], h[0])) * gradient * gradient
            var inverse = 1.0 / (terms[0] + terms[1])
            var multiplier = inverse * (numerator[0] + numerator[1])
            if abs(multiplier) < 1.0e-8:
                multiplier = 0.0
            if multiplier < 0.0:
                use_reduced = False
                multiplier = 0.0
            self._evolve(surface, multiplier, gradient, active)
            if use_reduced:
                var scaled = elastic * gradient
                tangent[0] -= scaled[0] * scaled[0] * inverse
                tangent[1] = -scaled[0] * scaled[1] * inverse
                tangent[6] = tangent[1]
                tangent[7] -= scaled[1] * scaled[1] * inverse
            if self.split:
                self.force -= elastic * gradient * multiplier
            elif use_reduced:
                self.force = on_surface + _Point(
                    tangent[0] * increment[0] + tangent[1] * increment[1],
                    tangent[6] * increment[0] + tangent[7] * increment[1],
                )
            point = _local(self.force, surface.capacity, self.scale, self.shift)
            var drift = _drift(point)
            if _location(drift) != 0:
                var inside = _Point(0.0, point[1])
                if drift < 0.0:
                    point[0] += -1.0 if point[0] < 0.0 else 1.0
                var projected = _intersect(inside, point)
                self.force = _section_force(projected, surface.capacity, self.scale, self.shift)
        var response = NDSectionResponse()
        response.force[0] = self.force[0]
        response.force[1] = self.force[1]
        response.tangent = tangent^
        return response^

    def commit(mut self, definition: OrbisonSection):
        self.committed_strain = self.strain
        self.commit_surface_force(definition.surface, self.force)
        self.peak_rotation = max(self.peak_rotation, abs(self.plastic[0 if self.positive_x else 1]))
        if definition.max_plastic_rotation > 1.0e-10:
            self.factor = max(0.02, 1.0 - self.peak_rotation / definition.max_plastic_rotation)

    def commit_surface_force(mut self, surface: OrbisonSurface, force: _Point):
        self.committed_force = force
        self.committed_scale = self.scale
        self.dimensional_scale = self.scale
        self.committed_shift = self.shift
        self.committed_plastic = self.plastic
        ref capacity = surface.capacity
        self.committed_local = _local(force, capacity, self.scale, self.shift)
        self.committed_location = _location(_drift(self.committed_local))
        self.committed_gradient = _gradient(
            self.committed_local, capacity * self.scale
        ) if self.committed_location == 0 else _Point(0.0)
        self.split = False
        self.frozen = False
