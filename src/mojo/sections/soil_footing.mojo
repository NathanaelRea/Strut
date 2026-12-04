from std.math import ceil, cos, pow, sqrt, tan
from sections.nd_fiber import NDSectionResponse, SectionMatrix, SectionVector

comptime _Node = SIMD[DType.float64, 4]
comptime _Vector = SIMD[DType.float64, 4]
comptime _Pair = SIMD[DType.float64, 2]
comptime _small = 1.0e-20


@fieldwise_init
struct SoilFootingDefinition(ImplicitlyCopyable):
    var safety_factor: Float64
    var capacity: Float64
    var length: Float64
    var vertical: Float64
    var horizontal: Float64
    var recovery: Float64
    var spacing: Float64

    def rotational(self) -> Float64:
        return self.vertical * pow(self.length, 3.0) / 12.0

    def elastic_tangent(self) -> SectionMatrix:
        var tangent = SectionMatrix(fill=0.0)
        tangent[0] = self.vertical
        tangent[7] = self.horizontal
        tangent[14] = self.rotational()
        return tangent^


def _clamp(x: Float64, low: Float64, high: Float64) -> Float64:
    # The order of comparisons also preserves the upstream treatment of NaNs.
    var result = high if x > high else x
    return low if result < low else result


def _cap_shear(h: Float64, m: Float64, a: Float64, b: Float64) -> Float64:
    var bound = abs(sqrt((a * a * b * b - m * m * a * a) / (b * b)))
    return _clamp(h, -bound, bound)


def _bounding_ray(first: _Pair, second: _Pair, a: Float64, b: Float64) -> Tuple[_Pair, _Pair]:
    if first[0] == second[0]:
        var z = (a * a * b * b - b * b * first[0] * first[0]) / (a * a)
        var height = 0.0 if z < 0.0 else sqrt(z)
        var width = abs(first[0])
        return (_Pair(width, height), _Pair(-width, -height))
    var slope = (second[1] - first[1]) / (second[0] - first[0])
    var aa = b * b + a * a * slope * slope
    var bb = 2.0 * slope * a * a * (first[1] - slope * first[0])
    var cc = (
        a
        * a
        * (
            first[0] * first[0] * slope * slope
            + first[1] * first[1]
            - 2.0 * slope * first[0] * first[1]
            - b * b
        )
    )
    var discriminant = bb * bb - 4.0 * aa * cc
    var root = sqrt(0.0 if discriminant < 0.0 else discriminant)
    var x1 = (-bb + root) / 2.0 / aa
    var x2 = (-bb - root) / 2.0 / aa
    return (
        _Pair(x1, slope * (x1 - first[0]) + first[1]),
        _Pair(x2, slope * (x2 - first[0]) + first[1]),
    )


struct SoilFootingPoint(Movable):
    var nodes: Int
    var committed_contact: List[_Node]
    var trial_contact: List[_Node]
    var strong_left: Int
    var strong_right: Int
    var weak_left: Int
    var weak_right: Int
    var committed_strong_left: Int
    var committed_strong_right: Int
    var committed_weak_left: Int
    var committed_weak_right: Int
    var deformation: _Vector
    var force: _Vector
    var tangent: SectionMatrix
    var committed_deformation: _Vector
    var committed_force: _Vector
    var eccentricity: Float64
    var committed_eccentricity: Float64
    var height: Float64
    var committed_height: Float64
    var theta_plus: Float64
    var theta_minus: Float64
    var theta_range: Float64
    var alpha: Float64
    var load_ratio: Float64
    var tolerance: Float64
    var initialized: Bool

    def __init__(out self, definition: SoilFootingDefinition):
        self.nodes = Int(ceil(definition.length / definition.spacing)) + 1
        var nominal = definition.capacity / definition.safety_factor
        var displacement = nominal / definition.vertical
        self.load_ratio = 1.0 / definition.safety_factor
        var node = _Node(displacement, displacement, displacement, self.load_ratio)
        self.committed_contact = []
        self.committed_contact.resize(self.nodes + 1, node)
        self.trial_contact = self.committed_contact.copy()
        self.strong_left = 0
        self.strong_right = self.nodes
        self.weak_left = 0
        self.weak_right = self.nodes
        self.committed_strong_left = 0
        self.committed_strong_right = self.nodes
        self.committed_weak_left = 0
        self.committed_weak_right = self.nodes
        self.deformation = _Vector(0.0)
        self.force = _Vector(0.0)
        self.tangent = definition.elastic_tangent()
        self.committed_deformation = _Vector(0.0)
        self.committed_force = _Vector(0.0)
        self.eccentricity = 0.0
        self.committed_eccentricity = 0.0
        self.height = -10.0
        self.committed_height = -10.0
        self.theta_plus = (nominal * definition.length / 6.0) / (
            definition.vertical * pow(definition.length, 2.0) / 12.0
        )
        self.theta_minus = -self.theta_plus
        self.theta_range = 2.0 * self.theta_plus
        self.alpha = self.load_ratio
        self.tolerance = 0.01
        self.initialized = False

    def _contact_at_pivot(
        mut self,
        definition: SoilFootingDefinition,
        pivot: Int,
        rotation: Float64,
        recovery: Float64,
    ) -> Float64:
        # Each node stores footing depth, recovering soil depth, maximum soil
        # depth, and pressure normalized by the ultimate average pressure.
        var dx = definition.length / Float64(self.nodes)
        var rotation_slope = tan(rotation)
        self.strong_left = -1
        self.strong_right = -1
        for i in range(self.nodes + 1):
            var node = self.committed_contact[i]
            var depth = node[0] + Float64(i - pivot) * dx * rotation_slope
            ref trial = self.trial_contact[i]
            trial[0] = depth
            trial[1] = depth if depth >= node[1] else node[1]
            trial[2] = depth if depth >= node[2] else node[2]
            if depth >= trial[2]:
                if self.strong_left == -1:
                    self.strong_left = i
                self.strong_right = i
        if self.strong_left == -1:
            self.strong_left = pivot
            self.strong_right = pivot
        var edge_start = 0 if rotation > 0.0 else self.strong_right
        var edge_end = self.strong_left if rotation > 0.0 else self.nodes
        for i in range(edge_start, edge_end + 1):
            ref trial = self.trial_contact[i]
            var recovered = trial[2] - trial[2] * recovery
            trial[1] = trial[0] if trial[0] >= recovered else recovered
        var found = False
        for i in range(self.nodes + 1):
            var trial = self.trial_contact[i]
            if trial[0] >= trial[1]:
                if not found:
                    self.weak_left = i
                    found = True
                self.weak_right = i
        if self.strong_left == 0:
            self.weak_left = 0
        if self.strong_right == self.nodes:
            self.weak_right = self.nodes
        if self.weak_left != 0:
            for i in range(self.weak_left + 1):
                self.trial_contact[i][3] = 0.0
        var inverse_length = 1.0 / definition.length
        for i in range(self.strong_left, self.strong_right + 1):
            var committed = self.committed_contact[i]
            ref trial = self.trial_contact[i]
            trial[3] = (
                committed[3]
                + (trial[2] - committed[1])
                * inverse_length
                * definition.vertical
                / definition.capacity
            )
        var left_power = (
            9.5 * (self.committed_deformation[2] - self.theta_minus) / self.theta_range + 0.5
        )
        var right_power = (
            9.5 * (self.theta_plus - self.committed_deformation[2]) / self.theta_range + 0.5
        )
        if self.weak_left != self.strong_left:
            var pressure = self.trial_contact[self.strong_left][3]
            for i in range(self.weak_left, self.strong_left + 1):
                var fraction = Float64(i - self.weak_left) / Float64(
                    self.strong_left - self.weak_left
                )
                self.trial_contact[i][3] = pow(fraction, left_power) * pressure
        if self.weak_right != self.strong_right:
            var pressure = self.trial_contact[self.strong_right][3]
            for i in range(self.strong_right, self.weak_right + 1):
                var fraction = Float64(self.weak_right - i) / Float64(
                    self.weak_right - self.strong_right
                )
                self.trial_contact[i][3] = pow(fraction, right_power) * pressure
        for i in range(self.weak_right + 1, self.nodes + 1):
            self.trial_contact[i][3] = 0.0
        var area = 0.0
        var moment = 0.0
        for i in range(self.nodes + 1):
            ref node = self.trial_contact[i]
            node[3] = _clamp(node[3], 0.0, self.alpha)
            area += node[3]
            moment += node[3] * dx * Float64(i - self.nodes // 2) * dx
        area *= dx
        self.eccentricity = moment / area
        return area * cos(self.committed_deformation[2]) / definition.length

    def _rock(mut self, definition: SoilFootingDefinition, rotation: Float64, recovery: Float64):
        var increasing = rotation > 0.0
        var pivot = self.strong_left if increasing else self.strong_right
        var previous_area = 0.0
        for _ in range(self.nodes + 1):
            var area = self._contact_at_pivot(definition, pivot, rotation, recovery)
            if area < self.load_ratio and previous_area > self.load_ratio:
                self.tolerance *= 2.0
            if not (area > self.load_ratio and abs(area - self.load_ratio) > self.tolerance):
                break
            pivot += 1 if increasing else -1
            if pivot <= 0 or pivot >= self.nodes:
                break
            previous_area = area

    def _coupled_tangent(
        mut self, definition: SoilFootingDefinition, increment: _Vector, rotational_load: Bool
    ):
        var v = self.committed_force[0]
        var h = self.committed_force[1]
        var m = self.committed_force[2]
        var rotation = increment[2]
        self.load_ratio = v / definition.capacity
        var recovery = definition.recovery * (1.0 - self.load_ratio / self.alpha)
        var a = 0.32 * pow(self.load_ratio, 0.25) * pow(1.0 - self.load_ratio, 0.55)
        var b = 0.37 * pow(self.load_ratio, 0.8) * pow(1.0 - self.load_ratio, 0.8)
        self.height = m / h if h != 0.0 else self.committed_height
        if 0.0 <= self.height < 0.01:
            self.height = 0.01
        elif -0.01 < self.height <= 0.0:
            self.height = -0.01
        var ah = a * self.height
        var bl = b * definition.length
        var beta = 1.0 if rotational_load else abs(ah / sqrt(ah * ah + bl * bl))
        self.alpha = self.load_ratio / (1.0 - beta * (1.0 - self.load_ratio))
        if rotation != 0.0:
            self._rock(definition, rotation, recovery)
        var moment = v * self.eccentricity - m if rotation != 0.0 else 0.0
        var settlement = (
            self.trial_contact[self.nodes // 2][0]
            - self.committed_contact[self.nodes // 2][0] if self.initialized else 0.0
        )
        var compression = increment[0] - settlement
        var normal = definition.vertical * compression
        if v + normal > definition.capacity:
            normal = 0.99 * definition.capacity - v
        if v + normal < 0.0:
            normal = 0.01 * definition.capacity - v
        var moment_scale = definition.capacity * definition.length
        if (m + moment) / moment_scale > b:
            moment = 0.0
        var first = _Pair(h / definition.capacity, m / moment_scale)
        var second = _Pair(
            _cap_shear(
                (h + moment / self.height) / definition.capacity, (m + moment) / moment_scale, a, b
            ),
            (m + moment) / moment_scale,
        )
        var edge1, edge2 = _bounding_ray(first, second, a, b)
        for i in range(2):
            var larger = edge1[i] if edge1[i] > edge2[i] else edge2[i]
            var smaller = edge2[i] if edge1[i] > edge2[i] else edge1[i]
            first[i] = _clamp(first[i], smaller, larger)
            second[i] = _clamp(second[i], smaller, larger)
        var distance1 = edge1 - first
        var distance2 = edge1 - second
        var delta = abs(edge1[0] - first[0]) if (
            distance2[0] * distance2[0] + distance2[1] * distance2[1]
            < distance1[0] * distance1[0] + distance1[1] * distance1[1]
        ) else abs(edge2[0] - first[0])
        var diameter = abs(2.0 * a)
        if diameter - delta <= 0.0:
            diameter = delta + 0.0001
        var rotation_slip = 0.0 if delta / diameter > 1.0 else (
            definition.length
            * (rotation - moment / definition.rotational())
            * (definition.length / self.height)
            * pow(b / a, 2.0)
            * pow(1.0 - delta / diameter, 10.0)
        )
        var shear_slip = increment[1] - rotation_slip
        var contact = Float64(self.strong_right - self.strong_left) / Float64(self.nodes)
        var shear_trial = definition.horizontal * contact * shear_slip
        var shear = (
            _cap_shear((h + shear_trial) / definition.capacity, (m + moment) / moment_scale, a, b)
            * definition.capacity
            - h
        )
        if increment[1] == 0.0:
            shear = 0.0
        var shear_denom = shear_slip if self.initialized else increment[1]
        self.tangent[0] = normal / compression if compression != 0.0 else definition.vertical
        self.tangent[7] = shear / shear_denom if shear_denom != 0.0 else definition.horizontal
        self.tangent[14] = moment / rotation if rotation != 0.0 else definition.rotational()
        if rotation != 0.0:
            self.tangent[2] = (
                -settlement / rotation * self.tangent[0] if compression
                != 0.0 else -definition.vertical * increment[0] / rotation
            )
            self.tangent[8] = (
                -rotation_slip / shear_slip * shear / rotation if shear_slip
                != 0.0 else -definition.horizontal * increment[1] / rotation
            )
        if not self.initialized:
            for i in range(self.nodes + 1):
                self.trial_contact[i] = _Node(
                    increment[0], increment[0], increment[0], normal / definition.capacity
                )

    def evaluate(
        mut self, definition: SoilFootingDefinition, deformation: SectionVector
    ) -> NDSectionResponse:
        self.deformation = _Vector(deformation[0], deformation[1], deformation[2], 0.0)
        var increment = self.deformation - self.committed_deformation
        for i in range(3):
            if abs(increment[i]) < _small:
                increment[i] = 0.0
        self.force = self.committed_force
        if increment[0] != 0.0 or increment[1] != 0.0 or increment[2] != 0.0:
            self.strong_left = self.committed_strong_left
            self.strong_right = self.committed_strong_right
            self.weak_left = self.committed_weak_left
            self.weak_right = self.committed_weak_right
            self.eccentricity = self.committed_eccentricity
            var trial = _Vector(0.0)
            for i in range(3):
                for j in range(3):
                    trial[i] += self.tangent[6 * i + j] * increment[j]
                if abs(trial[i]) < _small:
                    trial[i] = 0.0
            self.tangent = SectionMatrix(fill=0.0)
            if self.initialized and trial[1] == 0.0 and trial[2] == 0.0:
                if trial[0] != 0.0:
                    self.tangent = definition.elastic_tangent()
                    increment = _Vector(trial[0] / definition.vertical, 0.0, 0.0, 0.0)
                else:
                    for i in range(3):
                        self.tangent[7 * i] = 1.0
            else:
                self._coupled_tangent(
                    definition, increment, self.initialized and trial[1] == 0.0 and trial[2] != 0.0
                )
            for i in range(3):
                var change = 0.0
                for j in range(3):
                    change += self.tangent[6 * i + j] * increment[j]
                if abs(change) >= _small or change != change:
                    self.force[i] += change
        var response = NDSectionResponse()
        for i in range(3):
            response.force[i] = self.force[i]
        response.tangent = self.tangent.copy()
        return response^

    def commit(mut self):
        var rotation = self.deformation[2]
        if rotation > self.theta_plus:
            self.theta_plus = rotation
            self.theta_minus = rotation - self.theta_range
        if rotation < self.theta_minus:
            self.theta_minus = rotation
            self.theta_plus = rotation + self.theta_range
        self.committed_deformation = self.deformation
        self.committed_force = self.force
        self.committed_contact = self.trial_contact.copy()
        self.committed_eccentricity = self.eccentricity
        self.committed_height = self.height
        self.committed_strong_left = self.strong_left
        self.committed_strong_right = self.strong_right
        self.committed_weak_left = self.weak_left
        self.committed_weak_right = self.weak_right
        self.initialized = True
        self.tolerance = 1.0e-13 * self.load_ratio
