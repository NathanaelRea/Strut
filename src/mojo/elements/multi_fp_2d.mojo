from std.os import abort

comptime MultiFPGeometry = Array[Float64, 3]
comptime MultiFPEnvelope = Array[Float64, 5]


@fieldwise_init
struct MultiFP2dParameters(Copyable, Movable):
    var weight: Float64
    var vertical_stiffness: Float64
    var displacement: MultiFPEnvelope
    var force: MultiFPEnvelope

    def __init__(out self, weight: Float64):
        self = MultiFP2dParameters(weight, 0.0, MultiFPEnvelope(fill=0), MultiFPEnvelope(fill=0))

    def __init__(
        out self,
        radius: MultiFPGeometry,
        height: MultiFPGeometry,
        outside: MultiFPGeometry,
        inside: MultiFPGeometry,
        friction: MultiFPGeometry,
        vertical_stiffness: Float64,
        weight: Float64,
    ):
        var lengths = MultiFPGeometry(fill=0)
        for i in range(3):
            lengths[i] = radius[i] - height[i]
            if radius[i] <= 0.0 or lengths[i] <= 0.0:
                abort("MultiFP2d requires positive radii and effective lengths")
        var left = lengths[1] * (outside[1] - inside[1]) / (2.0 * radius[1])
        var right = lengths[2] * (outside[2] - inside[2]) / (2.0 * radius[2])
        var displacement = MultiFPEnvelope(fill=0)
        var force = MultiFPEnvelope(fill=0)
        displacement[1] = 2.0 * lengths[0] * (friction[1] - friction[0])
        displacement[0] = displacement[1] / 100.0
        displacement[2] = lengths[0] * (friction[1] + friction[2] - 2.0 * friction[0]) + lengths[
            1
        ] * (friction[2] - friction[1])
        var rise = left / lengths[1] + friction[1] - friction[2]
        displacement[3] = displacement[2] + rise * (lengths[1] + lengths[2])
        var final_rise = right / lengths[2] + friction[2] - left / lengths[1] - friction[1]
        displacement[4] = displacement[3] + final_rise * (lengths[0] + lengths[2])
        for i in range(3):
            force[i] = friction[i]
        force[3] = force[2] + rise
        force[4] = force[3] + final_rise
        var previous = 0.0
        for point in displacement:
            if point <= previous:
                abort("MultiFP2d -triple requires strictly increasing envelope displacements")
            previous = point
        if vertical_stiffness <= 0.0:
            abort("MultiFP2d -triple requires positive vertical stiffness")
        self = MultiFP2dParameters(weight, vertical_stiffness, displacement^, force^)


@fieldwise_init
struct _MultiFPSegment(Copyable, Movable):
    var strain: Array[Float64, 2]
    var stress: Array[Float64, 2]
    var stiffness: Float64
    var width: Float64


struct MultiFP2dHistory(Copyable, Movable):
    var initial_weight: Float64
    var committed_weight: Float64
    var segments: List[_MultiFPSegment]
    var trial_strain: Float64
    var trial_stress: Float64
    var trial_segment: Int

    def __init__(out self, parameters: MultiFP2dParameters):
        self.initial_weight = parameters.weight
        self.committed_weight = parameters.weight
        self.segments = []
        self.trial_strain = 0.0
        self.trial_stress = 0.0
        self.trial_segment = 0
        if parameters.vertical_stiffness > 0.0:
            var previous_displacement = 0.0
            var previous_force = 0.0
            for i in range(5):
                var displacement = parameters.displacement[i]
                var force = parameters.force[i]
                var width = displacement - previous_displacement
                var stiffness = (force - previous_force) / width
                self.segments.append(
                    _MultiFPSegment(
                        [-displacement, displacement], [-force, force], stiffness, width
                    )
                )
                previous_displacement = displacement
                previous_force = force

    def set_trial(mut self, displacement: Float64):
        if abs(displacement - self.trial_strain) < 2.220446049250313e-16:
            return
        self.trial_strain = displacement
        var side = 0 if displacement < self.segments[0].strain[0] else 1
        var sign = -1.0 if side == 0 else 1.0
        var segment = 0
        while (
            segment < len(self.segments) - 1
            and (displacement - self.segments[segment].strain[side]) * sign > 0.0
        ):
            segment += 1
        self.trial_segment = segment
        ref bound = self.segments[segment]
        if segment == 0:
            side = 0
        self.trial_stress = (
            bound.stress[side] + (displacement - bound.strain[side]) * bound.stiffness
        )

    def commit(mut self, vertical_force: Float64):
        self.committed_weight = -vertical_force
        if self.trial_segment == 0:
            return
        # MultiLinear moves the elastic limits on yield and rebuilds the
        # opposite side of the envelope from the original segment widths.
        var side = 1 if self.trial_strain > self.segments[0].strain[1] else 0
        var opposite = 1 - side
        var sign = 1.0 if side == 1 else -1.0
        self.segments[0].strain[side] = self.trial_strain
        self.segments[0].stress[side] = self.trial_stress
        var width = 2.0 * sign * self.segments[0].width
        self.segments[0].strain[opposite] = self.trial_strain - width
        self.segments[0].stress[opposite] = self.trial_stress - width * self.segments[0].stiffness
        for i in range(1, len(self.segments)):
            ref previous = self.segments[i - 1]
            var previous_loaded = previous.strain[side]
            var previous_opposite = previous.strain[opposite]
            var previous_stress = previous.stress[opposite]
            ref segment = self.segments[i]
            if i < self.trial_segment:
                segment.strain[side] = self.trial_strain
                segment.stress[side] = self.trial_stress
            var increment = segment.strain[side] - previous_loaded - 2.0 * sign * segment.width
            segment.strain[opposite] = previous_opposite + increment
            segment.stress[opposite] = previous_stress + increment * segment.stiffness

    def stiffness(self, initial: Bool) -> Float64:
        return self.segments[0 if initial else self.trial_segment].stiffness
