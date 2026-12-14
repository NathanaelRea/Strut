from std.collections import List
from solver.rocking_numeric import has_rocking_lapack
from std.math import sqrt
from elements.bearing_state import (
    condense_pendulum_tangent,
    BearingShear,
    BearingShearMatrix,
    PendulumSegment,
    PendulumShearState,
    PendulumSurfaces,
    TriplePendulumHistory,
    TriplePendulumParameters,
)
from elements.friction_model import FrictionModel, friction_response


def _norm(vector: BearingShear) -> Float64:
    return sqrt(vector[0] * vector[0] + vector[1] * vector[1])


def _inverse(matrix: BearingShearMatrix) -> BearingShearMatrix:
    if matrix[0][1] == 0.0 and matrix[1][0] == 0.0 and matrix[0][0] != 0.0 and matrix[1][1] != 0.0:
        return [[1.0 / matrix[0][0], 0.0], [0.0, 1.0 / matrix[1][1]]]
    var reciprocal = 1.0 / (matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0])
    return [
        [matrix[1][1] * reciprocal, -matrix[0][1] * reciprocal],
        [-matrix[1][0] * reciprocal, matrix[0][0] * reciprocal],
    ]


def _multiply(matrix: BearingShearMatrix, value: BearingShear) -> BearingShear:
    return [
        matrix[0][0] * value[0] + matrix[0][1] * value[1],
        matrix[1][0] * value[0] + matrix[1][1] * value[1],
    ]


def _segment_update(
    mut segment: PendulumSegment,
    previous: PendulumSegment,
    delta: BearingShear,
    target: BearingShear,
    yield_force: Float64,
    elastic: Float64,
    hardening: Float64,
    gap: Float64,
    tolerance: Float64,
) -> Bool:
    var correction = _multiply(_inverse(segment.tangent), delta)
    for iteration in range(1, 21):
        var force = BearingShear(fill=0)
        var relative = BearingShear(fill=0)
        for i in range(2):
            segment.displacement[i] += correction[i]
            force[i] = elastic * (segment.displacement[i] - previous.plastic[i])
            relative[i] = force[i] - previous.backstress[i]

        var magnitude = _norm(relative)
        var residual = magnitude - yield_force
        segment.plastic = previous.plastic.copy()
        segment.backstress = previous.backstress.copy()
        segment.tangent = [[elastic, 0.0], [0.0, elastic]]
        if residual > 0.0:
            var step = residual / (elastic + hardening)
            var a = elastic * elastic / (elastic + hardening)
            var b = elastic * elastic * step / magnitude
            for i in range(2):
                var direction = relative[i] / magnitude
                var plastic_step = direction * step
                force[i] -= elastic * plastic_step
                segment.plastic[i] += plastic_step
                segment.backstress[i] += plastic_step * hardening
                for j in range(2):
                    var diagonal = elastic - b if i == j else 0.0
                    segment.tangent[i][j] = diagonal + (b - a) * direction * (
                        relative[j] / magnitude
                    )

        var radius = _norm(segment.displacement)
        if radius != 0.0 and radius > gap:
            for i in range(2):
                var direction = segment.displacement[i] / radius
                force[i] += elastic * (radius - gap) * direction
                for j in range(2):
                    var diagonal = 1.0 if i == j else 0.0
                    var other = segment.displacement[j] / radius
                    segment.tangent[i][j] += elastic * (
                        diagonal * (1.0 - gap / radius) + gap / radius * direction * other
                    )

        correction = _multiply(
            _inverse(segment.tangent), [target[0] - force[0], target[1] - force[1]]
        )
        if not (_norm(correction) > tolerance):
            return iteration < 20
    return False


def _update_shear(
    mut trial: PendulumShearState,
    previous: PendulumShearState,
    start: BearingShear,
    increment: BearingShear,
    elastic: Float64,
    hardening: PendulumSurfaces,
    gaps: PendulumSurfaces,
    tolerance: Float64,
    thermal: Bool,
) -> Bool:
    var condense = thermal and has_rocking_lapack()
    var correction = increment.copy()
    for iteration in range(1, 21):
        var delta = _multiply(trial.tangent, correction)
        var target: BearingShear = [trial.force[0] + delta[0], trial.force[1] + delta[1]]
        var compliance = BearingShearMatrix(fill=BearingShear(fill=0))
        var total = BearingShear(fill=0)
        for i in range(3):
            # The first segment iteration starts from the force increment. The
            # segment displacement already represents the preceding force.
            if not _segment_update(
                trial.segments[i],
                previous.segments[i],
                delta,
                target,
                trial.friction[i],
                elastic,
                hardening[i],
                gaps[i],
                (0.0001 if thermal else 0.01) * tolerance,
            ):
                return False
            var inverse = _inverse(trial.segments[i].tangent)
            for j in range(2):
                total[j] += trial.segments[i].displacement[j]
                for k in range(2):
                    compliance[j][k] += inverse[j][k]
        trial.force = target^
        for i in range(2):
            correction[i] = start[i] + increment[i] - total[i]
        # Three biaxial segments carry the same force in series.
        if not condense or not condense_pendulum_tangent(trial):
            trial.tangent = _inverse(compliance)
        if not (_norm(correction) > tolerance):
            return iteration < 20
    return False


def update_triple_pendulum_shear(
    parameters: TriplePendulumParameters,
    models: List[FrictionModel],
    displacement: BearingShear,
    previous: BearingShear,
    dt: Float64,
    mut history: TriplePendulumHistory,
    time: Float64,
):
    ref lengths = parameters.lengths
    ref limits = parameters.limits
    var factors: PendulumSurfaces = [
        0.5,
        lengths[1] / (lengths[1] - lengths[0]),
        lengths[2] / (lengths[2] - lengths[0]),
    ]
    var gaps: PendulumSurfaces = [
        2.0 * (lengths[0] / lengths[2] * limits[2] + limits[0]),
        limits[1] * (1.0 - lengths[0] / lengths[1]),
        limits[2] * (1.0 - lengths[0] / lengths[2]),
    ]
    if parameters.sliding:
        gaps[0] = (
            2.0 * limits[0]
            + limits[1]
            + limits[2]
            + parameters.sliding.value().diameters[0] / 2.0
            - gaps[1]
            - gaps[2]
        )
    var hardening: PendulumSurfaces = [
        1.0 / (2.0 * lengths[0]),
        1.0 / (lengths[1] - lengths[0]),
        1.0 / (lengths[2] - lengths[0]),
    ]
    var normal = (history.committed_normal + history.normal) / 2.0
    var friction_change = PendulumSurfaces(fill=0)
    if parameters.sliding:
        ref sliding = parameters.sliding.value()
        ref thermal = history.thermal[0]
        var coefficients: PendulumSurfaces = [
            models[0].parameters[0],
            models[1].parameters[0],
            models[2].parameters[0],
        ]
        if dt != 0.0:
            thermal.update(sliding, normal, time, coefficients)
        elif len(thermal.time) == 0:
            thermal.coefficient = coefficients.copy()
    for i in range(3):
        hardening[i] = history.elastic * hardening[i] / (history.elastic - hardening[i])
        var friction = friction_response(
            models[i], normal, factors[i] * history.speeds[i], history.friction_intervals[i]
        ).coefficient
        if parameters.sliding:
            friction = history.thermal[0].coefficient[i]
        friction_change[i] = friction - history.committed.friction[i]

    history.trial = history.committed.copy()
    var increment: BearingShear = [displacement[0] - previous[0], displacement[1] - previous[1]]
    var remaining = increment.copy()
    var tolerance = _norm(increment) * parameters.tolerance
    var start = previous.copy()
    var substeps = 1
    var accepted = 0
    var base = history.committed.copy()
    while _norm(remaining) > tolerance:
        for i in range(3):
            history.trial.friction[i] += friction_change[i]
        var converged = _update_shear(
            history.trial,
            base,
            start,
            increment,
            history.elastic,
            hardening,
            gaps,
            tolerance,
            Bool(parameters.sliding),
        )
        if not converged and substeps < 128:
            start = previous.copy()
            history.trial = history.committed.copy()
            base = history.committed.copy()
            for i in range(3):
                friction_change[i] /= 2.0
            for i in range(2):
                increment[i] /= 2.0
            substeps *= 2
            accepted = 0
        else:
            if accepted >= substeps:
                break
            base = history.trial.copy()
            for i in range(2):
                start[i] += increment[i]
                remaining[i] = displacement[i] - start[i]
            accepted += 1

        for i in range(3):
            ref current = history.trial.segments[i].displacement
            ref committed = history.committed.segments[i].displacement
            var speed: BearingShear = [
                (1.0 / dt) * (current[0] - committed[0]),
                (1.0 / dt) * (current[1] - committed[1]),
            ]
            history.speeds[i] = _norm(speed)

    if parameters.sliding:
        ref thermal = history.thermal[0]
        for axis in range(2):
            # The upstream series partition samples the inner slider before
            # solving the increment, and the outer sliders after solving it.
            var d1 = history.committed.segments[0].displacement[axis]
            var d3 = history.committed.segments[1].displacement[axis]
            var d5 = history.committed.segments[2].displacement[axis]
            thermal.position_trial[0][axis] = d1 + d3 + d5 - (factors[1] * d3 + factors[2] * d5)
            thermal.position_trial[1][axis] = history.trial.segments[1].displacement[axis]
            thermal.position_trial[2][axis] = history.trial.segments[2].displacement[axis]
        thermal.motion_scale = factors.copy()
        thermal.trial_dt = dt
        thermal.outer_velocity_updated = accepted > 0
