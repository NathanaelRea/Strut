from std.math import cos, exp, pi, sin, tan


@fieldwise_init
struct TubularJointProperties(ImplicitlyCopyable, Movable):
    var brace_diameter: Float64
    var brace_angle: Float64
    var elastic_modulus: Float64
    var chord_diameter: Float64
    var chord_thickness: Float64
    var chord_angle: Float64

    def stiffness(self, dx: Float64, dy: Float64) -> List[Float64]:
        var k: List[Float64] = []
        k.resize(36, 0.0)
        if dx == 0.0 and dy == 0.0:
            return k^
        var gamma = self.chord_diameter / (2.0 * self.chord_thickness)
        var beta = self.brace_diameter / self.chord_diameter
        var brace_sine = sin(self.brace_angle * pi / 180.0)
        var ed = self.elastic_modulus * self.chord_diameter
        var axial_flexibility = 1.95 * gamma**2.15 * (1.0 - beta) ** 1.3 * brace_sine**0.19 / ed
        var bending_flexibility = (
            134.0
            * gamma**1.73
            * exp(-4.52 * beta)
            * brace_sine**1.22
            / (ed * self.chord_diameter * self.chord_diameter)
        )
        # OpenSees gives the transverse direction the finite stiffness tan(pi/2).
        var transverse_flexibility = 1.0 / tan(Float64(pi) / 2.0)
        var chord = (90.0 - self.chord_angle) * pi / 180.0
        var s = sin(chord)
        var c = cos(chord)
        var xx = s * s / transverse_flexibility + c * c / axial_flexibility
        var xy = (
            (axial_flexibility - transverse_flexibility)
            / (axial_flexibility * transverse_flexibility)
            * s
            * c
        )
        var yy = c * c / transverse_flexibility + s * s / axial_flexibility
        var xrot = -xx * dy + xy * dx
        var yrot = yy * dx - xy * dy
        var rot = 1.0 / bending_flexibility
        k = [
            xx,
            xy,
            xrot,
            -xx,
            -xy,
            0.0,
            xy,
            yy,
            yrot,
            -xy,
            -yy,
            0.0,
            xrot,
            yrot,
            -xrot * dy + yrot * dx + rot,
            -xrot,
            -yrot,
            -rot,
            -xx,
            -xy,
            -xrot,
            xx,
            xy,
            0.0,
            -xy,
            -yy,
            -yrot,
            xy,
            yy,
            0.0,
            0.0,
            0.0,
            -rot,
            0.0,
            0.0,
            rot,
        ]
        return k^
