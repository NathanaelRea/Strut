# Antiderivatives from RockingBC.cpp, SIS integral routines.
from std.ffi import external_call

comptime SISfunclim = 1.0e-15


def YMXLOGYMX(y: Float64, p: Float64) -> Float64:
    var ymx = p - y
    if abs(ymx) < SISfunclim:
        return 0.0
    else:
        return ymx * log(abs(ymx))


def OMXYLOGOMXYOXY(yp: Float64) -> Float64:
    if abs(yp) < SISfunclim:
        return -1.0
    elif abs(yp - 1) < SISfunclim:
        return 0.0
    else:
        return (1.0 - yp) * log1p(-yp) / (yp)


def J2(yp: Float64) -> Float64:
    if abs(yp) < SISfunclim:
        return 0.5
    elif abs(yp - 1) < SISfunclim:
        return 1.0
    else:
        return (OMXYLOGOMXYOXY(yp) + 1.0) / (yp)


def OMXATANYMOOXMO(y: Float64, p: Float64) -> Float64:
    if abs(y - 1) < SISfunclim:
        return 0.0
    else:
        return (1.0 - y) * atan((p - 1.0) / (y - 1.0))


def OMYLOGSQ(y: Float64, p: Float64) -> Float64:
    if abs(p - 1) < SISfunclim:
        return 0.0
    else:
        return (1.0 - p) * log((y - 1.0) * (y - 1.0) + (p - 1.0) * (p - 1.0))


def I_FA(y: Float64, p: Float64) -> Float64:
    var FA1 = 2 * YMXLOGYMX(y, p)
    var FA2 = -OMXYLOGOMXYOXY(y * p) * p / 3.0 * (2 * y * y * p * p + 5 * y * p - 1)
    var FA3 = OMXYLOGOMXYOXY(-y * p) * p / 3.0 * (1 + y * p) * (2 * y * p - 1)
    var FA4 = 4.0 / 3.0 * y * p * p
    return FA1 + FA2 + FA3 + FA4


def J_FA(y: Float64, p: Float64) -> Float64:
    var FA1 = +YMXLOGYMX(y, p) * (p + y)
    var FA2 = (
        -p
        * p
        / 6.0
        * (OMXYLOGOMXYOXY(y * p) + YMXLOGYMX(y * p, 1.0) * (3.0 * y * p + 7.0) + J2(y * p))
    )
    var FA3 = (
        -p
        * p
        / 6.0
        * (OMXYLOGOMXYOXY(-y * p) + YMXLOGYMX(-y * p, 1.0) * (3.0 * y * p + 1.0) + J2(-y * p))
    )
    var FA4 = y * p * p * p + p * p / 3.0 - p * y
    return FA1 + FA2 + FA3 + FA4


def I_FB(y: Float64, p: Float64) -> Float64:
    var log2 = log(2.0)
    var pi = atan(1.0) * 4.0
    var FB1 = -4.0 * OMXATANYMOOXMO(y, p) - 2.0 * OMYLOGSQ(y, p)
    var FB2 = 4.0 * OMXATANYMOOXMO(-y, -p) + 2.0 * OMYLOGSQ(-y, -p)
    var FB3 = 3.0 / 2.0 * p * p * ((1 + y) * YMXLOGYMX(-y, 1.0) - (1 - y) * YMXLOGYMX(y, 1.0))
    var FB4 = y * ((1 + p) * (1 + p) * YMXLOGYMX(-p, 1.0) + (1 - p) * (1 - p) * YMXLOGYMX(p, 1.0))
    var FB5 = log((y - 1) * (y - 1) + 4) * p / 4.0 * (3 * p * y * y - 6 * p * y + 3 * p - 8)
    var FB6 = -log((y + 1) * (y + 1) + 4) * p / 4.0 * (3 * p * y * y + 6 * p * y + 3 * p + 8)
    var FB7 = +log((p - 1) * (p - 1) + 4) * (
        2 - y / 2.0 - 2 * p + 3.0 / 2.0 * y * p - 3.0 / 2.0 * y * p * p + y * p * p * p / 2.0
    )
    var FB8 = -log((p + 1) * (p + 1) + 4) * (
        2 + y / 2.0 + 2 * p + 3.0 / 2.0 * y * p + 3.0 / 2.0 * y * p * p + y * p * p * p / 2.0
    )
    var FB9 = atan(y / 2.0 - 1.0 / 2.0) * p * (3 * p + 2) * (y - 1)
    var FB10 = -atan(y / 2.0 + 1.0 / 2.0) * p * (3 * p - 2) * (y + 1)
    var FB11 = -atan(p / 2.0 - 1.0 / 2.0) * ((3 * y + 1) * (-5 + 2 * p - p * p) + 8 * (1 + y))
    var FB12 = -atan(p / 2.0 + 1.0 / 2.0) * ((3 * y - 1) * (5 + 2 * p + p * p) + 8 * (1 - y))
    var FB13 = +2 * p * (6.0 * log2 - pi) + 3.0 * y * p * p * (2 * log2 + pi + 1)
    return FB1 + FB2 + FB3 + FB4 + FB5 + FB6 + FB7 + FB8 + FB9 + FB10 + FB11 + FB12 + FB13


def J_FB(y: Float64, p: Float64) -> Float64:
    var log2 = log(2.0)
    var pi = atan(1.0) * 4.0
    var FB1 = -4.0 * OMXATANYMOOXMO(y, p) + (1 - y) * OMYLOGSQ(p, y) - (p + 1) * OMYLOGSQ(y, p)
    var FB2 = (
        -4.0 * OMXATANYMOOXMO(-y, -p) + (1 + y) * OMYLOGSQ(-p, -y) + (p - 1) * OMYLOGSQ(-y, -p)
    )
    var FB3 = p * p * p * ((1 + y) * YMXLOGYMX(-y, 1.0) - (1 - y) * YMXLOGYMX(y, 1.0))
    var FB4 = (
        y
        / 4.0
        * (
            (3.0 * p - 1) * (1 + p) * (1 + p) * YMXLOGYMX(-p, 1.0)
            + (3 * p + 1) * (1 - p) * (1 - p) * YMXLOGYMX(p, 1.0)
        )
    )
    var FB5 = log((y - 1) * (y - 1) + 4.0) * p * p * (p * y * y - 2 * p * y + p - 2.0) / 2.0
    var FB6 = -log((y + 1) * (y + 1) + 4.0) * p * p * (p * y * y + 2 * p * y + p + 2.0) / 2.0
    var FB7 = log((p - 1) * (p - 1) + 4.0) * (
        -1.0 / 3.0
        - p * p
        + 15.0 / 8.0 * y
        + 3.0 / 4.0 * y * p * p
        - y * p * p * p
        + 3.0 / 8.0 * y * pow(p, 4.0)
    )
    var FB8 = log((p + 1) * (p + 1) + 4.0) * (
        -1.0 / 3.0
        - p * p
        - 15.0 / 8.0 * y
        - 3.0 / 4.0 * y * p * p
        - y * p * p * p
        - 3.0 / 8.0 * y * pow(p, 4.0)
    )
    var FB9 = atan(y / 2.0 - 1.0 / 2.0) * p * p * (2 * p + 1) * (y - 1)
    var FB10 = -atan(y / 2.0 + 1.0 / 2.0) * p * p * (2 * p - 1) * (y + 1)
    var FB11 = -atan(p / 2.0 - 1.0 / 2.0) * (
        (y + 1.0 / 3.0) * (-13.0 + 3 * p * p - 2 * p * p * p) + 8.0 * (1 + y)
    )
    var FB12 = -atan(p / 2.0 + 1.0 / 2.0) * (
        (y - 1.0 / 3.0) * (-13.0 + 3 * p * p + 2 * p * p * p) - 8.0 * (1 - y)
    )
    var FB13 = (
        2.0 * y * (2.0 * log2 + pi + 1.0) * p * p * p
        + (6.0 * log2 - pi + 2.0 / 3.0) * p * p
        - (2.0 * y * p)
    )
    return FB1 + FB2 + FB3 + FB4 + FB5 + FB6 + FB7 + FB8 + FB9 + FB10 + FB11 + FB12 + FB13


def I_FP(y: Float64, p: Float64) -> Float64:
    var q22 = -1.23991592
    var q42 = 1.08897876
    var q44 = -9.726553
    var q62 = -1.50465044
    var q64 = 18.273236
    var q66 = -38.99971412
    var q82 = 0.74180336
    var q84 = -9.64366612
    var q86 = 22.03387365
    var q88 = -13.05630027
    var q31 = 0.74952005
    var q51 = -0.08175407
    var q53 = 5.10578057
    var q71 = 0.04700608
    var q73 = -2.9709584
    var q75 = 9.15391675
    var FP1 = (
        (
            (q88 * pow(y, 8.0)) / 9
            + (q86 * pow(y, 6.0)) / 9
            + (q84 * pow(y, 4.0)) / 9
            + (q82 * y * y) / 9
            - q82 / 27
            - q84 / 45
            - q86 / 63
            - q88 / 81
        )
        * pow(p, 9.0)
        + (
            (q86 * pow(y, 8.0)) / 7
            + (q66 * pow(y, 6.0)) / 7
            + (q64 * pow(y, 4.0)) / 7
            + (q62 * y * y) / 7
            - q62 / 21
            - q64 / 35
            - q66 / 49
            - q86 / 63
        )
        * pow(p, 7.0)
        + (
            (q84 * pow(y, 8.0)) / 5
            + (q64 * pow(y, 6.0)) / 5
            + (q44 * pow(y, 4.0)) / 5
            + (q42 * y * y) / 5
            - q42 / 15
            - q44 / 25
            - q64 / 35
            - q84 / 45
        )
        * pow(p, 5.0)
        + (
            (q82 * pow(y, 8.0)) / 3
            + (q62 * pow(y, 6.0)) / 3
            + (q42 * pow(y, 4.0)) / 3
            + (q22 * y * y) / 3
            - q22 / 9
            - q42 / 15
            - q62 / 21
            - q82 / 27
        )
        * p
        * p
        * p
        + (
            (-q82 / 3 - q84 / 5 - q86 / 7 - q88 / 9) * pow(y, 8.0)
            + (-q62 / 3 - q64 / 5 - q66 / 7 - q86 / 9) * pow(y, 6.0)
            + (-q42 / 3 - q44 / 5 - q64 / 7 - q84 / 9) * pow(y, 4.0)
            + (-q22 / 3 - q42 / 5 - q62 / 7 - q82 / 9) * y * y
            + q22 / 9
            + (2 * q42) / 15
            + q44 / 25
            + (2 * q62) / 21
            + (2 * q64) / 35
            + q66 / 49
            + (2 * q82) / 27
            + (2 * q84) / 45
            + (2 * q86) / 63
            + q88 / 81
        )
        * p
    )
    var FP2 = (
        (
            (q71 * y) / 8
            - (pow(y, 7.0) * (3 * q71 + (9 * q73) / 5 + (9 * q75) / 7)) / 8
            + (q73 * y * y * y) / 8
            + (q75 * pow(y, 5.0)) / 8
        )
        * pow(p, 8.0)
        + (
            (q51 * y) / 6
            - (pow(y, 5.0) * ((7 * q51) / 3 + (7 * q53) / 5 + (7 * q75) / 9)) / 6
            + (q53 * y * y * y) / 6
            + (q75 * pow(y, 7.0)) / 6
        )
        * pow(p, 6.0)
        + (
            (q31 * y) / 4
            - (y * y * y * ((5 * q31) / 3 + (5 * q53) / 7 + (5 * q73) / 9)) / 4
            + (q53 * pow(y, 5.0)) / 4
            + (q73 * pow(y, 7.0)) / 4
        )
        * pow(p, 4.0)
        + (
            (q31 * y * y * y) / 2
            - (y * ((3 * q31) / 5 + (3 * q51) / 7 + q71 / 3)) / 2
            + (q51 * pow(y, 5.0)) / 2
            + (q71 * pow(y, 7.0)) / 2
        )
        * p
        * p
    )
    return FP1 + FP2


def J_FP(y: Float64, p: Float64) -> Float64:
    var q22 = -1.23991592
    var q42 = 1.08897876
    var q44 = -9.726553
    var q62 = -1.50465044
    var q64 = 18.273236
    var q66 = -38.99971412
    var q82 = 0.74180336
    var q84 = -9.64366612
    var q86 = 22.03387365
    var q88 = -13.05630027
    var q31 = 0.74952005
    var q51 = -0.08175407
    var q53 = 5.10578057
    var q71 = 0.04700608
    var q73 = -2.9709584
    var q75 = 9.15391675
    var FP1 = (
        (
            (q88 * pow(y, 8.0)) / 10
            + (q86 * pow(y, 6.0)) / 10
            + (q84 * pow(y, 4.0)) / 10
            + (q82 * y * y) / 10
            - q82 / 30
            - q84 / 50
            - q86 / 70
            - q88 / 90
        )
        * pow(p, 10.0)
        + (
            (q86 * pow(y, 8.0)) / 8
            + (q66 * pow(y, 6.0)) / 8
            + (q64 * pow(y, 4.0)) / 8
            + (q62 * y * y) / 8
            - q62 / 24
            - q64 / 40
            - q66 / 56
            - q86 / 72
        )
        * pow(p, 8.0)
        + (
            (q84 * pow(y, 8.0)) / 6
            + (q64 * pow(y, 6.0)) / 6
            + (q44 * pow(y, 4.0)) / 6
            + (q42 * y * y) / 6
            - q42 / 18
            - q44 / 30
            - q64 / 42
            - q84 / 54
        )
        * pow(p, 6.0)
        + (
            (q82 * pow(y, 8.0)) / 4
            + (q62 * pow(y, 6.0)) / 4
            + (q42 * pow(y, 4.0)) / 4
            + (q22 * y * y) / 4
            - q22 / 12
            - q42 / 20
            - q62 / 28
            - q82 / 36
        )
        * pow(p, 4.0)
        + (
            q22 / 18
            + q42 / 15
            + q44 / 50
            + q62 / 21
            + q64 / 35
            + q66 / 98
            + q82 / 27
            + q84 / 45
            + q86 / 63
            + q88 / 162
            - (q22 * y * y) / 6
            - (q42 * y * y) / 10
            - (q42 * pow(y, 4.0)) / 6
            - (q44 * pow(y, 4.0)) / 10
            - (q62 * y * y) / 14
            - (q62 * pow(y, 6.0)) / 6
            - (q64 * pow(y, 4.0)) / 14
            - (q64 * pow(y, 6.0)) / 10
            - (q66 * pow(y, 6.0)) / 14
            - (q82 * y * y) / 18
            - (q84 * pow(y, 4.0)) / 18
            - (q82 * pow(y, 8.0)) / 6
            - (q84 * pow(y, 8.0)) / 10
            - (q86 * pow(y, 6.0)) / 18
            - (q86 * pow(y, 8.0)) / 14
            - (q88 * pow(y, 8.0)) / 18
        )
        * p
        * p
    )
    var FP2 = (
        y
        * p
        * p
        * p
        * (p * p - 1)
        * (
            63 * q31
            + 45 * q51
            + 35 * q71
            - 105 * q31 * y * y
            - 105 * q51 * pow(y, 4.0)
            - 105 * q71 * pow(y, 6.0)
            + 45 * q51 * p * p
            + 35 * q71 * p * p
            + 35 * q71 * pow(p, 4.0)
            - 105 * q51 * pow(y, 4.0) * p * p
            + 45 * q53 * y * y * p * p
            - 63 * q53 * pow(y, 4.0) * p * p
            + 35 * q73 * y * y * p * p
            - 105 * q71 * pow(y, 6.0) * p * p
            + 35 * q73 * y * y * pow(p, 4.0)
            - 105 * q71 * pow(y, 6.0) * pow(p, 4.0)
            - 63 * q73 * pow(y, 6.0) * p * p
            - 63 * q73 * pow(y, 6.0) * pow(p, 4.0)
            + 35 * q75 * pow(y, 4.0) * pow(p, 4.0)
            - 45 * q75 * pow(y, 6.0) * pow(p, 4.0)
        )
    ) / 315
    return FP1 + FP2


def I_calc(y: Float64, r: Float64) -> Float64:
    var pi = atan(1.0) * 4.0
    var A = -1 / pi
    var B = -0.19532775
    return A * I_FA(y, r) + B * I_FB(y, r) + I_FP(y, r)


def J_calc(y: Float64, r: Float64) -> Float64:
    var pi = atan(1.0) * 4.0
    var A = -1 / pi
    var B = -0.19532775
    return A * J_FA(y, r) + B * J_FB(y, r) + J_FP(y, r)


def log(v: Float64) -> Float64:
    return external_call["log", Float64](v)


def log1p(v: Float64) -> Float64:
    return external_call["log1p", Float64](v)


def atan(v: Float64) -> Float64:
    return external_call["atan", Float64](v)


def pow(v: Float64, exp: Float64) -> Float64:
    return external_call["pow", Float64](v, exp)
