from engine_api.case_builder import CaseBuilder
from engine_api.builder.transforms import TransformInput
from frontends.tcl.arguments import Raw, Words, expect, integer, number, require, word


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    expect(n >= 3, "geomTransf expects type and tag")
    var kind = word(w, 1)
    require(kind in ["Linear", "PDelta", "Corotational"], "geomTransf type " + kind)
    var tag = integer(interp, w, 2)
    var orientation: Optional[Tuple[Float64, Float64, Float64]] = None
    # The converter reads exactly three positional values and drops the tail.
    if n >= 6:
        require(word(w, 3) != "-jntOffset", "geomTransf -jntOffset in positional orientation")
        orientation = (number(interp, w, 3), number(interp, w, 4), number(interp, w, 5))
    s.transforms[tag] = TransformInput(kind, orientation)
