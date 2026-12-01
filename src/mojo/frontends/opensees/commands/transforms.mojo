from ..reply import Reply
from engine_api.case_builder import CaseBuilder
from engine_api.builder.transforms import TransformInput
from ..args import CommandArgs, expect, require


def handle[A: CommandArgs](mut s: CaseBuilder, command: String, args: A) raises -> Reply:
    var n = args.count()
    expect(n >= 3, "geomTransf expects type and tag")
    var kind = args.word(1)
    require(kind in ["Linear", "PDelta", "Corotational"], "geomTransf type " + kind)
    var tag = args.integer(2)
    var orientation: Optional[Tuple[Float64, Float64, Float64]] = None
    # The converter reads exactly three positional values and drops the tail.
    if n >= 6:
        require(args.token(3) != "-jntOffset", "geomTransf -jntOffset in positional orientation")
        orientation = (args.number(3), args.number(4), args.number(5))
    s.transforms[tag] = TransformInput(kind, orientation)
    return Reply()
