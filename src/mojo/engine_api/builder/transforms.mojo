from solver.run_case.input_types import ElementInput, geom_transf_tag


struct TransformInput(ImplicitlyCopyable, Movable):
    var kind: String
    var offsets: SIMD[DType.float64, 4]
    var offset_delta: SIMD[DType.float64, 2]
    var orientation: Optional[Tuple[Float64, Float64, Float64]]

    def __init__(out self, kind: String, orientation: Optional[Tuple[Float64, Float64, Float64]]):
        self.kind = kind
        self.offsets = SIMD[DType.float64, 4](0.0)
        self.offset_delta = SIMD[DType.float64, 2](0)
        self.orientation = orientation

    def apply(self, mut element: ElementInput):
        element.geom_transf = self.kind
        element.geom_tag = geom_transf_tag(self.kind)
        if self.orientation:
            var (x, y, z) = self.orientation.value()
            element.has_geom_vecxz = True
            element.geom_vecxz_1 = x
            element.geom_vecxz_2 = y
            element.geom_vecxz_3 = z
