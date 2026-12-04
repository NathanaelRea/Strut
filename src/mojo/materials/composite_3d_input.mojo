from std.collections import Array


comptime OrthotropicNDParameters = Array[Float64, 15]


@fieldwise_init
struct Composite3DInput(Copyable, Movable):
    var materials: List[Int]
    var weights: List[Float64]
    var series: Bool
    var max_iterations: Int
    var relative_tolerance: Float64
    var absolute_tolerance: Float64
    var verbose: Bool
    var strain_limits: Optional[Tuple[Float64, Float64]]
    var orthotropic: Optional[OrthotropicNDParameters]
