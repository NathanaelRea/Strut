from materials.j2_plasticity import J2Vector


@fieldwise_init
struct InitialNDMaterialInput(ImplicitlyCopyable, Movable):
    var strain: J2Vector
    var stress: Optional[Float64]

    def __init__(out self, *, copy: Self):
        self.strain = copy.strain.copy()
        self.stress = copy.stress


struct InitialNDOffset(ImplicitlyCopyable, Movable):
    var strain: J2Vector
    var adjustable_strain: J2Vector

    def __init__(out self):
        self.strain = J2Vector(fill=0.0)
        self.adjustable_strain = J2Vector(fill=0.0)

    def __init__(out self, *, copy: Self):
        self.strain = copy.strain.copy()
        self.adjustable_strain = copy.adjustable_strain.copy()

    def set_parameter(mut self, component: Int, value: Float64):
        var first = 0 if component < 0 else component
        var end = 3 if component < 0 else component + 1
        for i in range(first, end):
            self.strain[i] += value - self.adjustable_strain[i]
            self.adjustable_strain[i] = value
