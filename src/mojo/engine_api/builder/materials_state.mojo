from std.collections import Set


struct MaterialsState:
    var material_tags: Set[Int]
    var generated_elastic_moduli: List[Float64]

    def __init__(out self):
        self.material_tags = Set[Int]()
        self.generated_elastic_moduli = []
