from elements.friction_model import FrictionModel
from std.collections import Set


struct ElementsState:
    var element_tags: Set[Int]
    var friction_models: Dict[Int, FrictionModel]
    var axial_section_materials: Dict[Int, Tuple[Float64, Int]]

    def __init__(out self):
        self.element_tags = Set[Int]()
        self.friction_models = {}
        self.axial_section_materials = {}
