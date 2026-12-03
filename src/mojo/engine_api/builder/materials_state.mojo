from std.collections import Dict, Set
from materials.uniaxial.core import UniMaterialDef
from materials.uniaxial.oo_hysteretic_rules import OORuleDef


struct MaterialsState:
    var backbones: Dict[Int, UniMaterialDef]
    var limit_curves: Dict[Int, List[Float64]]
    var oo_rules: Dict[Tuple[Int, Int], OORuleDef]
    var material_tags: Set[Int]
    var uniaxial_tags: Set[Int]
    var nd_tags: Set[Int]
    var generated_uniaxial_j2: Set[Int]
    var generated_elastic_moduli: List[Float64]

    def __init__(out self):
        self.backbones = {}
        self.limit_curves = {}
        self.oo_rules = {}
        self.material_tags = Set[Int]()
        self.uniaxial_tags = Set[Int]()
        self.nd_tags = Set[Int]()
        self.generated_uniaxial_j2 = Set[Int]()
        self.generated_elastic_moduli = []
