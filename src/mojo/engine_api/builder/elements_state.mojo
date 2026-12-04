from engine_api.builder.beam_integration import HingeIntegration, RegularizedHinge
from elements.joint2d_damage import Joint2DDamageDef
from elements.friction_model import FrictionModel
from elements.beam_integration import BeamPointQuadrature
from std.collections import Set


struct ElementsState:
    var pressure_nodes: Dict[Int, Int]
    var declared_element_types: Dict[Int, String]
    var element_tags: Set[Int]
    var uniform_elastic_hinges_3d: Set[Int]
    var joint_damage_models: Dict[Int, Joint2DDamageDef]
    var friction_models: Dict[Int, FrictionModel]
    var axial_section_materials: Dict[Int, Tuple[Float64, Int]]
    var uniform_beam_sections: Dict[Int, Int]
    var beam_integrations: Dict[Int, Tuple[String, List[Int], BeamPointQuadrature]]
    var regularized_hinges: Dict[Int, RegularizedHinge]
    var hinge_integrations: Dict[Int, HingeIntegration]

    def __init__(out self):
        self.pressure_nodes = {}
        self.declared_element_types = {}
        self.element_tags = Set[Int]()
        self.uniform_elastic_hinges_3d = Set[Int]()
        self.joint_damage_models = {}
        self.friction_models = {}
        self.axial_section_materials = {}
        self.uniform_beam_sections = {}
        self.beam_integrations = {}
        self.hinge_integrations = {}
        self.regularized_hinges = {}
