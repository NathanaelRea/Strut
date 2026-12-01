from solver.run_case.input_types import NDMaterialParameterUpdate, SoilParameterUpdate, StageInput


struct NDMaterialStageState:
    var bounding_cam_clay: Optional[Int]
    var soil: List[SoilParameterUpdate]
    var cyc_liq_cp: Optional[Int]
    var cyc_liq_cpsp: Optional[Int]
    var j2_cyclic_bounding_surface: Optional[Int]
    var pending: List[NDMaterialParameterUpdate]

    def __init__(out self):
        self.bounding_cam_clay = None
        self.soil = []
        self.cyc_liq_cp = None
        self.cyc_liq_cpsp = None
        self.j2_cyclic_bounding_surface = None
        self.pending = []

    def snapshot(mut self, mut stage: StageInput):
        stage.bounding_cam_clay_stage = self.bounding_cam_clay
        stage.soil_parameter_updates = self.soil.copy()
        self.soil.clear()
        stage.cyc_liq_cp_stage = self.cyc_liq_cp
        stage.cyc_liq_cpsp_stage = self.cyc_liq_cpsp
        stage.j2_cyclic_bounding_surface_stage = self.j2_cyclic_bounding_surface
        stage.nd_material_parameters = self.pending.copy()
        self.pending.clear()


def same_nd_material_stages(previous: StageInput, stage: StageInput) -> Bool:
    return (
        previous.bounding_cam_clay_stage == stage.bounding_cam_clay_stage
        and len(stage.soil_parameter_updates) == 0
        and previous.cyc_liq_cp_stage == stage.cyc_liq_cp_stage
        and previous.cyc_liq_cpsp_stage == stage.cyc_liq_cpsp_stage
        and previous.j2_cyclic_bounding_surface_stage == stage.j2_cyclic_bounding_surface_stage
        and len(stage.nd_material_parameters) == 0
    )


def insert_soil_definition[
    T: Copyable & Deinitable
](mut definitions: List[T], var definition: T, index: Int):
    definitions.append(definition^)
    var i = len(definitions) - 1
    while i > index:
        var previous = definitions[i - 1].copy()
        definitions[i - 1] = definitions[i].copy()
        definitions[i] = previous^
        i -= 1
