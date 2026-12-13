from engine_api.case_builder import CaseBuilder, require_builder
from solver.run_case.input_types import (
    DampingInput,
    ElementRayleighCoefficients,
    ElementInput,
    RayleighCoefficient,
    RayleighInput,
)


def has_damping(self: CaseBuilder, tag: Int) -> Bool:
    for damping in self.input.dampings:
        if damping.tag == tag:
            return True
    return False


def add_damping(mut self: CaseBuilder, var damping: DampingInput) raises:
    require_builder(damping.tag >= 0 and (damping.beta > 0.0 or len(damping.filters) > 0))
    require_builder(not has_damping(self, damping.tag))
    self.input.dampings.append(damping^)


def set_rayleigh(
    mut self: CaseBuilder, alpha: Float64, beta: Float64, initial: Float64, committed: Float64
):
    var damping = RayleighInput()
    damping.has_rayleigh = True
    damping.alpha_m = alpha
    damping.beta_k = beta
    damping.beta_k_init = initial
    damping.beta_k_comm = committed
    self.analysis_state.rayleigh = damping^
    for tag in self.nodes.keys():
        self.analysis_state.node_rayleigh[tag] = alpha


def _update_element_factors(mut damping: RayleighInput, tag: Int, factors: SIMD[DType.float64, 4]):
    for i in range(len(damping.element_factors)):
        if damping.element_factors[i].tag == tag:
            damping.element_factors[i].factors = factors
            return
    damping.element_factors.append(ElementRayleighCoefficients(tag, factors))


def supports_element_rayleigh(kind: String) -> Bool:
    return kind in ["truss", "corotTruss", "zeroLength", "elasticBeamColumn2d"]


def set_element_rayleigh(mut self: CaseBuilder, tag: Int, factors: SIMD[DType.float64, 4]) raises:
    for element in self.input.elements:
        if element.id == tag:
            require_builder(supports_element_rayleigh(element.type))
            self.analysis_state.rayleigh.has_rayleigh = True
            _update_element_factors(self.analysis_state.rayleigh, tag, factors)
            return
    raise Error("unknown Rayleigh damping element")


def _update_coefficient(mut coefficients: List[RayleighCoefficient], tag: Int, value: Float64):
    for i in range(len(coefficients)):
        if coefficients[i].tag == tag:
            coefficients[i].coefficient = value
            return
    coefficients.append(RayleighCoefficient(tag, value))


def _omit_global(mut coefficients: List[RayleighCoefficient], global_value: Float64):
    var overrides: List[RayleighCoefficient] = []
    for coefficient in coefficients:
        if coefficient.coefficient != global_value:
            overrides.append(coefficient)
    coefficients = overrides^


def add_damping_region(
    mut self: CaseBuilder,
    tag: Int,
    node_tags: List[Int],
    element_tags: List[Int],
    node_only: Bool,
    element_only: Bool,
    coefficients: Tuple[Float64, Float64, Float64, Float64],
) raises:
    if tag in self.analysis_state.regions:
        raise Error("duplicate region " + String(tag))
    var nodes: List[Int] = []
    for node in node_tags:
        if node in self.nodes and node not in nodes:
            nodes.append(node)
    var elements: List[Int] = []
    for element in element_tags:
        if element in self.elements_state.element_tags and element not in elements:
            elements.append(element)
    if len(elements) > 0 and not element_only and not node_only:
        nodes.clear()
        for id in elements:
            for element in self.input.elements:
                if element.id == id:
                    for node in _element_nodes(element):
                        if node not in nodes:
                            nodes.append(node)
    elif len(element_tags) == 0 and not node_only:
        for element in self.input.elements:
            var selected = True
            for node in _element_nodes(element):
                selected = selected and node in nodes
            if selected:
                elements.append(element.id)
    var (alpha, beta, initial, committed) = coefficients
    if alpha == 0 and beta == 0 and initial == 0 and committed == 0:
        self.analysis_state.regions[tag] = (nodes^, elements^)
        return
    var damping = self.analysis_state.rayleigh

    for node in nodes:
        self.analysis_state.node_rayleigh[node] = alpha
        _update_coefficient(damping.node_alpha_m, node, alpha)
    for id in elements:
        for element in self.input.elements:
            if element.id != id:
                continue
            if (
                element.type in ["truss", "zeroLength", "CoupledZeroLength", "twoNodeLink"]
                and not element.do_rayleigh
            ):
                continue
            if supports_element_rayleigh(element.type) or (
                element.type == "forceBeamColumn3d"
                and alpha == damping.alpha_m
                and beta == damping.beta_k
                and initial == damping.beta_k_init
            ):
                _update_element_factors(
                    damping, id, SIMD[DType.float64, 4](alpha, beta, initial, committed)
                )
                continue
            if beta != damping.beta_k or committed != damping.beta_k_comm:
                raise Error("unsupported region betaK or betaKComm override")
            if alpha != damping.alpha_m and (element.rho != 0.0 or element.element_mass != 0.0):
                raise Error("unsupported region alphaM override on element mass")
            if element.type == "elasticBeamColumn2d":
                _update_coefficient(damping.element_beta_k_init, id, initial)
            elif initial != damping.beta_k_init:
                raise Error("unsupported region betaKInit override outside elasticBeamColumn2d")
    _omit_global(damping.node_alpha_m, damping.alpha_m)
    _omit_global(damping.element_beta_k_init, damping.beta_k_init)
    damping.has_rayleigh = True
    self.analysis_state.rayleigh = damping^
    self.analysis_state.regions[tag] = (nodes^, elements^)


def _element_nodes(element: ElementInput) raises -> List[Int]:
    if element.node_count > 4:
        raise Error("unsupported region on elements with more than four nodes")
    var nodes: List[Int] = [element.node_1, element.node_2, element.node_3, element.node_4]
    nodes.resize(element.node_count, -1)
    return nodes^
