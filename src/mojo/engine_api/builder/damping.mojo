from engine_api.case_builder import CaseBuilder, require_builder
from std.collections import Set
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
    var (alpha, beta, initial, committed) = coefficients
    var has_damping = alpha != 0 or beta != 0 or initial != 0 or committed != 0
    var nodes: List[Int] = []
    var selected_nodes = Set[Int]()
    for node in node_tags:
        if node in self.nodes and node not in selected_nodes:
            selected_nodes.add(node)
            nodes.append(node)
    var elements: List[Int] = []
    # Preserve request order for -region recorders. Resolve just the requested
    # tags in one pass over the builder, whose elements need not be tag-sorted.
    var element_indices: Dict[Int, Int] = {}
    for element in element_tags:
        if element in self.elements_state.element_tags and element not in element_indices:
            element_indices[element] = -1
            elements.append(element)
    var expand_nodes = len(elements) > 0 and not element_only and not node_only
    if len(elements) > 0 and (expand_nodes or has_damping):
        var remaining = len(elements)
        for i in range(len(self.input.elements)):
            var id = self.input.elements[i].id
            if element_indices.get(id, 0) == -1:
                element_indices[id] = i
                remaining -= 1
                if remaining == 0:
                    break
    if expand_nodes:
        nodes.clear()
        selected_nodes.clear()
        for id in elements:
            var index = element_indices[id]
            if index >= 0:
                for node in _element_nodes(self.input.elements[index]):
                    if node not in selected_nodes:
                        selected_nodes.add(node)
                        nodes.append(node)
    elif len(element_tags) == 0 and not node_only:
        for i in range(len(self.input.elements)):
            ref element = self.input.elements[i]
            var selected = True
            for node in _element_nodes(element):
                selected = selected and node in selected_nodes
            if selected:
                elements.append(element.id)
                if has_damping:
                    element_indices[element.id] = i
    if not has_damping:
        self.analysis_state.regions[tag] = (nodes^, elements^)
        return
    var damping = self.analysis_state.rayleigh

    var node_coefficient_indices: Dict[Int, Int] = {}
    if len(nodes) > 1:
        for i in range(len(damping.node_alpha_m)):
            var id = damping.node_alpha_m[i].tag
            if id in selected_nodes and id not in node_coefficient_indices:
                node_coefficient_indices[id] = i
    for node in nodes:
        self.analysis_state.node_rayleigh[node] = alpha
        if len(nodes) == 1:
            _update_coefficient(damping.node_alpha_m, node, alpha)
        elif node in node_coefficient_indices:
            damping.node_alpha_m[node_coefficient_indices[node]].coefficient = alpha
        else:
            damping.node_alpha_m.append(RayleighCoefficient(node, alpha))

    var element_factor_indices: Dict[Int, Int] = {}
    if len(elements) > 1:
        for i in range(len(damping.element_factors)):
            var id = damping.element_factors[i].tag
            if id in element_indices and id not in element_factor_indices:
                element_factor_indices[id] = i
    var factors = SIMD[DType.float64, 4](alpha, beta, initial, committed)
    for id in elements:
        var index = element_indices[id]
        if index < 0:
            continue
        ref element = self.input.elements[index]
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
            if len(elements) == 1:
                _update_element_factors(damping, id, factors)
            elif id in element_factor_indices:
                damping.element_factors[element_factor_indices[id]].factors = factors
            else:
                damping.element_factors.append(ElementRayleighCoefficients(id, factors))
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
