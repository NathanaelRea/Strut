from std.math import sqrt
from materials.j2_plasticity import J2Vector, J2Tangent


@fieldwise_init
struct LinearCapDefinition(ImplicitlyCopyable, Movable):
    var dimensions: Int
    var shear: Float64
    var bulk: Float64
    var slope: Float64
    var intercept: Float64
    var cap: Float64

    def strength(self, trace: Float64) -> Float64:
        return self.intercept + self.slope * trace

    def initial_tangent(self) -> J2Tangent:
        return J2Tangent(fill=0.0)


struct LinearCapPoint(ImplicitlyCopyable, Movable):
    var committed: J2Vector
    var plastic: J2Vector
    var strain: J2Vector
    var stress: J2Vector
    var tangent: J2Tangent

    def __init__(out self):
        self.committed = J2Vector(fill=0.0)
        self.plastic = J2Vector(fill=0.0)
        self.strain = J2Vector(fill=0.0)
        self.stress = J2Vector(fill=0.0)
        self.tangent = J2Tangent(fill=0.0)

    def __init__(out self, *, copy: Self):
        self.committed = copy.committed.copy()
        self.plastic = copy.plastic.copy()
        self.strain = copy.strain.copy()
        self.stress = copy.stress.copy()
        self.tangent = copy.tangent.copy()

    def commit(mut self):
        self.committed = self.plastic.copy()

    def evaluate(mut self, mat: LinearCapDefinition, engineering: J2Vector):
        var G = mat.shear
        var K = mat.bulk
        var theta = mat.slope
        var cap = mat.cap
        for i in range(6):
            self.strain[i] = -engineering[i] * (1.0 if i < 3 else 0.5)
        var p_old = self.committed[0] + self.committed[1] + self.committed[2]
        var trace = self.strain[0] + self.strain[1] + self.strain[2]
        var trial_trace = 3.0 * K * (trace - p_old)
        var trial_dev = J2Vector(fill=0.0)
        var squared_norm = 0.0
        for i in range(6):
            var strain_dev = self.strain[i] - trace / 3.0 if i < 3 else self.strain[i]
            var plast_dev = self.committed[i] - p_old / 3.0 if i < 3 else self.committed[i]
            trial_dev[i] = 2.0 * G * (strain_dev - plast_dev)
            squared_norm += (1.0 if i < 3 else 2.0) * trial_dev[i] * trial_dev[i]
        var trial_norm = sqrt(squared_norm)
        var cap_strength = mat.strength(cap)
        var trial_strength = mat.strength(trial_trace)
        var transition = cap_strength + 2.0 * G / (9.0 * K) * (cap - trial_trace) / theta
        var mode = -1
        if trial_trace <= cap and trial_norm <= cap_strength:
            mode = 1
        elif trial_trace <= cap and trial_norm >= cap_strength and trial_norm <= transition:
            mode = 2
        elif trial_norm <= trial_strength and trial_trace >= cap:
            mode = 4
        elif trial_norm >= transition:
            mode = 3

        var stress_trace = trial_trace
        var stress_norm = trial_norm
        var plastic_increment = 0.0
        var plastic_trace = 0.0
        var denominator = 2.0 * G + 9.0 * K * theta * theta
        if mode == 1 or mode == 2:
            stress_trace = cap
            var cap_flow = (cap - trial_trace) / (9.0 * K)
            if mode == 2:
                plastic_increment = (trial_norm - cap_strength) / (2.0 * G)
                cap_flow -= plastic_increment * theta
                stress_norm = cap_strength
            plastic_trace = -3.0 * (plastic_increment * theta + cap_flow)
        elif mode == 3:
            plastic_increment = (trial_norm - trial_strength) / denominator
            stress_norm = trial_norm - 2.0 * G * plastic_increment
            stress_trace = 9.0 * theta * K * plastic_increment + trial_trace
            plastic_trace = -3.0 * plastic_increment * theta

        var dev_scale = stress_norm / trial_norm if mode in [2, 3] else 1.0
        for i in range(6):
            var plast_dev = self.committed[i] - p_old / 3.0 if i < 3 else self.committed[i]
            var stress_dev = trial_dev[i] * dev_scale
            if mode == 2:
                plast_dev += trial_dev[i] * (plastic_increment / trial_norm)
            elif mode == 3:
                plast_dev += stress_dev * (plastic_increment / stress_norm)
            self.stress[i] = stress_dev + stress_trace / 3.0 if i < 3 else stress_dev
            self.plastic[i] = plast_dev + (p_old + plastic_trace) / 3.0 if i < 3 else plast_dev

        var tangent = J2Tangent(fill=0.0)
        for i in range(6):
            for j in range(6):
                var vol_i = 1.0 if i < 3 else 0.0
                var vol_j = 1.0 if j < 3 else 0.0
                var shear_factor = 1.0 if j < 3 else 2.0
                var dev_derivative = 2.0 * G * ((1.0 if i == j else 0.0) - vol_i * vol_j / 3.0)
                var trace_derivative = 0.0
                if mode in [2, 3]:
                    var norm_derivative = 2.0 * G * trial_dev[j] / trial_norm
                    dev_derivative = stress_norm * (
                        dev_derivative / trial_norm
                        - trial_dev[i] * norm_derivative * shear_factor / (trial_norm * trial_norm)
                    )
                    if mode == 3:
                        var flow_derivative = (
                            norm_derivative - 3.0 * theta * K * vol_j
                        ) / denominator
                        var final_norm_derivative = norm_derivative - 2.0 * G * flow_derivative
                        dev_derivative += (
                            trial_dev[i] * final_norm_derivative * shear_factor / trial_norm
                        )
                        trace_derivative = (
                            3.0 * K * vol_j + 9.0 * K * theta * flow_derivative
                        ) * shear_factor
                elif mode == 4:
                    trace_derivative = 3.0 * K * vol_j
                tangent[6 * i + j] = (
                    dev_derivative + vol_i * trace_derivative / 3.0
                ) / shear_factor
        self.tangent = tangent^
