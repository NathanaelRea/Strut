from std.math import sqrt
from materials.j2_plasticity import J2Definition, J2History, J2Tangent, J2Vector, j2_trial


@fieldwise_init
struct ContinuumJ2History(ImplicitlyCopyable, Movable):
    var material: J2History
    var transverse_strain: Float64

    def __init__(out self):
        self.material = J2History()
        self.transverse_strain = 0.0


def continuum_j2_tangent(tangent: J2Tangent) -> Float64:
    # The zero-shear, equal-transverse-strain subspace is invariant for isotropic J2.
    # The other three Schur-complement terms vanish.
    return tangent[0] - (tangent[1] + tangent[2]) * tangent[6] / (tangent[7] + tangent[8])


def continuum_j2_trial(
    definition: J2Definition,
    committed: ContinuumJ2History,
    mut current: ContinuumJ2History,
    axial_strain: Float64,
) -> Tuple[Float64, Float64]:
    var strain = J2Vector(fill=0.0)
    strain[0] = axial_strain
    strain[1] = current.transverse_strain
    strain[2] = current.transverse_strain
    var trial = j2_trial(definition, committed.material, strain)
    var initial_norm = sqrt(trial.stress[1] ** 2 + trial.stress[2] ** 2)
    for iteration in range(21):
        if iteration != 0:
            trial = j2_trial(definition, committed.material, strain)
        var norm = sqrt(trial.stress[1] ** 2 + trial.stress[2] ** 2)
        var lateral_tangent = trial.tangent[7] + trial.tangent[8]
        if lateral_tangent == 0.0:
            break
        strain[1] -= trial.stress[1] / lateral_tangent
        strain[2] = strain[1]
        # OpenSees updates the lateral strain estimate before testing
        # convergence. The returned point response is from the preceding strain.
        if norm == 0.0 or norm / initial_norm <= 1.0e-8:
            break
    current = ContinuumJ2History(trial.history, strain[1])
    return (trial.stress[0], continuum_j2_tangent(trial.tangent))
