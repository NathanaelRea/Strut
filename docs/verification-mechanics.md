# Independent mechanics results

Both engines passed the ten baseline checks for the selected formulations.
Several more demanding variants exposed problems. For example, an elastic
force beam balances a distributed load exactly but gives the wrong cantilever
deflection. Checks of equilibrium alone would miss that error.

This is a reproducible snapshot of the [verification suite](verification.md)
on the 3.8.0 compatibility target. No result here changes solver behavior or
the parity acceptance criteria. The [original pilot](verification-results.md)
covers the tangent, trial-state and triangular surface mass findings.

## Reproduce the run

After [building the engines](verification.md#run-the-pilot) and preparing the
[reference sources](setup.md), run these commands from the repository root.

```sh
uv run scripts/command_coverage.py --json /tmp/strut-vv-inventory.json
uv run scripts/run_verification.py --with-fixed --random 4 --samples 12 --catalogue --seed 42 --inventory /tmp/strut-vv-inventory.json
```

Each engine ran 40 fixed cases, 44 generated mechanics cases, 12 generated
bilinear histories and 74 material catalogue cases. Every case used the same
input in each engine. The runner launched 1,568 Strut and 1,569 OpenSees
observations. Only OpenSees could perform the pre-analysis surface force read.
The Linux x86-64 run used the CPU binaries and the local pinned Python modules.

| Run | Passed | Contradicted | Inconclusive | Unsupported | Execution errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strut fixed | 125 | 22 | 2 | 1 | 0 |
| OpenSees fixed | 125 | 24 | 2 | 0 | 0 |
| Generated mechanics, per engine | 206 | 19 | 0 | 0 | 0 |
| Generated bilinear histories, per engine | 36 | 4 | 0 | 0 | 0 |
| Material catalogue, per engine | 64 | 10 | 0 | 0 | 0 |

Counts are individual claims. A single issue can contradict several claims
or recur under different parameters. The two inconclusive claims per engine
are the ElasticPP yield corner and the plastic active-surface PIMY operator.
The additional OpenSees contradictions concern the [surface mass](verification-results.md#discrepancies).
The other fixed contradictions occur in both engines.

The observed primary families span **92 of 462** eligible registrations.
They include 11 of 178 elements, 74 of 160 uniaxial materials, 5 of 81 nD
materials and 2 of 43 sections. The other 370 families remain unprobed.
Many counted families have only one trial-history observation pair. A registered
spelling, embedded object or passing example does not establish coverage of
all formulations. The generated `coverage.md` and `report.json` give the
per-engine property matrix and the missing families.

## Baseline properties

| Property | Test and result in both engines |
| --- | --- |
| Rigid translation | Equal prescribed motions induced zero axial force in linear and corotational trusses. The runner also checked achieved motions. |
| Rigid rotation | Infinitesimal rotation gave zero force for a linear truss. Finite rotation gave zero force for a corotational truss and the expected projected strain cos(θ) − 1 for a linear truss. |
| Static equilibrium | Independently resolved joint forces, support reactions, force sums, shifted-origin moments and virtual work passed on an asymmetric two-bar model. Closing the triangle and freeing it gave a symmetric, positive semidefinite matrix with precisely three rigid modes. |
| Energy conservation | Average-acceleration Newmark preserved kinetic plus elastic energy for an undamped oscillator. A separate phase test and step halvings checked accuracy. |
| Units | Converting geometry, areas, loads and moduli from N–m to kN–mm and transforming results back preserved displacement, reaction and axial force. |
| Rotational invariance | A translated, rotated truss with rotated loads and fully fixed anchors gave the transformed solution. The beam load test also rotated the cantilever. |
| Reciprocity | The two independent load patterns satisfied Maxwell–Betti cross-work equality. |
| Superposition | Adding the patterns added the displacements, reactions and bar forces. Renumbering, element order, changing solver and replacing a tied apex by direct elimination also passed. |
| Dissipation | A stabilized ElasticPP cycle returned to the same stress and plastic strain. Signed work was 0.5, equal to 4σᵧ(εₘₐₓ − εᵧ). The elastic loop returned zero. The path includes every corner. |
| Mesh convergence | The plane-stress quadrilateral reproduced constant strain and stress on a distorted patch. A separate manufactured solution attained the predicted orders below. |

### Spatial and temporal error

The [continuum experiment](../tests/verification/continuum.py) prescribes
**u** = (0.17, −0.11) x(1−x)y(1−y) on a unit square with homogeneous
boundary displacement. It integrates the body load −div σ(**u**) against
the shape functions to provide consistent nodal loads. It measures the error
inside the cells using quadrature, including the strain error weighted by
the plane-stress constitutive matrix. This isolates interpolation, assembly
and solution error from the engine's built-in body-load command.

| Elements per side | Relative displacement L² error | Observed order | Relative energy-norm error | Observed order |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.0710951 | — | 0.252227 | — |
| 8 | 0.0175771 | 2.0161 | 0.125272 | 1.0097 |
| 16 | 0.00437998 | 2.0047 | 0.0625337 | 1.0024 |

The assertion allows 0.2 deviation from orders two and one and separately
caps the finest relative errors at 0.02 and 0.13. These thresholds are
specific to this smooth problem and mesh sequence.

The [rotating mass](../tests/verification/rotation.py) checks central
force balance and angular momentum about the pivot. For average-acceleration
Newmark and zero endpoint torque, the trapezoidal updates imply that
*m* (**r** − Δt² **a** / 4) × **v** is constant. Physical angular momentum
*m* **r** × **v** had maximum relative errors of 0.0007713, 0.0001936 and
0.00004841 at 24, 48 and 96 steps. They decrease by about four on each
halving. Demanding exact physical conservation at a fixed step would
incorrectly flag an integration error as an implementation defect.

Other passing controls include a freely moving pair's linear momentum and
center of mass, Rayleigh damping work, a perfect J2 radial return with
unloading and reversal under two pressure histories, elastic fiber
integration and subdivision, and the zero-hardening limit of Steel01.
The restart check rebuilds the analysis with `wipeAnalysis` while retaining
the committed domain. File checkpoint round trips remain limited by the
[documented header mismatch](opensees-bugs.md#filedatastore-checkpoints-use-different-domain-header-widths-for-save-and-restore).

## Additional shared discrepancies

| Fixed experiment | Independent expectation | Observation in each engine |
| --- | --- | --- |
| [Elastic force beam under uniform load](opensees-bugs.md#elasticforcebeamcolumn-omits-element-loads-from-basic-compatibility) | Tip axial displacement 0.000296107 and transverse displacement −0.01767325 from Euler–Bernoulli theory. Consistent nodal loads give the same solution. | Distributed loading gave 0 and −0.02356433. Reversing the element changed axial displacement to 0.000592214. Reactions passed. |
| [Consistent axial beam mass](opensees-bugs.md#elasticforcebeamcolumn-advertises-and-ignores--cmass) | Integrating the squared tip shape function gives ρL/3 and an eigenvalue of 1,320.7101. | The force beam gave 880.47337 with or without `-cMass`, consistent with ρL/2. The displacement beam control passed. This tests the advertised option. |
| [Corotational rigid offsets](opensees-bugs.md#corotational2d-uses-inconsistent-entries-when-applying-rigid-offsets-to-its-tangent) | The unloaded force derivative follows from beam and hinge flexibilities in series and the offset arm transformation. | The maximum absolute difference between analytical and extrapolated force derivatives was about 4 × 10⁻⁹. The reported tangent differed by 9.93239. Zero offsets passed. |
| [Skew rebar](opensees-bugs.md#skew-angle-plane-stress-rebar-returns-misplaced-tangent-terms) | With one free horizontal corner motion, integrate E(c²y + csx)² over the unit square, where c and s are the cosine and sine of 30°. | Force divided by achieved motion gave 412.37976, matching the integral. The assembled stiffness was 423.81806. |
| [J2 cyclic bounding surface](opensees-bugs.md#j2cyclicboundingsurface-uses-integer-division-in-the-tangent) | In elastic stage zero, uniform constrained extension gives K + 4G/3 = 173,333.33 for the specified bulk and shear moduli. | Both the matrix and the reciprocal displacement indicated 160,000. This tests the elastic modulus contract. The experiment alone cannot isolate a particular source expression. |
| [FullGenLapack](opensees-bugs.md#fullgenlapack-normalizes-coupled-mass-with-mass-row-sums) | Each mass-normalized vector has φᵀMφ = 1 for the analytical coupled mass. | The two norms squared were 0.992663 and 0.334157. Eigenvalues, normalized residuals, orthogonality and scale-independent completeness passed. |
| [CorotTruss2 excitation](opensees-bugs.md#corottruss2-omits-uniform-excitation-loading-from-its-own-mass) | A uniform ramp acceleration is equivalent to the imposed load −M**1**a. | Uniform excitation left the mass stationary. The explicit load followed the discrete analytical solution. The Truss2 control passed. |
| [Sliding contact](opensees-bugs.md#zerolengthcontact2d-resets-sliding-shear-at-commit) | Equilibrium with the auxiliary spring and the Coulomb limit gives shear ±8.25147. | Committed force readback gave zero sliding shear. The solved displacements, pressure, corrected normal gap and sticking force passed. This locates a readback discrepancy. |

## Discarded trials

The [catalogue sweep](../tests/verification/catalogue.py) extracts only
literal numeric constructor arguments from selected fixtures. It never runs
the fixture or uses its expected outputs. Both arms first set and commit zero.
Each then makes four accepted steps, alternating sign. One arm first tries a
larger excursion and the other reapplies the last accepted strain. Each arm
runs twice in fresh processes. The reducer deletes whole pairs while preserving
the signs of the stress and tangent discrepancies. The mandatory zero pair
is excluded from the pair counts below.

| Family | Remaining pairs | Final stress or force after detour | Control |
| --- | ---: | ---: | ---: |
| SteelFractureDI | 4 | −158.481 | −149.618 |
| OriginCentered | 2 | −1.24236 | −2.97836 |
| HyperbolicGapMaterial | 2 | −7.10563 | 0 |
| FRPConfinedConcrete02 | 1 | 0 | −5.37023 |
| Hardening | 1 | −20.9503 | −258.451 |
| ECC01 | 1 | −13.8527 | −21.9595 |
| SelfCentering | 4 | −8.59059 | −6.87900 |
| QzSimple1 | 2 | −33.7069 | −51.3252 |
| PySimple2 | 1 | −35.9260 | −38.7859 |
| QzSimple2 | 3 | −68.1528 | −122.316 |

Both engines gave the displayed results. These witnesses show sensitivity
to discarded trials under the tester protocol. Each model needs its own
contract review before assigning cause. For example, some soil springs
substep from the most recent trial. Giving Elastic2 a different first trial
also changes its reference strain, which is why initialization is fixed.
See the [source audit](opensees-bugs.md#discarded-uniaxial-trials-can-change-the-response-after-a-commit).
The generated summary links each reduced arm to its standalone deck.

### Excluded wall constituents

An exploratory run produced identical but physically implausible stresses
in both trial arms for standalone ConcreteZ01 and ConcreteL01. Their magnitudes
in one OpenSees run exceeded 10²⁰⁰. These materials depend on
[wall parameters](opensees-bugs.md#concretez01-reads-wall-variables-before-standalone-compression-initializes-them)
supplied by a surrounding panel. Repeated identical observations cannot
establish correct initialization. The snapshot excludes both from the
standalone sweep and leaves them unprobed pending a panel-level experiment.

## Separate Strut readback failure

During development the [plane-strain quad reproducer](research/quad-plane-strain-readback.tcl)
solved a linear extension problem, then the Strut CPU CLI exited with SIGILL
in `_element_force_global_for_recorder` on `eleForce 1`. OpenSees returned
the eight force components (−1/2, −1/6, 1/2, −1/6, 1/2, 1/6, −1/2, 1/6).
Run the reproducer in a fresh process using the [Tcl replay commands](verification.md#evidence-and-replay).
This manual reproducer is outside the default suite. The constrained-modulus
probe uses displacements and the assembled stiffness, so its evidence
does not depend on this readback. The solver was left unchanged.
