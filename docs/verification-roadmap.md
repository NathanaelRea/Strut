# How would we know if OpenSees is wrong?

The [parity harness](harness.md) tells us whether Strut reproduces OpenSees 3.8.0. To check the mathematics, make a prediction **before reading either engine's output** and test each engine separately. To check whether the model describes a real structure, compare its predictions with measurements.

## What the pilot taught us

The [verification runner](verification.md) checks each engine independently. Two cases from [the pilot](verification-results.md) explain why we want more than one check per problem.

**A tangent can be right for the wrong force.** In the [parallel spring test](verification-results.md), four stiffnesses sum to 600. Grouping two springs inside another parallel section leaves every spring's deformation unchanged. Both engines returned 900 after regrouping. Differentiating either engine's force gives 900 too. The independent sum catches what the derivative misses.

**Equilibrium can hold with the wrong history.** In the [two-bar test](solver-council.md), the final extension equals the permanent extension. That leaves zero elastic extension and therefore zero force. Both engines ended at 5 with one unloading step and zero with two. The joint balanced in both runs. Three other solvers agreed with the prediction. The closed-form solution sets the expectation for all five engines.

## Next investigation — follow the first wrong step

Start with the two bars. The pilot shows a change in final force but did not record the internal Newton trials. A discarded trial may have changed the plastic history. We can test that explanation.

1. Replay both paths. At each shared displacement record the joint displacement, both forces and the accepted plastic strain. If internal state is unavailable, infer the plastic strain from total extension and force using the pilot's unit bars, `p = u − 2F/1000`. Label it as inferred.
2. At the first disagreement, replay the preceding accepted history in a material tester. Compare a direct trial with one preceded by a discarded excursion. Commit the same target strain in both and apply the same next increment.
3. Check whether the discarded excursion alone reproduces the force change. To connect it to the structural run, capture the actual trial sequence and replay it. If that sequence is unavailable, keep the structural cause open. A material counterexample establishes what *can* happen.

Publish the shortest reproducer, the predicted and observed values at the first disagreement, and a nearby case that passes. Keep any instrumented build distinct from the released binary.

## Grow coverage by asking a second question

The [mechanics sweep](verification-mechanics.md) already explores generated histories, invariants and refinement. Use its gaps to choose follow-ups. Track which **quantity, branch and property** each case tests. Exercising a material once says little about unloading or reversal.

| Proposed extension | First check | Independent cross-check |
| --- | --- | --- |
| Cyclic uniaxial materials | Differentiate stress on smooth loading, unloading and reloading branches. | Derive the yield point, residual strain or loop work for a tractable parameter choice. |
| Coupled sections and elements | Perturb each deformation and compare every accessible column of the tangent. | Integrate fiber resultants independently or derive forces from strain energy for a conservative element. |
| Continuum plasticity | Check the [suspect Mohr–Coulomb shear terms](opensees-bugs.md#asdplasticmaterial3d-mohrcoulomb-uses-two-different-stress-directions) at a stress state with distinct nonzero shear components. | Differentiate the determinant of the deviatoric stress tensor independently, then check whether the discrepancy affects the flow direction and a measurable reaction. |
| Whole structures | Compare a displacement, reaction or frequency with a hand solution in a limiting case. | Vary mesh, time step and solve tolerance separately. Check how the error in that same quantity changes. |

For tangent checks, rebuild the same accepted history for each perturbation. Hold rate, temperature and time step fixed. Compare left and right slopes over several step sizes. At a sharp yield point the two slopes can legitimately differ. Record them and move the derivative check inside each branch. Verify that the reported operator is intended to differentiate that update. The [pilot research notes](research/independent-verification.md) cover trial access, numerical uncertainty and matrix conventions.

## What would change our minds?

- **A repeatable contradiction** warrants a reduced case and source review. Check units, signs, output timing and model assumptions first. Test the verifier itself with a known answer and a deliberately wrong one. Log suspected [OpenSees](opensees-bugs.md) or [OpenSeesPy](openseespy-bugs.md) behavior with affected parity cases. Keep the compatibility target and tolerances intact.
- **An unresolved discrepancy** stays open. Record what would settle it, such as a missing trial trace, a better resolved slope or a matched constitutive law in another solver. A crash or unavailable response supplies no mathematical verdict.
- **A claim about a real structure** needs experimental validation. A useful first study would fit a cyclic material law to one specimen and predict a held-out specimen's peak force, unloading stiffness and residual displacement. Choose the outputs and acceptance bounds in advance. Report measurement uncertainty, boundary conditions, parameter uncertainty and numerical error alongside the predictions.
