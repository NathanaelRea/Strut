# Independent verification results

For the extended suites and catalogue, see [independent mechanics results](verification-mechanics.md).

The pilot found four discrepancies shared by Strut and OpenSees 3.8.0. Two involved reported tangents, one involved trial history, and one involved grouping parallel springs. A fifth check, the initial eigenvalue of a system with surface mass, failed only in OpenSees.

**A correct tangent can coexist with an incorrect force.** Grouping the first two of four parallel springs changed the stiffness from 600 to 900 in both engines. Both tangents matched their measured force slopes. The independent check caught the discrepancy because regrouping leaves the sum of the spring energies unchanged.

## Fixed cases

Each engine ran the same 13 cases in isolation. Each row below counts individual claims. Several claims can expose the same underlying problem. No run had an execution error.

| Engine | Passed | Contradicted | Inconclusive | Unsupported |
| --- | ---: | ---: | ---: | ---: |
| Strut | 26 | 9 | 2 | 1 |
| OpenSees | 26 | 11 | 2 | 0 |

### Discrepancies

| Case and quantity | Independent expectation | Strut | OpenSees |
| --- | ---: | ---: | ---: |
| `impact` · JankowskiImpact tangent at −0.05 | +300 | −300 | −300 |
| `bwbn` · tangent at 0.125 | 11,661.061 | 45,485.412 | 45,485.412 |
| `hardening-replaced` · stress after replacing a plastic trial | 2 | −7.090909 | −7.090909 |
| `parallel-nested` · force at displacement 0.01 | 6 | 9 | 9 |
| `parallel-nested` · axial stiffness | 600 | 900 | 900 |
| `surface-mass` · initial eigenvalue with surface density 3 | 50 | 50 | 100 |

For `impact` and `bwbn`, both engines returned the expected stresses. The measured slopes were +300 and approximately 11,661.06. The former follows from the sign of the penetration derivative. The latter agrees with implicit differentiation of a separately solved BWBN residual. This checks consistency with the chosen equation. It leaves the physical validity of the equation open.

For `surface-mass`, the one free degree of freedom has stiffness 100, nodal mass 1 and one third of a unit-area triangle's mass. Both engines returned 100 at zero surface density. At density 3, reading the surface force before the eigenvalue query changed the OpenSees result from 100 to 50. Strut's live Tcl interface does not support that extra read before analysis.

### Controls and limits

| Case | Observation in both engines |
| --- | --- |
| `elastic` | Reported and measured slopes were 1,000. |
| `yield` | At first yield, ElasticPP had one-sided slopes of 1,000 and 0. The stable centered value of 500 cannot establish a classical derivative. |
| `hardening-clean` | Stress was 2. Both the clean and replacement histories had tangent 1,000. |
| `parallel-flat` | The ungrouped springs gave force 6 and stiffness 600. |
| `bidirectional` | The plastic section passed the force and full 2×2 tangent checks, including the coupling terms. |
| `elastic-3d`, `pimy-elastic` | The stresses and all 36 matrix entries passed the elastic checks. |
| `pimy` | After plastic loading, the first diagonal entry was 173,333.33 and the measured slope was 126,197.30. The active-surface operator need not differentiate the entire substepped update. The verdict remains inconclusive. |

See the [derivations and standalone experiments](research/verification-probes.md) for the equations and loading protocols. These findings have no effect on the [compatibility policy](opensees-bugs.md).

## Reduced loading histories

With seed 42, the generator exercised 12 histories across Hardening, Steel01 and ElasticPP. Each engine passed 36 claims and contradicted four. The same two Hardening histories failed both the force prediction and the trial replacement check. Deleting whole trial/commit pairs reduced each failure to a single pair followed by the final trial. Each engine gave the values below.

| Sample | Original pairs | Reduced pairs | Stress with plastic detour | Control stress |
| --- | ---: | ---: | ---: | ---: |
| `sample-0` | 7 | 1 | −7.5479055231 | 3.0175638823 |
| `sample-6` | 3 | 1 | 22.088361676 | 5.4743941929 |

Run this reduced `sample-0` deck in a fresh process, then repeat with the first strain set to zero. Only the second assignment commits. The final tangent is 82,847.688409 in both runs.

```tcl
model testUniaxial 2
uniaxialMaterial Hardening 1 82847.688409338021 9.2961239513381511 2879.1757785443483 2492.8013156328611
uniaxialTest 1
strainUniaxialTest 0.00024800541506921482
strainUniaxialTest 2.9253205470126633e-05
strainUniaxialTest 3.6423030506090086e-05
puts "ROW [stressUniaxialTest] [tangUniaxialTest]"
```

## Reproduce the snapshot

The run used [Strut and verifier revision 703a2ae9](https://github.com/NathanaelRea/Strut/commit/703a2ae9ac5e9359f5fa673503e45a42b5440132), the locked OpenSees 3.8.0 Tcl binary and OpenSeesPy 3.8.0.0 on Linux x86-64 with Python 3.12.15 and NumPy 2.4.2. The runner limited OpenBLAS and OpenMP to one thread each and selected the Haswell OpenBLAS kernel.

Follow the [build and installation instructions](verification.md#run-the-pilot), then run both commands from the repository root. At the original revision, omit `--suite pilot` because the pilot was the only fixed suite.

```sh
uv run scripts/run_verification.py --suite pilot
uv run scripts/run_verification.py --samples 12 --seed 42
```

Each command prints its evidence directory under `build/verification/`. The generated `summary.md` links to the reduced inputs where applicable. The accompanying `report.json` records full binary hashes, raw observations, step sweeps and verdicts. These local artifacts can be regenerated without changing the tracked snapshot.
