# Independent verification probes on Strut and OpenSees 3.8.0

These small CPU experiments test the [proposed verification framework](independent-verification.md). Each engine runs each input in a fresh process. No saved parity output enters the calculations. The examples target existing suspicions in the [upstream log](../opensees-bugs.md). They establish specific discrepancies and controls, not a defect rate or a validation claim.

## What the probes distinguish

| Claim and trial point | Independent expectation | Strut | OpenSees Tcl | Finding |
| --- | ---: | ---: | ---: | --- |
| Elastic slope at 0.01 | 1000 | 1000 | 1000 | Smooth control |
| ElasticPP slope at first yield | Left 1000, right 0 | 0 | 0 | One sided, no classical derivative |
| JankowskiImpact slope at −0.05 | +300 | −300 | −300 | Both violate the derivative contract |
| BWBN slope at 0.125 | ≈11661.061 | 45485.412147 | 45485.412147 | Both inconsistent with the stress update |
| Bidirectional plastic section at (0.012, 0.016) | Full matrix below | Matches | Matches | Coupled control |
| Hardening stress after a superseded plastic trial | 2 | −7.0909090909 | −7.0909090909 | Trial history leaks into a later response |
| Flat parallel truss stiffness | 600 | 600 | 600 | Additivity control |
| Regrouped parallel truss stiffness | 600 | 900 | 900 | Both violate additivity despite consistent tangents |
| Initial eigenvalue with surface density 3 | 50 | 50 | 100 | Only Strut meets this lumped mass check |

These are signed stress or resisting-force derivatives in consistent arbitrary units. For the uniaxial tangent and damping definitions see [OpenSees material developer guide, equations 2 and 3](https://opensees.berkeley.edu/OpenSees/NewMaterial.pdf#page=4). A discrepancy with a derivative has narrower scope than a discrepancy with the physical force law.

### Smooth slopes and a false alarm at yield

The tester commits every second call. These are single calls from virgin state, with zero rate. The two engines gave the same printed results. Each entry below is the centered slope of the observed stresses.

| Material | h = 0.001 | h = 0.0001 | h = 0.00001 | h = 0.000001 |
| --- | ---: | ---: | ---: | ---: |
| Elastic | 1000 | 1000 | 1000 | 1000 |
| ElasticPP | 500 | 500 | 500 | 500 |
| JankowskiImpact | 299.992187 | 299.999922 | 300.000000 | 300.000000 |
| BWBN | 11661.7501 | 11661.0680 | 11661.0600 | 11661.0500 |

**ElasticPP** illustrates why a stable centered difference can be misleading. At the yield point the stress is 10. At ±0.0001 the two stresses are 9.9 and 10, giving incompatible one-sided slopes at every scale. The returned value selects the plastic side. A centered-only test would confidently flag a false positive.

**[JankowskiImpact](../opensees-bugs.md#jankowskiimpact-returns-the-negative-of-the-stress-derivative)** has positive penetration p = gap − strain = 0.04. On this closed, zero-rate branch the observed stress is −8, consistent with −1000 p^1.5. Differentiating with respect to signed strain gives +1500 √p = +300. At h = 0.0001 the measured endpoints are −8.0300187422 and −7.9700187578. The factor dp/dε = −1 explains the sign. This run does not exercise the approach damping term.

**[BWBN](../opensees-bugs.md#bwbn-reports-a-tangent-inconsistent-with-its-residual-derivative)** uses the [cyclic case parameters](../../tests/fixtures/strut_parity/material_bwbn.tcl) on one positive increment x from zero. At h = 0.00001 the endpoints are 2639.1124434 and 2639.3456646. The tester rounds these large stresses to 11 significant digits. A smaller h eventually worsens the estimate.

A separate bisection of the positive-branch residual checks the diagnosis. Write g = z − x Φ(z) H(z,x). The implicit slope is dz/dx = Φ(H + x Hₓ) / [1 − x(Φ′H + ΦH_z)]. In [BWBN.cpp](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/material/uniaxial/BWBN.cpp#L133-L216) the numerator uses H − Hₓ in place of H + x Hₓ. The following reconstruction uses the residual from the source, independently solves it without Newton or its gradient, and differences the resulting stress. The bracket [0, x] has opposite residual signs at its endpoints for these inputs. It gives 2639.22906295 and a slope of about 11661.061 at h = 0.000001. This checks consistency with the chosen equation. A test of the equation itself needs an independent specification.

```python
from math import exp


def stress(x):
    lo, hi = 0.0, x
    for _ in range(60):
        z = (lo + hi) / 2
        e = 0.97 * 24000 * x * z
        a = 0.6 * (1 - exp(-0.7 * e))
        b = (0.20 + 0.001 * e) * (0.05 + a)
        H = 1 - a * exp(-(((z - 0.4 * 0.6 ** (-1 / 1.6)) / b) ** 2))
        g = z - x * (1 - 0.6 * z**1.6) * H
        if g > 0:
            hi = z
        else:
            lo = z
    return 24000 * (0.03 * x + 0.97 * z)


for h in (1e-4, 1e-5, 1e-6, 1e-7):
    print(h, stress(0.125), (stress(0.125 + h) - stress(0.125 - h)) / (2 * h))
```

### Coupling, hidden history and assembly

**Bidirectional** uses a circular yield surface, modulus 1000, initial radius 10 and combined hardening 52. From zero the elastic predictor has norm 20 and direction n = (0.6, 0.8). Consistency gives a plastic multiplier (20 − 10)/(1000 + 52). The returned force has magnitude 20 − 1000 × (10/1052) = 10.49429658. The radial stiffness is 1000 × 52/1052, the transverse stiffness is the force magnitude divided by 0.02. Projecting these onto nnᵀ and I − nnᵀ gives the matrix below. Both engines returned the force (6.2965779468, 8.3954372624). See the [section fixture](../../tests/fixtures/strut_parity_geo/bidirectional_section.tcl) and [return map](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/material/section/Bidirectional.cpp#L237-L293).

```text
           Reported and derived             Centered difference, h = 1e-5
P      [ 353.612167  -228.136882 ]          [ 353.612195  -228.136885 ]
Vy     [-228.136882   220.532319 ]          [-228.136850   220.532365 ]
```

**[Hardening](../opensees-bugs.md#hardening-can-commit-plastic-history-from-a-rejected-trial)** replaces one trial before committing. The two runs first try 0.0005 or 0.02, then both accept 0.001 with stress 1. Neither calls explicit revert. The next trial 0.002 should be elastic with stress 2 under a trial-from-commit contract. The plastic detour alone changes it to −7.0909090909, exactly what a retained plastic increment (20 − 10)/1100 predicts. The tangent is 1000 in both paths. This isolates trial replacement. Explicit rollback is a separate experiment.

**[Parallel](../opensees-bugs.md#nested-parallel-sections-share-their-force-and-stiffness-workspaces)** compares a unit-length axial truss with four elastic components and the same model with the first pair grouped. The energy is ½(100 + 200 + 100 + 200)u² for either arrangement. At u = 0.0099, 0.0100 and 0.0101 the free-end forces are (5.94, 6, 6.06) flat and (8.91, 9, 9.09) grouped. Their slopes match the respective 1×1 assembled matrices 600 and 900. Only the flat form satisfies additivity. This uses constant stiffness, so the assembly time of the last Newton matrix cannot explain the difference.

**[TriSurfaceLoad](../opensees-bugs.md#trisurfaceload-evaluates-its-mass-before-initializing-the-area-vector)** uses a triangle of area 1 with the element's equal nodal lumping rule. One vertical DOF is free, with mass 1 and a unit-length truss of stiffness 100. Its eigenvalue is 100/(1 + ρH/3). Both engines return 100 at zero surface density. At density 3 the first query gives 50 in Strut and 100 in OpenSees. In a fresh OpenSees process, inserting a read of the zero pressure force before the eigen query restores 50. This isolates a dependence on evaluation order without changing any physical inputs. Strut live Tcl rejects that additional read before analysis, so only the direct query is comparable. See [area calculation](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/element/surfaceLoad/TriSurfaceLoad.cpp#L265-L271) and [mass assembly](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/element/surfaceLoad/TriSurfaceLoad.cpp#L490-L509).

## Repeat the observations

Run from the repository root on Linux. The source reference is [v3.8.0 at 6e55293](../../tests/fixtures/opensees/reference-data.lock.json). The locked executable banner reported 3.8.0 at ab407ed3d73d4dd3a166dac7fa8c3f199067adf6. These identifiers differ. Source links explain candidate mechanisms and the executable measurements stand separately. The Strut checkout was 50ed6f95e76d906661cf62692baf78d0ecc676ed. SHA-256 digests for this run were

```text
1c6dc46ebf4116842092d556b5731be1d5028705be2ada5e796b3a3e4d342f91  OpenSees
cf2508338f4c21d6d7581b0fbd53968df04c684a9fb305c211d310e21cf63ee2  build/strut/strut
```

Install the [locked OpenSees environment](../setup.md) if needed. Run the following shell block. To run a single engine, set `PROBE_ENGINE=strut` or `PROBE_ENGINE=opensees` in the shell first. Only the selected executable is required. To repeat the independent BWBN calculation, run the earlier Python block with `uv run python -` as well. This is a research transcript. It prints observations and fails on missing rows or process errors. There are no expected engine outputs used as assertions.

```bash
set -e
export PROBE_ENGINE="${PROBE_ENGINE:-both}"
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1
if [[ "$PROBE_ENGINE" != opensees ]]; then
    uv run python scripts/build_mojo_solver.py
    sha256sum build/strut/strut
fi
if [[ "$PROBE_ENGINE" != strut ]]; then
    source scripts/opensees_env.sh
    OS="$(strut_opensees_ready_prefix)/bin/OpenSees"
    export OS
    sha256sum "$OS"
fi
uv run python - <<'PY'
import os
import subprocess
import tempfile
from pathlib import Path


def material(law, x):
    return f"""model testUniaxial 2
uniaxialMaterial {law}
uniaxialTest 1
strainUniaxialTest {x:.17g}
puts "ROW [stressUniaxialTest] [tangUniaxialTest]"
"""


def section(x, y):
    return f"""model sectionTest 2
section Bidirectional 1 1000 10 20 32 P Vy
sectionTest 1
strainSectionTest {x:.17g} {y:.17g}
puts "ROW [stressSectionTest] [tangSectionTest]"
"""


def truss(children, x):
    return f"""model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100
uniaxialMaterial Elastic 2 200
section Uniaxial 1 1 P
section Uniaxial 2 2 P
section Parallel 3 1 2
section Parallel 4 {children}
element trussSection 1 1 2 4
timeSeries Linear 1
pattern Plain 1 1 {{load 2 1 0}}
constraints Plain
numberer Plain
system FullGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator DisplacementControl 2 1 {x:.17g}
analysis Static
if {{[analyze 1] != 0}} {{error "failed"}}
puts "ROW [nodeDisp 2 1] [eleForce 1] [printA -ret]"
"""


def evaluate(script):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "probe.tcl"
        p.write_text(script)
        cmd = (
            [engine, str(p)]
            if name == "opensees"
            else [
                engine,
                "--interactive-tcl",
                str(p),
                "--replay-mode",
                "live",
                "--output",
                d + "/out",
            ]
        )
        r = subprocess.run(
            cmd, cwd=d, capture_output=True, text=True, timeout=15, check=True
        )
        lines = (r.stdout + "\n" + r.stderr).splitlines()
        if any("WARNING" in s or "ERROR" in s for s in lines):
            raise RuntimeError(lines)
        (row,) = [s.split()[1:] for s in lines if s.startswith("ROW ")]
        return list(map(float, row))


selection = os.environ["PROBE_ENGINE"]
if selection not in ("both", "strut", "opensees"):
    raise ValueError(selection)
for name in (("opensees", "strut") if selection == "both" else (selection,)):
    engine = os.environ["OS"] if name == "opensees" else str(Path("build/strut/strut").resolve())
    print(engine)
    for law, x in [
        ("Elastic 1 1000", 0.01),
        ("ElasticPP 1 1000 .01", 0.01),
        ("JankowskiImpact 1 1000 .1 1 -.01 1.5", -0.05),
        ("BWBN 1 .03 24000 1.6 .1 .5 1 .4 .6 .7 .20 .001 .05 1e-10 100", 0.125),
    ]:
        f, k = evaluate(material(law, x))
        print(law, f, k)
        for h in (1e-3, 1e-4, 1e-5, 1e-6):
            a, b = [evaluate(material(law, z))[0] for z in (x - h, x + h)]
            print(h, a, b, (f - a) / h, (b - f) / h, (b - a) / (2 * h))
    print("section", evaluate(section(0.012, 0.016)))
    for i in (0, 1):
        for h in (1e-4, 1e-5, 1e-6):
            a, b = [
                evaluate(section(0.012 + s * (1 - i), 0.016 + s * i)) for s in (-h, h)
            ]
            print(i, h, [(b[j] - a[j]) / (2 * h) for j in (0, 1)])
    for tree in ("1 2 1 2", "3 1 2"):
        for x in (0.0099, 0.01, 0.0101):
            print(tree, x, evaluate(truss(tree, x)))
    for first in (0.0005, 0.02):
        print(
            "Hardening",
            first,
            evaluate(f"""model testUniaxial 2
uniaxialMaterial Hardening 1 1000 10 50 50
uniaxialTest 1
strainUniaxialTest {first}
strainUniaxialTest .001
set accepted [stressUniaxialTest]
strainUniaxialTest .002
puts "ROW $accepted [stressUniaxialTest] [tangUniaxialTest]"
"""),
        )
    for rho in (0, 3):
        mass = f"""model basic -ndm 3 -ndf 3
node 1 0 0 0
node 2 2 0 0
node 3 0 1 0
node 4 0 0 -1
fix 1 1 1 0
foreach i {{2 3 4}} {{fix $i 1 1 1}}
mass 1 0 0 1
uniaxialMaterial Elastic 1 100
element truss 1 4 1 1 1
element TriSurfaceLoad 2 1 2 3 0 {rho}
"""
        query = 'puts "ROW [eigen -fullGenLapack 1]"'
        print("density", rho, evaluate(mass + query))
        if name == "opensees":
            print(
                "after read", rho, evaluate(mass + "set dummy [eleForce 2]\n" + query)
            )
PY
```
