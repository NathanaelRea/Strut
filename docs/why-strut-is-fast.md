# Why Strut is fast

[MegaTall](../README.md#performance) takes 1,093.9 seconds in OpenSees, 26.0 seconds in Strut on one CPU thread and 8.96 seconds on eight. The **122×** speedup breaks down into **42× on one thread** and a further **2.9× from threading**.

The 42× figure compares two complete analyses. It includes how often each engine visits the elements, how it evaluates material laws and how much fill its sparse solver creates. The 2.9× gain raises a numerical question. If eight workers finish in a different order each time, how can they produce byte-identical results?

## The cost of asking for one reaction

Suppose you want the reaction at one support. In OpenSees, a [node recorder](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/recorder/NodeRecorder.cpp#L547-L552) asks the domain to calculate reactions. The [domain](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/domain/domain/Domain.cpp#L3886-L3903) reapplies loads, clears every node's reaction and walks the elements to add their resisting forces. Now ask for the reaction at the next support with a second recorder. The whole calculation runs again.

The [reconstructed Tcl](../scripts/megatall_recon/properties.py#L1108) groups 116 supports in one recorder. The [benchmark converter](../scripts/json_to_tcl.py#L1330-L1337) writes a separate recorder for each support so each history has its own file. Over 10 gravity steps and 30 earthquake steps, that gives **4,640 passes over the building**. Each pass visits 50,350 elements. Keeping the original grouping would require only 40 such passes.

[Strut’s recorder](../src/mojo/solver/run_case/recorder/__init__.mojo#L894-L944) can read the assembled internal forces and calculate just the requested degrees of freedom for ordinary reactions. When it needs a full reaction vector, consecutive recorders requesting the same kind of reaction can share that vector within a sampling pass.

This explains how two programs can write the same number of rows while doing very different amounts of work. We have no grouped-recorder timing for this comparison, so we can’t assign a fraction of the 42× speedup to those passes.

## What happens inside a step

At each Newton iteration the solver computes a displacement correction from $K_\mathrm{eff}\,\Delta u = r$. The residual $r$ measures the force imbalance at the trial displacement. In a transient analysis, the effective tangent $K_\mathrm{eff}$ includes mass and damping terms as well as stiffness. Updating the trial displacement changes the strains at thousands of material points. Even when the algorithm reuses a factorization, it still needs the new resisting forces.

In an [earlier controlled comparison](performance-log.md#2026-12-06--opensees-with-umfpack-as-a-stronger-mega-tall-baseline), both engines took **50 Newton iterations** with no fallback. Strut counted 40 factorizations. The OpenSees algorithms and iteration counts imply 40 there too. Switching OpenSees from SparseSYM to UmfPack cut its wall time from 1,766 to 1,048 seconds. That’s why the headline comparison uses UmfPack for OpenSees and SparseSYM for Strut.

### Eight material updates in one SIMD vector

Consider a shell with four Gauss points and two ConcreteS layers. Under bending, the two layers see different strains because they sit at different depths. For example, the axial strain at depth $z$ is $\varepsilon_x(z) = \varepsilon_x^0 - z\kappa_x$. Strut [packs the eight layer–point pairs](../src/mojo/sections/shell_layered_batch.mojo#L205-L280) into double-precision SIMD vectors. Each vector holds one quantity, such as axial strain, across all eight pairs.

```text
lane             0   1   2   3   4   5   6   7
layer            A   A   A   A   B   B   B   B
Gauss point      1   2   3   4   1   2   3   4
plastic mask     0   1   0   0   1   1   0   0   (example)
```

SIMD means a single instruction operates on multiple data values. The points can still follow different branches of the material law. In this example the [plastic correction](../src/mojo/sections/shell_layered_batch.mojo#L115-L140) runs on the vector, but only lanes 1, 4 and 5 select the corrected stress. The other lanes retain their uncorrected trial stresses.

The sum through the thickness needs more care. Lanes 0 and 4 contribute to the same point. Strut [accumulates across four points in parallel](../src/mojo/sections/shell_layered_batch.mojo#L397-L445), adding layer A first and then B at each point. This preserves the scalar addition order even when a section has dozens of layers.

Rounding matters inside the material law too. The [solver build](../scripts/mojo_target.py#L8-L10) disables automatic contraction of a multiply and add into a single operation, which would round once instead of twice. The [shell test](../tests/mojo/test_shell_layered_batch.mojo) compares the bits of stresses, tangents and material state after each trial, including repeated trials and reversions to a committed state.

In a [paired test of the batched shell routine](performance-log.md#element-state-determination), the profiler counted 1,345,896 shell calls in both builds. Time inside the shell calculation fell from 5.65 to 2.79 seconds on one thread. Total time fell from 31.45 to 28.27 seconds. On eight threads both builds took 10.57 seconds.

### Parallel assembly with a fixed addition order

Three elements contribute $a$, $b$ and $c$ to one entry of the global tangent. In double precision, $a = 10^{16}$, $b = -10^{16}$ and $c = 1$ give

```text
(a + b) + c = 1
(a + c) + b = 0
```

Atomic addition prevents workers from overwriting each other’s contributions. It still lets the order of arrival decide which sum the solver gets.

Strut’s [assembly pipeline](../src/mojo/solver/assembly/parallel_elements.mojo#L1-L21) reserves a separate slot for each element in a batch. Workers write local matrices and forces into those slots. The calling thread then adds them to the global system in element order, a step called *scatter*. Two buffers let scatter overlap the next batch of element calculations.

```text
                 time →
workers          compute A    compute B    compute C
calling thread                scatter A    scatter B    scatter C
```

Batch C can reuse A’s storage as soon as scatter A finishes. The [multi-batch tests](../tests/unit/test_multi_batch_threads.py) compare recorder files byte for byte at one, two, four and eight threads.

## How Strut factors the tangent

For a symmetric effective tangent $K$, Strut factors $PKP^T = LDL^T$. The permutation $P$ reorders rows and columns together, $L$ is lower triangular with ones on its diagonal, and $D$ is diagonal.

### How ordering changes the work

Eliminating an equation connects its remaining neighbors. Entries that appear in the factor where the original matrix had structural zeros are called *fill*.

Take a cycle A–B–C–D–A with three extra connections, E–B, F–C, and G–D. The example order puts leaves F and E first. Eliminating B before E would create entries connecting E to A and C. With E already eliminated, removing A introduces only the B–D connection. Here are the lower triangles before and after accounting for fill. An `x` marks an original entry, `+` marks fill, and dots mark structural zeros.

```text
       K in order F E A B C D G       L pattern in the same order
                  F E A B C D G                    F E A B C D G
                F x                              F x
                E . x                            E . x
                A . . x                          A . . x
                B . x x x                        B . x x x
                C x . . x x                      C x . . x x
                D . . x . x x                    D . . x + x x
                G . . . . . x x                  G . . . . . x x
```

On a building, the same principle motivates *nested dissection*. Find a small set of equations whose removal separates the graph into independent regions. Order each region recursively and put the separating equations last. Eliminating the interior of one region then creates no fill in the interior of another.

In an [earlier MegaTall experiment](performance-log.md#ordering-factorization-slices-assembly-and-fiber-state-on-c7a3df51), multilevel nested dissection cut the estimated work per factorization from **81.6 to 31.5 billion floating-point operations**. One-thread factorization time fell from 814 to 361 ms. Strut [estimates the work and storage](../src/mojo/solver/sparse_ldlt.mojo#L1209) before choosing an ordering because the best choice depends on the graph.

### From sparse columns to dense panels

In the [elimination tree](../src/mojo/solver/sparse_ldlt.mojo#L796), a column’s parent is the first nonzero row below its diagonal in the factor pattern. In the example, B’s parent is C. Below the B–C diagonal block both columns have exactly the same row list, just D. They form a *supernode*. Strut [packs consecutive columns](../src/mojo/solver/sparse_ldlt.mojo#L4636) along such chains into panels, allowing a small amount of padding when the lists differ.

```text
Column tree                     After grouping

    E   A   F                   E   A
     \ /    |                    \ /
      B     |                   [B C] <- F
       \   /                      |
         C                      [D G]
         |
         D
         |
         G
```

A supernode stores a triangular diagonal block and a dense rectangle beneath it. After applying earlier updates, Strut factors the diagonal block and computes the rectangle. The next panel then uses those values in an update. For B and C the rectangle has just one row, so the update targets one entry.

```text
      B    C
  B [ 1         ]  Contributions from B and C to the diagonal at D
  C [ l_CB 1    ]  K_DD <- K_DD - [l_DB l_DC] diag(d_B,d_C) [l_DB l_DC]^T
  D [ l_DB l_DC ]
```

For a single sparse column, the solver needs row indices to find the entries to update. A panel shares one row list across many columns. Inside the rectangle, a [dense kernel](../src/mojo/solver/sparse_ldlt.mojo#L2638) can multiply and add whole runs of values without looking up a row index for each one. Symbolic analysis builds the ordering, panel layout, and update maps from the sparsity pattern. The numeric factorization fills those panels with values.

To solve for the correction, Strut permutes the residual, solves successively with $L$, $D$ and $L^T$, then undoes the permutation. A new right-hand side alone requires only those solves.

## What can the next step reuse?

**Same pattern, different values.** A change in material stiffness can leave the connectivity intact. Strut can keep the ordering and panel layout while recomputing the numbers in the factors. On MegaTall, [sharing the symbolic analysis](performance-log.md#factorization-fronts-stage-reuse-residual-band-lu-and-fiber-trial-state-on-8fbe216d) between gravity and shaking cut measured setup time from 1.77 to 0.88 seconds in an earlier test under load.

**Same values too.** Strut can reuse the factors themselves. A hash screens candidate matrices, then a bitwise comparison checks equality. In [one dynamic shell example](performance-log.md#2026-12-08--speed-up-prototypes-on-34dd11dd) this cut a single-thread run from 2.11 to 1.01 seconds. On MegaTall the same change made no measurable difference. All 40 factorizations remained in the published tower run.

## Different schedules, identical CPU factors

In the tree above, E, A and F can finish in any order. Panel `[B C]` waits for all three. As branches merge, fewer panels are ready at once. To keep workers busy near the root, Strut also splits a large panel into [disjoint blocks of rows](../src/mojo/solver/sparse_ldlt.mojo#L3124).

Each worker applies the [same ordered list of incoming updates](../src/mojo/solver/sparse_ldlt.mojo#L2664) to its rows. One subtlety is the choice between a scalar loop and a blocked matrix kernel. If that choice depended on the height of a worker’s slice, adding workers could change the arithmetic. Strut [chooses the kernel from the full update dimensions](../src/mojo/solver/sparse_ldlt.mojo#L2734) before processing the slice.

The [threaded factor test](../tests/mojo/test_sparse_ldlt.mojo#L258-L300) reverses and scrambles task priorities, then compares every 64-bit word of the packed factor and solution against the serial result at 2, 3, 4, 8 and 16 threads. In a [MegaTall run](performance-log.md#ordering-factorization-slices-assembly-and-fiber-state-on-c7a3df51), all 371 recorder files matched byte for byte at one and eight threads.

That comparison holds the equation ordering fixed. A different ordering can change the sequence of floating-point operations. In the nested dissection experiment above, the largest change in recorded values was $9.4 \times 10^{-10}$ relative to each file’s peak. [GPU updates](../src/mojo/solver/sparse_ldlt.mojo#L23) can also sum contributions in a different order.

## How much can the GPU save?

In an [eight-worker CPU experiment](../benchmark/README.md#large-models), numeric factorization took 2.25 seconds of a 7.46-second analysis. Even an instantaneous factorization would leave about 5.21 seconds for assembly, triangular solves and other work.

[Strut Hybrid](gpu.md) gives the GPU independent branches of the tree while the CPU works on others. It can also evaluate Steel02 material points while the CPU assembles other elements. A separate [13-worker experiment](../benchmark/README.md#large-models) isolated the two effects.

| Work assigned to the GPU | Median analysis time |
| --- | ---: |
| None | 7.348 s |
| Factorization only | 7.155 s |
| Factorization and Steel02 | 6.245 s |

In that experiment the bigger gain came from moving the steel calculations. The [7.28-second Hybrid result](../benchmark/README.md#calibration-experiments) in the README measures wall time including input and output, with eight assembly workers and twelve factor workers. Calibration ran before timing.

## Other models and accuracy

The [benchmark report](benchmark-opensees-examples.md) shows 23× on two 3D fiber frames and 3.2× in aggregate across 53 validation cases on eight threads. On a [single-degree-of-freedom verification script](benchmark-opensees-examples.md#cases-where-strut-takes-longer), OpenSees finished in 3.03 seconds and eight-thread Strut took 3.81 seconds. A single equation leaves little opportunity for parallel sparse factorization.

The [accuracy check](../benchmark/README.md#do-the-large-models-match-opensees) is a separate run. With the displacement-increment tolerance tightened to `1e-7`, the largest difference across MegaTall's reaction, displacement and drift histories was four parts per million of the corresponding group's peak.

For a model of your own, [time the same script](../benchmark/README.md#runner) with its usual recorders, first on one thread and then on several. Compare the response histories and iteration counts. If you suspect output is expensive, repeat with fewer recorders. On a model like MegaTall, changing how you ask for a result can change how often the entire building is evaluated.
