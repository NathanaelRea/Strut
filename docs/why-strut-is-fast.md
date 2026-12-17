# Why Strut is fast

On [MegaTall](../README.md#performance), OpenSees took 1,093.9 seconds and Strut took 8.96 seconds on eight CPU threads. How much of that 122× speedup comes from threading?

Run Strut on **one thread** and it takes 26.0 seconds. That's already **42×** faster than OpenSees. Going from one thread to eight buys another **2.9×**. To understand the first number, start with what happens *after* the solver converges.

## The cost of asking for one reaction

Suppose you want the reaction at one support. In OpenSees, a [node recorder](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/recorder/NodeRecorder.cpp#L547-L552) asks the domain to calculate reactions. The [domain](https://github.com/OpenSees/OpenSees/blob/6e55293513192aa05c7e1205e66a5a1a1ed088c4/SRC/domain/domain/Domain.cpp#L3886-L3903) reapplies loads, clears every node's reaction and walks the elements to add their resisting forces. Now ask for the reaction at the next support with a second recorder. The whole calculation runs again.

The [reconstructed Tcl](../scripts/megatall_recon/properties.py#L1108) groups 116 supports in one recorder. The [benchmark converter](../scripts/json_to_tcl.py#L1330-L1337) writes a separate recorder for each support so each history has its own file. Over 10 gravity steps and 30 earthquake steps, that gives **4,640 passes over the building**. Each pass visits 50,350 elements. Keeping the original grouping would require only 40 such passes.

[Strut's recorder](../src/mojo/solver/run_case/recorder/__init__.mojo#L894-L944) can read the assembled internal forces and calculate just the requested degrees of freedom for ordinary reactions. When it needs a full reaction vector, consecutive recorders requesting the same kind of reaction can share that vector within a sampling pass.

This explains how two programs can write the same number of rows while doing very different amounts of work. We have no grouped-recorder timing for this comparison, so we can’t assign a fraction of the 42× speedup to those passes.

## What happens inside a step

At a trial displacement, each element reports its resisting force and, when needed, its tangent stiffness. Assembly adds those contributions into a global force vector and matrix. The solver uses the force imbalance to compute a displacement correction, updates the trial state and checks convergence. A step can take several iterations.

Did Strut simply take fewer iterations? In an [earlier controlled comparison](performance-log.md#2026-12-06--opensees-with-umfpack-as-a-stronger-mega-tall-baseline), both engines took **50 Newton iterations** with no fallback. Strut counted 40 factorizations. The OpenSees algorithms and iteration counts imply 40 there too. Switching OpenSees from SparseSYM to UmfPack cut its wall time from 1,766 to 1,048 seconds. That's why the headline comparison uses UmfPack for OpenSees and SparseSYM for Strut.

### Evaluating many material points at once

A layered shell needs stresses and stiffnesses at several integration points through its layers. Strut's [batched shell routine](../src/mojo/sections/shell_layered_batch.mojo) evaluates up to eight material points in one vector instruction stream on supported sections. It still sums the layers at each point in their original order.

In a [paired test of that change](performance-log.md#element-state-determination), the profiler counted 1,345,896 shell calls in both builds. Time inside the shell calculation fell from 5.65 to 2.79 seconds on one thread. The entire run went from 31.45 to 28.27 seconds. On eight threads both builds took 10.57 seconds. A faster element routine can make a substantial difference on one core and disappear in the timing of a parallel run.

### Assembling contributions in order

Two beams meeting at a joint both contribute to the same matrix entries. If workers add contributions as they finish, the order of floating-point additions can change between runs. Strut's [ordered assembly pipeline](../src/mojo/solver/assembly/parallel_elements.mojo) gives each element its own output space. While workers compute the next batch, the calling thread adds the completed batch to the global system in element order. This overlaps computation with assembly while keeping the sums reproducible.

## How Strut factors the tangent

For a symmetric sparse tangent $K$, Strut's sparse LDLᵀ solver permutes the equations and factors $PKP^T = LDL^T$. Here $P$ reorders rows and columns together, $L$ is lower triangular with ones on its diagonal, and $D$ is diagonal. Eliminating an equation connects its remaining neighbors, so the order determines which structural zeros can become nonzeros in the factor. These new entries are called *fill*. Strut's automatic ordering can compare candidates using symbolic estimates of factor size and arithmetic work. [Ordering selection](../src/mojo/solver/sparse_ldlt.mojo#L1209)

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

In the elimination tree, a column's parent is the first nonzero row below its diagonal in the factor pattern. Strut groups consecutive columns along a parent chain when they have matching rows below the group, allowing a small amount of padding for some panels. Here B and C form a *supernode* with shared row D. D and G form another. Branches can proceed independently until they meet at a dependent panel. [Elimination tree](../src/mojo/solver/sparse_ldlt.mojo#L796) · [Panel construction](../src/mojo/solver/sparse_ldlt.mojo#L4636)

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

For a single sparse column, the solver needs row indices to find the entries to update. A panel shares one row list across many columns. Inside the rectangle, a dense kernel can multiply and add whole runs of values without looking up a row index for each one. Symbolic analysis builds the ordering, panel layout, and update maps from the sparsity pattern. When a new tangent has the same pattern, the numeric factorization can reuse that structure. [Numeric panel factorization](../src/mojo/solver/sparse_ldlt.mojo#L2638) · [Numeric refactorization](../src/mojo/solver/sparse_ldlt.mojo#L4723)

To solve for the correction, Strut permutes the residual, solves successively with $L$, $D$ and $L^T$, then undoes the permutation. A new right-hand side alone requires only those solves.

## What can the next step reuse?

**Same pattern, different values.** A change in material stiffness can leave the connectivity intact. Strut can keep the ordering and panel layout while recomputing the numbers in the factors. On MegaTall, [sharing the symbolic analysis](performance-log.md#factorization-fronts-stage-reuse-residual-band-lu-and-fiber-trial-state-on-8fbe216d) between gravity and shaking cut measured setup time from 1.77 to 0.88 seconds in an earlier test under load.

**Same values too.** Strut can reuse the factors themselves. A hash screens candidate matrices, then a bitwise comparison checks equality. In [one dynamic shell example](performance-log.md#2026-12-08--speed-up-prototypes-on-34dd11dd) this cut a single-thread run from 2.11 to 1.01 seconds. On MegaTall the same change made no measurable difference. All 40 factorizations remained in the published tower run.

## How much work can run in parallel?

The tree above explains one limit. Once the independent branches finish, every remaining panel may depend on the one before it. Strut can split work *within* a large panel among workers, but they still have to finish its updates before the next panel can use them.

There's a second limit. In an [eight-worker CPU experiment](../benchmark/README.md#large-models), numeric factorization took 2.25 seconds of a 7.46-second analysis. Even an instantaneous factorization would leave about 5.21 seconds for assembly, triangular solves and other work.

[Strut Hybrid](gpu.md) gives the GPU independent branches of the tree while the CPU works on others. It can also evaluate Steel02 material points while the CPU assembles other elements. A separate [13-worker experiment](../benchmark/README.md#large-models) isolated the two effects.

| Work assigned to the GPU | Median analysis time |
| --- | ---: |
| None | 7.348 s |
| Factorization only | 7.155 s |
| Factorization and Steel02 | 6.245 s |

In that experiment the bigger gain came from moving the steel calculations. The [7.28-second Hybrid result](../benchmark/README.md#calibration-experiments) in the README measures wall time including input and output, with eight assembly workers and twelve factor workers. Calibration ran before timing.

## How far does the result travel?

The [benchmark report](benchmark-opensees-examples.md) shows 23× on two 3D fiber frames and 3.2× in aggregate across 53 validation cases on eight threads. On a [single-degree-of-freedom verification script](benchmark-opensees-examples.md#cases-where-strut-takes-longer), OpenSees finished in 3.03 seconds and eight-thread Strut took 3.81 seconds. A single equation leaves little opportunity for parallel sparse factorization.

The [accuracy check](../benchmark/README.md#do-the-large-models-match-opensees) is a separate run. With the displacement-increment tolerance tightened to `1e-7`, the largest difference across MegaTall's reaction, displacement and drift histories was four parts per million of the corresponding group's peak.

For a model of your own, [time the same script](../benchmark/README.md#runner) with its usual recorders, first on one thread and then on several. Compare the response histories and iteration counts. If you suspect output is expensive, repeat with fewer recorders. On a model like MegaTall, changing how you ask for a result can change how often the entire building is evaluated.
