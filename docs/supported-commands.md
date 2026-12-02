# Supported OpenSees commands

Strut tracks released OpenSees, currently 3.8.0. It implements commands that work in that release. It does not port legacy, withdrawn or restricted code that remains only in the OpenSees source tree.

The chart counts, per OpenSees factory with aliases grouped, the share of commands the OpenSees 3.8.0 Tcl interpreter accepts that Strut also runs. The denominator includes niche factories such as hybrid-simulation adapters, PFEM and fluid elements, and sensitivity variants.

<!-- Regenerate: uv run scripts/command_coverage.py --update-doc -->
```mermaid
xychart-beta
    title "OpenSees 3.8.0 Tcl commands that Strut supports (%)"
    x-axis ["Elements (75/156)", "Uniaxial materials (62/152)", "nD materials (34/88)", "Sections (13/35)"]
    y-axis "Supported (%)" 0 --> 100
    bar [48, 41, 39, 37]
```

| | Supported |
| --- | --- |
| Beam-columns | `elasticBeamColumn`, `ElasticTimoshenkoBeam`, `forceBeamColumn`, `dispBeamColumn`, `elasticForceBeamColumn`, `mixedBeamColumn`, `beamWithHinges`, `forceBeamColumnCBDI`, `dispBeamColumnThermal` in 2D and 3D |
| Joints | `beamColumnJoint` in 2D and 3D, `Joint2D` |
| Seismic isolation bearings | `elastomericBearingPlasticity`, `elastomericBearingBoucWen`, `flatSliderBearing`, `singleFPBearing`, and `RJWatsonEqsBearing` in 2D and 3D. `MultiFP2d` in 2D. `TripleFrictionPendulum`, `ElastomericX`, `LeadRubberX`, and `HDR` in 3D. Friction models include `Coulomb`, `VelDependent`, `VelPressureDep`, `VelNormalFrcDep`, and `VelDepMultiLinear`. |
| Trusses, links, and springs | `truss`, `corotTruss`, `twoNodeLink`, `zeroLength`, `zeroLengthSection`, `zeroLengthND`, `CoupledZeroLength`, `CatenaryCable` |
| Contact, interfaces, and embedment | `BeamContact2D`, `zeroLengthContact2D`, `zeroLengthContact3D`, `zeroLengthContactNTS2D`, `zeroLengthContactASDimplex`, `zeroLengthInterface2D`, `ASDEmbeddedNodeElement` |
| Walls | `MVLEM`, `SFI_MVLEM`, `MVLEM_3D`, `SFI_MVLEM_3D` |
| Shells | `ShellMITC4`, `ShellMITC9`, `ShellDKGQ`, `ShellDKGT`, `ShellNLDKGQ`, `ShellNLDKGT`, `ASDShellQ4`, `ASDShellT3` |
| Solids | `quad`, `tri31`, `tri6n`, `SSPquad`, `bbarQuad`, `enhancedQuad`, `quad8n`, `quad9n`, `quad3d`, `stdBrick`, `bbarBrick`, `SSPbrick`, `FourNodeTetrahedron`, `TenNodeTetrahedron`; `block2D`, `block3D` |
| Soil (u-p coupled) | `quadUP`, `9_4_QuadUP`, `bbarQuadUP`, `SSPquadUP`, `brickUP`, `bbarBrickUP`, `20_8_BrickUP`, `SSPbrickUP` |
| Site-response boundaries | `LysmerTriangle`, `ASDAbsorbingBoundary2D`, `ASDAbsorbingBoundary3D`, `PML` (`PML2D`, `PML2D_3`, `PML2D_5`, `PML2D_12`, `PMLVISCOUS`, and the 3D form) |
| Piles and soil springs | `PileToe3D`; uniaxial `PySimple1`, `PySimple2`, `PySimple3`, `TzSimple1`, `QzSimple1`, `PyLiq1`, `TzLiq1`, `QbSandCPT`, `TzSandCPT` |
| Sections | elastic, fiber (2D and 3D, `rect`/`quad`/`circ` patches and layers), `NDFiber` (2D and 3D), `FiberThermal`, `WFSection2d`, `RCSection2d`, `Elliptical2`, `Iso2spring`, `Uniaxial`/`Generic1D`, aggregator, elastic membrane-plate, layered shell, plate fiber |
| Uniaxial materials | `Elastic` (including `eta` and `Eneg`), `ElasticPP`, `ElasticPPGap`, `ElasticBilin` (also `ElasticBilinear`), `ElasticMultiLinear`, `MultiLinear`, `ENT`, `Steel01`, `Steel01Thermal`, `Steel02`, `Steel02Fatigue`, `Steel4`, `SteelMP`, `SteelMPF`, `SteelBRB`, `ReinforcingSteel`, `Concrete01`, `Concrete02`, `Concrete04`, `Concrete06`, `Concrete07`, `ConfinedConcrete01`, `ConcreteCM`, `Hysteretic`, `HystereticSM`, `HystereticSmooth`, `HystereticAsym`, `Pinching4`, `Bilin`, `Bilin02`, `IMKBilin`, `IMKPinching`, `ModIMKPeakOriented`, `ModIMKPinching`, `BarSlip`, `BoucWen`, `SelfCentering`, `Ratchet`, `Hardening`, `Viscous`, `ViscousDamper`, `BilinearOilDamper`, `Damper`, `CoulombDamper`, `Maxwell`, `Hertzdamp`, `ViscoelasticGap`, `Parallel`, `Series`, `MinMax`, `Fatigue`, `TensionOnly`, `InitStrainMaterial`, `InitStressMaterial` |
| nD materials | `ElasticIsotropic`, `ElasticOrthotropic`, `J2Plasticity`, `DruckerPrager`, `PlasticDamageConcrete`, `PlasticDamageConcretePlaneStress`, `ASDConcrete3D`, `ConcreteS`, `FSAM`, `ContactMaterial2D`, `InitialStateAnalysisWrapper`; wrappers `PlaneStress`, `PlateFiber`, `PlateFromPlaneStress`, `PlateRebar`, `BeamFiber`, `BeamFiber2d` |
| Soil constitutive models | `PressureIndependMultiYield`, `PressureDependMultiYield`, `PressureDependMultiYield02`, `PressureDependMultiYield03`, `MultiYieldSurfaceClay`, `PM4Sand`, `PM4Silt`, `ManzariDafalias`, `SAniSandMS`, `stressDensity`, `BoundingCamClay`, `J2CyclicBoundingSurface`, `CycLiqCP`, `CycLiqCPSP`, `PressureDependentElastic3D`, `FluidSolidPorous` |
| Geometric transformations | `Linear`, `PDelta`, `Corotational` |
| Analyses | static and transient, linear and nonlinear; staged, including `updateMaterialStage` and `setParameter`; modal eigen; Rayleigh and modal damping; uniform and multiple-support excitation |
| Integrators | `LoadControl`, `DisplacementControl`, `HSConstraint`, `ArcLength`, `ArcLength1`, `MinUnbalDispNorm`, `EQPath`, `Newmark` (D, V, A), `HHT`, `GeneralizedAlpha`, `TRBDF2` / `Bathe`, `BackwardEuler`, `Houbolt`, `WilsonTheta`, `Collocation`, `CentralDifference`, `ExplicitDifference`, `NewmarkExplicit`, `HHTExplicit`, `KRAlphaExplicit`, `AlphaOS`, `AlphaOSGeneralized` |
| Algorithms | `Linear`, `Newton`, `ModifiedNewton` (also `-initial`), `NewtonLineSearch` (InitialInterpolated, Bisection, Secant, RegulaFalsi), `Broyden`, `BFGS` (also `-initial`, `-count`, and `-secant` with DisplacementControl or transient integrators), `KrylovNewton`, `SecantNewton`, `RaphsonNewton`, `PeriodicNewton`, `ExpressNewton`, `NewtonHallM` |
| Convergence tests | `NormDispIncr`, `NormUnbalance`, `EnergyIncr`, `RelativeNormDispIncr`, `RelativeNormUnbalance`, `RelativeEnergyIncr`, `RelativeTotalNormDispIncr`, `FixedNumIter`, `NormDispAndUnbalance`, `NormDispOrUnbalance`, `MaxDispIncr` (JSON) |
| Linear systems | `BandGeneral`, `BandSPD`, `ProfileSPD`, `SuperLU`, `UmfPack`, `FullGeneral`, `SparseSYM`, `Diagonal` (single-update transient analyses) |
| Constraints | `Plain`, `Transformation`, `Lagrange`, `Penalty`; `equalDOF`, `rigidDiaphragm` |
| Numberers | `RCM`, `Plain` |
| Live Tcl recorders | Tcl `open` and `read` can publish and read committed recorder rows between `analyze` calls, including the successful steps of a partially failed call. |

The OpenSees 3.8.0 Tcl interpreter does not register `TensionOnly` (OpenSeesPy does), so hand-derived strain histories verify it.

Not yet: `BFGS -secant` with LoadControl, `TripleFrictionPendulumX` (the pinned OpenSees 3.8.0 binary crashes), `elastomericBearingUFRP` (the 3.8.0 factory rejects its documented arguments), `FPBearingPTV`, `DistributedDisplacementControl` and `LoadPath` (the 3.8.0 Tcl parser rejects them), variants such as `CentralDifferenceAlternative`, `CentralDifferenceNoDamping`, `AlphaOS_TP`, and `AlphaOSGeneralized_TP`, and `HystereticSM` limit-state recorders. Strut reports an unsupported command with a clear error instead of skipping it.
