struct ElementTypeTag:
    comptime Unknown = 0
    comptime ElasticBeamColumn2d = 1
    comptime ForceBeamColumn2d = 2
    comptime DispBeamColumn2d = 3
    comptime ElasticBeamColumn3d = 5
    comptime Truss = 6
    comptime ZeroLength = 7
    comptime TwoNodeLink = 13
    comptime MVLEM = 25
    comptime SFIMVLEM = 28
    comptime CatenaryCable = 29
    comptime BeamContact2D = 30
    comptime ZeroLengthContact2D = 37
    comptime ZeroLengthContact3D = 38
    comptime ZeroLengthContactNTS2D = 39
    comptime ZeroLengthContactASDimplex = 40
    comptime ZeroLengthInterface2D = 41
    comptime PileToe3D = 42
    comptime ASDEmbeddedNode = 43
    comptime FourNodeQuad = 8
    comptime Shell = 9
    comptime ZeroLengthSection = 10
    comptime ForceBeamColumn3d = 11
    comptime DispBeamColumn3d = 12
    comptime Tri31 = 14
    comptime QuadUP = 26
    comptime SSPBrickUP = 27
    comptime Continuum = 15
    comptime Bearing = 31
    comptime MVLEM3D = 32
    comptime SFIMVLEM3D = 33
    comptime LysmerTriangle = 35
    comptime ASDAbsorbingBoundary = 36
    comptime PML = 34


struct ElementLoadTypeTag:
    comptime Unknown = 0
    comptime BeamUniform = 1
    comptime BeamPoint = 2
    comptime BeamThermal = 3
    comptime SelfWeight = 4


struct GeomTransfTag:
    comptime Unknown = 0
    comptime Linear = 1
    comptime PDelta = 2
    comptime Corotational = 3


struct BeamIntegrationTag:
    comptime Unknown = 0
    comptime Lobatto = 1
    comptime Legendre = 2
    comptime Radau = 3
    comptime HingeRadau = 4
    comptime Trapezoidal = 5
    comptime NewtonCotes = 6
    comptime CompositeSimpson = 7
    comptime Custom = 8


struct NumbererTag:
    comptime Unknown = 0
    comptime RCM = 1
    comptime Plain = 2


struct AnalysisSystemTag:
    comptime Unknown = 0
    comptime BandGeneral = 1
    comptime BandSPD = 2
    comptime ProfileSPD = 3
    comptime SuperLU = 4
    comptime UmfPack = 5
    comptime FullGeneral = 6
    comptime SparseSYM = 7
    comptime Diagonal = 8


struct AnalysisTypeTag:
    comptime Unknown = 0
    comptime StaticLinear = 1
    comptime StaticNonlinear = 2
    comptime TransientLinear = 3
    comptime TransientNonlinear = 4
    comptime Staged = 5
    comptime ModalEigen = 6


struct ConstraintHandlerTag:
    comptime Unknown = 0
    comptime Plain = 1
    comptime Transformation = 2
    comptime Lagrange = 3
    comptime Penalty = 4


struct ForceBeamModeTag:
    comptime Unknown = 0
    comptime Auto = 1
    comptime LinearIfElastic = 2
    comptime Nonlinear = 3


struct IntegratorTypeTag:
    comptime Unknown = 0
    comptime LoadControl = 1
    comptime DisplacementControl = 2
    comptime Newmark = 3
    comptime HSConstraint = 4
    comptime HHT = 5
    comptime GeneralizedAlpha = 6
    comptime TRBDF2 = 7
    comptime BackwardEuler = 8
    comptime Houbolt = 9
    comptime WilsonTheta = 10
    comptime Collocation = 11
    comptime CentralDifference = 12
    comptime ExplicitDifference = 13
    comptime NewmarkExplicit = 14
    comptime HHTExplicit = 15
    comptime KRAlphaExplicit = 16
    comptime AlphaOS = 17
    comptime AlphaOSGeneralized = 18
    comptime ArcLength = 19
    comptime ArcLength1 = 20
    comptime MinUnbalDispNorm = 21
    comptime EQPath = 22


struct PatternTypeTag:
    comptime Unknown = 0
    comptime Plain = 1
    comptime UniformExcitation = 2
    comptime `None` = 3


struct AnalysisAlgorithmTag:
    comptime Unknown = 0
    comptime Newton = 1
    comptime ModifiedNewton = 2
    comptime ModifiedNewtonInitial = 3
    comptime Broyden = 4
    comptime NewtonLineSearch = 5
    comptime KrylovNewton = 6
    comptime BFGS = 7
    comptime BFGSInitial = 8
    comptime BFGSSecant = 9
    comptime SecantNewton = 10
    comptime RaphsonNewton = 11
    comptime PeriodicNewton = 12
    comptime ExpressNewton = 13
    comptime NewtonHallM = 14


struct NonlinearTestTypeTag:
    comptime Unknown = 0
    comptime MaxDispIncr = 1
    comptime NormDispIncr = 2
    comptime NormUnbalance = 3
    comptime EnergyIncr = 4
    comptime RelativeNormDispIncr = 5
    comptime RelativeNormUnbalance = 6
    comptime RelativeEnergyIncr = 7
    comptime RelativeTotalNormDispIncr = 8
    comptime FixedNumIter = 9
    comptime NormDispAndUnbalance = 10
    comptime NormDispOrUnbalance = 11


struct RecorderTypeTag:
    comptime Unknown = 0
    comptime NodeDisplacement = 1
    comptime ElementForce = 2
    comptime NodeReaction = 3
    comptime Drift = 4
    comptime EnvelopeElementForce = 5
    comptime ModalEigen = 6
    comptime SectionForce = 7
    comptime SectionDeformation = 8
    comptime ElementLocalForce = 9
    comptime ElementBasicForce = 10
    comptime ElementDeformation = 11
    comptime EnvelopeElementLocalForce = 12
    comptime EnvelopeNodeDisplacement = 13
    comptime EnvelopeNodeAcceleration = 14
    comptime NodeAcceleration = 15
    comptime NodeVelocity = 16
    comptime QuadStress = 17
    comptime QuadStrain = 18
    comptime QuadState = 19
    comptime ContactSecondaryForce = 20
    comptime ContactFrictionForce = 21
    comptime ContactScalarForce = 22
    comptime ContactPrimaryForce = 23
    comptime SfiWallResponse = 24
    comptime ContinuumResponse = 25
    comptime ASDResponse = 26
    comptime SectionFiberStressStrain = 27
    comptime SessionTime = 28
    comptime ElementMaterialStressStrain = 29


struct TimeSeriesTypeTag:
    comptime Unknown = 0
    comptime Constant = 1
    comptime Linear = 2
    comptime Path = 3
    comptime Trig = 4


struct UniMaterialTypeTag:
    comptime Elastic = 0
    comptime Steel01 = 1
    comptime Concrete01 = 2
    comptime Steel02 = 3
    comptime Concrete02 = 4
    comptime Bilin = 5
    comptime Hysteretic = 6
    comptime PySimple1 = 20
    comptime TzSimple1 = 21
    comptime QzSimple1 = 22
    comptime Hardening = 23
    comptime ViscousDamper = 7
    comptime HystereticSmooth = 8
    comptime HystereticAsym = 9
    comptime ENT = 10
    comptime Parallel = 11
    comptime ConcreteCM = 12
    comptime SteelMPF = 13
    comptime ModIMKPeakOriented = 18
    comptime Viscous = 14
    comptime ElasticPP = 15
    comptime ElasticBilin = 16
    comptime Ratchet = 17
    comptime Steel01Thermal = 19
    comptime Series = 24
    comptime TensionOnly = 25
    comptime InitStrain = 26
    comptime InitStress = 27
    comptime ElasticMultiLinear = 28
    comptime MultiLinear = 29
    comptime ElasticPPGap = 30
    comptime Pinching4 = 31
    comptime ReinforcingSteel = 32
    comptime Concrete04 = 33
    comptime Concrete06 = 34
    comptime Steel4 = 35
    comptime BoucWen = 36
    comptime SelfCentering = 37
    comptime HystereticSM = 38
    comptime IMKBilin = 39
    comptime SteelMP = 41
    comptime IMKPinching = 40
    comptime ModIMKPinching = 43
    comptime SteelBRB = 44
    comptime Steel02Fatigue = 45
    comptime ConfinedConcrete01 = 46
    comptime Concrete07 = 47
    comptime BarSlip = 48
    comptime ViscoelasticGap = 49
    comptime BilinearOilDamper = 50
    comptime Maxwell = 51
    comptime Hertzdamp = 52
    comptime CoulombDamper = 53
    comptime Damper = 54
    comptime PySimple2 = 55
    comptime PySimple3 = 56
    comptime PyLiq1 = 57
    comptime TzLiq1 = 58
    comptime QbSandCPT = 59
    comptime TzSandCPT = 60


struct NonlinearAlgorithmMode:
    comptime Unknown = -1
    comptime Newton = 0
    comptime ModifiedNewton = 1
    comptime ModifiedNewtonInitial = 2


struct LinkDirectionTag:
    comptime UX = 1
    comptime UY = 2
    comptime UZ = 3
    comptime RX = 4
    comptime RY = 5
    comptime RZ = 6
