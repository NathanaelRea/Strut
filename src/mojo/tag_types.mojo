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
    comptime BeamContact3D = 47
    comptime QuadBeamEmbedContact = 48
    comptime GenericCopy = 49
    comptime SimpleContact2D = 44
    comptime SimpleContact3D = 45
    comptime Acoustic = 46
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
    # One past the largest tag; arrays indexed by element type use this size.
    # tests/unit/test_analysis_profile.py keeps it and the names below in sync.
    comptime Count = 50


def element_type_tag_name(tag: Int) -> StaticString:
    """OpenSees name for an element type tag, or the family name when one tag
    covers several OpenSees elements. Returns "" for Unknown or unused tags."""
    if tag == ElementTypeTag.ElasticBeamColumn2d:
        return "elasticBeamColumn2d"
    if tag == ElementTypeTag.ForceBeamColumn2d:
        return "forceBeamColumn2d"
    if tag == ElementTypeTag.DispBeamColumn2d:
        return "dispBeamColumn2d"
    if tag == ElementTypeTag.ElasticBeamColumn3d:
        return "elasticBeamColumn3d"
    if tag == ElementTypeTag.Truss:
        return "truss"
    if tag == ElementTypeTag.ZeroLength:
        return "zeroLength"
    if tag == ElementTypeTag.FourNodeQuad:
        return "fourNodeQuad"
    if tag == ElementTypeTag.Shell:
        return "shell"
    if tag == ElementTypeTag.ZeroLengthSection:
        return "zeroLengthSection"
    if tag == ElementTypeTag.ForceBeamColumn3d:
        return "forceBeamColumn3d"
    if tag == ElementTypeTag.DispBeamColumn3d:
        return "dispBeamColumn3d"
    if tag == ElementTypeTag.TwoNodeLink:
        return "twoNodeLink"
    if tag == ElementTypeTag.Tri31:
        return "tri31"
    if tag == ElementTypeTag.Continuum:
        return "continuum"
    if tag == ElementTypeTag.MVLEM:
        return "MVLEM"
    if tag == ElementTypeTag.QuadUP:
        return "quadUP"
    if tag == ElementTypeTag.SSPBrickUP:
        return "SSPbrickUP"
    if tag == ElementTypeTag.SFIMVLEM:
        return "SFI_MVLEM"
    if tag == ElementTypeTag.CatenaryCable:
        return "CatenaryCable"
    if tag == ElementTypeTag.BeamContact2D:
        return "BeamContact2D"
    if tag == ElementTypeTag.Bearing:
        return "bearing"
    if tag == ElementTypeTag.MVLEM3D:
        return "MVLEM_3D"
    if tag == ElementTypeTag.SFIMVLEM3D:
        return "SFI_MVLEM_3D"
    if tag == ElementTypeTag.PML:
        return "PML"
    if tag == ElementTypeTag.LysmerTriangle:
        return "LysmerTriangle"
    if tag == ElementTypeTag.ASDAbsorbingBoundary:
        return "ASDAbsorbingBoundary"
    if tag == ElementTypeTag.ZeroLengthContact2D:
        return "zeroLengthContact2D"
    if tag == ElementTypeTag.ZeroLengthContact3D:
        return "zeroLengthContact3D"
    if tag == ElementTypeTag.ZeroLengthContactNTS2D:
        return "zeroLengthContactNTS2D"
    if tag == ElementTypeTag.ZeroLengthContactASDimplex:
        return "zeroLengthContactASDimplex"
    if tag == ElementTypeTag.ZeroLengthInterface2D:
        return "zeroLengthInterface2D"
    if tag == ElementTypeTag.PileToe3D:
        return "PileToe3D"
    if tag == ElementTypeTag.ASDEmbeddedNode:
        return "ASDEmbeddedNodeElement"
    if tag == ElementTypeTag.SimpleContact2D:
        return "SimpleContact2D"
    if tag == ElementTypeTag.SimpleContact3D:
        return "SimpleContact3D"
    if tag == ElementTypeTag.Acoustic:
        return "acoustic"
    if tag == ElementTypeTag.BeamContact3D:
        return "BeamContact3D"
    if tag == ElementTypeTag.QuadBeamEmbedContact:
        return "QuadBeamEmbedContact"
    if tag == ElementTypeTag.GenericCopy:
        return "genericCopy"
    return ""


struct ElementLoadTypeTag:
    comptime Unknown = 0
    comptime BeamUniform = 1
    comptime BeamPoint = 2
    comptime BeamThermal = 3
    comptime SelfWeight = 4
    comptime SurfaceLoader = 5
    comptime ShellThermal = 6
    comptime BeamTemp = 7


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
    comptime Simpson = 9
    comptime Chebyshev = 10


struct NumbererTag:
    comptime Unknown = 0
    comptime RCM = 1
    comptime Plain = 2
    comptime ParallelPlain = 3
    comptime ParallelRCM = 4
    comptime AMD = 5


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
    comptime Auto = 5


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
    comptime HHTGeneralized = 29
    comptime HHTGeneralized_TP = 30
    comptime HHT_TP = 31
    comptime GimmeMCK = 32
    comptime HHTGeneralizedExplicit = 33
    comptime HHTGeneralizedExplicit_TP = 34
    comptime HHTExplicit = 15
    comptime KRAlphaExplicit = 16
    comptime AlphaOS = 17
    comptime AlphaOSGeneralized = 18
    comptime ArcLength = 19
    comptime ArcLength1 = 20
    comptime MinUnbalDispNorm = 21
    comptime EQPath = 22
    comptime PFEM = 23
    comptime CentralDifferenceAlternative = 24
    comptime CentralDifferenceNoDamping = 25
    comptime AlphaOS_TP = 26
    comptime AlphaOSGeneralized_TP = 27
    comptime TRBDF3 = 28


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
    comptime MillerNewton = 15
    comptime ModifiedNewtonHall = 16
    comptime ModifiedNewtonSecant = 17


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
    comptime SimulatedRandomProcess = 5
    comptime DiscretizedRandomProcess = 6
    comptime Rectangular = 7
    comptime Ramp = 8
    comptime Triangle = 9
    comptime Pulse = 10
    comptime MPAcc = 11
    comptime ContinuousMotion = 12


struct UniMaterialTypeTag:
    comptime Elastic = 0
    comptime Steel01 = 1
    comptime Concrete01 = 2
    comptime Steel02 = 3
    comptime Concrete02 = 4
    comptime Masonry = 150
    comptime FRPConfinedConcrete02 = 147
    comptime Bilin = 5
    comptime Hysteretic = 6
    comptime OOHysteretic = 152
    comptime PySimple1 = 20
    comptime TzSimple1 = 21
    comptime QzSimple1 = 22
    comptime DrainHardening = 139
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
    comptime ShearPanel = 148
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
    comptime IMKPeakOriented = 107
    comptime ModIMKPinching = 43
    comptime SteelBRB = 44
    comptime Steel02Fatigue = 45
    comptime SteelDRC = 146
    comptime ASDConcrete1D = 153
    comptime LimitState = 155
    comptime PinchingLimitState = 156
    comptime ASDSteel1D = 154
    comptime GMGCyclicReinforcedConcrete = 157
    comptime SLModel = 151
    comptime CreepWrapper = 161
    comptime Penalty = 160
    comptime DowelType = 149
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
    comptime QzLiq1 = 98
    comptime QbSandCPT = 59
    comptime HookGap = 61
    comptime ImpactMaterial = 62
    comptime JankowskiImpact = 63
    comptime DegradingPinchedBW = 84
    comptime SMA = 101
    comptime ASDSMA3K = 102
    comptime ResilienceHR = 103
    comptime ResilienceLow = 104
    comptime PyUCLA = 126
    comptime Steel2 = 111
    comptime SteelZ01 = 112
    comptime ConcreteZ01 = 113
    comptime ConcreteL01 = 117
    comptime TendonL01 = 118
    comptime Steel03 = 105
    comptime BoucWenInfill = 106
    comptime TDConcrete = 108
    comptime ConcreteECThermal = 119
    comptime KikuchiAikenHDR = 121
    comptime KikuchiAikenLRB = 122
    comptime ECC01 = 123
    comptime Cast = 124
    comptime SPSW02 = 128
    comptime ConcreteSakaiKawashima = 127
    comptime FRCC = 129
    comptime DoddRestr = 135
    comptime DoddRestrepo = 134
    comptime SnapBilinear = 133
    comptime SnapCyclic = 136
    comptime DuctileFracture = 132
    comptime SmoothPSConcrete = 131
    comptime ContinuumJ2 = 140
    comptime SAWS = 130
    comptime BondSP01 = 120
    comptime Concrete02Thermal = 109
    comptime ConcreteZBH = 110
    comptime Steel02Thermal = 114
    comptime SteelECThermal = 115
    comptime StainlessECThermal = 116
    comptime SteelFractureDI = 88
    comptime UVCUniaxial = 87
    comptime ConcretewBeta = 90
    comptime ConcreteD = 89
    comptime AxialSpring = 86
    comptime TrilinWP = 85
    comptime BWBN = 83
    comptime Backbone = 82
    comptime BoucWenOriginal = 81
    comptime ElasticPowerFunc = 64
    comptime TzSimple2 = 65
    comptime QzSimple2 = 66
    comptime OriginCentered = 67
    comptime Cable = 68
    comptime Elastic2 = 69
    comptime FlagShape = 70
    comptime Multiplier = 71
    comptime HyperbolicGapMaterial = 72
    comptime Concrete02IS = 73
    comptime PathIndependent = 74
    comptime ElasticThermal = 75
    comptime GNG = 76
    comptime Concrete01WithSITC = 77
    comptime SimpleFracture = 78
    comptime UniaxialJ2Plasticity = 79
    comptime HystereticPoly = 80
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
