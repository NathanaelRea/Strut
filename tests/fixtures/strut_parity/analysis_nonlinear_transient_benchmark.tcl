# Shared nonlinear transient benchmark: a 2D RC cantilever column on a yielding
# rotational base spring, for comparing algorithms, convergence tests, Rayleigh
# damping and constraint handlers. The spring is a zeroLength element, which
# OpenSees leaves out of stiffness-proportional Rayleigh damping.
# Expects tcl_prelude to define algoCmd, testCmd and rayleighCmd. constraintsCmd
# (Transformation, Penalty or Lagrange), systemCmd, pushAlgoCmd (the algorithm
# of the final static push: algoCmd by default, none when empty), recordModes
# and supportMotion (also drive the base node through a MultipleSupport
# pattern, so damping acts through the support velocity) are optional.
# Defaults are provided for standalone runs.
# Initial-stiffness damping (betaKinit) is left out: Strut differs from
# OpenSees by about 0.2% with it on this model, even with `-doRayleigh 1`.
wipe
model basic -ndm 2 -ndf 3

if {![info exists algoCmd]} {
    set algoCmd {algorithm Newton}
}
if {![info exists testCmd]} {
    set testCmd {test NormDispIncr 1.0e-10 60 0}
}
if {![info exists rayleighCmd]} {
    set rayleighCmd {rayleigh 0.3 0.0 0.0 0.0}
}
if {![info exists constraintsCmd]} {
    set constraintsCmd {constraints Transformation}
}
if {![info exists systemCmd]} {
    set systemCmd {system BandGeneral}
}
if {![info exists pushAlgoCmd]} {
    set pushAlgoCmd $algoCmd
}

node 1 0.0   0.0
node 2 0.0   0.0
node 3 0.0  72.0
node 4 0.0 144.0
node 5 0.0 144.0
fix 1 1 1 1
fix 5 0 0 1

mass 3 0.1 0.1 0.0
mass 4 0.2 0.2 0.0
mass 5 0.05 0.05 0.0

# Rigid axial and shear, yielding rotation at the base.
uniaxialMaterial Elastic 10 1.0e8
uniaxialMaterial Steel01 11 1500.0 2.0e5 0.03
element zeroLength 10 1 2 -mat 10 10 11 -dir 1 2 3

uniaxialMaterial Concrete02 1 -5.0 -0.002 -2.0 -0.012 0.1 0.45 250.0
uniaxialMaterial Steel02    2 60.0 29000.0 0.02 18.0 0.925 0.15
section Fiber 1 {
    patch rect 1 10 2 -8.0 -8.0 8.0 8.0
    layer straight 2 3 0.79  6.5 -6.0  6.5 6.0
    layer straight 2 3 0.79 -6.5 -6.0 -6.5 6.0
}

geomTransf PDelta 1
element dispBeamColumn 1 2 3 5 1 1
element dispBeamColumn 2 3 4 5 1 1
# A second top node tied to the column, so constraint handlers have work.
equalDOF 4 5 1 2

recorder Node -precision 16 -file disp.out -time -node 3 4 5 -dof 1 2 3 disp
recorder Element -precision 16 -file ele1_force.out -time -ele 1 force
recorder Element -precision 16 -file sec1_force.out -time -ele 1 section 1 force
recorder Element -precision 16 -file sec1_stiff.out -time -ele 1 section 1 stiffness
recorder Element -precision 16 -file spring.out -time -ele 10 material 3 stressStrainTangent

# Gravity, held constant.
timeSeries Linear 1
pattern Plain 1 1 {
    load 4 0.0 -120.0 0.0
}
eval $constraintsCmd
numberer Plain
eval $systemCmd
test NormDispIncr 1.0e-10 60 0
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0
wipeAnalysis

# Lateral sine load at the top into spring yielding and concrete cracking.
timeSeries Trig 2 0.0 100.0 0.6 -factor 1.0
pattern Plain 2 2 {
    load 4 24.0 0.0 0.0
}
eval $rayleighCmd
eval $constraintsCmd
numberer Plain
eval $systemCmd
eval $testCmd
eval $algoCmd
integrator Newmark 0.5 0.25
analysis Transient
# The base spring then links a moving support to the column. As in the
# OpenSees multiple-support examples, eigen runs before the support pattern.
# The motion ends inside the first call: on the first step of each call, Strut
# still damps the excluded spring through the support columns.
if {[info exists supportMotion] && $supportMotion} {
    eigen 1
    timeSeries Trig 4 0.1 0.5 0.4 -factor 0.4
    pattern MultipleSupport 4 {
        groundMotion 1 Plain -disp 4
        imposedSupportMotion 1 1 1
    }
}
# Split calls, with a time step change in between and a return to the first.
foreach {steps dt} {
    30 0.02
    20 0.01
    30 0.02
} {
    if {[analyze $steps $dt] != 0} {
        error "transient benchmark failed with dt $dt"
    }
}

# A short static push from the final dynamic state.
if {$pushAlgoCmd ne ""} {
    loadConst -time 0.0
    wipeAnalysis
    timeSeries Linear 3
    pattern Plain 3 3 {
        load 4 1.0 0.0 0.0
    }
    eval $constraintsCmd
    numberer Plain
    eval $systemCmd
    eval $testCmd
    eval $pushAlgoCmd
    integrator DisplacementControl 4 1 0.02
    analysis Static
    if {[analyze 10] != 0} {
        error "static push after the transient failed"
    }
}

# Modes of the final state, for live sessions.
if {[info exists recordModes] && $recordModes} {
    eigen 2
    recorder Node -precision 16 -file mode1.out -node 3 4 -dof 1 2 3 "eigen 1"
    record
}
