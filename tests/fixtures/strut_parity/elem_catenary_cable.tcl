# Cyclic 3D CatenaryCable parity test (free 3D middle node, nonzero weight + thermal, cyclic 3D reversals)
wipe
model basic -ndm 3 -ndf 3

node 1  0.0  0.0 20.0
node 2 25.0  2.0 10.0
node 3 50.0 -1.0 18.0

fix 1 1 1 1
fix 2 0 0 0
fix 3 1 1 1

# CatenaryCable: id i j weight E A L0 alpha dT rho tol substeps massType
set w -0.15
set E 2.0e7
set A 0.02
set alpha 1.2e-5
set dT 35.0
set rho 0.015
set tol 1.0e-9
set substeps 20
if {![info exists cableMassType]} {set cableMassType 0}

element CatenaryCable 1 1 2 $w $E $A 27.5 $alpha $dT $rho $tol $substeps $cableMassType
element CatenaryCable 2 2 3 $w $E $A 26.8 $alpha $dT $rho $tol $substeps $cableMassType

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Node -precision 16 -file react.out -node 1 3 -dof 1 2 3 reaction
recorder Element -precision 16 -file ele1_force.out -ele 1 force
recorder Element -precision 16 -file ele2_force.out -ele 2 force

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 50 0
algorithm Newton

# Stage 1: apply vertical gravity load at free middle node and hold constant
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 0.0 -35.0
}
integrator LoadControl 0.1
analysis Static
analyze 10
loadConst -time 0.0

# Stage 2: cyclic 3D lateral + vertical Path load on free middle node (both signs)
timeSeries Path 2 -dt 1.0 -values {0.0 1.0 -1.2 1.5 -1.4 0.5}
pattern Plain 2 2 {
    load 2 14.0 -11.0 -12.0
}
integrator LoadControl 0.1
analyze 50

if {[info exists cableTransient]} {
    loadConst -time 0.0
    wipeAnalysis
    timeSeries Path 3 -dt 0.05 -values {0 0.5 1.0 0.2 -0.6 -0.3 0.1 0.0 0.0}
    pattern Plain 3 3 {load 2 0.8 -0.4 -1.6}
    constraints Plain
    numberer Plain
    system BandGeneral
    test NormDispIncr 1.0e-10 50
    algorithm Newton
    integrator Newmark 0.5 0.25
    analysis Transient
    analyze 20 0.02
}
