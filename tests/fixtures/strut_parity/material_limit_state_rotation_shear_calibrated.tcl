model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 10
node 3 0 10
fix 1 1 1 1
fix 2 0 0 0
fix 3 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 1 10000 1 1
limitCurve RotationShearCurve 3 1 1 2 3 -1 -1 0 4 16 14 16 120 4 3 35 60 1 .003 4 60 60 -.027
uniaxialMaterial LimitState 2 100 .01 120 .03 90 .06 -100 -.01 -120 -.03 -90 -.06 .4 .6 .01 .02 .3 3 2
element zeroLength 2 3 2 -mat 2 -dir 1
recorder Node -precision 16 -file displacement.out -node 2 -dof 1 disp
recorder Element -precision 16 -file stress.out -ele 2 material 1 stress
recorder Element -precision 16 -file tangent.out -ele 2 material 1 tangent
timeSeries Linear 1
pattern Plain 1 1 {load 2 100 -15 0}
system BandGeneral
constraints Plain
numberer Plain
test NormUnbalance 1.e-10 30
algorithm Newton
integrator DisplacementControl 2 1 .001
analysis Static
set previous 0
foreach target {0.001 .002 .003 .004 .005 .006 .008 .011 .015 .02 .027 .032 .025 .017 .004 -.007 -.014 -.022 -.028 -.034 -.024 -.009 .004 .017 .031} {
    integrator DisplacementControl 2 1 [expr {$target-$previous}]
    set result [analyze 1]
    if {$result != 0} {break}
    set previous $target
}
