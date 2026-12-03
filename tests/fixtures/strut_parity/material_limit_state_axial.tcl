model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 1
node 3 0 1
fix 1 1 1 1
fix 2 0 0 1
fix 3 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 1 10000 .01 1
limitCurve Axial 3 1 20 -1800 18 2 2 1 2 1 2 .001
uniaxialMaterial LimitState 2 100 .01 120 .03 90 .06 -100 -.01 -120 -.03 -90 -.06 .4 .6 .01 .02 .3 3 1
element zeroLength 2 3 2 -mat 2 -dir 2
recorder Node -precision 16 -file displacement.out -node 2 -dof 2 disp
recorder Element -precision 16 -file stress.out -ele 2 material 1 stress
recorder Element -precision 16 -file tangent.out -ele 2 material 1 tangent
recorder Element -precision 16 -file strain.out -ele 2 material 1 strain
timeSeries Linear 1
pattern Plain 1 1 {load 2 100 -500 0}
system BandGeneral
constraints Plain
numberer Plain
test NormDispIncr 1.e-10 30
algorithm Newton
integrator DisplacementControl 2 1 .001
analysis Static
set previous 0
foreach target {.002 .005 .009 .013 .018 .024 .030 .036 .042 .048 .055 .062 .072 .084 .099 .118 .135 .121 .095 .075 .05 .03 .01 -.012 -.025 -.035 -.04} {
    integrator DisplacementControl 2 1 [expr {$target-$previous}]
    set result [analyze 1]
    if {$result != 0} {break}
    set previous $target
}
