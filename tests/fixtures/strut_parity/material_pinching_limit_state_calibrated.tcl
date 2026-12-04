model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 10
node 3 0 10
fix 1 1 1 1
fix 2 0 0 1
fix 3 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 1 10000 1 1
limitCurve ThreePoint 3 1 0 70 .001 20 .03 15 -2200 18 2 0 1 2 1 2
uniaxialMaterial PinchingLimitState 2 2 1 1 10000 2 3 1 12 11 14 15 4 1.8 6 12 .75 .014 4 60 52
element zeroLength 2 3 2 -mat 2 -dir 1
timeSeries Linear 10
pattern Plain 10 10 {load 2 0 -125 0}
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1.e-9 30
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1
loadConst -time 0
wipeAnalysis
recorder Node -precision 16 -file displacement.out -node 2 -dof 1 disp
recorder Element -precision 16 -file stress.out -ele 2 material 1 stress
recorder Element -precision 16 -file tangent.out -ele 2 material 1 tangent
timeSeries Linear 1
pattern Plain 1 1 {load 2 100 0 0}
system BandGeneral
constraints Plain
numberer Plain
test NormUnbalance 1.e-10 30
algorithm Newton
integrator DisplacementControl 2 1 .001
analysis Static
set previous 0
foreach {target n} {.013 26 .005 17 -.005 24 -.016 22 -.008 16 .002 23 .018 31 .009 18 -.003 21} {
    set step [expr {($target-$previous)/$n}]
    integrator DisplacementControl 2 1 $step
    for {set i 1} {$i <= $n} {incr i} {
        set result [analyze 1]
        if {$result != 0} {error "failed at $target substep $i"}
    }
    set previous $target
}
