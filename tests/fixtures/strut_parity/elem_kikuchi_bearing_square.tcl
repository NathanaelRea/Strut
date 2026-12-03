wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 .3
fix 1 1 1 1 1 1 1
fix 2 0 0 0 1 1 0
uniaxialMaterial Elastic 1 100
uniaxialMaterial Elastic 2 1500
element KikuchiBearing 1 1 2 -shape square -size 1 .2 -nMSS 8 -matMSS 1 -nMNS 3 -matMNS 2 -lambda 2 -limDisp .002 -noTilt -noPDInput -mass 1.5 -orient 0 0 1 0 1 0
timeSeries Constant 1
pattern Plain 1 1 {load 2 0 0 -20 0 0 .002}
timeSeries Path 2 -dt 1 -values {0 .25 .5 .8 1 .5 0 -.5 -1 -.6 -.2 0 .4 .8 .4 0}
pattern Plain 2 2 {load 2 1.1 .7 0 0 0 0}
recorder Node -file displacement.out -precision 16 -time -node 2 -dof 1 2 3 6 disp
recorder Element -file force.out -precision 16 -time -ele 1 force
recorder Element -file local_force.out -precision 16 -time -ele 1 localForce
recorder Element -file basic_force.out -precision 16 -time -ele 1 basicForce
recorder Element -file basic_deformation.out -precision 16 -time -ele 1 basicDeformation
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 80
algorithm Newton
integrator LoadControl .1
analysis Static
for {set i 0} {$i < 150} {incr i} {
    if {[analyze 1] != 0} {error "Kikuchi bearing did not converge"}
}
