wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
fix 1 1 1 1 1 1 1
fix 2 1 0 0 1 1 1
uniaxialMaterial Steel01 1 4 200 0.15
uniaxialMaterial Steel01 2 6 300 0.25
element MSS 1 1 2 8 -nMat 1 2 1 2 1 2 1 2 -lim 0.03 -mass 2 -orient 1 0 0 0 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 0 10 5 0 0 0}
recorder Node -precision 16 -file disp.out -time -node 2 -dof 2 3 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file local.out -time -ele 1 localForce
recorder Element -precision 16 -file basic.out -time -ele 1 basicForce
recorder Element -precision 16 -file deformation.out -time -ele 1 basicDeformation
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 50
algorithm Newton
integrator LoadControl 0.1
analysis Static
foreach {increment steps} {0.1 10 -0.1 16 0.1 10} {
    integrator LoadControl $increment
    if {[analyze $steps] != 0} {error "spring analysis failed"}
}
