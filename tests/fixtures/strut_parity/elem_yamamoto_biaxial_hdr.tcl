wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 1.2 0 0
node 3 1.2 0 0
fix 1 1 1 1 1 1 1
fix 2 1 0 0 1 1 1
fix 3 1 1 1 1 1 1
element YamamotoBiaxialHDR 1 1 2 1 0.8 0.15 0.16 -orient 0 1 1 -coRS 1.17 0.93 -mass 2
uniaxialMaterial Elastic 1 8e6
element zeroLength 2 3 2 -mat 1 -dir 3
recorder Node -precision 16 -file disp.out -time -node 2 -dof 2 3 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file localForce.out -time -ele 1 localForce
recorder Element -precision 16 -file basicForce.out -time -ele 1 basicForce
recorder Element -precision 16 -file localDisplacement.out -time -ele 1 localDisplacement
recorder Element -precision 16 -file basicDeformation.out -time -ele 1 basicDeformation
timeSeries Constant 1
pattern Plain 1 1 {load 2 0 0 8e4 0 0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 200
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "bearing preload failed"}
loadConst -time 0
timeSeries Linear 2
pattern Plain 2 2 {load 2 0 1 0.23 0 0 0}
foreach {increment steps} {0.012 28 -0.012 56 0.012 29} {
    integrator DisplacementControl 2 2 $increment
    if {[analyze $steps] != 0} {error "Yamamoto bearing cyclic shear failed"}
}
