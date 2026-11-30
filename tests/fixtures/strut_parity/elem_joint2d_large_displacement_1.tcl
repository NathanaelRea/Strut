wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 -0.8
node 2 0.5 0
node 3 0 0.8
node 4 -0.5 0
uniaxialMaterial Steel01 1 2.5 200 0.48
uniaxialMaterial Steel01 2 0.7 40 0.49
damageModel NormalizedPeak 20 0.10 -0.10 deformation
element Joint2D 1 1 2 3 4 90 0 0 2 0 1 1 -damage 0 0 20 0 20
node 5 3.0 0.2
fix 5 1 1 1
uniaxialMaterial Elastic 4 40
element truss 2 3 5 1.0 4
timeSeries Path 1 -dt 1 -values {0 1 2 3 4 5 6 7 8 7 6 5 4 3 2 1 0 -1 -2 -3 -4 -5 -6 -7 -8 -7 -6 -5 -4 -3 -2 -1 0 1 2 3 4 5 4 3 2 1 0}
pattern Plain 1 1 {load 3 1 0 0.6}
fix 90 1 1 0 1
recorder Node -precision 16 -file disp.out -node 90 -dof 3 disp
recorder Node -precision 16 -file rotation.out -node 3 -dof 3 disp
recorder Node -precision 16 -file arm.out -node 3 -dof 1 2 disp
recorder Node -precision 16 -file other.out -node 1 -dof 1 2 disp
recorder Element -precision 16 -file center.out -ele 1 internalNode
recorder Element -precision 16 -file size.out -ele 1 jointSize
recorder Element -precision 16 -file moments.out -ele 1 moment
recorder Element -precision 16 -file deformation.out -ele 1 deformation
recorder Element -precision 16 -file paired.out -ele 1 deformationANDforce
recorder Element -precision 16 -file plastic.out -ele 1 plasticRotation
recorder Element -precision 16 -file energy.out -ele 1 energy
recorder Element -precision 16 -file stiffness.out -ele 1 stiffness
recorder Element -precision 16 -file spring.out -ele 1 spring 3 stressStrain
recorder Element -precision 16 -file damage.out -ele 1 damage
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 50
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 40] != 0} {error "Joint2D cycle failed"}
