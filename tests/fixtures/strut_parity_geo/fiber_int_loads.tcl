wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 1.6 1.2
fix 1 1 1 1
uniaxialMaterial Concrete01 10 -30 -0.002 -5 -0.006
uniaxialMaterial Steel01 1002 400 200000 0.01
section FiberInt 8 -NStrip 2 0.1 0 0 0 0 {
  fiber -0.5 0 0.4 10
  fiber -0.5 0 0.008 1002
  fiber 0.5 0 0.4 10
  fiber 0.5 0 0.008 1002
  Hfiber 0 0 0.01 1002
}
geomTransf LinearInt 5 -jntOffset 0.1 0.02 0.03 0.05
element dispBeamColumnInt 1 1 2 3 -sections 8 8 8 5 0.45 -mass 2.5
timeSeries Path 9 -dt 1 -values {0 1 -0.5 0.8 -1 0.4 0}
pattern Plain 1 9 {
    eleLoad -ele 1 -type -beamUniform -0.16 0.21
    eleLoad -ele 1 -type -beamPoint 0.13 0.32 -0.18
}
recorder Node -precision 16 -file deformation.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file section.out -ele 1 section 1 force
recorder Element -precision 16 -file principal.out -ele 1 section 2 e2
recorder Element -precision 16 -file shear.out -ele 1 section 3 tau
recorder Element -precision 16 -file horizontal.out -ele 1 section 3 eX
recorder Element -precision 16 -file local.out -ele 1 localForce
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.e-10 50
algorithm Newton
integrator LoadControl 0.2
analysis Static
analyze 29
