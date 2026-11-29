wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 -0.8
node 2 0.5 0
node 3 0 0.8
node 4 -0.5 0
fix 1 1 1 1
fix 2 1 1 1
fix 3 0 1 1
fix 4 1 1 1
uniaxialMaterial Elastic 1 18000
uniaxialMaterial ElasticPP 2 6000 0.001 -0.0013 0
element beamColumnJoint 1 1 2 3 4 1 1 1 1 1 1 1 1 1 1 1 1 2 0.81 0.92
recorder Node -precision 16 -file disp.out -node 3 -dof 1 disp
recorder Node -precision 16 -file react.out -node 1 2 4 -dof 1 2 3 reaction
recorder Element -precision 16 -file external.out -ele 1 externalDisplacement
recorder Element -precision 16 -file internal.out -ele 1 internalDisplacement
recorder Element -precision 16 -file deform.out -ele 1 deformation
recorder Element -precision 16 -file panel.out -ele 1 shearPanel stressStrain
recorder Element -precision 16 -file slip.out -ele 1 node3BarSlipL tangent
timeSeries Linear 1
pattern Plain 1 1 {load 3 1 0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 50
algorithm Newton
integrator DisplacementControl 3 1 0.001
analysis Static
foreach {du steps} {0.001 8 -0.001 16 0.001 12} {
  integrator DisplacementControl 3 1 $du
  if {[analyze $steps] != 0} {error "beamColumnJoint cycle failed"}
}
