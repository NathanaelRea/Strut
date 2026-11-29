# Two isolated masses exercise five selectable friction laws under acceleration.
wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 0.3 -mass 10 10 1 0 0 0
node 3 0 0 0.3
node 4 2 0 0
node 5 2 0 0.3 -mass 10 10 1 0 0 0
node 6 2 0 0.3
fix 1 1 1 1 1 1 1
fix 2 0 0 0 1 1 1
fix 3 1 1 1 1 1 1
fix 4 1 1 1 1 1 1
fix 5 0 0 0 1 1 1
fix 6 1 1 1 1 1 1
uniaxialMaterial Elastic 1 40000
uniaxialMaterial Elastic 2 5000
uniaxialMaterial Elastic 3 105
frictionModel Coulomb 1 0.025
frictionModel VelDependent 2 0.045 0.051 0.2
frictionModel VelPressureDep 3 0.085 0.09 0.15 0.005 0.0001 0.3
frictionModel VelNormalFrcDep 4 0.055 1.0 0.059 1.0 0.2 0.0002 0.0 2.0
frictionModel VelDepMultiLinear 5 -vel 0.0 0.1 0.5 1.5 -frn 0.085 0.0851 0.0857 0.087
element TripleFrictionPendulum 1 1 2 1 2 3 1 2 2 2 0.35 1.55 2.6 0.02 0.065 0.12 300 0.001 0.01 0.03 1e-9
element TripleFrictionPendulum 2 4 5 1 4 5 1 2 2 2 0.35 1.55 2.6 0.02 0.065 0.12 300 0.001 0.01 0.03 1e-9
element zeroLength 3 3 2 -mat 3 3 -dir 1 2
element zeroLength 4 6 5 -mat 3 3 -dir 1 2

recorder Node -precision 16 -file disp.out -node 2 5 -dof 1 2 3 disp
recorder Node -precision 16 -file vel.out -node 2 5 -dof 1 2 3 vel
recorder Element -precision 16 -file force.out -ele 1 2 force
recorder Element -precision 16 -file localForce.out -ele 1 2 localForce
recorder Element -precision 16 -file basicForce.out -ele 1 2 basicForce
recorder Element -precision 16 -file basicDisplacement.out -ele 1 2 basicDisplacement

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0 0 -300 0 0 0
    load 5 0 0 -300 0 0 0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 80 0
algorithm Newton
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "bearing preload failed"}
loadConst -time 0

wipeAnalysis
timeSeries Path 2 -dt 0.07 -values {0 4 8 10 6 0 -6 -10 -8 -2 4 9 10 6 0 -7 -10 -6 -2 0 0}
timeSeries Path 3 -dt 0.07 -values {0 0 1 3 4 3 0 -3 -5 -4 -1 2 5 4 1 -3 -5 -3 0 0 0}
pattern UniformExcitation 2 1 -accel 2
pattern UniformExcitation 3 2 -accel 3
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 70 0
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 70 0.02] != 0} {error "bearing transient failed"}
