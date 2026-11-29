# Reversed biaxial travel through the inner and outer sliding regimes.
wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 0.3
node 3 0 0 0.3
fix 1 1 1 1 1 1 1
fix 2 0 0 0 1 1 1
fix 3 1 1 1 1 1 1
uniaxialMaterial Elastic 1 40000
uniaxialMaterial Elastic 2 5000
uniaxialMaterial Elastic 3 100
frictionModel Coulomb 1 0.025
frictionModel Coulomb 2 0.048
frictionModel Coulomb 3 0.086
element TripleFrictionPendulum 1 1 2 1 2 3 1 2 2 2 0.35 1.55 2.6 0.02 0.065 0.12 300 0.001 0.01 0.03 1e-9
element zeroLength 2 3 2 -mat 3 3 -dir 1 2

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file localForce.out -ele 1 localForce
recorder Element -precision 16 -file basicForce.out -ele 1 basicForce
recorder Element -precision 16 -file basicDisplacement.out -ele 1 basicDisplacement

timeSeries Linear 1
pattern Plain 1 1 {load 2 0 0 -300 0 0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 80 0
algorithm Newton
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "bearing preload failed"}
loadConst -time 0

timeSeries Linear 2
pattern Plain 2 2 {load 2 1 0.62 0 0 0 0}
foreach {du steps} {0.013 13 -0.013 26 0.013 27 -0.013 14} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $steps] != 0} {error "bearing cycle failed"}
}
