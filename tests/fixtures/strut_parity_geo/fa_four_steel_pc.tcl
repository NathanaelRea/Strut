wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
fix 1 1 1
fix 2 1 1
fix 3 0 1
fix 4 0 1
equalDOF 3 4 1
uniaxialMaterial SteelZ01 1 400 200000 -30 0.02
uniaxialMaterial SteelZ01 2 400 200000 -30 0.015 2.1 11.0
uniaxialMaterial ConcreteZ01 3 -30 -0.002
uniaxialMaterial ConcreteZ01 4 -28 -0.002
uniaxialMaterial ConcreteL01 7 -28 -.002
uniaxialMaterial TendonL01 8 1800 195000 2000 .015 .001
uniaxialMaterial TendonL01Material 9 1700 190000 1950 .01 .0014
nDMaterial FAFourSteelPCPlaneStress 5 0 8 9 1 2 7 7 0.12 0.3 1.2 1.5 0.02 0.01 0.025 0.02 0.001 0.00014 30 1800 400 200000 -0.002
uniaxialMaterial Elastic 10 200000
node 20 0 1
fix 20 1 1
element truss 10 20 3 1 10
element quad 1 1 2 3 4 1.0 PlaneStress 5
recorder Element -precision 16 -file stress.out -ele 1 material 1 stress
recorder Element -precision 16 -file strain.out -ele 1 material 1 strain
recorder Element -precision 16 -file force.out -ele 1 forces
recorder Node -precision 16 -file disp.out -node 3 -dof 1 2 disp

timeSeries Linear 1
pattern Plain 1 1 {load 3 1.0 0.0}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 80
algorithm Newton
integrator DisplacementControl 3 1 0.00025
analysis Static
foreach {du nsteps} {0.00025 16 -0.00025 24 0.00025 18} {
    integrator DisplacementControl 3 1 $du
    if {[analyze $nsteps] != 0} {error "mixed cyclic trial failed"}
}
wipe
