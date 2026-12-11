# Numerical workload from EXAMPLES/Example1/main.cpp and ShadowTruss/ClientMain.cpp.
# ShadowTruss sends member 3's trial strain to ActorTruss, which computes the same
# small-displacement elastic tangent and resisting force as the local truss.
wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 144.0 0.0
node 3 168.0 0.0
node 4 72.0 96.0
uniaxialMaterial Elastic 1 3000.0
element truss 1 1 4 10.0 1
element truss 2 2 4 5.0 1
element truss 3 3 4 5.0 1
fix 1 1 1
fix 2 1 1
fix 3 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 4 100.0 -50.0}

constraints Penalty 1.0e8 1.0e8
numberer RCM
system BandSPD
algorithm Linear
integrator LoadControl 1.0 1 1.0 1.0
analysis Static

recorder Node -file displacement.out -precision 16 -time -node 1 2 3 4 -dof 1 2 disp
recorder Element -file axial_force.out -precision 16 -time -ele 1 2 3 axialForce
if {[analyze 1] != 0} {error "The Example1 truss solve failed"}
wipe
