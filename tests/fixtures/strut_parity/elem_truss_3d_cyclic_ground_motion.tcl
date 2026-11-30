# Two inclined 3D truss members with different cyclic steel laws.
wipe
model BasicBuilder -ndm 3 -ndf 3
node 1 0.0 0.0 0.0
node 2 1.0 0.3 0.4
node 3 2.1 0.0 0.2
fix 1 1 1 1
fix 2 0 1 1
fix 3 1 1 1
mass 2 2.0 0.0 0.0

uniaxialMaterial Steel01 1 20.0 8000.0 0.02 0.03 1.0 0.01 1.0
uniaxialMaterial Steel02 2 24.0 11000.0 0.04 18.0 0.925 0.15
element truss 1 1 2 0.8 1
element truss 2 2 3 1.2 2

recorder Node -precision 16 -file displacement.out -time -node 2 -dof 1 disp
recorder Element -precision 16 -file force1.out -time -ele 1 axialForce
recorder Element -precision 16 -file force2.out -time -ele 2 axialForce

timeSeries Linear 1
pattern Plain 1 1 {load 2 1 0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30
algorithm Newton
integrator DisplacementControl 2 1 0.001
analysis Static
foreach {increment steps} {0.001 12 -0.001 24 0.001 24 -0.001 12} {
    integrator DisplacementControl 2 1 $increment
    analyze $steps
}
loadConst -time 0.0
wipeAnalysis

timeSeries Path 2 -dt 0.01 -values {0 10 25 40 20 -15 -45 -30 5 32 19 -5 0}
pattern UniformExcitation 2 1 -accel 2
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 16 0.01
