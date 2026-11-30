# Two spring elements with a yielding stage followed by uniform excitation.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 0 0
node 3 0 0
fix 1 1 1
fix 2 0 1
fix 3 0 1
mass 2 0.9 0
mass 3 1.2 0
uniaxialMaterial Steel02 1 25.0 9000.0 0.04 18.0 0.925 0.15
uniaxialMaterial Elastic 2 7000.0 2.5
element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 2 3 -mat 2 -dir 1
recorder Node -precision 16 -file disp.out -time -node 2 3 -dof 1 disp
recorder Element -precision 16 -file force.out -time -ele 1 2 force
recorder Element -precision 16 -file deformation.out -time -ele 1 2 deformation

timeSeries Linear 1
pattern Plain 1 1 {load 3 1 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator DisplacementControl 3 1 0.001
analysis Static
foreach {increment steps} {0.001 12 -0.001 24 0.001 24 -0.001 12} {
    integrator DisplacementControl 3 1 $increment
    analyze $steps
}
loadConst -time 0.0
wipeAnalysis

timeSeries Path 2 -dt 0.01 -values {0 10 25 40 20 -15 -45 -30 5 32 19 -5 0}
pattern UniformExcitation 2 1 -accel 2
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 16 0.01
