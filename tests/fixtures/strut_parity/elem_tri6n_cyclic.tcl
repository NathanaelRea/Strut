# Curved SixNodeTri under pressure, confinement and reversing plastic shear.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
node 3 0.2 1.0
node 4 0.5 0.0
node 5 0.62 0.52
node 6 0.08 0.52
fix 1 1 1
fix 2 1 1
fix 4 1 1

nDMaterial PressureIndependMultiYield 1 2 1.8 40000.0 120000.0 35.0 0.1 0.0 100.0 0.0 20
element tri6n 1 1 2 3 4 5 6 0.7 PlaneStrain 1 0.35 2.4 0.0 -4.0
recorder Node -precision 16 -file disp.out -time -node 3 5 6 -dof 1 2 disp
recorder Node -precision 16 -file react.out -time -node 1 2 4 -dof 1 2 reaction
recorder Element -precision 16 -file stress.out -time -ele 1 material 3 stress
recorder Element -precision 16 -file strain.out -time -ele 1 material 3 strain

updateMaterialStage -material 1 -stage 0
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 -9.0
    load 5 0.0 -6.0
    load 6 0.0 -6.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-13 75
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0
updateMaterialStage -material 1 -stage 1

timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1.0 0.0
}
foreach {du nsteps} {
     0.0004 16
    -0.0004 32
     0.0004 32
} {
    integrator DisplacementControl 3 1 $du
    analyze $nsteps
}

loadConst -time 0.0
wipeAnalysis
timeSeries Trig 3 0.0 0.08 0.08
pattern Plain 3 3 {
    load 3 0.02 0.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-13 75
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 6 0.002
