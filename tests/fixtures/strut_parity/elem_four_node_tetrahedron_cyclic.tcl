# FourNodeTetrahedron confinement and reversing shear with DruckerPrager.
wipe
model BasicBuilder -ndm 3 -ndf 3
node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
node 3 0.0 1.0 0.0
node 4 0.0 0.0 1.0
fix 1 1 1 1
fix 2 1 1 1
fix 3 1 1 1

nDMaterial DruckerPrager 1 30000.0 12000.0 5.0 0.35 0.20 10.0 2.0 5.0 0.0 500.0 0.5 1.8 101.0
element FourNodeTetrahedron 1 1 2 3 4 1 0.0 0.0 -2.0

recorder Node -precision 16 -file disp.out -time -node 4 -dof 1 2 3 disp
recorder Node -precision 16 -file react.out -time -node 1 2 3 -dof 1 2 3 reaction
recorder Element -precision 16 -file stress.out -time -ele 1 material 1 stress
recorder Element -precision 16 -file strain.out -time -ele 1 material 1 strain

timeSeries Linear 1
pattern Plain 1 1 {
    load 4 0.0 0.0 -12.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 45
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

timeSeries Linear 2
pattern Plain 2 2 {
    load 4 1.0 0.0 0.0
}
foreach {du nsteps} {
    0.0005 16
   -0.0005 32
    0.0005 32
} {
    integrator DisplacementControl 4 1 $du
    analyze $nsteps
}

# Continue from the plastic state to exercise the consistent tetrahedron mass.
loadConst -time 0.0
wipeAnalysis
timeSeries Trig 3 0.0 0.12 0.08
pattern Plain 3 3 {
    load 4 0.2 0.0 0.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 45
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 12 0.01
