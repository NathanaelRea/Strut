# A single Generic1D moment component loaded through both yield directions.
wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 0 0
fix 1 1 1 1
fix 2 1 1 0
uniaxialMaterial Steel02 1 25.0 10000.0 0.03 18.0 0.925 0.15
section Generic1D 1 1 Mz
element zeroLengthSection 1 1 2 1

recorder Node -precision 16 -file rotation.out -time -node 2 -dof 3 disp
recorder Element -precision 16 -file force.out -time -ele 1 force

timeSeries Linear 1
pattern Plain 1 1 {load 2 0 0 1}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 20
algorithm Newton
integrator DisplacementControl 2 3 0.001
analysis Static
foreach {increment steps} {0.001 12 -0.001 24 0.001 26} {
    integrator DisplacementControl 2 3 $increment
    analyze $steps
}
