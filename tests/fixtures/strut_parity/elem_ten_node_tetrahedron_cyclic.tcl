# TenNodeTetrahedron reversing shear with DruckerPrager and a curved midside.
wipe
model BasicBuilder -ndm 3 -ndf 3
node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
node 3 0.0 1.0 0.0
node 4 0.0 0.0 1.0
fix 1 1 1 1
fix 2 1 1 1
fix 3 1 1 1
node 5 0.5 0.0 0.0
node 6 0.5 0.5 0.0
node 7 0.0 0.5 0.0
node 8 0.0 0.0 0.5
node 9 0.0 0.52 0.48
node 10 0.5 0.0 0.5
fix 5 1 1 1
fix 6 1 1 1
fix 7 1 1 1
fix 4 0 1 1
fix 8 0 1 1
fix 9 0 1 1
fix 10 0 1 1
equalDOF 4 8 1
equalDOF 4 9 1
equalDOF 4 10 1

nDMaterial DruckerPrager 1 30000.0 12000.0 5.0 0.35 0.20 10.0 2.0 5.0 0.0 500.0 0.5 1.8 101.0
element TenNodeTetrahedron 1 1 2 3 4 5 6 7 8 9 10 1 0.0 0.0 -2.0

recorder Node -precision 16 -file disp.out -time -node 4 -dof 1 2 3 disp
recorder Node -precision 16 -file react.out -time -node 1 2 3 -dof 1 2 3 reaction
recorder Element -precision 16 -file stress.out -time -ele 1 material 4 stress
recorder Element -precision 16 -file strain.out -time -ele 1 material 4 strain

constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 45
algorithm Newton

timeSeries Linear 2
pattern Plain 2 2 {
    load 4 1.0 0.0 0.0
}
integrator DisplacementControl 4 1 0.0005
analysis Static
foreach {du nsteps} {
    0.0005 16
   -0.0005 32
    0.0005 32
} {
    integrator DisplacementControl 4 1 $du
    analyze $nsteps
}
