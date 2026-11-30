# A distorted quad in the YZ plane under reversing in-plane bending.
wipe
model BasicBuilder -ndm 3 -ndf 3
node 1 0.4 0.0 0.0
node 2 0.4 2.0 0.0
node 3 0.4 2.1 1.0
node 4 0.4 -0.1 0.8
fix 1 1 1 1
fix 2 1 0 0
fix 3 1 0 0
fix 4 1 1 1
nDMaterial ElasticIsotropic 1 30000 0.24 2.4
element quad3d 1 1 2 3 4 0.65 PlaneStress 1
recorder Node -precision 16 -file disp.out -time -node 2 3 -dof 2 3 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file stress.out -time -ele 1 material 1 stress
recorder Element -precision 16 -file strain.out -time -ele 1 material 3 strain

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 0.25 0.5
    load 3 0.0 -0.3 1.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30
algorithm Newton
integrator DisplacementControl 3 3 0.0002
analysis Static
foreach {increment steps} {0.0002 8 -0.0002 16 0.0002 20} {
    integrator DisplacementControl 3 3 $increment
    analyze $steps
}
