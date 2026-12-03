wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 -2
node 11 0 0 0
fix 11 1 1 1 1 1 1
uniaxialMaterial Elastic 10 350
element zeroLength 12 11 1 -mat 10 10 10 10 10 10 -dir 1 2 3 4 5 6
fix 2 1 1 1 1 1 1
model BasicBuilder -ndm 3 -ndf 3
node 3 0.05 0 0
node 4 0.05 0 0
node 5 0.05 0 0
fix 4 1 1 1
uniaxialMaterial Elastic 11 260
element zeroLength 8 4 3 -mat 11 11 11 -dir 1 2 3
element BeamEndContact3D 7 1 2 3 5 0.5 1e-7 0.05 0
timeSeries Path 1 -dt 5 -values {0 1 0.4 -1 -0.2 0.8}
pattern Plain 1 1 {
    load 3 1 0.4 -12
    load 1 0 0 0 6 4 2
}
recorder Node -precision 16 -file disp.out -node 3 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 7 force
recorder Element -precision 16 -file primary.out -ele 7 primaryforce
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 70
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 25
