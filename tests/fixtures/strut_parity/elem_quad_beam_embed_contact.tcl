wipe
model basic -ndm 2 -ndf 3
node 1 0 0 -ndf 2
node 2 2 0 -ndf 2
node 3 2 2 -ndf 2
node 4 0 2 -ndf 2
node 5 -1 1
node 6 3 1
fix 1 1 1
fix 2 1 1
fix 3 1 1
fix 4 1 1
element QuadBeamEmbedContact 1 1 2 3 4 5 6 0.1 0.25 1000 600
recorder Element -precision 16 -file bv.out -ele 1 beamForces
recorder Element -precision 16 -file sv.out -ele 1 solidForces
recorder Element -precision 16 -file scalar.out -ele 1 Forces
recorder Element -precision 16 -file stress.out -ele 1 stresses
recorder Node -precision 16 -file move.out -node 5 6 -dof 1 2 3 disp
recorder Node -precision 16 -file solid_move.out -node 1 2 3 4 -dof 1 2 disp
timeSeries Path 1 -time {0 1 2 3 4 5} -values {0 1 0 -1 0 0.6} -useLast
pattern Plain 1 1 {
    sp 5 1 0.04
    sp 5 2 0.06
    sp 5 3 0.02
    sp 6 1 0.04
    sp 6 2 0.06
    sp 6 3 -0.015
}
constraints Penalty 1e6 1e6
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 30
algorithm Newton
integrator LoadControl 0.05
analysis Static
if {[analyze 100] != 0} {error "beam embed contact convergence failed"}
wipe
