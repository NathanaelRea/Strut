# A single global correction exposes the section state accepted by -iter.
model Basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
fix 1 1 1 1 1 1 1
uniaxialMaterial Steel02 1 50 20000 0.01
section Fiber 5 -GJ 500 {patch rect 1 3 2 -1 -1 1 1}
geomTransf Linear 1 0 0 1
element forceBeamColumn 1 1 2 1 Lobatto 5 3 -iter 10 0.01
pattern Plain 1 Linear {load 2 1 4 4 3 4 15}
system BandGeneral
numberer Plain
constraints Plain
test FixedNumIter 1
algorithm Newton
integrator LoadControl 1.0
analysis Static
recorder Node -file tip.out -time -node 2 -dof 1 2 3 4 5 6 disp
recorder Element -file section.out -time -ele 1 section 1 force
analyze 3
