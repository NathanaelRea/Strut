wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 4 0 0
fix 1 1 1 1 1 1 1
section Elastic 1 20000 1.5 0.125 0.25 6000 1
geomTransf Linear 1 0 0 1
element dispBeamColumn 1 1 2 1 Lobatto 1 2
# Two Lobatto points give a different bending stiffness from exact integration.
recorder Node -file disp.out -node 2 -dof 1 2 3 4 5 6 disp
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 3 7 -11 2 0 0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 10 0
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1
