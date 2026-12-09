wipe
model BasicBuilder -ndm 1 -ndf 1
node 1 0.0
node 2 0.0 -mass 1.0
node 3 0.0 -mass 1.0
fix 1 1
uniaxialMaterial Steel01 1 10.0 100.0 0.5
element zeroLength 1 1 2 -mat 1 -dir 1
equalDOF 2 3 1
timeSeries Linear 1
pattern Plain 1 1 {load 3 50.0}

recorder Node -file disp.out -precision 16 -time -node 2 3 -dof 1 disp
constraints Penalty 1.0e8 1.0e8
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-8 100
# OpenSees weights element tangents only. With factors that do not sum to one,
# a weighted penalty stiffness would change the constraint.
algorithm ModifiedNewton -hall 1.0 1.0
integrator Newmark 0.5 0.25
analysis Transient
analyze 6 0.1
