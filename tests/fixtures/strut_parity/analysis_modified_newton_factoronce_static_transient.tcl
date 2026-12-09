wipe
model BasicBuilder -ndm 1 -ndf 1
node 1 0.0
node 2 0.0 -mass 1.0
fix 1 1
uniaxialMaterial Steel01 1 10.0 100.0 0.5
element zeroLength 1 1 2 -mat 1 -dir 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 1.0}

recorder Node -file disp.out -precision 16 -time -node 2 -dof 1 disp
constraints Plain
numberer Plain
system ProfileSPD
test NormDispIncr 1.0e-8 80
algorithm ModifiedNewton -factoronce
integrator LoadControl 4.0
analysis Static
analyze 2
loadConst -time 0.0
pattern Plain 2 1 {load 2 1.0}
# The transient analysis keeps the algorithm and its factor-once latch. Its
# first step resizes the linear system, which keeps only UmfPack's matrix.
integrator Newmark 0.5 0.25
analysis Transient
analyze 3 1.0
