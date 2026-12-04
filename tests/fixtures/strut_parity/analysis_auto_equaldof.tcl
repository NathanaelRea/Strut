# Two tied springs and an unrelated stiffer spring at the fixed support.
wipe
model basic -ndm 1 -ndf 1
foreach n {1 2 3 4} {node $n 0}
fix 1 1
uniaxialMaterial Elastic 1 140
uniaxialMaterial Elastic 2 300
uniaxialMaterial Elastic 3 140000
element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 3 -mat 2 -dir 1
element zeroLength 3 1 4 -mat 3 -dir 1
equalDOF 2 3 1

recorder Node -precision 16 -file disp.out -node 2 3 4 -dof 1 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 reaction

timeSeries Linear 1
pattern Plain 1 1 {load 3 10}
constraints Auto -autoPenalty 1.5
numberer Plain
system FullGeneral
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
