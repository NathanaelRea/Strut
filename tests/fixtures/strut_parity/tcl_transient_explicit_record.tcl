wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 0 0
mass 2 1 1
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 10
element zeroLength 1 1 2 -mat 1 -dir 1

pattern Plain 1 Linear {load 2 1 0}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1

recorder Node -file disp.out -time -precision 17 -node 2 -dof 1 disp
wipeAnalysis
setTime 0
remove loadPattern 1
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
record
analyze 3 0.125
