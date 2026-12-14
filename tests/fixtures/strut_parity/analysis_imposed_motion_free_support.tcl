wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 0 0
node 3 0 0
fix 1 1 1
fix 2 0 1
fix 3 0 1
uniaxialMaterial Elastic 1 200
element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 2 3 -mat 1 -dir 1
mass 3 1 0
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 12
algorithm Newton
integrator LoadControl 1.0
analysis Static
analyze 1
loadConst -time 0
timeSeries Path 1 -dt 0.01 -values {0 0.1 0.2 -0.1 0}
pattern MultipleSupport 2 {
 groundMotion 1 Plain -disp 1
 imposedMotion 2 1 1
}
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 12
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
recorder Node -file response.out -time -precision 16 -node 2 3 -dof 1 disp
if {[analyze 4 0.01] != 0} {error "support motion failed"}
