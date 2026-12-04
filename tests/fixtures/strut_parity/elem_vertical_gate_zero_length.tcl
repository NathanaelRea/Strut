wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 0
node 3 0 1
fix 1 1 1 1
fix 2 0 0 1
fix 3 1 1 1
uniaxialMaterial Elastic 1 100
uniaxialMaterial Elastic 2 70
uniaxialMaterial Steel01 3 4 180 0.15
element ZeroLengthVG_HG 1 1 2 3 -mat 1 3 -dir 2 1 -tol 1.0e-12
element zeroLength 2 1 2 -mat 2 2 -dir 1 2
recorder Element -file force.out -precision 16 -ele 1 force
recorder Element -file basic.out -precision 16 -ele 1 basicForce
recorder Element -file deform.out -precision 16 -ele 1 deformation
recorder Element -file combined.out -precision 16 -ele 1 defoANDforce
recorder Element -file tangent.out -precision 16 -ele 1 basicStiffness
recorder Element -file state.out -precision 16 -ele 1 material 2 stressStrainTangent
recorder Node -file disp.out -precision 16 -node 2 -dof 1 2 disp
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 50
algorithm NewtonLineSearch
timeSeries Path 1 -time {0 1 2 3 4 5} -values {0 -1 1 -1 1 -1} -useLast
timeSeries Path 2 -time {0 0.8 1.2 1.3 1.7 2 2.3 2.7 3 3.3 3.7 4 4.3 4.7 5} -values {0 0.3 0 0 0 -0.1 0 0 0.3 0 0 -0.1 0 0 1} -useLast
pattern Plain 1 1 {load 2 0 3 0}
pattern Plain 2 2 {load 2 12 0 0}
integrator LoadControl 0.025
analysis Static
if {[analyze 200] != 0} {error "VG/HG failed"}
wipe
