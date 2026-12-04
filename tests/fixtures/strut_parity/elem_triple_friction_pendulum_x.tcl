# Reversed biaxial travel through the inner and outer sliding regimes.
wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 0.3
node 3 0 0 0.3
fix 1 1 1 1 1 1 1
fix 2 0 0 0 1 1 1
fix 3 1 1 1 1 1 1
uniaxialMaterial Elastic 1 40000
uniaxialMaterial Elastic 2 5000
uniaxialMaterial Elastic 3 100
setTime 0.01
element TripleFrictionPendulumX 1 1 2 1 1 2 2 2 2 0 0 0 0.025 0.048 0.086 0.35 1.55 2.6 0.02 0.065 0.12 0.16 0.3 0.3 0.02 0.02 300 0.001 0.01 0.03 1e-9 500 300 300 4.44e-6 18 20 100 1 1
element zeroLength 2 3 2 -mat 3 3 -dir 1 2

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 force

timeSeries Linear 1
pattern Plain 1 1 {load 2 0 0 -300 0 0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 80 0
algorithm Newton
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "bearing preload failed"}
loadConst

timeSeries Path 2 -time {0 1.01 66.01 196.01 331.01 401.01} -values {0 0 25 -25 25 0} -useLast
pattern Plain 2 2 {load 2 1 0.62 0 0 0 0}
integrator LoadControl 1
if {[analyze 400] != 0} {error "bearing load cycle failed"}
