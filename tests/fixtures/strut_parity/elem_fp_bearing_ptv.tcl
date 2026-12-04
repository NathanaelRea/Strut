wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 1 0 0
fix 1 1 1 1 1 1 1
fix 2 0 0 0 1 1 1
uniaxialMaterial Elastic 1 1000
uniaxialMaterial Elastic 2 100
element FPBearingPTV 1 1 2 0.09 1 80 1 0.00001 45 1 50 2 0.1 150 1 2 2 2 1 0 0 0 1 0 0.4 0 0 30 1e-12 2
recorder Node -file disp.out -precision 16 -node 2 -dof 1 2 3 disp
recorder Element -file force.out -precision 16 -ele 1 force
recorder Element -file ptv_basic_force.out -precision 16 -ele 1 basicForce
recorder Element -file ptv_basic_def.out -precision 16 -ele 1 basicDeformation
recorder Element -file ptv_local_disp.out -precision 16 -ele 1 localDisplacement
recorder Element -file friction.out -precision 16 -ele 1 MuAdjusted
recorder Element -file temp.out -precision 16 -ele 1 Temperature
recorder Element -file factor.out -precision 16 -ele 1 MuFactors
recorder Element -file flux.out -precision 16 -ele 1 HeatFlux
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 30
algorithm Newton
timeSeries Linear 1
pattern Plain 1 1 {load 2 -8 0 0 0 0 0}
timeSeries Path 2 -time {0 1 2 3 4} -values {0 0 1 -1 1} -useLast
pattern Plain 2 2 {sp 2 2 0.04; sp 2 3 -0.02}
integrator LoadControl 0.05
analysis Static
if {[analyze 80] != 0} {error "PTV failed"}
wipe
