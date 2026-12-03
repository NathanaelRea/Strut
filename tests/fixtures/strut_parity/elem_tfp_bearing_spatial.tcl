wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 0.3
fix 1 1 1 1 1 1 1
fix 2 0 0 0 1 1 1
element TFPbearing 1 1 2 2.5 3 0.6 0.8 1.1 1.2 0.5 0.55 0.2 0.2 0.1 0.1 0.08 0.09 0.025 0.03 0.08 0.09 0.045 0.05 0.3 10 0.001 10000
recorder Node -file disp.out -precision 16 -node 2 -dof 1 2 3 disp
recorder Element -file v.out -precision 16 -ele 1 v
recorder Element -file vp.out -precision 16 -ele 1 vp
recorder Element -file force.out -precision 16 -ele 1 force
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
timeSeries Linear 1
pattern Plain 1 1 {load 2 0 0 -10 0 0 0}
timeSeries Path 2 -time {0 1 2 3 4 5} -values {0 0 1 -1 1 1}
pattern Plain 2 2 {sp 2 1 0.078125; sp 2 2 -0.0390625}
integrator LoadControl 0.05
analysis Static
if {[analyze 80] != 0} {error "TFP failed"}
wipe
