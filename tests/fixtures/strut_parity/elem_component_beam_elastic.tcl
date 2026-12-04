wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 4 3
fix 1 1 1 1
geomTransf Linear 1
element componentElement2d 1 1 2 3 1000 2 1 -k 350 940
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Node -precision 16 -file reaction.out -node 1 -dof 1 2 3 reaction
recorder Element -precision 16 -file force.out -ele 1 force
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 12 -17 9
}
constraints Plain
numberer RCM
system BandGeneral
test NormUnbalance 1e-11 15
algorithm Newton
integrator LoadControl 0.1
analysis Static
if {[analyze 10] != 0} { error "component beam loading failed" }
integrator LoadControl -0.1
if {[analyze 13] != 0} { error "component beam reversal failed" }
wipe
