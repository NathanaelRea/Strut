wipe
model BasicBuilder -ndm 1 -ndf 1
node 1 0.0
node 2 0.0
fix 1 1
uniaxialMaterial Steel01 1 10.0 100.0 0.5
element zeroLength 1 1 2 -mat 1 -dir 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 1.0}

recorder Node -file disp.out -precision 16 -time -node 2 -dof 1 disp
constraints Plain
numberer Plain
system ProfileSPD
test NormDispIncr 1.0e-4 80
algorithm ModifiedNewton -factoronce
integrator LoadControl 8.0
analysis Static
analyze 2
# OpenSees Tcl gives these to the next analysis it creates. The current one
# keeps its numberer, handler and factored tangent.
numberer RCM
constraints Plain
analyze 1
