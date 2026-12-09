wipe
model BasicBuilder -ndm 1 -ndf 1
node 1 0.0
node 2 0.0 -mass 1.0
fix 1 1
uniaxialMaterial Steel01 1 10.0 100.0 0.5
element zeroLength 1 1 2 -mat 1 -dir 1 -doRayleigh 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 50.0}
rayleigh 0.0 0.05 0.0 0.0

recorder Node -file disp.out -precision 16 -time -node 2 -dof 1 disp
recorder Node -file vel.out -precision 16 -time -node 2 -dof 1 vel
constraints Plain
numberer Plain
system ProfileSPD
test NormDispIncr 1.0e-8 80
algorithm ModifiedNewton -factoronce
integrator Newmark 0.5 0.25
analysis Transient
# The spring yields in the third step, so its current tangent leaves the factored one.
analyze 3 0.1
# New tests start further analysis calls, which resume the formed tangent.
test NormDispIncr 1.0e-8 81
analyze 1 0.1
test NormDispIncr 1.0e-8 82
analyze 2 0.1
