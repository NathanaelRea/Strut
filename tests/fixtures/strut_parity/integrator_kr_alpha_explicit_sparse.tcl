wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 0.0 0.0
node 3 0.0 0.0
node 4 0.0 0.0
fix 1 1 1
fix 2 0 1
fix 3 0 1
fix 4 0 1
mass 2 2.0 0.0
mass 3 1.5 0.0
mass 4 1.75 0.0
uniaxialMaterial Steel01 1 0.8 40.0 0.05
element zeroLength 1 1 2 -mat 1 -dir 1 -doRayleigh 1
element zeroLength 2 2 3 -mat 1 -dir 1 -doRayleigh 1
element zeroLength 3 3 4 -mat 1 -dir 1 -doRayleigh 1
rayleigh 0.14 0.001 0.002 0.003

timeSeries Trig 1 0.0 3.0 1.4 -factor 6.0
pattern UniformExcitation 1 1 -accel 1
recorder Node -precision 16 -time -file disp.out -node 2 3 4 -dof 1 disp
recorder Node -precision 16 -time -file vel.out -node 2 3 4 -dof 1 vel
recorder Node -precision 16 -time -file accel.out -node 2 3 4 -dof 1 accel
recorder Element -precision 16 -time -file force.out -ele 1 2 3 force

constraints Plain
numberer Plain
system UmfPack
algorithm Linear
integrator KRAlphaExplicit 0.65
analysis Transient
analyze 180 0.01
