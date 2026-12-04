wipe
model basic -ndm 1 -ndf 1
node 1 3
node 2 0
fix 1 1
uniaxialMaterial Elastic 1 1200
section Aggregator 1 1 P
element twoNodeLinkSection 1 1 2 1 -mass 5 -doRayleigh
timeSeries Linear 1
pattern Plain 1 1 {load 2 12}
rayleigh 0.2 0.01 0 0
recorder Node -precision 16 -file disp.out -time -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file basic.out -time -ele 1 defoANDforce
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-13 20
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 10 0.05
