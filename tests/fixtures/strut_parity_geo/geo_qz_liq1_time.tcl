wipe
model BasicBuilder -ndm 1 -ndf 1
node 1 0.0
node 2 0.0
fix 1 1
mass 2 0.8
timeSeries Path 4 -dt 0.1 -values {100 100 70 20 5 55 98 10 65 100} -useLast
uniaxialMaterial QzLiq1 12 2 90.0 0.02 0.08 0.3 0.65 -timeSeries 4
element zeroLength 3 1 2 -mat 12 -dir 1
recorder Node -precision 16 -file spring_disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file spring_force.out -ele 3 force
timeSeries Path 2 -dt 0.1 -values {0 10 -20 15 -24 18 8 -15 11 -8}
pattern Plain 1 2 {load 2 1.0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 60 0
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 10 0.01
updateMaterialStage -material 12 -stage 1
analyze 85 0.01
