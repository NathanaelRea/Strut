wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0
fix 1 1 1
fix 2 0 1
mass 2 0.8 0.0

timeSeries Path 2 -dt 0.04 -values {-100 -100 -80 -50 -60 -80 -95 -100 -100} -useLast
uniaxialMaterial PyLiq1 1 2 100.0 0.02 0.1 0.4 15.0 -timeSeries 2
element zeroLength 1 1 2 -mat 1 -dir 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Node -precision 16 -file vel.out -node 2 -dof 1 vel
recorder Element -precision 16 -file force.out -ele 1 force

timeSeries Path 1 -dt 0.04 -values {0 44 -50 45 -42 36 -20 0}
pattern Plain 1 1 {
    load 2 1.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40 0
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 4 0.01
updateMaterialStage -material 1 -stage 1
analyze 156 0.01
