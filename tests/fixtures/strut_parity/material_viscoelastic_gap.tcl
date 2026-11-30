wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0
fix 1 1 1
fix 2 0 1
mass 2 0.8 0.0

uniaxialMaterial ViscoelasticGap 1 850 1.5 -0.003
uniaxialMaterial Elastic 2 200
element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 2 -mat 2 -dir 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Node -precision 16 -file vel.out -node 2 -dof 1 vel
recorder Element -precision 16 -file force.out -ele 1 force

timeSeries Path 1 -dt 0.04 -values {0 8 -10 12 -9 4 -3 0}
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
analyze 160 0.01
