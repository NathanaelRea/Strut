wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 0.0 0.0 -mass 1.0 0.0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Steel01 1 0.4 10.0 0.05
element zeroLength 1 1 2 -mat 1 -dir 1

timeSeries Trig 1 0.0 8.0 1.2 -factor 5.0
pattern Plain 1 1 {
    load 2 1.0 0.0
}

recorder Node -file disp.out -time -node 2 -dof 1 disp
recorder Element -file force.out -time -ele 1 force

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 20 0
algorithm BFGS -initial -count 2
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 80 0.05] != 0} {
    error "BFGS Transient analysis with initial tangent failed"
}
algorithm BFGS -secant -count 1
if {[analyze 80 0.05] != 0} {
    error "BFGS Transient analysis with secant flag failed"
}
