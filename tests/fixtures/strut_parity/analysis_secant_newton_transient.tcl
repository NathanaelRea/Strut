wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 0.0 0.0 -mass 0.1 0.15
fix 1 1 1
uniaxialMaterial Steel02 1 0.4 10.0 0.18 12.0 0.925 0.15
uniaxialMaterial Steel02 2 0.25 8.0 0.2 10.0 0.925 0.15
element zeroLength 1 1 2 -mat 1 2 -dir 1 2

timeSeries Trig 1 0.0 8.0 0.95 -factor 0.65
pattern Plain 1 1 {
    load 2 1.0 0.7
}

recorder Node -file disp.out -time -node 2 -dof 1 2 disp
recorder Element -file force.out -time -ele 1 force
constraints Plain
numberer Plain
system BandGeneral
integrator Newmark 0.5 0.25
test NormDispIncr 0.0001 35 0

algorithm SecantNewton -initial -iterate current -increment current -maxDim 3
analysis Transient
if {[analyze 12 0.1] != 0} {
    error "SecantNewton stage 1 failed"
}

algorithm SecantNewton -iterate initial -increment current -maxDim 2 -numTerms 1
if {[analyze 12 0.1] != 0} {
    error "SecantNewton stage 2 failed"
}

algorithm SecantNewton -iterate current -increment initial -maxDim 1 -numTerms 3 -cutOut 1.15 0.15
if {[analyze 12 0.1] != 0} {
    error "SecantNewton stage 3 failed"
}
