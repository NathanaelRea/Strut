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
algorithm Newton
integrator Newmark 0.5 0.25
test RelativeNormDispIncr 0.08 30 0 1
analysis Transient
if {[analyze 8 0.1] != 0} {
    error "RelativeNormDispIncr transient convergence failed"
}

test RelativeNormUnbalance 0.05 30 0 3
if {[analyze 8 0.1] != 0} {
    error "RelativeNormUnbalance transient convergence failed"
}

test RelativeEnergyIncr 0.025 30 0 2
if {[analyze 8 0.1] != 0} {
    error "RelativeEnergyIncr transient convergence failed"
}

test RelativeTotalNormDispIncr 0.03 30 0 0
if {[analyze 8 0.1] != 0} {
    error "RelativeTotalNormDispIncr transient convergence failed"
}

test FixedNumIter 2 0 1
if {[analyze 8 0.1] != 0} {
    error "FixedNumIter transient convergence failed"
}

test NormDispAndUnbalance 0.008 0.03 30 0 1 20
if {[analyze 8 0.1] != 0} {
    error "NormDispAndUnbalance transient convergence failed"
}

test NormDispOrUnbalance 0.008 0.03 30 0 0 20
if {[analyze 8 0.1] != 0} {
    error "NormDispOrUnbalance transient convergence failed"
}

test NormDispIncr 0.008 30 0 0
if {[analyze 8 0.1] != 0} {
    error "NormDispIncr transient convergence failed"
}

test NormUnbalance 0.03 30 0 3
if {[analyze 8 0.1] != 0} {
    error "NormUnbalance transient convergence failed"
}
