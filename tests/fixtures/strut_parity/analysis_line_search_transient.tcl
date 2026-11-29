wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 0.0 0.0 -mass 0.025 0.0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Steel01 1 0.4 10.0 0.12
element zeroLength 1 1 2 -mat 1 -dir 1

timeSeries Trig 1 0.0 4.0 0.8 -factor 1.5
pattern Plain 1 1 {
    load 2 1.0 0.0
}

recorder Node -file disp.out -time -node 2 -dof 1 disp
recorder Element -file force.out -time -ele 1 force
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 25 0
integrator Newmark 0.5 0.25
algorithm NewtonLineSearch -type Bisection -tol 0.3 -maxIter 4 -minEta 0.2 -maxEta 6.0
analysis Transient
if {[analyze 10 0.1] != 0} {
    error "Bisection transient line search failed"
}

algorithm NewtonLineSearch -type Secant -tol 0.3 -maxIter 4 -minEta 0.2 -maxEta 6.0
if {[analyze 10 0.1] != 0} {
    error "Secant transient line search failed"
}

algorithm NewtonLineSearch -type RegulaFalsi -tol 0.3 -maxIter 4 -minEta 0.2 -maxEta 6.0
if {[analyze 10 0.1] != 0} {
    error "RegulaFalsi transient line search failed"
}

algorithm NewtonLineSearch -type InitialInterpolated -tol 0.3 -maxIter 4 -minEta 0.2 -maxEta 6.0
if {[analyze 10 0.1] != 0} {
    error "InitialInterpolated transient line search failed"
}
