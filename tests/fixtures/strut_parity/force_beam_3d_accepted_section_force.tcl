wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 10 0 0
fix 1 1 1 1 1 1 1
fix 2 0 1 1 1 1 1

uniaxialMaterial Concrete02 1 -4 -0.002 -0.5 -0.006 0.1 0.35 200
section Fiber 1 -GJ 20000 {
    fiber -1 -1 1 1
    fiber -1 1 1 1
    fiber 1 -1 1 1
    fiber 1 1 1 1
}
geomTransf Linear 1 0 0 1
element forceBeamColumn 1 1 2 1 Lobatto 1 3
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 -10 0 0 0 0 0
    eleLoad -ele 1 -type -beamUniform 0 0 -0.3
}
constraints Plain
numberer Plain
system BandGeneral
# One global iteration leaves the finite compatibility residual observable.
test FixedNumIter 1
algorithm Newton
integrator LoadControl 1
analysis Static
recorder Element -file section_force.out -ele 1 section 3 force
recorder Element -file section_deformation.out -ele 1 section 3 deformation
recorder Element -file basic_force.out -ele 1 basicForce
if {[analyze 1] != 0} {
    error "axial load step failed"
}

set strain [lindex [eleResponse 1 section 3 deformation] 0]
set force [lindex [eleResponse 1 section 3 force] 0]
# The four identical, unit-area fibers all have this strain.
set ratio [expr {$strain / -0.002}]
set expected [expr {-16.0 * $ratio * (2.0 - $ratio)}]
if {abs($force - $expected) > 1e-10} {
    error "section force $force disagrees with material force $expected"
}
