# Offset annular concrete sector and two circular steel layouts in cyclic bending.
wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
fix 1 1 1 1
uniaxialMaterial Concrete02 1 -30.0 -0.002 -6.0 -0.008 0.1 2.7 1000.0
uniaxialMaterial Steel02 2 420.0 200000.0 0.02 18.0 0.925 0.15
section Fiber 1 {
    patch circ 1 12 3 0.015 -0.020 0.04 0.20 0 360
    patch circ 1 7 2 0.015 -0.020 0.20 0.23 20 165
    layer circ 2 8 0.00015 0.015 -0.020 0.17
    layer circ 2 4 0.00010 0.015 -0.020 0.21 30 150
}
geomTransf PDelta 1
element dispBeamColumn 1 1 2 1 Lobatto 1 5
recorder Node -precision 16 -file disp.out -time -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file section_force.out -time -ele 1 section 1 force
recorder Element -precision 16 -file section_deformation.out -time -ele 1 section 1 deformation

timeSeries Linear 1
pattern Plain 1 1 {load 2 -0.7 0.0 0.0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 40
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

timeSeries Linear 2
pattern Plain 2 2 {load 2 0.0 1.0 0.0}
foreach {increment steps} {0.0015 12 -0.0015 24 0.0015 28} {
    integrator DisplacementControl 2 2 $increment
    analyze $steps
}
