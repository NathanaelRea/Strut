# Cyclic 3D elasticBeamColumn with Corotational transformation parity test (large 3D spatial rotations)
wipe
model basic -ndm 3 -ndf 6

# 3D right-angle L-frame: vertical column along Y, horizontal arm along X (creates coupled biaxial bending + torsion)
node 1 0.0 0.0 0.0
node 2 0.0 4.0 0.0
node 3 0.0 8.0 0.0
node 4 3.0 8.0 0.0
node 5 6.0 8.0 0.0

fix 1 1 1 1 1 1 1

set A  2.0
set E  10000.0
set G  4000.0
set J  0.45
set Iy 0.30
set Iz 0.50

geomTransf Corotational 1 0.0 0.0 1.0
geomTransf Corotational 2 0.0 1.0 0.0

element elasticBeamColumn 1 1 2 $A $E $G $J $Iy $Iz 1
element elasticBeamColumn 2 2 3 $A $E $G $J $Iy $Iz 1
element elasticBeamColumn 3 3 4 $A $E $G $J $Iy $Iz 2
element elasticBeamColumn 4 4 5 $A $E $G $J $Iy $Iz 2

recorder Node -precision 16 -file disp.out -node 3 5 -dof 1 2 3 4 5 6 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 2 3 4 5 6 reaction
recorder Element -precision 16 -file ele1_force.out -ele 1 force
recorder Element -precision 16 -file ele4_force.out -ele 4 force
recorder Element -precision 16 -file ele1_local.out -ele 1 localForce

# Stage 1: constant gravity + out-of-plane preload on tip
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 40 0
algorithm Newton

timeSeries Linear 1
pattern Plain 1 1 {
    load 5 0.0 -15.0 8.0 0.0 0.0 0.0
}
integrator LoadControl 0.2
analysis Static
analyze 5
loadConst -time 0.0

# Stage 2: cyclic large-rotation 3D out-of-plane + lateral excursions at tip (node 5 Z displacement)
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 0.4 -0.3 1.0 0.0 0.0 0.0
}

foreach {du nsteps} {
     0.15 20
    -0.15 40
     0.15 35
    -0.15 30
} {
    integrator DisplacementControl 5 3 $du
    analyze $nsteps
}
