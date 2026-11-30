# Four-by-four reinforced concrete cantilever wall in the X-Z plane.
wipe
model BasicBuilder -ndm 3 -ndf 6
for {set row 0} {$row <= 4} {incr row} {
    for {set col 0} {$col <= 4} {incr col} {
        set tag [expr {5*$row+$col+1}]
        node $tag [expr {0.375*$col}] 0 [expr {0.5*$row}]
        if {$row == 0} {
            fix $tag 1 1 1 1 1 1
        } else {
            fix $tag 0 1 0 1 0 1
        }
    }
}
foreach tag {22 23 24 25} {
    equalDOF 21 $tag 1
}

# Materials (units: N, m, Pa)
nDMaterial ConcreteS 1 34.0e9 0.20 36.0e6 2.8e6 3.4e9
nDMaterial PlateFromPlaneStress 2 1 14.2e9
uniaxialMaterial Steel02 3 400.0e6 200.0e9 0.01 18.5 0.925 0.15
nDMaterial PlateRebar 4 3 0.0
nDMaterial PlateRebar 5 3 90.0

# 8-layer RC wall section (total thickness = 0.20 m)
section LayeredShell 1 8 \
    2 0.025 \
    4 0.002 \
    5 0.003 \
    2 0.070 \
    2 0.070 \
    5 0.003 \
    4 0.002 \
    2 0.025

for {set row 0} {$row < 4} {incr row} {
    for {set col 0} {$col < 4} {incr col} {
        set tag [expr {4*$row+$col+1}]
        set ll [expr {5*$row+$col+1}]
        element ShellMITC4 $tag $ll [expr {$ll+1}] [expr {$ll+6}] [expr {$ll+5}] 1
    }
}

recorder Node -precision 16 -file disp.out -time -node 21 25 -dof 1 3 disp
recorder Node -precision 16 -file reaction.out -time -node 1 5 -dof 1 3 reaction
recorder Element -precision 16 -file force.out -time -ele 1 4 13 16 globalForce
recorder Element -precision 16 -file section_force.out -time -ele 1 4 13 16 section 1 forces
recorder Element -precision 16 -file section_deformation.out -time -ele 1 4 13 16 section 1 deformations
recorder Element -precision 16 -file rebar_stress.out -time -ele 1 4 13 16 section 1 fiber 2 stress
recorder Element -precision 16 -file rebar_strain.out -time -ele 1 4 13 16 section 1 fiber 2 strain

constraints Transformation
numberer RCM
system BandGeneral
test NormUnbalance 1.0e-6 100
algorithm KrylovNewton

# Stage 1: Axial gravity compression
timeSeries Linear 1
pattern Plain 1 1 {
    foreach tag {21 22 23 24 25} {
        load $tag 0.0 0.0 -1.2e5 0.0 0.0 0.0
    }
}
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "gravity failed"}
loadConst -time 0.0

# Stage 2: Cyclic in-plane lateral displacement control
timeSeries Linear 2
pattern Plain 2 2 {
    load 21 1.0 0.0 0.0 0.0 0.0 0.0
}
integrator DisplacementControl 21 1 0.00005
if {[analyze 12] != 0} {error "first loading branch failed"}
integrator DisplacementControl 21 1 -0.00005
if {[analyze 24] != 0} {error "reversal failed"}
integrator DisplacementControl 21 1 0.00005
if {[analyze 24] != 0} {error "reversal failed"}
wipe
