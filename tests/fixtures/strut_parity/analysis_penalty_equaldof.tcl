# Nonlinear cyclic 2D portal frame with equalDOF constraints using Penalty constraint handler
# Exercises rigid-diaphragm equalDOF (dof 1) and pinned beam-column equalDOF (dofs 1 2)
# Uses cyclic Path LoadControl (Strut Penalty supports static LoadControl and transient)
wipe
model basic -ndm 2 -ndf 3

node 1   0.0   0.0
node 2 180.0   0.0
node 3   0.0 120.0
node 4 180.0 120.0
node 5   0.0 120.0

fix 1 1 1 1
fix 2 1 1 1

# Rigid diaphragm horizontal tie between column tops + pinned beam end at left column top
equalDOF 3 4 1
equalDOF 3 5 1 2

# RC column section: Concrete02 + Steel02
uniaxialMaterial Concrete02 1 -5.0 -0.002 -2.0 -0.012 0.1 0.45 250.0
uniaxialMaterial Steel02    2 60.0 29000.0 0.02 18.0 0.925 0.15

section Fiber 1 {
    patch rect 1 10 2 -7.0 -7.0 7.0 7.0
    layer straight 2 3 0.60  5.5 -5.0  5.5 5.0
    layer straight 2 3 0.60 -5.5 -5.0 -5.5 5.0
}

geomTransf PDelta 1
geomTransf Linear 2

# Left and right nonlinear RC columns + elastic girder pinned at left end (node 5)
element dispBeamColumn 1 1 3 5 1 1
element dispBeamColumn 2 2 4 5 1 1
element elasticBeamColumn 3 5 4 18.0 29000.0 900.0 2

recorder Node -precision 16 -file disp.out -node 3 4 5 -dof 1 2 3 disp
recorder Node -precision 16 -file react.out -node 1 2 -dof 1 2 3 reaction
recorder Element -precision 16 -file col1_force.out -ele 1 force
recorder Element -precision 16 -file col2_force.out -ele 2 force
recorder Element -precision 16 -file beam_force.out -ele 3 force
recorder Element -precision 16 -file sec1_force.out -ele 1 section 1 force
recorder Element -precision 16 -file sec1_def.out -ele 1 section 1 deformation

constraints Penalty 1.0e12 1.0e12
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 40 0
algorithm Newton

# Stage 1: constant gravity loads on both columns
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 -90.0 0.0
    load 4 0.0 -70.0 0.0
}
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

# Stage 2: cyclic lateral force reversals into nonlinear yielding in both signs
timeSeries Path 2 -time {0.0 1.0 3.0 5.0 7.0} -values {0.0 64.0 -66.0 68.0 -35.0}
pattern Plain 2 2 {
    load 3 1.0 0.0 0.0
}
integrator LoadControl 0.1
analyze 70
