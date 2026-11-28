# Biaxial non-proportional cyclic CoupledZeroLength parity test (dir 1 and dir 2 simultaneously nonlinear)
wipe
model basic -ndm 3 -ndf 6

node 1 0.0 0.0 0.0
node 2 0.0 0.0 0.0

fix 1 1 1 1 1 1 1
fix 2 0 0 1 1 1 1

# Nonlinear ElasticBilin coupled radially across DOFs 1 and 2 (stiffness drops from 5000 to 1200 at r=0.02)
uniaxialMaterial ElasticBilin 1 5000.0 1200.0 0.02
element CoupledZeroLength 1 1 2 1 2 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 2 reaction
recorder Element -precision 16 -file ele_force.out -ele 1 force

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 60 0
algorithm KrylovNewton

# Stage 1: constant orthogonal preload in Y (pushes node 2 off origin in Y)
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 75.0 0.0 0.0 0.0 0.0
}
integrator LoadControl 0.1
analysis Static
analyze 10
loadConst -time 0.0

# Stage 2: cyclic X+Y oblique displacement-controlled excursions while holding Y preload
# Drives coupled radial deformation well into nonlinear yielding and Bauschinger reversals in both signs
timeSeries Linear 2
pattern Plain 2 2 {
    load 2 1.0 0.35 0.0 0.0 0.0 0.0
}

foreach {du nsteps} {
     0.005 12
    -0.005 24
     0.005 28
    -0.005 28
     0.005 18
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
