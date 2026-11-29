# Cyclic 3D nonlinear twoNodeLink parity test (all 6 directions, -orient, -shearDist, -pDelta)
wipe
model basic -ndm 3 -ndf 6

node 1 0.0 0.0 0.0
node 2 0.0 0.0 4.0

fix 1 1 1 1 1 1 1

# Nonlinear materials across axial, two shear, torsion, and two flexural directions
uniaxialMaterial Elastic 1 50000.0
uniaxialMaterial Steel02 2 120.0 8000.0 0.03 18.0 0.925 0.15
uniaxialMaterial Steel02 3 90.0 6000.0 0.04 18.0 0.925 0.15
uniaxialMaterial Elastic 4 25000.0
uniaxialMaterial ElasticPP 5 18000.0 0.004 -0.003 0.0
uniaxialMaterial Steel02 6 150.0 15000.0 0.05 18.0 0.925 0.15

# Vertical 3D twoNodeLink with non-axis-aligned orientation, asymmetric shearDist, and P-Delta ratios
element twoNodeLink 1 1 2 -mat 1 2 3 4 5 6 -dir 1 2 3 4 5 6 \
    -orient 0.0 0.0 1.0 0.8 0.6 0.0 \
    -pDelta 0.25 0.25 0.25 0.25 \
    -shearDist 0.35 0.65

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 4 5 6 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 2 3 4 5 6 reaction
recorder Element -precision 16 -file ele_force.out -ele 1 force
recorder Element -precision 16 -file ele_local_force.out -ele 1 localForce
recorder Element -precision 16 -file ele_basic_force.out -ele 1 basicForce
recorder Element -precision 16 -file ele_def.out -ele 1 deformation

# Stage 1: constant axial compression so P-Delta terms are active
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 0.0 -400.0 0.0 0.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 40 0
algorithm Newton
integrator LoadControl 0.2
analysis Static
analyze 5
loadConst -time 0.0

# Stage 2: cyclic biaxial lateral + torsional loading driving shear and flexural links nonlinear
timeSeries Linear 2
pattern Plain 2 2 {
    load 2 1.0 0.65 0.0 0.4 -0.3 0.25
}

foreach {du nsteps} {
     0.008 12
    -0.008 24
     0.008 28
    -0.008 28
     0.008 16
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
