# Cyclic 2D forceBeamColumnCBDI parity test (slender column with strong axial P-delta + cyclic lateral reversals)
wipe
model basic -ndm 2 -ndf 3

node 1 0.0   0.0
node 2 0.0 180.0

fix 1 1 1 1

# Elastic section without shear (supported by Strut's forceBeamColumnCBDI)
# Critical Euler cantilever buckling load Pcr = pi^2*E*I/(4*L^2) = 9.8696*29000*400/(4*32400) = 883.4
section Elastic 1 29000.0 12.0 400.0

geomTransf Corotational 1
element forceBeamColumnCBDI 1 1 2 5 1 1 -iter 30 1.0e-15

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Node -precision 16 -file react.out -node 1 -dof 1 2 3 reaction
recorder Element -precision 16 -file ele_force.out -ele 1 force
recorder Element -precision 16 -file sec1_force.out -ele 1 section 1 force
recorder Element -precision 16 -file sec1_def.out -ele 1 section 1 deformation
recorder Element -precision 16 -file sec3_force.out -ele 1 section 3 force
recorder Element -precision 16 -file sec3_def.out -ele 1 section 3 deformation

constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1.0e-9 50 0
algorithm Newton

# Stage 1: constant axial compression (~55% of Euler buckling load -> strong CBDI P-delta amplification)
# plus small uniform transverse load (imperfection) exercising CBDI particular-moment terms
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.5 -480.0 0.0
    eleLoad -ele 1 -type -beamUniform 0.02
}
integrator LoadControl 0.2
analysis Static
analyze 5
loadConst -time 0.0

# Stage 2: large cyclic lateral displacement reversals both signs
timeSeries Linear 2
pattern Plain 2 2 {
    load 2 1.0 0.0 0.0
}

foreach {du nsteps} {
     0.20 30
    -0.20 70
     0.20 80
    -0.20 90
     0.20 50
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
