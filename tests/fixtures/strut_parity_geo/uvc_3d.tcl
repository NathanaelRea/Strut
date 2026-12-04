# Three-dimensional UVC with two backstresses under reversing biaxial shear.
wipe
model BasicBuilder -ndm 3 -ndf 3

node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
node 3 1.0 1.0 0.0
node 4 0.0 1.0 0.0
node 5 0.0 0.0 1.0
node 6 1.0 0.0 1.0
node 7 1.0 1.0 1.0
node 8 0.0 1.0 1.0

fix 1 1 1 1
fix 2 1 1 1
fix 3 1 1 1
fix 4 1 1 1
equalDOF 5 6 1 2 3
equalDOF 5 7 1 2 3
equalDOF 5 8 1 2 3

nDMaterial UVCmultiaxial 1 210000 0.29 250 32 12 13 3 2 3500 35 750 8
element stdBrick 1 1 2 3 4 5 6 7 8 1 0.0 0.0 -18.0

recorder Node -file disp.out -precision 16 -time -node 5 -dof 1 2 3 disp
recorder Element -file stress_gp1.out -precision 16 -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -precision 16 -time -ele 1 material 1 strain

# Stage 1: Vertical overburden confinement
timeSeries Linear 1
pattern Plain 1 1 {
    load 5 0.0 0.0 -25.0
    load 6 0.0 0.0 -25.0
    load 7 0.0 0.0 -25.0
    load 8 0.0 0.0 -25.0
}

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 30
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

# Stage 2: Cyclic shear in X under displacement control
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 1.0 -0.35 0.0
}

integrator DisplacementControl 5 1 0.0005
analyze 20
integrator DisplacementControl 5 1 -0.0005
analyze 40
integrator DisplacementControl 5 1 0.0005
analyze 40
wipe
