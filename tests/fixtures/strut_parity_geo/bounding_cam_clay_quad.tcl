# Single PlaneStrain quad with BoundingCamClay:
# elastic confinement followed by cyclic horizontal shear.
wipe
model BasicBuilder -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
node 3 1.0 1.0
node 4 0.0 1.0

fix 1 1 1
fix 2 1 1
equalDOF 3 4 1 2

nDMaterial BoundingCamClay 1 1.8 1.2 120000 2 3000 0 0.2 10 1
element quad 1 1 2 3 4 1.0 PlaneStrain 1 0.0 0.0 0.0 -18.0
setParameter -value 0 -ele 1 material 1 materialState

recorder Node -file disp.out -time -node 3 4 -dof 1 2 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain
recorder Element -file state_gp1.out -time -ele 1 material 1 state

# Apply gravity and overburden confinement.
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 -50.0
    load 4 0.0 -50.0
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

# Hold confinement.
analyze 4

# Switch to plastic response and reverse the horizontal shear.
setParameter -value 1 -ele 1 material 1 materialState
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1.0 0.0
}

integrator DisplacementControl 3 1 0.0001
analyze 20
integrator DisplacementControl 3 1 -0.0001
analyze 40
integrator DisplacementControl 3 1 0.0001
analyze 40
wipe
