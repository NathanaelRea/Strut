# J2CyclicBoundingSurface under repeated PlaneStrain shear.
wipe
model BasicBuilder -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
node 3 1.0 1.0
node 4 0.0 1.0

fix 1 1 1
fix 2 1 1
equalDOF 3 4 1

nDMaterial J2CyclicBoundingSurface 1 40000 120000 35 1.8 20000 1 0 0 0.5
element quad 1 1 2 3 4 1.0 PlaneStrain 1 0.0 0.0 0.0 0.0

recorder Node -file disp.out -time -node 3 4 -dof 1 2 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

fix 3 0 1
fix 4 0 1
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 30
algorithm Newton
integrator LoadControl 1
analysis Static

timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1.0 0.0
}

# Start elastically and return to zero shear before switching to plastic response.
updateMaterialStage -material 1 -stage 0
integrator DisplacementControl 3 1 0.00025
analyze 1
integrator DisplacementControl 3 1 -0.00025
analyze 1
updateMaterialStage -material 1 -stage 1
integrator DisplacementControl 3 1 0.00025
analyze 20
integrator DisplacementControl 3 1 -0.00025
analyze 40
integrator DisplacementControl 3 1 0.00025
analyze 40
wipe
