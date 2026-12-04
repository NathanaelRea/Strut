# Two-dimensional Hardin–Drnevich stiffness reduction in a plane-strain quad.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
fix 1 1 1
fix 2 1 1
equalDOF 3 4 1 2
nDMaterial LinearElasticGGmax 1 12000 0.25 2 1 0 0.025
element quad 1 1 2 3 4 1 PlaneStrain 1
recorder Node -file disp.out -time -node 3 -dof 1 2 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 1 0.25
}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 30
algorithm Newton -initial
integrator LoadControl 0.1
analysis Static
analyze 1
integrator DisplacementControl 3 1 0.0005
analyze 5
wipe
