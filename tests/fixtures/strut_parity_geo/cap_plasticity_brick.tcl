wipe
model basic -ndm 3 -ndf 3
node 1 0 0 0
node 2 1 0 0
node 3 1 1 0
node 4 0 1 0
node 5 0 0 1
node 6 1 0 1
node 7 1 1 1
node 8 0 1 1
fix 1 1 1 1
fix 2 1 1 1
fix 3 1 1 1
fix 4 1 1 1
fix 5 0 1 0
fix 6 0 1 0
fix 7 0 1 0
fix 8 0 1 0
equalDOF 5 6 1 3
equalDOF 5 7 1 3
equalDOF 5 8 1 3

nDMaterial CapPlasticity 1 3 0 1.0e10 1.1e10 1.13e8 4.6412e-10 0.42 4.43 7.9979e6 0.105 6.3816e-8 2.6614e7 2.0684e6 1.0e-10
element stdBrick 1 1 2 3 4 5 6 7 8 1
recorder Node -precision 16 -file disp.out -node 5 -dof 1 3 disp
recorder Element -precision 16 -file history.out -ele 1 material 1 stress_and_k
recorder Element -precision 16 -file forces.out -ele 1 forces
recorder Element -precision 16 -file stress.out -ele 1 material 1 stress
recorder Element -precision 16 -file strain.out -ele 1 material 1 strain

timeSeries Linear 1
pattern Plain 1 1 {
    load 5 0 0 -1.0e8
}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-11 60
algorithm Newton
integrator DisplacementControl 5 3 -0.0004
analysis Static
if {[analyze 14] != 0} {error "cap compression failed"}
integrator DisplacementControl 5 3 0.0004
if {[analyze 6] != 0} {error "cap unloading failed"}

wipe
