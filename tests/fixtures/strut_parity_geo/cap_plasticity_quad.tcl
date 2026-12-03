wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
fix 1 1 1
fix 2 1 1
equalDOF 3 4 1 2

nDMaterial CapPlasticity 1 2 0 1.0e10 1.1e10
element quad 1 1 2 3 4 1.0 PlaneStrain 1
uniaxialMaterial Elastic 2 1.0e9
element truss 2 2 3 1.0 2
recorder Node -precision 16 -file disp.out -node 3 -dof 1 2 disp
recorder Element -precision 16 -file history.out -ele 1 material 1 stress_and_k
recorder Element -precision 16 -file forces.out -ele 1 forces
recorder Element -precision 16 -file stress.out -ele 1 material 1 stress
recorder Element -precision 16 -file strain.out -ele 1 material 1 strain

timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0 1.0e8
}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-11 60
algorithm Newton
integrator DisplacementControl 3 2 0.0001
analysis Static
if {[analyze 12] != 0} {error "tensile loading failed"}
integrator DisplacementControl 3 2 -0.0003
if {[analyze 18] != 0} {error "compression reversal failed"}
wipe
