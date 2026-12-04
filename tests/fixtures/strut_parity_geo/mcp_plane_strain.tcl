wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
fix 1 1 1
fix 2 1 1
fix 3 0 1
fix 4 0 1
equalDOF 3 4 1
nDMaterial MCP 5 0 50000 15000 15 1000 30000 0.7 0.5 0.62
element quad 1 1 2 3 4 1.0 PlaneStrain 5
updateMaterialStage -material 5 -stage 1
recorder Element -precision 16 -file stress.out -ele 1 material 1 stress
recorder Element -precision 16 -file strain.out -ele 1 material 1 strain
recorder Element -precision 16 -file force.out -ele 1 forces
recorder Node -precision 16 -file disp.out -node 3 -dof 1 2 disp

timeSeries Linear 1
pattern Plain 1 1 {load 3 1.0 0.0}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 40
algorithm Newton
integrator DisplacementControl 3 1 0.00025
analysis Static
foreach {du nsteps} {0.00025 16 -0.00025 24 0.00025 18} {
    integrator DisplacementControl 3 1 $du
    if {[analyze $nsteps] != 0} {error "cyclic shear failed"}
}
wipe
