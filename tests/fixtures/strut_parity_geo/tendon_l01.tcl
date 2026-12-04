wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial TendonL01Material 1 1800 195000 2000 0.015 0.001 1.9 10
uniaxialMaterial Elastic 2 50000
element truss 1 1 2 1 1
element truss 2 1 2 1 2
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file stress.out -ele 1 material stress
recorder Element -precision 16 -file strain.out -ele 1 material strain
recorder Element -precision 16 -file tangent.out -ele 1 material tangent
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 0}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-11 30
algorithm Newton
integrator DisplacementControl 2 1 0.00025
analysis Static
foreach {step count} {0.0005 40 -0.0005 25 0.0005 4 -0.0005 45 0.0005 30} {
    integrator DisplacementControl 2 1 $step
    if {[analyze $count] != 0} {error "tendon history failed"}
}
wipe
