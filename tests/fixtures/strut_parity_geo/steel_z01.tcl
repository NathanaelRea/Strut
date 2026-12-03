wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial SteelZ01Material 1 400 200000 -30 0.015 2.1 11.0
uniaxialMaterial Elastic 2 50000
element truss 1 1 2 1 1
element truss 2 1 2 1 2
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file stress.out -ele 1 material stress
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
foreach {step count} {0.00025 24 -0.00025 9 0.00025 3 -0.00025 38 0.00025 9 -0.00025 4 0.00025 42} {
    integrator DisplacementControl 2 1 $step
    if {[analyze $count] != 0} {error "steel history failed"}
}
wipe
