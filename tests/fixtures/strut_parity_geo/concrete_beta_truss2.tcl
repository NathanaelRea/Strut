wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1

node 3 0.25 0
node 4 0.25 1
node 5 0.50 0
node 6 0.50 1
node 7 0.75 0
node 8 0.75 1
fix 3 1 1
fix 4 1 0
fix 5 1 1
fix 6 1 0
fix 7 1 1
fix 8 1 0

uniaxialMaterial ConcretewBeta 1 -30 -.002 -18 -.004 -7 -.009 3.0 1.2 .001 .2 .006 -beta .65 .001 .3 .008 -lambda .42 -alpha .7 -E 27000
uniaxialMaterial ConcretewBeta 2 -30 -.002 -18 -.004 -7 -.009 3.0 1.2 .001 .2 .006 -beta .65 .001 .3 .008 -M .18 -conf -34 -.003
uniaxialMaterial Elastic 3 1000
uniaxialMaterial Elastic 4 90000

element Truss2 1 1 2 3 4 1.0 1
element Truss2 2 1 2 5 6 0.75 1
element CorotTruss2 3 1 2 7 8 1.2 2
element truss 4 1 2 1.0 4
element truss 5 3 4 1.0 3
element truss 6 5 6 1.0 3
element truss 7 7 8 1.0 3


timeSeries Constant 2
pattern Plain 2 2 {
    load 4 0 0.5
    load 6 0 3.0
    load 8 0 9.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 40
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "auxiliary preload did not converge"}
loadConst -time 0.0
recorder Node -precision 16 -file axial.out -node 2 -dof 1 disp
recorder Node -precision 16 -file transverse.out -node 4 6 8 -dof 2 disp
recorder Element -precision 16 -file forces.out -ele 1 2 3 forces
recorder Element -precision 16 -file stress.out -ele 1 2 3 material stress
recorder Element -precision 16 -file tangent.out -ele 1 2 3 material tangent
recorder Element -precision 16 -file beta.out -ele 1 2 3 material beta

timeSeries Linear 1
pattern Plain 1 1 {load 2 1.0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 40
algorithm Newton
integrator DisplacementControl 2 1 -0.0004
analysis Static
foreach {du n} {-0.0004 11 0.0004 16 -0.0004 19 0.0004 17 -0.0004 14} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $n] != 0} {error "cyclic analysis did not converge"}
}
