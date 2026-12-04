wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 0
fix 1 1 1 1
fix 2 0 1 0
section SoilFootingSection2d 1 2 1000 4 20000 12000 0.6 0.2
element zeroLengthSection 1 1 2 1
recorder Node -precision 16 -file disp.out -node 2 -dof 1 3 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file sec_force.out -ele 1 section 1 force
recorder Element -precision 16 -file sec_defo.out -ele 1 section 1 deformation
timeSeries Linear 1
pattern Plain 1 1 {load 2 500 0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 100
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "footing preload failed"}
loadConst -time 0
timeSeries Linear 2
pattern Plain 2 2 {load 2 0 0 1}
foreach {du steps} {.0005 8 -.0005 12 .0005 12} {
    integrator DisplacementControl 2 3 $du
    if {[analyze $steps] != 0} {error "footing rotation failed"}
}
wipe
