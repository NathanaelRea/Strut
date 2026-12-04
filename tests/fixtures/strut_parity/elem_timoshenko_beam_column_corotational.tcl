wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 3 1
fix 1 1 1 1
section Elastic 1 20000 2.0 1.0 700 0.35
geomTransf Corotational 1
beamIntegration Lobatto 1 1 3
element timoshenkoBeamColumn 1 1 2 1 1
foreach {name response} {disp basicDeformation q basicForce kb basicStiffness plastic plasticDeformation local localForce force force x integrationPoints w integrationWeights} {
    recorder Element -precision 16 -file $name.out -ele 1 $response
}
recorder Node -precision 16 -file nodal.out -node 2 -dof 1 2 3 disp
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1 -20 0.5
    eleLoad -ele 1 -type -beamUniform -0.6 0.2
    eleLoad -ele 1 -type -beamPoint 0.3 0.35 0.1
}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-11 30
algorithm Newton
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "Timoshenko corotational loading failed"}
set nearest [eleResponse 1 sectionX 1.4 force]
set middle [eleResponse 1 section 2 force]
if {[llength $nearest] != 3 || [llength $middle] != 3} {error "invalid section response width"}
for {set i 0} {$i < 3} {incr i} {
    if {abs([lindex $nearest $i] - [lindex $middle $i]) > 1.0e-10} {error "wrong nearest section"}
}
if {[llength [eleResponse 1 section force]] != 9} {error "invalid combined section response width"}
wipe
