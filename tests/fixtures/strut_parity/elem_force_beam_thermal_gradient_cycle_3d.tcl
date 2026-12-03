# Restrained spatial beam with a driven rotation during two thermal cycles.
wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 2 1200 0 0
fix 1 1 1 1 1 1 1
fix 2 1 1 1 1 1 0
uniaxialMaterial Steel01Thermal 1 250 210000 0.001
section FiberThermal 1 -GJ 1 {
    patch rect 1 6 2 -100 -5 100 5
}
geomTransf Linear 1 0 0 1
element forceBeamColumnThermal 1 1 2 4 1 1
if {[lindex [getEleClassTags 1] 0] != 172} {error "spatial forceBeamColumnThermal class"}
recorder Node -precision 16 -file rotation.out -time -node 2 -dof 6 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file section_force.out -time -ele 1 section 1 force
recorder Element -precision 16 -file section_deformation.out -time -ele 1 section 1 deformation

timeSeries Path 1 -dt 0.2 -values {0 0.3 0.7 1 0.7 0.3 0 0.2 0.6 0.85 0.5 0.2 0 0}
pattern Plain 1 1 {
    eleLoad -ele 1 -type -beamThermal 16 -100 58 100
    load 2 0 0 0 0 0 250000
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 50
algorithm Newton
integrator LoadControl 0.05
analysis Static
if {[analyze 48] != 0} {error "elastic thermal force cycle failed"}
