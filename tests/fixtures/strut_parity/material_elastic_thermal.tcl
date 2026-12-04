# Restrained beam under a thermal gradient and two heating/cooling cycles.
wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 1200 0
fix 1 1 1 1
fix 2 1 1 0
uniaxialMaterial ElasticThermal 1 210000 1.2e-5 -SteelSoft 0.0 180000
section FiberThermal 1 -GJ 1 {
    patch rect 1 6 2 -100 -50 100 50
}
geomTransf Linear 1
element dispBeamColumnThermal 1 1 2 4 1 1
recorder Node -precision 16 -file rotation.out -time -node 2 -dof 3 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file section_force.out -time -ele 1 section 1 force
recorder Element -precision 16 -file section_deformation.out -time -ele 1 section 1 deformation

timeSeries Path 1 -dt 0.2 -values {0 0.3 0.7 1 0.7 0.3 0 0.2 0.6 0.85 0.5 0.2 0 0}
pattern Plain 1 1 {
    eleLoad -ele 1 -type -beamThermal 160 -100 580 100
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 50
algorithm Newton
integrator LoadControl 0.05
analysis Static
analyze 48
