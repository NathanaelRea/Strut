# Restrained fiber beam under a thermal gradient.
wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 1200 0
fix 1 1 1 1
fix 2 1 1 0
uniaxialMaterial Concrete02Thermal 1 -30 -0.0025 -6 -0.02 0.1 3 500
section FiberThermal 1 -GJ 1 {
    patch rect 1 6 2 -100 -50 100 50
}
geomTransf Linear 1
element dispBeamColumnThermal 1 1 2 4 1 1
recorder Node -precision 16 -file rotation.out -time -node 2 -dof 3 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file section_force.out -time -ele 1 section 1 force
recorder Element -precision 16 -file section_deformation.out -time -ele 1 section 1 deformation

timeSeries Path 1 -dt 1 -values {0 1 0.5}
pattern Plain 1 1 {
    eleLoad -ele 1 -type -beamThermal 20 -100 175 100
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 50
algorithm Newton
integrator LoadControl 0.05
analysis Static
analyze 30
