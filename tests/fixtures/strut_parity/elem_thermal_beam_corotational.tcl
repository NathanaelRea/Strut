# A mechanically loaded corotational beam expands and bends during a thermal cycle.
wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0.0 0.0
node 2 1200.0 900.0
fix 1 1 1 1
uniaxialMaterial Steel01Thermal 1 250 210000 0.001
section FiberThermal 1 -GJ 1 {
    patch rect 1 6 2 -100 -50 100 50
}
geomTransf Corotational 1
element dispBeamColumnThermal 1 1 2 3 1 1
recorder Node -precision 16 -file tip.out -time -node 2 -dof 1 2 3 disp
recorder Node -precision 16 -file support.out -time -node 1 -dof 1 2 3 reaction
recorder Element -precision 16 -file section.out -time -ele 1 section 1 force

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1000 -3000 10000
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 50
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "gravity failed"}
loadConst -time 0.0

timeSeries Path 2 -dt 0.25 -values {0 0.3 0.7 1 0.7 0.3 0 0}
pattern Plain 2 2 {
    eleLoad -ele 1 -type -beamThermal 160 -100 580 100
}
integrator LoadControl 0.05
if {[analyze 30] != 0} {error "thermal cycle failed"}
