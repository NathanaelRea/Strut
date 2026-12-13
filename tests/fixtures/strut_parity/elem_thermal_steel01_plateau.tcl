# Compare steel response for zero strain increments and tiny prescribed motion
# while thermal elongation stays constant and the steel modulus falls.
wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0.0 0.0
node 2 1.0 0.0
node 3 0.0 0.0
fix 1 1 1 1
fix 2 0 1 1
fix 3 0 1 1
uniaxialMaterial Steel01Thermal 1 275 210000 0.01
uniaxialMaterial Elastic 2 1000
section FiberThermal 1 -GJ 1 {
    patch rect 1 2 1 -1 -1 1 1
}
geomTransf Linear 1
element dispBeamColumnThermal 1 1 2 3 1 1
element zeroLength 2 1 3 -mat 2 -dir 1
recorder Node -precision 16 -file displacement.out -time -node 2 -dof 1 disp
recorder Element -precision 16 -file section.out -time -ele 1 section 1 force

timeSeries Path 1 -dt 1.0 -values {0 0.755 0.770 0.785 0.800 0.810 0.820}
pattern Plain 1 1 {
    eleLoad -ele 1 -type -beamThermal 1000 -1 1000 1
}
timeSeries Path 2 -dt 1.0 -values {0 0 0 1e-16 1e-16 1e-14 1e-14}
pattern Plain 2 2 {
    sp 2 1 1.0
}
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 30
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 5] != 0} {error "thermal plateau analysis failed"}
