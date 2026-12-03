wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 1200 0
node 3 0 400
node 4 1200 400
fix 1 1 1 1
fix 2 1 1 1
fix 3 1 1 1
fix 4 0 1 1

uniaxialMaterial ConcreteECThermal 1 -30 -0.0025 -5 -0.025 0.1 3 150
uniaxialMaterial ConcreteECThermal 2 -48 -0.0038 -9 -0.033 0.12 2.5 120
uniaxialMaterial Elastic 3 200000
geomTransf Linear 1
foreach tag {1 2} {
    section FiberThermal $tag -GJ 1 [list patch rect $tag 4 2 -100 -50 100 50]
    element dispBeamColumnThermal $tag 1 2 4 $tag 1
    recorder Element -precision 16 -time -file force_$tag.out -ele $tag force
    recorder Element -precision 16 -time -file section_$tag.out -ele $tag section 1 force
}
element truss 3 3 4 100.0 3
recorder Node -precision 16 -time -file displacement.out -node 4 -dof 1 disp

timeSeries Path 1 -dt 0.2 -values {0 0.3 0.7 1 0.75 0.45 0.15 0 0.4 0.85 0.2 0 0}
pattern Plain 1 1 {
    eleLoad -ele 1 2 -type -beamThermal 40 -100 1110 100
    load 4 1.0 0.0 0.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
integrator LoadControl 0.05
analysis Static
if {[analyze 48] != 0} {
    error "thermal cycling failed"
}
