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

uniaxialMaterial Steel02Thermal 1 300 200000 .02 18 .925 .15 .01 1 .02 1 25
uniaxialMaterial SteelECThermal 2 EC3 300 200000 .02
uniaxialMaterial SteelECThermal 3 EC2Nh 300 200000 .02
uniaxialMaterial SteelECThermal 4 EC2NC 300 200000 .02
uniaxialMaterial SteelECThermal 5 EC2X 300 200000 .02
uniaxialMaterial StainlessECThermal 6 Grade14301 240 195000 550
uniaxialMaterial StainlessECThermal 7 Grade14404 240 195000 550
uniaxialMaterial StainlessECThermal 8 Grade14571 240 195000 550
uniaxialMaterial StainlessECThermal 9 Grade14003 240 195000 550
uniaxialMaterial StainlessECThermal 10 Grade14462 240 195000 550 25
uniaxialMaterial Elastic 11 200000
geomTransf Linear 1
foreach tag {1 2 3 4 5 6 7 8 9 10} {
    section FiberThermal $tag -GJ 1 [list patch rect $tag 4 2 -100 -50 100 50]
    element dispBeamColumnThermal $tag 1 2 4 $tag 1
    recorder Element -precision 16 -time -file force_$tag.out -ele $tag force
    recorder Element -precision 16 -time -file section_$tag.out -ele $tag section 1 force
}
element truss 11 3 4 100.0 11
recorder Node -precision 16 -time -file displacement.out -node 4 -dof 1 disp

timeSeries Path 1 -dt 0.2 -values {0 0.3 0.7 1 0.75 0.45 0.15 0 0.4 0.85 0.2 0 0}
pattern Plain 1 1 {
    eleLoad -ele 1 2 3 4 5 6 7 8 9 10 -type -beamThermal 100 -100 950 100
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
