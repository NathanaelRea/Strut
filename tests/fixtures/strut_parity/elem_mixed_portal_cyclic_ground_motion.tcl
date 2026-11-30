# One-story RC portal with force- and displacement-based columns and an elastic roof beam.
wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 4 0
node 3 0 3
node 4 4 3
fix 1 1 1 1
fix 2 1 1 1
mass 3 0.35 0.20 0.0
mass 4 0.30 0.18 0.0

uniaxialMaterial Concrete01 1 -28000 -0.002 -6000 -0.008
uniaxialMaterial Concrete02 2 -30000 -0.002 -7000 -0.008 0.1 2500 1200000
uniaxialMaterial Steel01 3 420000 200000000 0.025
uniaxialMaterial Steel02 4 400000 200000000 0.02 18.0 0.925 0.15
section Fiber 1 {
    patch rect 1 12 1 -0.22 -0.18 0.22 0.18
    layer straight 3 2 0.0004 -0.18 -0.14 -0.18 0.14
    layer straight 3 2 0.0004  0.18 -0.14  0.18 0.14
}
section Fiber 2 {
    patch rect 2 12 1 -0.22 -0.18 0.22 0.18
    layer straight 4 2 0.0004 -0.18 -0.14 -0.18 0.14
    layer straight 4 2 0.0004  0.18 -0.14  0.18 0.14
}
geomTransf PDelta 1
geomTransf Linear 2
element forceBeamColumn 1 1 3 1 Lobatto 1 5 -iter 40 1.0e-12
element dispBeamColumn 2 2 4 1 Radau 2 5
element elasticBeamColumn 3 3 4 0.18 28000000 0.004 2

recorder Node -precision 16 -file disp.out -time -node 3 4 -dof 1 2 3 disp
recorder Element -precision 16 -file forces.out -time -ele 1 2 3 force
foreach id {1 2} {
    recorder Element -precision 16 -file section_force$id.out -time -ele $id section 1 force
    recorder Element -precision 16 -file section_deformation$id.out -time -ele $id section 1 deformation
}

timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0 -70 0
    load 4 0 -60 0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 50
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

timeSeries Linear 2
pattern Plain 2 2 {
    load 3 1 0 0
    load 4 1 0 0
}
foreach {increment steps} {0.003 10 -0.003 20 0.003 20 -0.003 10} {
    integrator DisplacementControl 3 1 $increment
    analyze $steps
}
loadConst -time 0.0
wipeAnalysis

timeSeries Path 3 -dt 0.02 -values {0 4 9 11 7 0 -7 -11 -9 -2 4 9 11 6 0 -7 -10 -6 -2 0 0}
pattern UniformExcitation 3 1 -accel 3
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 50
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 44 0.01
