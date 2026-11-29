wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0.0 0.0 0.0
node 2 3.0 1.0 0.5
fix 1 1 1 1 1 1 1
geomTransf Linear 1 0 0 1
element ElasticTimoshenkoBeam 1 1 2 30000 4500 0.38 0.011 0.014 0.021 0.12 0.16 1 -geomNonlinear
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 4 5 6 disp
recorder Element -precision 16 -file force.out -ele 1 force
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 -5.0 -1.6 -0.8 0.0 0.0 0.0
    eleLoad -ele 1 -type -beamUniform 0.05 -0.04 0.03
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40 0
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "preload failed"}
loadConst -time 0.0
timeSeries Linear 2
pattern Plain 2 2 {load 2 0.25 1.00 0.64 0.12 -0.09 0.07}
foreach {du steps} {0.002 4 -0.002 8 0.002 6} {
    integrator DisplacementControl 2 2 $du
    if {[analyze $steps] != 0} {error "cycle failed"}
}
