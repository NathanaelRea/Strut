wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0.0 0.0
fix 1 1 1 1
model BasicBuilder -ndm 2 -ndf 2
node 2 0.0 0.0
node 3 0.0 0.0
mass 2 0.8 1.2
fix 3 1 1
uniaxialMaterial Elastic 10 180.0
element zeroLength 10 3 2 -mat 10 10 -dir 1 2 -doRayleigh 1
element zeroLengthContactASDimplex 1 1 2 10000.0 4000.0 0.35 -orient 0.0 1.0 0.0 -intType 1
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 disp
recorder Element -precision 16 -file contact.out -ele 1 force
recorder Element -precision 16 -file predictor.out -ele 1 localForceImplex

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 -1.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30 0
algorithm Newton
integrator DisplacementControl 2 2 -0.001
analysis Static
if {[analyze 5] != 0} {error "ASD contact seating failed"}
loadConst -time 0.0
wipeAnalysis

timeSeries Path 2 -dt 0.04 -values {0 1 -0.8 0.6 -0.7 0.3 0}
pattern Plain 2 2 {
    load 2 90.0 0.0
}
rayleigh 0.0 0.003 0.002 0.001
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30 0
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 30 0.01] != 0} {error "ASD contact transient failed"}
