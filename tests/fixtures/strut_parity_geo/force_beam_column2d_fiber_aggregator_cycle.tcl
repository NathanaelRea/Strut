wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
fix 1 1 1 1
uniaxialMaterial Steel01 1 40 20000 0.02
uniaxialMaterial Steel01 2 2 1000 0.03
section Fiber 1 {
    fiber -0.2 0 0.25 1
    fiber 0.2 0 0.25 1
}
section Aggregator 2 2 Vy -section 1
geomTransf Linear 1
element forceBeamColumn 1 1 2 1 Lobatto 2 3
recorder Node -precision 17 -file tip.out -time -node 2 -dof 1 2 3 disp
recorder Element -precision 17 -file section.out -time -ele 1 section 1 force
recorder Element -precision 17 -file deformation.out -time -ele 1 section 1 deformation
timeSeries Linear 1
pattern Plain 1 1 {load 2 -0.1 1 0}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
integrator DisplacementControl 2 2 0.002
analysis Static
analyze 20
integrator DisplacementControl 2 2 -0.002
analyze 40
integrator DisplacementControl 2 2 0.002
analyze 20
wipe
