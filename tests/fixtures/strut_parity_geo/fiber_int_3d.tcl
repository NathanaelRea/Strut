wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
fix 1 1 1 1 1 1 1
geomTransf Linear 5 0 0 1
uniaxialMaterial Elastic 11 15000
uniaxialMaterial Elastic 12 26000
section FiberInt 88 -GJ 1e10 {
    fiber 0.7 -0.4 0.8 11
    fiber -0.75 0.1 0.4 12
    fiber 0.25 0.4 0.3 11
    fiber -0.2 -0.5 0.15 12
}
element forceBeamColumn 1 1 2 4 88 5
timeSeries Path 9 -dt 1 -values {0 1 -0.5 0.8 -1 0.4 0}
pattern Plain 1 9 {load 2 1.5 2.8 -1.2 1.6 -0.7 0.35}
recorder Node -precision 16 -file deformation.out -node 2 -dof 1 2 3 4 5 6 disp
recorder Element -precision 16 -file section.out -ele 1 section 1 force
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.e-11 25
algorithm Newton
integrator LoadControl 0.2
analysis Static
analyze 30
