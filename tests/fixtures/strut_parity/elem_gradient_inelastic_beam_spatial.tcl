wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
fix 1 1 1 1 1 1 1
uniaxialMaterial Steel01 1 40 20000 .03
section Fiber 1 -GJ 120 {
    patch rect 1 4 2 -0.25 -0.15 0.25 0.15
}
section Fiber 2 -GJ 160 {
    patch rect 1 4 2 -0.30 -0.18 0.30 0.18
}
section Fiber 3 -GJ 85 {
    patch rect 1 4 2 -0.20 -0.12 0.20 0.12
}
geomTransf Linear 1 0 0 1
element gradientInelasticBeamColumn 1 1 2 5 2 1 3 0.1 0.1 .6 1 -constH -integration Lobatto
if {[lindex [getEleClassTags 1] 0] != 193} {error "gradient beam class"}
recorder Node -precision 16 -time -file disp.out -node 2 -dof 1 2 3 4 5 6 disp
recorder Element -precision 16 -time -file force.out -ele 1 force
recorder Element -precision 16 -time -file reactions_local.out -ele 1 localForce
recorder Element -precision 16 -time -file local.out -ele 1 localStrain
recorder Element -precision 16 -time -file nonlocal.out -ele 1 nonlocalStrain
recorder Element -precision 16 -time -file h.out -ele 1 Hdiagonal
recorder Element -precision 16 -time -file stress.out -ele 1 section 2 force
timeSeries Linear 1
pattern Plain 1 1 {load 2 .2 1 -.6 .1 0 0}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 55
algorithm Newton
integrator DisplacementControl 2 2 0.002
analysis Static
if {[analyze 25] != 0} {error "gradient beam positive loading"}
integrator DisplacementControl 2 2 -0.002
if {[analyze 50] != 0} {error "gradient beam reversal"}
wipe
