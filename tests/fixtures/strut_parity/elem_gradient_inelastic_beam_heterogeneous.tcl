wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
fix 1 1 1 1
uniaxialMaterial Steel01 1 40 20000 .03
section Fiber 1 {
    patch rect 1 4 1 -0.25 -0.15 0.25 0.15
}
section Fiber 2 {patch rect 1 4 1 -0.3 -0.2 0.3 0.2}
section Fiber 3 {patch rect 1 4 1 -0.2 -0.1 0.2 0.1}
geomTransf Linear 1
element gradientInelasticBeamColumn 1 1 2 5 2 1 3 0.1 0.1 .6 1 -constH
if {[lindex [getEleClassTags 1] 0] != 192} {error "gradient beam class"}
recorder Node -precision 16 -time -file disp.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -time -file force.out -ele 1 force
recorder Element -precision 16 -time -file local.out -ele 1 localStrain
recorder Element -precision 16 -time -file nonlocal.out -ele 1 nonlocalStrain
recorder Element -precision 16 -time -file h.out -ele 1 Hdiagonal
recorder Element -precision 16 -time -file stress.out -ele 1 section 2 force
timeSeries Linear 1
pattern Plain 1 1 {load 2 .2 1 0}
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
