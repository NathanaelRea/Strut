wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 5 0
node 3 9 0
node 4 14 0
fix 1 1 1 1
fix 3 1 1 1
geomTransf Linear 1
uniaxialMaterial Steel01 1 18 600 0.12
uniaxialMaterial Steel01 2 11 330 0.18
section Fiber 1 {
    fiber -0.9 0 1.1 1
    fiber -0.1 0 0.8 2
    fiber 0.6 0 1.4 1
}
section Elastic 2 500 3.0 1.0
beamIntegration Lobatto 1 1 5
beamIntegration Legendre 2 2 5
element dispBeamColumnNL 1 1 2 1 1
element dispBeamColumnNL 2 3 4 1 2 -mass 2 -cMass
recorder Node -precision 16 -file disp.out -node 2 4 -dof 1 2 3 disp
recorder Element -precision 16 -file global.out -ele 1 2 force
recorder Element -precision 16 -file basic.out -ele 1 2 basicForce
for {set p 1} {$p <= 5} {incr p} {
    recorder Element -precision 16 -file sectionForce${p}.out -ele 1 2 section $p force
    recorder Element -precision 16 -file sectionDisp${p}.out -ele 1 2 section $p deformation
}
constraints Plain
numberer RCM
system BandGeneral
test NormUnbalance 1e-10 50
algorithm NewtonLineSearch
timeSeries Linear 1
pattern Plain 1 1 {load 2 -10 0 0; load 4 -7 0 0}
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "preload"}
loadConst -time 0.0
timeSeries Linear 2
pattern Plain 2 2 {load 2 0 3 0.5; load 4 0 4 0.3}
integrator LoadControl 0.1
if {[analyze 26] != 0} {error "first bending"}
integrator LoadControl -0.1
if {[analyze 56] != 0} {error "reversal"}
integrator LoadControl 0.1
if {[analyze 38] != 0} {error "reload"}
wipe
