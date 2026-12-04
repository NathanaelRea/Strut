wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0.0 0.0
node 2 0.0 24.0
fix 1 1 1 1

uniaxialMaterial Elastic 1 29000.0
uniaxialMaterial Elastic 2 29000.0
uniaxialMaterial ConcreteCM 3 -6.0 -0.0022 4500.0 8.0 1.03 0.22 0.00010 0.5 10000.0 -GapClose 0
nDMaterial FSAM 4 0.0 1 2 3 0.012 0.025 0.2 0.012
nDMaterial FSAM 5 0.0 1 2 3 0.025 0.018 0.2 0.012
element E_SFI 1 1 2 2 0.4 -thick 6.0 6.5 -width 11.0 13.0 -mat 4 5

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 globalForce
recorder Node -precision 16 -file reaction.out -node 1 -dof 1 2 3 reaction
recorder Element -precision 16 -file shear.out -ele 1 ShearDef
recorder Element -precision 16 -file curvature.out -ele 1 Curvature
recorder Element -precision 16 -file strain.out -ele 1 RCPanel 1 panel_strain
recorder Element -precision 16 -file stress.out -ele 1 RCPanel 2 panel_stress

constraints Plain
numberer RCM
system BandGeneral
test NormUnbalance 1.0e-9 100
algorithm Newton

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 -25.0 0.0
}
integrator LoadControl 0.2
analysis Static
set rc [analyze 5]
if {$rc != 0} { error "axial loading failed" }
loadConst -time 0.0

timeSeries Linear 2
pattern Plain 2 2 {
    load 2 1.0 0.0 0.0
}
integrator DisplacementControl 2 1 0.001
set rc [analyze 12]
if {$rc != 0} { error "positive loading failed" }
integrator DisplacementControl 2 1 -0.001
set rc [analyze 24]
if {$rc != 0} { error "negative loading failed" }
integrator DisplacementControl 2 1 0.001
set rc [analyze 24]
if {$rc != 0} { error "reloading failed" }
wipe
