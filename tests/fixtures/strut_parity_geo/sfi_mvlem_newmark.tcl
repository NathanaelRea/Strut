wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0.0 0.0
node 2 0.0 24.0
fix 1 1 1 1
fix 2 0 0 1
mass 2 1.0 0.5 0.0

uniaxialMaterial Elastic 1 29000.0
uniaxialMaterial ConcreteCM 2 -6.0 -0.0022 4500.0 8.0 1.03 0.22 0.00010 0.5 10000.0 -GapClose 0
nDMaterial FSAM 3 0.0 1 1 2 0.025 0.025 0.2 0.012
element SFI_MVLEM 1 1 2 1 0.4 -thick 6.0 -width 24.0 -mat 3

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1e-5 200
algorithm Newton
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.0 -20.0 0.0
}
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} { error "gravity did not converge" }
loadConst -time 0.0

# SFI_MVLEM advances its tangent on each current-stiffness getter.
rayleigh 0.0 0.0005 0.0 0.0
timeSeries Path 2 -dt 0.02 -values {0.0 2.0 1.25 -0.5 -1.0 0.0}
pattern Plain 2 2 {
    load 2 1.0 0.0 0.0
}
recorder Node -file disp.out -time -precision 17 -node 2 -dof 1 2 disp
recorder Node -file velocity.out -time -precision 17 -node 2 -dof 1 2 vel
recorder Node -file reaction.out -time -precision 17 -node 1 -dof 1 2 3 reaction
recorder Element -file force.out -time -precision 17 -ele 1 globalForce

wipeAnalysis
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-5 100
algorithm ModifiedNewton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 5 0.02] != 0} { error "transient did not converge" }
wipe
