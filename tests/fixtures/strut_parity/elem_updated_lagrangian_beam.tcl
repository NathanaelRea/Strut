wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 3 4
node 3 8 0
node 4 11 4
fix 1 1 1 1
fix 3 1 1 1
element element2dGNL 1 1 2 2 200 0.7
element elastic2dGNL 2 3 4 2 200 0.7 1
recorder Node -precision 16 -file geom.out -node 2 -dof 1 2 3 disp
recorder Node -precision 16 -file lin.out -node 4 -dof 1 2 3 disp
recorder Node -precision 16 -file geom_reaction.out -node 1 -dof 1 2 3 reaction
recorder Node -precision 16 -file lin_reaction.out -node 3 -dof 1 2 3 reaction

constraints Plain
numberer RCM
system BandGeneral
test NormUnbalance 1e-11 40
algorithm Newton
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 -1.8 -2.4 0
    load 4 -1.8 -2.4 0
}
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "updated Lagrangian beam compression failed"}
loadConst -time 0
timeSeries Linear 2
pattern Plain 2 2 {
    load 2 -0.4 0.3 0.2
    load 4 -0.4 0.3 0.2
}
integrator LoadControl 0.25
if {[analyze 12] != 0} {error "updated Lagrangian beam loading failed"}
integrator LoadControl -0.25
if {[analyze 21] != 0} {error "updated Lagrangian beam reversal failed"}
integrator LoadControl 0.25
if {[analyze 15] != 0} {error "updated Lagrangian beam reloading failed"}
wipe
