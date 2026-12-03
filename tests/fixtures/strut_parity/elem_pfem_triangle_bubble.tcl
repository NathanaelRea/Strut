wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0 -ndf 1
node 2 0 0
node 3 1 0
node 4 0 1
element PFEMElement2D 1 2 3 4 1 .02 0 -1 1 100
remove element 1
element PFEMElement2DBuble 2 2 3 4 1 .02 0 -1 1 100
if {[lindex [getEleClassTags 2] 0] != 143} {error "PFEM class"}
fix 2 1 1
fix 3 0 1
fix 4 1 0
recorder Node -precision 16 -time -file v.out -node 3 4 -dof 1 2 vel
recorder Node -precision 16 -time -file p.out -node 1 -dof 1 vel
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 100
algorithm Newton
integrator PFEM
analysis Transient
if {[analyze 8 0.02] != 0} {error "PFEM transient analysis"}
wipe
