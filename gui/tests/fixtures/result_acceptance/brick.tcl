# Uniform compression in a unit cube. Only axial extension is free.
wipe
model BasicBuilder -ndm 3 -ndf 3
node 1 0 0 0
node 2 1 0 0
node 3 1 1 0
node 4 0 1 0
node 5 0 0 1
node 6 1 0 1
node 7 1 1 1
node 8 0 1 1
fix 1 1 1 1
fix 2 1 1 1
fix 3 1 1 1
fix 4 1 1 1
fix 5 1 1 0
fix 6 1 1 0
fix 7 1 1 0
fix 8 1 1 0
nDMaterial ElasticIsotropic 1 200000 0.0
element stdBrick 1 1 2 3 4 5 6 7 8 1 0.0 0.0 0.0
timeSeries Linear 1
pattern Plain 1 1 {
    load 5 0 0 -3
    load 6 0 0 -3
    load 7 0 0 -3
    load 8 0 0 -3
}
recorder Node -file reaction.out -precision 17 -time -node 1 2 3 4 -dof 3 reaction
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "Brick analysis failed"}
