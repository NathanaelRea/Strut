wipe
model basic -ndm 2 -ndf 3
uniaxialMaterial Steel01 1 5 1200 0.08
uniaxialMaterial Steel01 2 6 900 0.05
node 1 0.0 0.0
fix 1 1 1 1
node 2 0.8 0.0
fix 2 1 1 1
node 3 3.2 0.0
fix 3 1 0 1
node 4 4.0 0.0
fix 4 0 1 1
node 5 4.0 0.7
fix 5 1 0 1
node 6 4.0 2.3
fix 6 0 1 1
node 7 4.0 3.0
fix 7 1 0 1
node 8 3.2 3.0
fix 8 0 1 1
node 9 0.8 3.0
fix 9 1 1 1
node 10 0.0 3.0
fix 10 1 1 1
node 11 0.0 2.3
fix 11 1 1 1
node 12 0.0 0.7
fix 12 1 1 1
element MasonPan12 1 1 2 3 4 5 6 7 8 9 10 11 12 1 2 0.2 0.3 0.6
recorder Element -precision 16 -file basic1.out -ele 1 basicForce
recorder Element -precision 16 -file strains1.out -ele 1 deformation
recorder Element -precision 16 -file tangent1.out -ele 1 basicStiffness
recorder Element -precision 16 -file shear1.out -ele 1 shear
recorder Element -precision 16 -file combined1.out -ele 1 defoANDforce
recorder Element -precision 16 -file global1.out -ele 1 forces
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0 0.28 0
    load 4 -0.21 0 0
    load 5 0 0.35 0
    load 6 -0.49 0 0
    load 7 0 0.42000000000000004 0
    load 8 -0.56 0 0
}
constraints Plain
numberer RCM
system BandGeneral
test NormUnbalance 1e-11 20
algorithm NewtonLineSearch
integrator LoadControl 0.2
analysis Static
if {[analyze 20] != 0} {error "masonry first load failed"}
integrator LoadControl -0.2
if {[analyze 45] != 0} {error "masonry reversal failed"}
integrator LoadControl 0.2
if {[analyze 30] != 0} {error "masonry reloading failed"}
wipe
