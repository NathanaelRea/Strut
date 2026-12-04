wipe
model basic -ndm 3 -ndf 6
uniaxialMaterial Steel01 1 5 1200 0.08
uniaxialMaterial Steel01 2 6 900 0.05
node 1 0.0 0.0 0.0
fix 1 1 1 1 1 1 1
node 2 0.8 0.0 0.0
fix 2 1 1 1 1 1 1
node 3 3.2 0.0 0.0
fix 3 1 0 1 1 1 1
node 4 4.0 0.0 0.0
fix 4 0 1 1 1 1 1
node 5 4.0 0.7 0.0
fix 5 1 0 1 1 1 1
node 6 4.0 2.3 0.0
fix 6 0 1 1 1 1 1
node 7 4.0 3.0 0.0
fix 7 1 0 1 1 1 1
node 8 3.2 3.0 0.0
fix 8 0 1 1 1 1 1
node 9 0.8 3.0 0.0
fix 9 1 1 1 1 1 1
node 10 0.0 3.0 0.0
fix 10 1 1 1 1 1 1
node 11 0.0 2.3 0.0
fix 11 1 1 1 1 1 1
node 12 0.0 0.7 0.0
fix 12 1 1 1 1 1 1
element MasonPan3D 1 1 2 3 4 5 6 7 8 9 10 11 12 1 2 0.2 0.3 0.6
recorder Element -precision 16 -file basic1.out -ele 1 basicForce
recorder Element -precision 16 -file strains1.out -ele 1 deformation
recorder Element -precision 16 -file material1.out -ele 1 material 1 stressStrainTangent
recorder Node -precision 16 -file reaction1.out -node 10 11 9 1 2 12 -dof 1 2 3 reaction
# Global force recorder is unavailable for MasonPan3D in OpenSees 3.8.0.
node 21 10.0 10.0 10.0
fix 21 1 1 1 1 1 1
node 22 10.8 10.0 10.0
fix 22 1 1 1 1 1 1
node 23 13.2 10.0 10.0
fix 23 1 1 0 1 1 1
node 24 14.0 10.0 10.0
fix 24 0 1 1 1 1 1
node 25 14.0 10.0 10.7
fix 25 1 1 0 1 1 1
node 26 14.0 10.0 12.3
fix 26 0 1 1 1 1 1
node 27 14.0 10.0 13.0
fix 27 1 1 0 1 1 1
node 28 13.2 10.0 13.0
fix 28 0 1 1 1 1 1
node 29 10.8 10.0 13.0
fix 29 1 1 1 1 1 1
node 30 10.0 10.0 13.0
fix 30 1 1 1 1 1 1
node 31 10.0 10.0 12.3
fix 31 1 1 1 1 1 1
node 32 10.0 10.0 10.7
fix 32 1 1 1 1 1 1
element MasonPan3D 2 21 22 23 24 25 26 27 28 29 30 31 32 1 2 0.2 0.3 0.6
recorder Element -precision 16 -file basic2.out -ele 2 basicForce
recorder Element -precision 16 -file strains2.out -ele 2 deformation
recorder Element -precision 16 -file material2.out -ele 2 material 2 stressStrainTangent
recorder Node -precision 16 -file reaction2.out -node 30 31 29 21 22 32 -dof 1 2 3 reaction
# Global force recorder is unavailable for MasonPan3D in OpenSees 3.8.0.
node 41 20.0 20.0 20.0
fix 41 1 1 1 1 1 1
node 42 20.0 20.8 20.0
fix 42 1 1 1 1 1 1
node 43 20.0 23.2 20.0
fix 43 1 1 0 1 1 1
node 44 20.0 24.0 20.0
fix 44 1 0 1 1 1 1
node 45 20.0 24.0 20.7
fix 45 1 1 0 1 1 1
node 46 20.0 24.0 22.3
fix 46 1 0 1 1 1 1
node 47 20.0 24.0 23.0
fix 47 1 1 0 1 1 1
node 48 20.0 23.2 23.0
fix 48 1 0 1 1 1 1
node 49 20.0 20.8 23.0
fix 49 1 1 1 1 1 1
node 50 20.0 20.0 23.0
fix 50 1 1 1 1 1 1
node 51 20.0 20.0 22.3
fix 51 1 1 1 1 1 1
node 52 20.0 20.0 20.7
fix 52 1 1 1 1 1 1
element MasonPan3D 3 41 42 43 44 45 46 47 48 49 50 51 52 1 2 0.2 0.3 0.6
recorder Element -precision 16 -file basic3.out -ele 3 basicForce
recorder Element -precision 16 -file strains3.out -ele 3 deformation
recorder Element -precision 16 -file material3.out -ele 3 material 5 stressStrainTangent
recorder Node -precision 16 -file reaction3.out -node 50 51 49 41 42 52 -dof 1 2 3 reaction
# Global force recorder is unavailable for MasonPan3D in OpenSees 3.8.0.
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0 0.28 0 0 0 0
    load 4 -0.21 0 0 0 0 0
    load 5 0 0.35 0 0 0 0
    load 6 -0.49 0 0 0 0 0
    load 7 0 0.42000000000000004 0 0 0 0
    load 8 -0.56 0 0 0 0 0
    load 23 0 0 0.28 0 0 0
    load 24 -0.21 0 0 0 0 0
    load 25 0 0 0.35 0 0 0
    load 26 -0.49 0 0 0 0 0
    load 27 0 0 0.42000000000000004 0 0 0
    load 28 -0.56 0 0 0 0 0
    load 43 0 0 0.28 0 0 0
    load 44 0 -0.21 0 0 0 0
    load 45 0 0 0.35 0 0 0
    load 46 0 -0.49 0 0 0 0
    load 47 0 0 0.42000000000000004 0 0 0
    load 48 0 -0.56 0 0 0 0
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
