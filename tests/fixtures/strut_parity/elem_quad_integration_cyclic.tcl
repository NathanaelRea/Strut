# Distorted plane-stress patch with bending and shear, run for one quad variant.
wipe
model BasicBuilder -ndm 2 -ndf 2
set coordinates {
    {1 0.0 0.0} {2 2.0 0.0} {3 2.1 1.0} {4 -0.1 0.8}
    {5 1.0 0.0} {6 2.05 0.5} {7 1.0 0.9} {8 -0.05 0.4} {9 1.0 0.45}
}
foreach coordinate [lrange $coordinates 0 [expr {$nodeCount - 1}]] {
    node {*}$coordinate
}
fix 1 1 1
fix 4 1 1
if {$nodeCount > 4} {fix 8 1 1}

nDMaterial ElasticIsotropic 1 30000 0.24 2.4
element $quadType 1 {*}[getNodeTags] 0.65 PlaneStress 1
recorder Node -precision 16 -file disp.out -time -node 2 3 -dof 1 2 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file stress.out -time -ele 1 material 1 stress
recorder Element -precision 16 -file strain.out -time -ele 1 material 3 strain

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0.25 0.5
    load 3 -0.3 1.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30
algorithm Newton
integrator DisplacementControl 3 2 0.0002
analysis Static
foreach {increment steps} {0.0002 8 -0.0002 16 0.0002 20} {
    integrator DisplacementControl 3 2 $increment
    analyze $steps
}
