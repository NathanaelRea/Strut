# Thick, distorted plane-strain specimen with near-incompressible response.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.2 0.0
node 3 1.1 1.0
node 4 -0.1 0.8
fix 1 1 1
fix 2 1 1
nDMaterial ElasticIsotropic 1 30000 0.48 2.4
if {![info exists quadType]} {set quadType bbarQuad}
element $quadType 1 1 2 3 4 0.7 1

recorder Node -precision 16 -file disp.out -time -node 3 4 -dof 1 2 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file stress.out -time -ele 1 material 2 stress
recorder Element -precision 16 -file strain.out -time -ele 1 material 4 strain

timeSeries Linear 1
pattern Plain 1 1 {
    load 3 1.0 -0.4
    load 4 0.8 -0.3
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 20
algorithm Newton
integrator DisplacementControl 3 1 0.0002
analysis Static
foreach {increment steps} {0.0002 8 -0.0002 16 0.0002 20} {
    integrator DisplacementControl 3 1 $increment
    analyze $steps
}
