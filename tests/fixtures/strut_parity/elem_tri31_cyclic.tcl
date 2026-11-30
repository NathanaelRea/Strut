# Single CST under confinement and reversing in-plane shear.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.1 0.0
node 3 0.2 0.9
fix 1 1 1
fix 2 1 1

nDMaterial ElasticIsotropic 1 30000.0 0.26 2.4
element tri31 1 1 2 3 0.7 PlaneStrain 1
recorder Node -precision 16 -file disp.out -time -node 3 -dof 1 2 disp
recorder Node -precision 16 -file react.out -time -node 1 2 -dof 1 2 reaction
recorder Element -precision 16 -file force.out -time -ele 1 force

timeSeries Linear 1
pattern Plain 1 1 {load 3 0.0 -20.0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 50
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0

timeSeries Linear 2
pattern Plain 2 2 {load 3 1.0 0.0}
foreach {du nsteps} {
     0.0004 16
    -0.0004 32
     0.0004 32
} {
    integrator DisplacementControl 3 1 $du
    analyze $nsteps
}
