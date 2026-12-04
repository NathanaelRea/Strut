wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial UniaxialJ2Plasticity 1 4000 30 50 1
uniaxialMaterial Elastic 2 80
element truss 1 1 2 1.0 1
element truss 2 1 2 1.0 1
element truss 3 1 2 1.0 2
parameter 1 element 1 material E
parameter 2 element 1 fy
parameter 3 element 1 material H_kin
updateParameter 1 1000.0
updateParameter 2 10.0
updateParameter 3 50.0
setParameter -value 5.0 -ele 1 material Hiso

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file stress.out -ele 1 2 material stress

timeSeries Linear 1
pattern Plain 1 1 {load 2 1.0 0.0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40 0
algorithm Newton
integrator DisplacementControl 2 1 0.005
analysis Static

foreach {du nsteps} {
    0.005 8
   -0.005 15
    0.005 14
   -0.005 9
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
