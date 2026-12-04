wipe
model basic -ndm 3 -ndf 3
node 1 0 0 0
node 2 2 0.6 0.8
node 3 2 0 0
node 4 0 0.6 0.8
node 5 0 0.6 0.8
fix 1 1 1 1
fix 2 0 1 1
fix 3 1 1 1
fix 4 0 1 0
fix 5 1 1 1
uniaxialMaterial Elastic 1 1200 25
uniaxialMaterial Elastic 2 500
element N4BiaxialTruss 1 1 2 3 4 1.3 1 -rho 0.8 -doRayleigh 1
element zeroLength 2 5 4 -mat 2 -dir 3
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 2 0 0
    load 4 -3 0 1
}
rayleigh 0.003 0.0008 0 0
recorder Node -precision 16 -file disp.out -time -node 2 4 -dof 1 3 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file material.out -time -ele 1 material stressStrain
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 50
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 30 0.03] != 0} {error "biaxial truss transient analysis failed"}
