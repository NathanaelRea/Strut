# Cyclic 3D RJWatsonEqsBearing response under sustained compression.
wipe
model basic -ndm 3 -ndf 6

node 1 0.0 0.0 0.0
node 2 0.0 0.0 0.55
node 3 0.0 0.0 0.55
node 4 0.0 0.0 0.0
fix 4 1 1 1 1 1 1
fix 1 1 1 1 1 0 0
fix 3 1 1 1 1 1 1

uniaxialMaterial Elastic 1 40000.0
uniaxialMaterial Elastic 2 7000.0
uniaxialMaterial Elastic 3 9000.0
uniaxialMaterial Elastic 4 6500.0
uniaxialMaterial Elastic 5 120.0
frictionModel Coulomb 1 0.09
uniaxialMaterial Steel01 6 8.0 160.0 0.08
uniaxialMaterial Steel01 7 5.0 130.0 0.06
element RJWatsonEqsBearing 1 1 2 1 1600.0 -Vz 7 -P 1 -Vy 6 -T 3 -My 4 -Mz 2 -orient 0.0 0.0 1.0 0.8 0.6 0.0 -shearDist 0.32 -iter 40 2.0e-13 -kFactUplift 1.0e-10
element zeroLength 2 3 2 -mat 5 5 -dir 1 2
element zeroLength 3 4 1 -mat 4 4 -dir 5 6

recorder Node -precision 16 -file disp.out -node 1 2 -dof 1 2 3 4 5 6 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file localForce.out -ele 1 localForce
recorder Element -precision 16 -file basicForce.out -ele 1 basicForce
recorder Element -precision 16 -file basicDisplacement.out -ele 1 basicDisplacement

timeSeries Linear 1
pattern Plain 1 1 {load 2 0.0 0.0 -320.0 0.0 0.0 0.0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 60 0
algorithm Newton
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {
    error "bearing preload failed"
}
loadConst -time 0.0

timeSeries Linear 2
pattern Plain 2 2 {load 2 1.0 0.64 0.0 0.12 -0.09 0.07}
foreach {du steps} {0.009 10 -0.009 20 0.009 22 -0.009 12} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $steps] != 0} {
        error "bearing cycle failed"
    }
}
