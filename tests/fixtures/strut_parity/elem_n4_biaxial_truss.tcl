wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 2 1
node 3 2 0
node 4 0 1
node 5 2 1
fix 1 1 1
fix 3 1 1
fix 5 1 1
uniaxialMaterial ConcretewBeta 1 -30 -.002 -18 -.004 -7 -.009 3 1.2 .001 .2 .006 -beta .65 .001 .3 .008 -lambda .42 -alpha .7 -E 27000
uniaxialMaterial Elastic 2 40000
element N4BiaxialTruss 1 1 2 3 4 1.25 1 -rho 0.5 -doRayleigh 1
element truss 2 3 2 1 2
element truss 3 1 4 1 2
element truss 4 5 4 1 2
element zeroLength 5 5 2 -mat 2 -dir 1
recorder Node -precision 16 -file disp.out -time -node 2 4 -dof 1 2 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file axial.out -time -ele 1 axialForce
recorder Element -precision 16 -file deformation.out -time -ele 1 basicDeformation
recorder Element -precision 16 -file material.out -time -ele 1 material 1 stressStrain
recorder Element -precision 16 -file beta.out -time -ele 1 material beta
timeSeries Constant 1
pattern Plain 1 1 {
    load 2 0 170
    load 4 0 130
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 100
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "biaxial truss preload failed"}
loadConst -time 0
timeSeries Linear 2
pattern Plain 2 2 {
    load 2 1 0.1
    load 4 -0.6 0.2
}
foreach {increment steps} {-0.00075 12 0.00075 20 -0.00075 19 0.00075 7} {
    integrator DisplacementControl 2 1 $increment
    if {[analyze $steps] != 0} {error "biaxial truss cyclic analysis failed"}
}
