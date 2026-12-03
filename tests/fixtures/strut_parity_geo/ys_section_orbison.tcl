wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 0
fix 1 1 1 1
fix 2 0 1 0
plasticMaterial multiLinearKp 1 0 0.3 2000 1800
plasticMaterial multiLinearKp 2 0 0.3 2500 2200
ysEvolutionModel isotropic2D01 1 0.1 1 2
yieldSurface_BC Orbison2D 1 100 170 1
section YS_Section2D02 1 2000 4 1 0.25 1
element zeroLengthSection 1 1 2 1
recorder Node -precision 16 -file disp.out -node 2 -dof 1 3 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file sec_force.out -ele 1 section 1 force
recorder Element -precision 16 -file sec_defo.out -ele 1 section 1 deformation
timeSeries Linear 1
pattern Plain 1 1 {load 2 -30 0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 50
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "axial preload failed"}
loadConst -time 0
timeSeries Linear 2
pattern Plain 2 2 {load 2 0 0 1}
foreach {du steps} {0.005 22 -0.005 48 0.005 52 -0.005 26} {
    integrator DisplacementControl 2 3 $du
    if {[analyze $steps] != 0} {error "Orbison cyclic analysis failed"}
}
wipe
