wipe
model basic -ndm 2 -ndf 3
node 1 0. 0.
node 2 2. 0.
fix 1 1 1 0
fix 2 0 1 0
equalDOF 1 2 3
plasticMaterial multiLinearKp 1 0 .2 10 10
plasticMaterial multiLinearKp 2 0 .2 15 15
ysEvolutionModel isotropic2D01 2 .1 1 2
yieldSurface_BC Orbison2D 1 2.4 150 2
yieldSurface_BC Orbison2D 2 3.2 150 2
element inelastic2dYS01 1 1 2 .4 1000. .08 1 2 -1
if {[lindex [getEleClassTags 1] 0] != -1} {error "yield surface beam class"}
recorder Node -precision 16 -time -file disp.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -time -file force.out -ele 1 globalForce
recorder Element -precision 16 -time -file local.out -ele 1 localForce
timeSeries Linear 1
pattern Plain 1 1 {load 2 -.3 0 1}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 70
algorithm Newton
integrator DisplacementControl 1 3 .002
analysis Static
if {[analyze 35] != 0} {error "yield surface beam loading failed"}
if {abs([eleForce 1 3] - 2.9904638498) > 1.0e-4} {error "positive first end yield"}
if {abs([eleForce 1 6] - 3.7431268559) > 1.0e-4} {error "positive second end yield"}
integrator DisplacementControl 1 3 -.002
if {[analyze 70] != 0} {error "yield surface beam reversal failed"}
if {abs([eleForce 1 3] + 4.1234199468) > 1.0e-4} {error "negative first end yield"}
if {abs([eleForce 1 6] + 4.7872476345) > 1.0e-4} {error "negative second end yield"}
wipe
