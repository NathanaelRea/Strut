wipe
model basic -ndm 2 -ndf 3
node 1 0. 0.
node 2 2. 0.
fix 1 1 1 1
ysEvolutionModel null 1 1 1
plasticMaterial multiLinearKp 1 0 .2 10 10
plasticMaterial multiLinearKp 2 0 .2 15 15
ysEvolutionModel isotropic2D01 2 .1 1 2
yieldSurface_BC Orbison2D 1 2.4 150 2
yieldSurface_BC Orbison2D 2 20 150 1
cyclicModel linear 1
element inelastic2dYS02 1 1 2 .4 1000. .08 1 2 1 .03 .9 .03
if {[lindex [getEleClassTags 1] 0] != -1} {error "yield surface beam class"}
recorder Node -precision 16 -time -file disp.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -time -file force.out -ele 1 globalForce
recorder Element -precision 16 -time -file local.out -ele 1 localForce
timeSeries Linear 1
pattern Plain 1 1 {load 2 -.3 1 0}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 70
algorithm Newton
integrator DisplacementControl 2 2 .002
analysis Static
if {[analyze 35] != 0} {error "yield surface beam loading failed"}
if {abs([eleForce 1 3] + 2.5061257776) > 1.0e-5} {error "negative end yield"}
integrator DisplacementControl 2 2 -.002
if {[analyze 1] != 0} {error "yield surface beam unloading failed"}
if {abs([eleForce 1 3] + 2.4150218942) > 1.0e-5} {error "degraded unloading stiffness"}
if {[analyze 66] != 0} {error "yield surface beam reversal failed"}
if {abs([eleForce 1 3] - 2.6223561216) > 1.0e-7} {error "active stiffness after reverse degradation"}
if {[analyze 3] != 0} {error "yield surface beam reverse loading failed"}
if {abs([eleForce 1 3] - 2.6431356481) > 1.0e-5} {error "positive end yield"}
wipe
