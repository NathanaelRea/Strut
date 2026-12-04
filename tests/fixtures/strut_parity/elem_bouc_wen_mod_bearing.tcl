wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
fix 1 1 1 1 1 1 1
fix 2 0 0 0 1 1 1
element elastomericBearingBoucWenMod 1 1 2 110 4.5 0.9 1900 0 1.2 0.015 0.025 10 0.13 0.02 2 1.4 0.55 0.45 -PMod 0.035 1.02 -TMod 1 2 3 0.91 -shearDist 0.4 -iter 40 1e-13
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Node -precision 16 -file reaction.out -node 1 -dof 1 2 3 4 5 6 reaction
recorder Element -precision 16 -file force.out -ele 1 globalForce
recorder Element -precision 16 -file local.out -ele 1 localForce
recorder Element -precision 16 -file basic.out -ele 1 basicForce
recorder Element -precision 16 -file deformation.out -ele 1 basicDeformation
recorder Element -precision 16 -file displacement.out -ele 1 localDisplacement
recorder Element -precision 16 -file hysteretic.out -ele 1 z
constraints Penalty 100000 100000
numberer RCM
system BandGeneral
test NormDispIncr 1e-12 100
algorithm Newton
timeSeries Linear 1
pattern Plain 1 1 {load 2 -8 0 0 0 0 0}
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "bearing compression failed"}
loadConst -time 0
timeSeries Path 2 -dt 1 -values {0 0.06 -0.05 0.04} -useLast
pattern Plain 2 2 {
    load 2 0.15 0 0 0 0 0
    sp 2 2 1
    sp 2 3 -0.45
}
integrator LoadControl 0.025
if {[analyze 120] != 0} {error "biaxial bearing history failed"}
wipe
