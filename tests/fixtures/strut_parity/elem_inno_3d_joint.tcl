wipe
model basic -ndm 3 -ndf 6
node 1 0 0 1
node 2 1.3 0 0
node 3 0 0 -1
node 4 -1.3 0 0
node 5 0 0 0
fix 1 0 0 0 1 1 1
fix 2 1 0 1 1 1 1
fix 3 1 1 1 1 1 1
fix 4 1 1 1 1 1 1
fix 5 1 0 1 1 1 1
uniaxialMaterial Elastic 1 500
uniaxialMaterial Steel01 2 1.13 350 0.22
set mats {}
for {set i 1} {$i <= 32} {incr i} {
    lappend mats [expr {$i in {3 9 19 25 31 32} ? 2 : 1}]
}
element Inno3DPnPJoint 1 1 2 3 4 5 {*}$mats
if {[lindex [getEleClassTags 1] 0] != 263} {error "Inno3D class"}
recorder Element -file combined.out -precision 16 -ele 1 matStressStrain
recorder Element -file external.out -precision 16 -ele 1 extDisp
recorder Element -file defo.out -precision 16 -ele 1 disp
recorder Element -file internal.out -precision 16 -ele 1 intDisp
recorder Element -file reaction.out -precision 16 -ele 1 reaction
recorder Element -file stress.out -precision 16 -ele 1 matStress
recorder Element -file strain.out -precision 16 -ele 1 matStrain
recorder Element -file spring.out -precision 16 -ele 1 spring 3 stressStrain
constraints Transformation
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 70
algorithm Newton
timeSeries Path 1 -time {0 1 2 3 4} -values {0 1 -1 1 1}
pattern Plain 1 1 {sp 1 1 0.013; sp 1 2 -0.008; sp 1 3 0.04; sp 2 2 0.025; load 5 0 3 0 0 0 0}
integrator LoadControl 0.025
analysis Static
if {[analyze 120] != 0} {error "Inno3D analysis"}
wipe
