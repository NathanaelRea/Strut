# Both factory forms with reversal beyond the initial friction branch and varying axial load.
wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 0.4
node 3 1 0
node 4 1 0.4
fix 1 1 1 1
fix 2 0 0 1
fix 3 1 1 1
fix 4 0 0 1
uniaxialMaterial Steel01 1 0.02 350 0.04
uniaxialMaterial ENT 2 25000
element MultiFP2d 1 1 2 -triple 1 2 3 0.1 0.15 0.2 0.3 0.4 0.5 0.1 0.1 0.1 0.02 0.04 0.06 20000 300
element MultiFPB2d 2 3 4 -material 1 2 300

recorder Node -precision 16 -file disp.out -node 2 4 -dof 1 2 disp
recorder Element -precision 16 -file force.out -ele 1 2 force

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0 -300 0
    load 4 0 -300 0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 60 0
algorithm Newton
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {error "MultiFP2d preload failed"}
loadConst -time 0

timeSeries Path 2 -dt 1 -values {0 0.4 -0.4 0.34 -0.34 0}
pattern Plain 2 2 {
    sp 2 1 1
    sp 4 1 0.01
    load 2 0 -100 0
    load 4 0 -140 0
}
wipeAnalysis
constraints Penalty 1e9 1e9
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 60 0
algorithm Newton
integrator LoadControl 0.02
analysis Static
if {[analyze 250] != 0} {error "MultiFP2d cyclic analysis failed"}
