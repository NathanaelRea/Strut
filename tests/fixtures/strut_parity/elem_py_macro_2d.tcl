wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 4 3
fix 1 1 1
fix 2 0 1
element pyMacro2D 1 1 2 100 8 1.2 0.6 0.4 1 0.9 2 0.8 1 0.015 1 1e-10 25
recorder Node -precision 16 -file disp.out -time -node 2 -dof 1 disp
recorder Node -precision 16 -file reaction.out -time -node 1 -dof 1 2 reaction
recorder Element -precision 16 -file force.out -time -ele 1 force

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1 0
}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-12 60
algorithm Newton
integrator DisplacementControl 2 1 0.005
analysis Static
set result [analyze 7]
if {$result != 0} { error "forward displacement failed" }
integrator DisplacementControl 2 1 -0.005
set result [analyze 14]
if {$result != 0} { error "reverse displacement failed" }
integrator DisplacementControl 2 1 0.005
set result [analyze 12]
if {$result != 0} { error "reload failed" }
wipe
