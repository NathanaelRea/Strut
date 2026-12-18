model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 2 0
fix 1 1 1
fix 2 0 1
fix 3 0 1
uniaxialMaterial Hardening 1 1000 10 100 0
element truss 1 1 2 1 1
uniaxialMaterial Elastic 2 1000
element truss 2 2 3 1 2
timeSeries Linear 1
pattern Plain 1 1 {load 3 1 0}
constraints Plain
numberer Plain
system FullGeneral
test NormDispIncr 1e-12 20
algorithm Newton
integrator DisplacementControl 3 1 0.005
analysis Static
set prev 0
set observations {}
foreach target {@targets@} {
    integrator DisplacementControl 3 1 [expr {$target - $prev}]
    if {[analyze 1] != 0} {error "failed"}
    lappend observations [nodeDisp 3 1] [nodeDisp 2 1] [lindex [eleForce 1] 2] [lindex [eleForce 2] 2]
    set prev $target
}
puts "ROW [join $observations]"
