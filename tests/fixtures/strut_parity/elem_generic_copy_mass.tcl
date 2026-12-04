wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 2 0
node 3 0 0
node 4 9 0
fix 1 1 1
fix 3 1 1
fix 2 0 1
fix 4 0 1
uniaxialMaterial Elastic 1 300
uniaxialMaterial Elastic 2 900
element truss 1 1 2 1 1 -rho 3 -cMass 1
element genericCopy 2 -node 3 4 -src 1
element truss 3 3 4 1 2
constraints Plain
numberer Plain
system FullGeneral
set e [eigen -fullGenLapack 2]
if {abs([lindex $e 0] - 75) > 1e-8 || abs([lindex $e 1] - 125) > 1e-8} {
    error "genericCopy mass mismatch: $e"
}
recorder Node -file lower.out -precision 16 -node 2 4 -dof 1 "eigen 1"
recorder Node -file upper.out -precision 16 -node 2 4 -dof 1 "eigen 2"
record
wipe
