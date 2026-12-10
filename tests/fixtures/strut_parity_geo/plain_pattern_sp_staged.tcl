wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
fix 1 1 1
foreach tag {2 3 4 5} {
    node $tag 0 0
    fix $tag 0 1
}
uniaxialMaterial Elastic 1 100.0
uniaxialMaterial Elastic 2 200.0
element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 3 -mat 2 -dir 1
element zeroLength 3 1 4 -mat 2 -dir 1
element zeroLength 4 1 5 -mat 2 -dir 1
equalDOF 4 5 1
mass 2 100.0 0.0
mass 3 1.0 0.0
mass 4 1.0 0.0

timeSeries Linear 1
pattern Plain 1 1 {sp 2 1 0.5}
constraints Plain
numberer Plain
system FullGeneral
test NormUnbalance 1e-10 10
algorithm Newton
integrator LoadControl 1.0
analysis Static
recorder Node -file node_disp.out -time -node 2 3 4 5 -dof 1 disp

analyze 1
if {abs([lindex [eigen -fullGenLapack 1] 0] - 200.0) > 1e-8} {
    error "staged eigen must use the Plain SP reduced system"
}

loadConst -time 0.0
pattern Plain 2 1 {
    load 2 10.0 0.0
    load 5 20.0 0.0
}
analyze 1
remove loadPattern 1
analyze 1

pattern Plain 3 1 {sp 2 1 0.5}
analyze 1
