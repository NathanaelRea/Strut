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

if {[analyze 1] != 0 || abs([nodeDisp 2 1]) > 1e-10 ||
    [lindex [nodeDOFs 2] 0] != -1 ||
    [lindex [nodeDOFs 5] 0] != [lindex [nodeDOFs 4] 0]} {
    error "Plain SP with a disjoint equalDOF must hold its committed displacement"
}
set lambda [lindex [eigen -fullGenLapack 1] 0]
if {abs($lambda - 200.0) > 1e-8 || [systemSize] != 2 ||
    [lindex [nodeDOFs 2] 0] != -1 || abs([nodeEigenvector 2 1 1]) > 1e-10 ||
    [lindex [nodeDOFs 5] 0] != [lindex [nodeDOFs 4] 0]} {
    error "eigen must use the Plain SP reduced system"
}

loadConst -time 0.0
if {abs([lindex [eigen -fullGenLapack 1] 0] - 200.0) > 1e-8} {
    error "loadConst must keep the Plain SP in the modal equation set"
}
pattern Plain 2 1 {
    load 2 10.0 0.0
    load 5 20.0 0.0
}
if {[analyze 1] != 0 || abs([nodeDisp 2 1]) > 1e-10} {
    error "loadConst must keep the Plain SP in the domain"
}
remove loadPattern 1
if {[analyze 1] != 0 || abs([nodeDisp 2 1] - 0.2) > 1e-10} {
    error "removing the frozen SP pattern must release the DOF"
}

pattern Plain 3 1 {sp 2 1 0.5}
if {[analyze 1] != 0 || abs([nodeDisp 2 1] - 0.2) > 1e-10} {
    error "Plain SP must hold the previously committed nonzero displacement"
}
