wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
node 3 0 2
node 4 9 2
node 5 0 4
node 6 3 4
node 7 0 6
node 8 4 10
node 9 9 2
node 10 4 10
fix 1 1 1 1
fix 2 0 1 1
fix 3 1 1 1
fix 4 0 1 1
fix 5 1 1 1
fix 6 1 0 1
fix 7 1 1 1
fix 8 1 0 1
fix 9 1 1 1
fix 10 1 1 1
uniaxialMaterial Steel01 1 3 200 0.15
uniaxialMaterial Elastic 2 500
uniaxialMaterial Elastic 3 600
geomTransf Linear 1
element truss 1 1 2 1 1
element elasticBeamColumn 2 5 6 0.4 2000 0.2 1
element genericCopy 3 -node 3 4 -src 1
element genericCopy 4 -node 7 8 -src 2
element zeroLength 5 9 4 -mat 2 -dir 1
element zeroLength 6 10 8 -mat 3 -dir 2
if {[lindex [getEleClassTags 3] 0] != 111} {error "GenericCopy class"}
recorder Node -file horizontal.out -precision 16 -node 2 4 -dof 1 disp
recorder Node -file vertical.out -precision 16 -node 6 8 -dof 2 disp
recorder Element -file force.out -precision 16 -ele 1 2 3 4 force
recorder Element -file copylocal.out -precision 16 -ele 3 4 localForce
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 60
algorithm Newton
timeSeries Path 1 -time {0 1 2 3 4} -values {0 1 -1 0 0}
pattern Plain 1 1 {load 2 8 0 0; load 4 12 0 0; load 6 0 6 0; load 8 0 11 0}
integrator LoadControl 0.025
analysis Static
if {[analyze 120] != 0} {error "genericCopy load history"}
set source [eleForce 2]
set copy [eleResponse 4 localForce]
foreach a $source b $copy {
    if {abs($a - $b) > 1.0e-9} {error "genericCopy localForce query"}
}
wipe
