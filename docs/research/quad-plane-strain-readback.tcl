model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
fix 1 1 1
fix 3 0 1
fix 4 1 1
fix 2 0 1
equalDOF 2 3 1
nDMaterial ElasticIsotropic 1 1000 0.25
element quad 1 1 2 3 4 1 PlaneStrain 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 0}
constraints Transformation
numberer Plain
system FullGeneral
algorithm Linear
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "linear probe failed"}
puts "ROW [eleForce 1]"
