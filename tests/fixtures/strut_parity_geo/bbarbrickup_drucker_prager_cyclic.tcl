# Cyclic shear with a drained top and one drained node in the fixed base.
wipe
model BasicBuilder -ndm 3 -ndf 4
node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
node 3 1.0 1.0 0.0
node 4 0.0 1.0 0.0
node 5 0.0 0.0 1.0
node 6 1.08 0.0 1.02
node 7 1.06 1.03 1.12
node 8 0.0 1.0 1.0

fix 1 1 1 1 1
foreach n {2 3 4} { fix $n 1 1 1 0 }
foreach n {5 6 7 8} { fix $n 0 1 1 1 }
foreach n {6 7 8} { equalDOF 5 $n 1 }

nDMaterial DruckerPrager 1 30000.0 12000.0 5.0 0.35 0.20 10.0 2.0 5.0 0.0 500.0 0.5 1.8 101.0
if {![info exists massOption]} { set massOption {} }
element bbarBrickUP 1 1 2 3 4 5 6 7 8 1 2.0e5 1.0 0.001 0.002 0.003 0.0 0.0 -9.81 {*}$massOption

timeSeries Path 1 -dt 0.1 -values {0 1 2 2.5 3 1.5 0 -1.5 -3 -1.5 0 1.5 3 0}
pattern Plain 1 1 {
    load 5 1.0 0.0 0.0 0.0
    load 6 1.0 0.0 0.0 0.0
    load 7 1.0 0.0 0.0 0.0
    load 8 1.0 0.0 0.0 0.0
}
recorder Node -file disp.out -time -node 5 -dof 1 2 3 disp
recorder Node -file pore.out -time -node 2 3 -dof 4 vel
recorder Element -file stress.out -time -ele 1 material 1 stress
recorder Element -file strain.out -time -ele 1 material 8 strain
recorder Element -file state.out -time -ele 1 material 1 state
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 60
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 20 0.03
parameter 1 element 1 vPerm
updateParameter 1 0.005
analyze 20 0.03
wipe
