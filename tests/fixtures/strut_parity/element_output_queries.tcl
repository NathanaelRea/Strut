wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 3 0
fix 1 1 1 1
geomTransf Linear 1
section Elastic 1 200 4 7
beamIntegration Lobatto 1 1 3
element forceBeamColumn 1 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 6 -3 4}
constraints Transformation
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 12
algorithm Newton
integrator LoadControl 0.1
analysis Static
if {[analyze 10] != 0} {error "beam analysis"}
foreach {command expected} {
    {basicForce 1} {6 5 4}
    {basicDeformation 1} {0.0225 0.002142857142857143 0.001071428571428571}
    {localForce 1} {-6 3 5 6 -3 4}
    {localForce 1 2} {3}
    {sectionForce 1 2} {-5}
    {sectionForce 1 2 1} {6}
    {sectionForce 1 2 7} {0}
    {sectionDeformation 1 3 2} {0.002857142857142857}
} {
    set values [{*}$command]
    if {[llength $values] != [llength $expected]} {error "$command returned $values"}
    foreach value $values expected_value $expected {
        if {abs($value-$expected_value)>5.1e-9} {error "$command returned $values"}
    }
}
wipe
