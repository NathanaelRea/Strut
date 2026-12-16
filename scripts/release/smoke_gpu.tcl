wipe
model basic -ndm 2 -ndf 3
node 1 0.0 0.0
fix 1 1 1 1
geomTransf Linear 1
for {set i 1} {$i <= 96} {incr i} {
    set next [expr {$i + 1}]
    node $next $i 0.0
    element elasticBeamColumn $i $i $next 1.0 2000.0 1.0 1
}

timeSeries Linear 1
pattern Plain 1 1 {
    load 97 1.0 0.0 0.0
}
constraints Plain
numberer RCM
system SparseSYM
test NormDispIncr 1e-10 20
algorithm Newton
integrator LoadControl 1.0
analysis Static

for {set step 1} {$step <= 2} {incr step} {
    if {[analyze 1] != 0} {
        error "analysis failed at step $step"
    }
    set tip [nodeDisp 97 1]
    if {abs($tip - $step * 96.0 / 2000.0) > 1e-9} {
        error "unexpected tip displacement at step $step: $tip"
    }
}
puts "tip displacement: $tip"
wipe
