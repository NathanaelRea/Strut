# Gallery example. Twelve-storey moment frame, Z vertical, SI units.
wipe
model BasicBuilder -ndm 3 -ndf 6
uniaxialMaterial Elastic 1 30.0e9
section Fiber 1 -GJ 2.2e8 {
    patch rect 1 6 6 -0.325 -0.325 0.325 0.325
}
section Fiber 2 -GJ 7.0e7 {
    patch rect 1 6 4 -0.30 -0.18 0.30 0.18
}
geomTransf Linear 1 1 0 0
geomTransf Linear 2 0 0 1
set tag 0
for {set floor 0} {$floor <= 12} {incr floor} {
    for {set j 0} {$j <= 2} {incr j} {
        for {set i 0} {$i <= 3} {incr i} {
            set n [expr {12*$floor + 4*$j + $i + 1}]
            node $n [expr {6.*$i}] [expr {6.*$j}] [expr {3.6*$floor}]
            if {$floor == 0} {
                fix $n 1 1 1 1 1 1
                continue
            }
            set m [expr {27000. * (($i == 0 || $i == 3) ? 0.5 : 1.) * ($j == 1 ? 1. : 0.5)}]
            mass $n $m $m $m 0 0 0
            element dispBeamColumn [incr tag] [expr {$n-12}] $n 3 1 1
            if {$i > 0} {element dispBeamColumn [incr tag] [expr {$n-1}] $n 3 2 2}
            if {$j > 0} {element dispBeamColumn [incr tag] [expr {$n-4}] $n 3 2 2}
        }
    }
}

# Static lateral loading for the storey and section-cut exhibits.
# A triangular distribution in height, reversed at the same load points.
timeSeries Path 1 -dt 1 -values {0 0.4 -0.4 0.7 -0.7 1 -1 0}
pattern Plain 1 1 {
    for {set floor 1} {$floor <= 12} {incr floor} {
        for {set i 1} {$i <= 12} {incr i} {
            load [expr {12*$floor+$i}] [expr {500.*$floor}] 0 0 0 0 0
        }
    }
}
constraints Plain
numberer RCM
system UmfPack
test NormDispIncr 1.0e-8 15
algorithm Newton
integrator LoadControl 0.1
analysis Static
analyze 70
