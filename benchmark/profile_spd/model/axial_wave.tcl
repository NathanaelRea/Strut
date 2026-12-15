# Axial wave in a 100 m steel bar. The triangular pulse travels about 2 m
# in 400 steps. Record the loaded end and two stations along the bar.
wipe
model BasicBuilder -ndm 2 -ndf 2
set n 10000
set dx [expr {100.0 / $n}]
set area 0.01
set rho 7850.0
set E 2.0e11
set mass [expr {$rho * $area * $dx}]
set dt [expr {0.5 * $dx / sqrt($E / $rho)}]
set end [expr {$n + 1}]
# Set to 10002 to move only the first free node to the end of Plain numbering.
set firstFree 2
uniaxialMaterial Elastic 1 $E
node 1 0.0 0.0
fix 1 1 1
for {set i 1} {$i <= $n} {incr i} {
    set j [expr {$i == 1 ? $firstFree : $i + 1}]
    node $j [expr {$i * $dx}] 0.0
    fix $j 0 1
    mass $j [expr {$j == $end ? 0.5 * $mass : $mass}] 0.0
}
set previous 1
for {set i 1} {$i <= $n} {incr i} {
    set j [expr {$i == 1 ? $firstFree : $i + 1}]
    element truss $i $previous $j $area 1
    set previous $j
}
timeSeries Path 1 -dt [expr {10 * $dt}] -values {0 1 0}
pattern Plain 1 1 {
    load $end 10000.0 0.0
}
set a [expr {$end - 150}]
set b [expr {$end - 100}]
recorder Node -file disp.out -precision 16 -time -node $a $b $end -dof 1 disp
recorder Node -file accel.out -precision 16 -time -node $a $b $end -dof 1 accel
constraints Plain
numberer Plain
system ProfileSPD
algorithm Linear
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 400 $dt] != 0} {
    error "Axial wave analysis failed before completing 400 steps"
}
wipe
