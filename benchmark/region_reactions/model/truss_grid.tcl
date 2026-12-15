# Transient version of truss_grid in scripts/python_benchmark_models.py.
# Vertical bars, horizontal bars, and one diagonal per bay form a 32 m by
# 240 m planar grid with 1 m spacing. Units are N, m, kg, and s.
wipe
model BasicBuilder -ndm 2 -ndf 2
uniaxialMaterial Elastic 1 200.0e9
set bays 32
set stories 240
set nodesPerFloor [expr {$bays + 1}]
set dampedFloors 200
set area 0.006
set nodalMass 120.0
set e 0
for {set floor 0} {$floor <= $stories} {incr floor} {
    for {set bay 0} {$bay <= $bays} {incr bay} {
        set node [expr {$floor * $nodesPerFloor + $bay + 1}]
        node $node $bay $floor
        if {$floor == 0} {
            fix $node 1 1
            continue
        }
        mass $node $nodalMass $nodalMass
        set below [expr {$node - $nodesPerFloor}]
        element truss [incr e] $below $node $area 1 -doRayleigh 1
        if {$bay > 0} {
            element truss [incr e] [expr {$node - 1}] $node $area 1 -doRayleigh 1
            element truss [incr e] [expr {$below - 1}] $node $area 1 -doRayleigh 1
        }
    }
    if {$floor == $dampedFloors} {
        set lastDampedElement $e
    }
}

# Apply Rayleigh damping through floor 200 (mass coefficient 0.05 1/s,
# initial stiffness coefficient 0.0001 s).
region 1 -eleRange 1 $lastDampedElement -rayleigh 0.05 0 0.0001 0
set roofCorner $node
recorder Node -file base.out -precision 16 -time -node 1 17 33 -dof 1 2 reactionIncInertia
recorder Node -file disp.out -precision 16 -time -node $roofCorner -dof 1 2 disp

# Two triangular pulses scale the horizontal and vertical load at each roof node.
timeSeries Path 1 -dt 0.01 -values {0 1 0 -1 0}
pattern Plain 1 1 {
    for {set roofNode [expr {$roofCorner - $bays}]} {$roofNode <= $roofCorner} {incr roofNode} {
        load $roofNode 12.0 -100.0
    }
}
constraints Plain
numberer RCM
system ProfileSPD
algorithm Newton
test NormDispIncr 1.0e-10 10
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 40 0.002] != 0} {
    error "Truss grid analysis failed before completing 40 steps"
}
wipe
