"""Generate curved viaduct earthquake benchmarks as standalone Tcl models."""

from __future__ import annotations

from dataclasses import dataclass

from scripts.earthquake_motion import acceleration


@dataclass(frozen=True)
class BridgePreset:
    spans: int
    panels_per_span: int
    steps: int


PRESETS = {
    "small": BridgePreset(3, 4, 500),
    "medium": BridgePreset(10, 6, 1500),
    "large": BridgePreset(24, 12, 3000),
    "xl": BridgePreset(36, 16, 2000),
}


def _motion(tag: int, dt: float, steps: int) -> str:
    # The margin avoids endpoint roundoff between Path and the analysis clock.
    record = acceleration(steps + 1, dt, component=tag - 2)
    lines = [
        " ".join(f"{a:.10g}" for a in record[i : i + 10])
        for i in range(0, len(record), 10)
    ]
    samples = "\n    ".join(lines)
    return f"timeSeries Path {tag} -dt $dt -values {{\n    {samples}\n}}\n"


def generate(size: str, steps: int | None = None) -> str:
    """Return a standalone SI-unit benchmark with an optional analysis step limit."""
    if size not in PRESETS:
        raise ValueError(f"unknown bridge size {size!r}")
    preset = PRESETS[size]
    if steps is None:
        steps = preset.steps
    if not 1 <= steps <= preset.steps:
        raise ValueError(f"steps must be between 1 and {preset.steps}")
    dt = 20.0 / preset.steps if size in ("small", "medium") else 0.005
    return (
        f"# Curved reinforced-concrete viaduct, {size} preset. Units: N, m, s.\n"
        "# 1954 Ferndale City Hall horizontal components 44 and 314 degrees.\n"
        f"set spans {preset.spans}\n"
        f"set panelsPerSpan {preset.panels_per_span}\n"
        f"set steps {steps}\n"
        f"set dt {dt:.16g}\n"
        + _MODEL
        + _motion(2, dt, steps)
        + _motion(3, dt, steps)
        + _TRANSIENT
    )


_MODEL = """\
wipe
model BasicBuilder -ndm 3 -ndf 6
set stations [expr {$spans * $panelsPerSpan}]
set panelLength [expr {32.0 / $panelsPerSpan}]
set radius [expr {max(220.0, 32.0 * $spans / 1.9)}]
set deckZ 0.0
set e 0
set masses [dict create]

# Declare materials and sections before elastic beams allocate generated tags.
# RC shafts with confined cores, cover, and longitudinal bars.
uniaxialMaterial Concrete02 101 -38.0e6 -0.0026 -7.6e6 -0.018 0.10 3.1e6 1.8e9
uniaxialMaterial Concrete02 102 -30.0e6 -0.0020 -3.0e6 -0.006 0.10 2.7e6 1.8e9
uniaxialMaterial Steel02 103 4.2e8 2.0e11 0.012 18 0.925 0.15
section Fiber 2 -GJ 4.0e9 {
    patch circ 101 24 5 0 0 0 0.80 0 360
    patch circ 102 24 2 0 0 0.80 0.90 0 360
    layer circ 103 28 0.001257 0 0 0.78
}

# Force-displacement laws for laminated bearings and equivalent pile groups.
# Spring nodes are coincident, with local bearing axes following the alignment.
uniaxialMaterial Steel01 104 4.0e5 2.2e7 0.09
uniaxialMaterial Steel01 105 5.5e5 2.9e7 0.08
uniaxialMaterial Elastic 106 3.5e9
uniaxialMaterial Elastic 107 1.5e5
uniaxialMaterial Steel01 108 1.8e6 2.5e8 0.12
uniaxialMaterial Elastic 109 1.1e9
uniaxialMaterial Elastic 110 7.0e8
# Equivalent backfill and abutment seat stiffness beneath the end bearings.
uniaxialMaterial Steel01 111 1.1e6 8.0e7 0.10
# Four deck panels across a 12 m roadway. The two girder strips run over the
# piers. Elastic girders represent the section below the modeled deck slab.
section ElasticMembranePlateSection 1 3.25e10 0.20 0.25 0.0
geomTransf Linear 1 0 0 1
geomTransf PDelta 2 1 0 0
for {set i 0} {$i <= $stations} {incr i} {
    set theta [expr {$i * $panelLength / $radius}]
    set tributary [expr {$i == 0 || $i == $stations ? 0.5 : 1.0}]
    for {set j 0} {$j <= 4} {incr j} {
        set offset [expr {3.0 * ($j - 2)}]
        set n [expr {5 * $i + $j + 1}]
        set x [expr {($radius + $offset) * sin($theta)}]
        set y [expr {($radius + $offset) * cos($theta) - $radius}]
        node $n $x $y $deckZ
        # Slab, surfacing, and girder tributary mass.
        set widthWeight [expr {$j == 0 || $j == 4 ? 0.5 : 1.0}]
        set girderMass [expr {$j == 1 || $j == 3 ? 3200.0 : 0.0}]
        set m [expr {$tributary * $panelLength * ($widthWeight * 3.0 * 770.0 + $girderMass)}]
        mass $n $m $m $m 0 0 0
        dict set masses $n $m
        if {$i > 0 && $j > 0} {
            element ShellMITC4 [incr e] [expr {$n - 6}] [expr {$n - 1}] $n [expr {$n - 5}] 1
        }
        if {$i > 0 && ($j == 1 || $j == 3)} {
            element elasticBeamColumn [incr e] [expr {$n - 5}] $n 1.28 3.5e10 1.46e10 0.21 0.29 0.32 1
        }
    }
    if {$i % $panelsPerSpan == 0 || (2 * ($i % $panelsPerSpan)) == $panelsPerSpan} {
        # Transverse diaphragms at supports and midspans.
        element elasticBeamColumn [incr e] [expr {5 * $i + 2}] [expr {5 * $i + 4}] 0.8 3.3e10 1.38e10 0.08 0.17 0.04 1
    }
}

set monitorBent [expr {$spans / 2}]
for {set bent 0} {$bent <= $spans} {incr bent} {
    set i [expr {$bent * $panelsPerSpan}]
    set theta [expr {$i * $panelLength / $radius}]
    set ux [expr {cos($theta)}]
    set uy [expr {-sin($theta)}]
    set vx [expr {sin($theta)}]
    set vy [expr {cos($theta)}]
    set shaftHeight [expr {8.5 + 0.65 * (($bent * 7) % 11)}]
    set seatNodes {}
    foreach j {1 3} {
        set deck [expr {$i * 5 + $j + 1}]
        set seat [expr {100000 + 20 * $bent + 4 * $j}]
        lassign [nodeCoord $deck] x y z
        node $seat $x $y $z
        lappend seatNodes $seat
        set bearing [incr e]
        element zeroLength $bearing $seat $deck -mat 104 105 106 107 107 107 -dir 1 2 3 4 5 6 -orient $ux $uy 0 $vx $vy 0
        if {$bent == 0 || $bent == $spans} {
            set ground [expr {$seat + 1}]
            node $ground $x $y $z
            fix $ground 1 1 1 1 1 1
            element zeroLength [incr e] $ground $seat -mat 111 108 106 110 110 110 -dir 1 2 3 4 5 6 -orient $ux $uy 0 $vx $vy 0
        } else {
            set middle [expr {$seat + 1}]
            set toe [expr {$seat + 2}]
            set ground [expr {$seat + 3}]
            set bottom [expr {$deckZ - $shaftHeight}]
            node $middle $x $y [expr {0.5 * ($deckZ + $bottom)}]
            node $toe $x $y $bottom
            node $ground $x $y $bottom
            fix $ground 1 1 1 1 1 1
            element zeroLength [incr e] $ground $toe -mat 108 108 109 110 110 110 -dir 1 2 3 4 5 6
            element dispBeamColumn [incr e] $toe $middle 2 Lobatto 2 5
            set pierBase $e
            element dispBeamColumn [incr e] $middle $seat 2 Lobatto 2 5
            set shaftMass [expr {2.54469 * 2500.0 * $shaftHeight}]
            foreach {node fraction} [list $seat 0.25 $middle 0.50 $toe 0.25] {
                set m [expr {$shaftMass * $fraction}]
                mass $node $m $m $m 0 0 0
                dict set masses $node $m
            }
            if {$bent == $monitorBent && $j == 1} {
                set deckMonitor $deck
                set toeMonitor $toe
                set groundMonitor $ground
                set bearingMonitor $bearing
                set pierMonitor $pierBase
            }
        }
    }
    # Cap beam couples the two shafts below their bearings.
    if {$bent > 0 && $bent < $spans} {
        lassign $seatNodes left right
        element elasticBeamColumn [incr e] $left $right 3.5 3.3e10 1.38e10 2.4 1.05 1.82 1
    }
}

timeSeries Linear 1
pattern Plain 1 1 {
    dict for {n m} $masses {
        load $n 0 0 [expr {-9.80665 * $m}] 0 0 0
    }
}
constraints Plain
numberer RCM
system UmfPack
test NormDispIncr 1.0e-8 30
algorithm Newton
integrator LoadControl 0.1
analysis Static
if {[analyze 10] != 0} {
    puts stderr "Viaduct gravity analysis failed"
    exit 1
}
loadConst -time 0.0
wipeAnalysis
"""

_TRANSIENT = """\
pattern UniformExcitation 2 1 -accel 2
pattern UniformExcitation 3 2 -accel 3
# 2% Rayleigh damping at 0.5 and 4 Hz using mass and initial stiffness.
rayleigh 0.1117010721 0 0.0014147106 0
recorder Node -file deck_disp.out -precision 12 -time -node $deckMonitor $toeMonitor -dof 1 2 3 disp
recorder Element -file bearing_force.out -precision 12 -time -ele $bearingMonitor force
recorder Node -file foundation_reaction.out -precision 12 -time -node $groundMonitor -dof 1 2 3 4 5 6 reaction
recorder Element -file bearing_deformation.out -precision 12 -time -ele $bearingMonitor deformation
recorder Element -file pier_section_deformation.out -precision 12 -time -ele $pierMonitor section 1 deformation
recorder Element -file pier_section_force.out -precision 12 -time -ele $pierMonitor section 1 force
constraints Plain
numberer RCM
system UmfPack
test NormDispIncr 1.0e-8 30
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze $steps $dt] != 0} {
    puts stderr "Viaduct transient analysis failed at time [getTime]"
    exit 1
}
"""
