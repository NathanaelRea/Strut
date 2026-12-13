wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 120 0
fix 1 1 1 1 1 1 1
mass 2 1 1 1 0.2 0.2 0.2

uniaxialMaterial Concrete02 1 -4 -0.002 -0.5 -0.006 0.1 0.35 200
uniaxialMaterial Steel02 2 60 29000 0.01 18 0.925 0.15
section Fiber 1 -GJ 20000 {
    patch rect 1 8 4 -8 -5 8 5
    fiber -7 -4 0.5 2
    fiber -7 4 0.5 2
    fiber 7 -4 0.5 2
    fiber 7 4 0.5 2
}
geomTransf Linear 1 0 0 1
element forceBeamColumn 1 1 2 1 Lobatto 1 5
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0 -80 0 0 0 0
    eleLoad -ele 1 -type -beamUniform 0.04 0.035 0
}
constraints Plain
numberer Plain
system BandGeneral
test FixedNumIter 1
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {
    error "gravity failed"
}
loadConst -time 0
wipeAnalysis

# Capture the gravity tangent for damping, then change dt at each analyze call.
# The persistent gravity element load exposes an extra compatibility update.
rayleigh 0 0 0 0.02
constraints Plain
numberer Plain
system BandGeneral
test FixedNumIter 1
algorithm ModifiedNewton
integrator Newmark 0.5 0.25
analysis Transient
recorder Node -file transient_disp.out -time -node 2 -dof 1 2 3 4 6 disp
recorder Element -file transient_section.out -time -ele 1 section 1 force
foreach dt {0.01 0.0125 0.01 0.0125 0.01 0.0125} {
    if {[analyze 1 $dt] != 0} {
        error "transient analysis failed at dt=$dt"
    }
}
