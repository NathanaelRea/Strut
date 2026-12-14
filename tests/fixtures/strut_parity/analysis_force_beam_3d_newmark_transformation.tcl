wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 120 0
fix 1 1 1 1 1 1 1
mass 2 1 1 1 0 0 0

uniaxialMaterial Concrete02 1 -4 -0.002 -0.5 -0.006 0.1 0.35 200
uniaxialMaterial Steel02 2 60 29000 0.01 18 0.925 0.15
section Fiber 1 -GJ 1.0e6 {
    patch rect 1 8 4 -8 -5 8 5
    fiber -7 -4 1 2
    fiber -7 4 1 2
    fiber 7 -4 1 2
    fiber 7 4 1 2
}
geomTransf Linear 1 0 0 1
# A loose element tolerance leaves compatibility work for the next update.
element forceBeamColumn 1 1 2 1 Lobatto 1 5 -iter 10 1e-1
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 0 -80 0 0 0 0
    eleLoad -ele 1 -type -beamUniform 0.1 0.02 0.0
}
constraints Plain
numberer Plain
system BandGeneral
test FixedNumIter 1
algorithm Newton
integrator LoadControl 1.0
analysis Static
if {[analyze 1] != 0} {error "gravity failed"}
loadConst -time 0
wipeAnalysis

rayleigh 0 0 0 0.02
constraints Transformation
numberer Plain
system BandGeneral
test FixedNumIter 1
algorithm ModifiedNewton
integrator Newmark 0.5 0.25
analysis Transient
recorder Node -file disp.out -time -node 2 -dof 1 2 3 disp
recorder Element -file section.out -time -ele 1 section 1 force
if {[analyze 4 0.001] != 0} {error "transient failed"}
