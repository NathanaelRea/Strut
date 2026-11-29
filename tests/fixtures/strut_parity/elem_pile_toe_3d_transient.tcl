wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 11 0 0 0
node 12 0 2 0
fix 1 1 1 0 0 0 1
fix 11 1 1 1 1 1 1
fix 12 1 1 1 1 1 1
geomTransf Linear 12 1 0 0
element PileToe3D 1 1 11 12 0.35 920 12
recorder Node -precision 16 -file disp.out -node 1 -dof 3 4 5 disp
recorder Element -precision 16 -file toe.out -ele 1 reaction
mass 1 0.0 0.0 2.0 0.2 0.2 0.0
timeSeries Path 1 -dt 0.04 -values {0 1 -0.8 0.6 -0.7 0.3 0}
pattern Plain 1 1 {
    load 1 0 0 1.0 0.25 -0.4 0
}
rayleigh 0.0 0.1 0.02 0.03
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30 0
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 30 0.01] != 0} {error "pile toe failed"}
