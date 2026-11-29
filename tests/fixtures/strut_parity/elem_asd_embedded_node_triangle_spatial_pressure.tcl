wipe
model BasicBuilder -ndm 3 -ndf 4
node 1 0.30 0.25 0.30
node 11 0.0 0.0 0.0
node 12 1.5 0.2 0.1
node 13 0.1 1.6 0.2
fix 11 1 1 1 1
fix 12 1 1 1 1
fix 13 1 1 1 1
element ASDEmbeddedNodeElement 1 1 11 12 13 -p -K 1200 -KP 460
recorder Node -precision 16 -file disp.out -node 1 -dof 1 2 3 4 disp
recorder Element -precision 16 -file embed.out -ele 1 force
mass 1 1.1 0.8 0.9 0.6
timeSeries Path 1 -dt 0.04 -values {0 1 -0.8 0.6 -0.7 0.3 0}
pattern Plain 1 1 {
    load 1 1.0 -0.4 0.2 -0.3
}
rayleigh 0.0 0.02 0.03 0.01
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 30 0
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 30 0.01] != 0} {error "embedded node transient failed"}
