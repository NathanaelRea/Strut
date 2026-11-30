wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0.30 0.25 0.30
model BasicBuilder -ndm 3 -ndf 3
node 11 0.0 0.0 0.0
node 12 1.5 0.2 0.1
node 13 0.1 1.6 0.2
node 14 0.1 0.3 1.2
fix 11 1 1 1
fix 12 1 1 1
fix 13 1 1 1
fix 14 1 1 1
element ASDEmbeddedNodeElement 1 1 11 12 13 14 -rot -K 1200
recorder Node -precision 16 -file disp.out -node 1 -dof 1 2 3 4 5 6 disp
recorder Element -precision 16 -file embed.out -ele 1 force
timeSeries Linear 1
pattern Plain 1 1 {
    load 1 1.0 -0.4 0.2 0.1 -0.2 0.3
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 20 0
algorithm Newton
integrator LoadControl 0.4
analysis Static
foreach {dl steps} {0.4 5 -0.4 10 0.4 8 -0.4 5} {
    integrator LoadControl $dl
    if {[analyze $steps] != 0} {error "embedded node failed"}
}
