# Uniform compression with zero Poisson coupling. Only vertical motion is free.
wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
node 3 2 0 4
node 4 0 0 4
fix 1 1 1 1 1 1 1
fix 2 1 1 1 1 1 1
fix 3 1 1 0 1 1 1
fix 4 1 1 0 1 1 1
section ElasticMembranePlateSection 1 200000 0.0 0.2 0.0
element ShellMITC4 1 1 2 3 4 1
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0 0 -6 0 0 0
    load 4 0 0 -6 0 0 0
}
recorder Node -file reaction.out -precision 17 -time -node 1 2 -dof 3 reaction
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "Membrane analysis failed"}
