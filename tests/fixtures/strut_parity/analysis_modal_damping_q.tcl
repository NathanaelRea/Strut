# One Linear correction per step exposes exclusion of modal damping from the tangent.
wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 0.0 0.0 -mass 1.0 0.0
node 3 0.0 0.0 -mass 2.0 0.0
fix 1 1 1
fix 2 0 1
fix 3 0 1
uniaxialMaterial Elastic 1 25.0
uniaxialMaterial Elastic 2 162.0
element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 3 -mat 2 -dir 1
recorder Node -file disp.out -time -node 2 3 -dof 1 disp

timeSeries Trig 1 0.0 1.0 0.8
pattern Plain 1 1 {
    load 2 1.0 0.0
    load 3 -2.0 0.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 10 0
algorithm Linear
integrator Newmark 0.5 0.25
analysis Transient
eigen -fullGenLapack 2
modalDampingQ 0.25 0.15
analyze 24 0.05
