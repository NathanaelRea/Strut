wipe
model basic -ndm 3 -ndf 6

node 1 0.0 0.0 0.0
node 2 4.0 0.0 0.0
fix 1 1 1 1 1 1 1

uniaxialMaterial Elastic 1 20000.0
section Fiber 1 -GJ 6000.0 {
    patch rect 1 4 4 -0.5 -0.75 0.5 0.75
}
geomTransf Linear 1 0.0 0.0 1.0
element dispBeamColumn 1 1 2 3 1 1

recorder Element -file sec_force.out -ele 1 section 1 force
recorder Element -file sec_def.out -ele 1 section 1 deformation

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 3.0 7.0 -11.0 2.0 0.0 0.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-10 10 0
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
