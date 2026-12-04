# Tensile cutoff, cap–cone intersection and pressure-dependent shear yield.
wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
fix 1 1 1
fix 2 1 1
nDMaterial TruncatedDP 1 2 0 80000 150000 0.15 125 -120 1e-10
element quad 1 1 2 3 4 1 PlaneStrain 1
recorder Node -precision 16 -file disp.out -time -node 3 -dof 1 2 disp
recorder Element -precision 16 -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -precision 16 -file strain_gp1.out -time -ele 1 material 1 strain

timeSeries Path 1 -dt 1 -values {0 1 2 3 2 1 0 -1 -2 -3 -4 -3 -2 -1 0 1 2 1 0} -useLast
pattern Plain 1 1 {
    sp 3 2 0.0006
    sp 4 2 0.0006
    sp 3 1 0.00035
    sp 4 1 0.00035
}
constraints Penalty 1.0e14 1.0e14
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-11 60
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 18] != 0} {error "cap path failed"}
wipe
