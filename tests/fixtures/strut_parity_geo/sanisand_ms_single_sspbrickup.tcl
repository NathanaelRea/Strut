# Drained SAniSandMS SSPbrickUP with cyclic shear.
wipe
model BasicBuilder -ndm 3 -ndf 4

node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
node 3 1.0 1.0 0.0
node 4 0.0 1.0 0.0
node 5 0.0 0.0 1.0
node 6 1.0 0.0 1.0
node 7 1.0 1.0 1.0
node 8 0.0 1.0 1.0

# Fixed base, drained top & base (p = 0) to isolate 3D soil constitutive path
foreach n {1 2 3 4} {
    fix $n 1 1 1 1
}
foreach n {5 6 7 8} {
    fix $n 0 1 0 1
}

# Tie top face horizontal and vertical displacements (uniform simple shear + compression)

nDMaterial SAniSandMS 1 125 0.05 0.8 1.25 0.712 0.019 0.934 0.7 100 0.01 7.05 0.968 1.1 0.704 3.5 0.0005 1.0 1.0 1.8

element SSPbrickUP 1 1 2 3 4 5 6 7 8 1 2.2e6 1.0 1.0 1.0 1.0 0.6 1.0e-5 0.0 0.0 0.0

recorder Node -file disp.out -time -node 5 -dof 1 3 disp
recorder Element -file stress.out -time -ele 1 stress
recorder Element -file strain.out -time -ele 1 strain

updateMaterialStage -material 1 -stage 0
timeSeries Path 1 -dt 1 -values {0 0.25 0.5 0.75 1 0.9 0.8 0.7 0.6 0.7 0.8 0.9 1 1.1 1.2 1.1 1 0.9 0.8 0.7 0.8} -useLast
pattern Plain 1 1 {
    sp 5 1 0.0009
    sp 5 3 -0.0015
    sp 6 1 0.0009
    sp 6 3 -0.0015
    sp 7 1 0.0009
    sp 7 3 -0.0015
    sp 8 1 0.0009
    sp 8 3 -0.0015
}
constraints Penalty 1e14 1e14
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 120
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 4] != 0} {error "confinement failed"}
updateMaterialStage -material 1 -stage 1
setParameter -value 123 -ele 1 ShearModulus 1
if {[analyze 16] != 0} {error "cycling failed"}
wipe
