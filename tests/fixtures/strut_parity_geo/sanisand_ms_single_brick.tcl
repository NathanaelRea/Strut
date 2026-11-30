# Confined SAniSandMS brick with cyclic shear.
wipe
model BasicBuilder -ndm 3 -ndf 3

node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
node 3 1.0 1.0 0.0
node 4 0.0 1.0 0.0
node 5 0.0 0.0 1.0
node 6 1.0 0.0 1.0
node 7 1.0 1.0 1.0
node 8 0.0 1.0 1.0

fix 1 1 1 1
fix 2 1 1 1
fix 3 1 1 1
fix 4 1 1 1
fix 5 0 1 0
fix 6 0 1 0
fix 7 0 1 0
fix 8 0 1 0

nDMaterial SAniSandMS 1 125 0.05 0.8 1.25 0.712 0.019 0.934 0.7 100 0.01 7.05 0.968 1.1 0.704 3.5 0.0005 1.0 1.0 1.8
element stdBrick 1 1 2 3 4 5 6 7 8 1 0.0 0.0 -18.0

recorder Node -file disp.out -time -node 5 -dof 1 2 3 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

# Impose vertical confinement in the elastic stage.
updateMaterialStage -material 1 -stage 0
timeSeries Linear 1
pattern Plain 1 1 {
    sp 5 3 -0.0015
    sp 5 1 0.0
    sp 6 3 -0.0015
    sp 6 1 0.0
    sp 7 3 -0.0015
    sp 7 1 0.0
    sp 8 3 -0.0015
    sp 8 1 0.0
}
constraints Penalty 1e14 1e14
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-12 120
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "confinement failed"}
# Switch to plastic integration and reverse the shear direction twice.
updateMaterialStage -material 1 -stage 1
setParameter -value 123 -ele 1 ShearModulus 1
remove loadPattern 1
setTime 0
timeSeries Path 2 -dt 1 -values {1 1 0.95 0.90 0.95 1 1.05 1.10 1.05 1} -useLast
pattern Plain 2 2 {
    sp 5 3 -0.0015
    sp 5 1 7e-05
    sp 6 3 -0.0015
    sp 6 1 7e-05
    sp 7 3 -0.0015
    sp 7 1 7e-05
    sp 8 3 -0.0015
    sp 8 1 7e-05
}
integrator LoadControl 1
if {[analyze 9] != 0} {error "cycling failed"}
remove loadPattern 2
setTime 0
timeSeries Path 3 -dt 1 -values {1 1 0.95 0.90 0.95 1 1.05 1.10 1.05 1} -useLast
pattern Plain 3 3 {
    sp 5 3 -0.0015
    sp 5 1 -7e-05
    sp 6 3 -0.0015
    sp 6 1 -7e-05
    sp 7 3 -0.0015
    sp 7 1 -7e-05
    sp 8 3 -0.0015
    sp 8 1 -7e-05
}
integrator LoadControl 1
if {[analyze 9] != 0} {error "cycling failed"}
remove loadPattern 3
setTime 0
timeSeries Path 4 -dt 1 -values {1 1 0.95 0.90 0.95 1 1.05 1.10 1.05 1} -useLast
pattern Plain 4 4 {
    sp 5 3 -0.0015
    sp 5 1 7e-05
    sp 6 3 -0.0015
    sp 6 1 7e-05
    sp 7 3 -0.0015
    sp 7 1 7e-05
    sp 8 3 -0.0015
    sp 8 1 7e-05
}
integrator LoadControl 1
if {[analyze 9] != 0} {error "cycling failed"}
wipe
