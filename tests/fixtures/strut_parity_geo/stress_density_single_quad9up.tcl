# stressDensity in a single quad9up with cyclic shear after confinement.
wipe
model BasicBuilder -ndm 2 -ndf 3

node 1 0.0 0.0
node 2 1.0 0.0
node 3 1.0 1.0
node 4 0.0 1.0

fix 1 1 1 1
fix 2 1 1 1
fix 3 0 0 1
fix 4 0 0 1

model BasicBuilder -ndm 2 -ndf 2
node 5 0.5 0.0
node 6 1.0 0.5
node 7 0.5 1.0
node 8 0.0 0.5
node 9 0.5 0.5
fix 5 1 1
nDMaterial stressDensity 1 1.8 0.8 250.0 0.6 0.1 0.58 0.023 230.0 65.0 79.0 16.0 4.0 0.22 0.0 0.0055 0.607 98.1
element 9_4_QuadUP 1 1 2 3 4 5 6 7 8 9 1.0 1 2.0e5 1.0 1.0e-3 1.0e-3 0.0 -10.0

recorder Node -file disp.out -time -node 3 4 -dof 1 2 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

# Impose vertical confinement in the elastic stage.
updateMaterialStage -material 1 -stage 0
timeSeries Linear 1
pattern Plain 1 1 {
    sp 3 2 -0.0015
    sp 3 1 0.0
    sp 4 2 -0.0015
    sp 4 1 0.0
    sp 6 1 0.0
    sp 6 2 -0.00075
    sp 7 1 0.0
    sp 7 2 -0.0015
    sp 8 1 0.0
    sp 8 2 -0.00075
    sp 9 1 0.0
    sp 9 2 -0.00075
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
setParameter -value 0.12 -ele 1 poissonRatio 1
remove loadPattern 1
setTime 0
timeSeries Path 2 -dt 1 -values {1 1 0.95 0.90 0.95 1 1.05 1.10 1.05 1} -useLast
pattern Plain 2 2 {
    sp 3 2 -0.0015
    sp 3 1 8e-05
    sp 4 2 -0.0015
    sp 4 1 8e-05
    sp 6 1 4e-05
    sp 6 2 -0.00075
    sp 7 1 8e-05
    sp 7 2 -0.0015
    sp 8 1 4e-05
    sp 8 2 -0.00075
    sp 9 1 4e-05
    sp 9 2 -0.00075
}
integrator LoadControl 1
if {[analyze 9] != 0} {error "cycling failed"}
remove loadPattern 2
setTime 0
timeSeries Path 3 -dt 1 -values {1 1 0.95 0.90 0.95 1 1.05 1.10 1.05 1} -useLast
pattern Plain 3 3 {
    sp 3 2 -0.0015
    sp 3 1 -8e-05
    sp 4 2 -0.0015
    sp 4 1 -8e-05
    sp 6 1 -4e-05
    sp 6 2 -0.00075
    sp 7 1 -8e-05
    sp 7 2 -0.0015
    sp 8 1 -4e-05
    sp 8 2 -0.00075
    sp 9 1 -4e-05
    sp 9 2 -0.00075
}
integrator LoadControl 1
if {[analyze 9] != 0} {error "cycling failed"}
remove loadPattern 3
setTime 0
timeSeries Path 4 -dt 1 -values {1 1 0.95 0.90 0.95 1 1.05 1.10 1.05 1} -useLast
pattern Plain 4 4 {
    sp 3 2 -0.0015
    sp 3 1 8e-05
    sp 4 2 -0.0015
    sp 4 1 8e-05
    sp 6 1 4e-05
    sp 6 2 -0.00075
    sp 7 1 8e-05
    sp 7 2 -0.0015
    sp 8 1 4e-05
    sp 8 2 -0.00075
    sp 9 1 4e-05
    sp 9 2 -0.00075
}
integrator LoadControl 1
if {[analyze 9] != 0} {error "cycling failed"}
wipe
