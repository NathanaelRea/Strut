# Single drained 9_4_QuadUP with PM4Silt.
wipe
model BasicBuilder -ndm 2 -ndf 3

node 1 0.0 0.0
node 2 1.0 0.0
node 3 1.0 1.0
node 4 0.0 1.0

fix 1 1 1 1
fix 2 1 1 1
equalDOF 3 4 1 2
fix 3 0 0 1
fix 4 0 0 1

model BasicBuilder -ndm 2 -ndf 2
node 5 0.5 0.0
node 6 1.0 0.5
node 7 0.5 1.0
node 8 0.0 0.5
node 9 0.5 0.5
fix 5 1 1
equalDOF 6 8 1 2
equalDOF 3 7 1 2
nDMaterial PM4Silt 1 35.0 0.25 500.0 0.5 1.8
element 9_4_QuadUP 1 1 2 3 4 5 6 7 8 9 1.0 1 2.0e5 1.0 1.0e-3 1.0e-3 0.0 -10.0

recorder Node -file disp.out -time -node 3 4 -dof 1 2 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain

# Stage 1: Elastic gravity + 80% overburden confinement
updateMaterialStage -material 1 -stage 0
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 0.0 -40.0 0.0
    load 4 0.0 -40.0 0.0
}

constraints Penalty 1.0e15 1.0e15
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 150
algorithm KrylovNewton
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "analysis failed"}
loadConst -time 0.0

# Stage 2: Switch to plastic stage and apply remaining 20% confinement
updateMaterialStage -material 1 -stage 1
setParameter -value 0 -ele 1 FirstCall 1
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 0.0 -10.0 0.0
    load 4 0.0 -10.0 0.0
}
if {[analyze 4] != 0} {error "analysis failed"}
loadConst -time 0.0

# Cyclic loads below the peak strength.
timeSeries Path 3 -dt 1.0 -values {0.0 1.08 2.16 3.24 4.32 5.4 4.32 3.24 2.16 1.08 0.54 -1.08 -2.16 -3.24 -4.32 -5.4 -4.32 -3.24 -2.16 -1.08 0.54 1.08 2.16 3.24 4.32 5.4} -useLast
pattern Plain 3 3 {
    load 3 0.16666666666666667 0.0 0.0
    load 4 0.16666666666666667 0.0 0.0
    load 7 0.66666666666666667 0.0
}
integrator LoadControl 1.0
if {[analyze 25] != 0} {error "analysis failed"}
wipe
