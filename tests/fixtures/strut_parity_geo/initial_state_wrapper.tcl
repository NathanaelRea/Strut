# 2-element PlaneStrain quad column with InitialStateAnalysisWrapper around PDMY02:
# InitialStateAnalysis on (elastic gravity + switch to plastic) -> InitialStateAnalysis off -> cyclic lateral load.
wipe
model BasicBuilder -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
node 3 0.0 1.0
node 4 1.0 1.0
node 5 0.0 2.0
node 6 1.0 2.0

fix 1 1 1
fix 2 1 1
equalDOF 3 4 1 2
equalDOF 5 6 1 2

# Base PDMY02 sand wrapped in InitialStateAnalysisWrapper
nDMaterial PressureDependMultiYield02 10 2 1.8 90000.0 220000.0 32.0 0.1 101.0 0.5 26.0 0.067 0.23 0.06 0.27 20 5.0 3.0 1.0 0.0 0.77 0.9 0.02 0.7 101.0
nDMaterial InitialStateAnalysisWrapper 1 10 2

element quad 1 1 2 4 3 1.0 PlaneStrain 1 0.0 0.0 0.0 -18.0
element quad 2 3 4 6 5 1.0 PlaneStrain 1 0.0 0.0 0.0 -18.0

recorder Node -file disp.out -time -node 3 5 -dof 1 2 disp
recorder Element -file stress_e1_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_e1_gp1.out -time -ele 1 material 1 strain
recorder Element -file stress_e2_gp1.out -time -ele 2 material 1 stress
recorder Element -file strain_e2_gp1.out -time -ele 2 material 1 strain

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 50
algorithm KrylovNewton
integrator LoadControl 0.25
analysis Static

# Stage 1: InitialStateAnalysis on, elastic gravity + overburden
InitialStateAnalysis on
remove parameter 0
updateMaterialStage -material 1 -stage 0
timeSeries Linear 1
pattern Plain 1 1 {
    load 5 0.0 -40.0
    load 6 0.0 -40.0
}
analyze 4
loadConst -time 0.0

# Stage 2: Switch wrapped PDMY02 to plastic stage, then turn InitialStateAnalysis off
updateMaterialStage -material 1 -stage 1
InitialStateAnalysis off
remove parameter 0

# Stage 3: Cyclic lateral displacement after reset
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 1.0 0.0
}
integrator DisplacementControl 5 1 0.0005
analyze 16
integrator DisplacementControl 5 1 -0.0005
analyze 32
integrator DisplacementControl 5 1 0.0005
analyze 32
wipe
