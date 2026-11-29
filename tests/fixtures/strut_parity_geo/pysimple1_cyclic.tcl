# PySimple1 cyclic test in zeroLength for both soilType=1 (soft clay) and soilType=2 (sand).
wipe
model BasicBuilder -ndm 2 -ndf 2

# Independent spring 1: PySimple1 soilType=1 (clay) with drag Cd=0.2
node 1 0.0 0.0
node 2 0.0 0.0
fix 1 1 1
fix 2 0 1

# Independent spring 2: PySimple1 soilType=2 (sand) with drag Cd=0.15
node 3 1.0 0.0
node 4 1.0 0.0
fix 3 1 1
fix 4 0 1
equalDOF 2 4 1

uniaxialMaterial PySimple1 1 1 100.0 0.01 0.2 0.0
uniaxialMaterial PySimple1 2 2 220.0 0.008 0.15 0.0

element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 3 4 -mat 2 -dir 1

recorder Node -file disp.out -time -node 2 4 -dof 1 disp
recorder Element -file force_clay.out -time -ele 1 force
recorder Element -file def_clay.out -time -ele 1 deformation
recorder Element -file force_sand.out -time -ele 2 force
recorder Element -file def_sand.out -time -ele 2 deformation

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 30
algorithm Newton
# Cyclic loading exercising yielding, unloading, gapping/drag, and reversal
integrator DisplacementControl 2 1 0.002
analysis Static
analyze 20
integrator DisplacementControl 2 1 -0.002
analyze 45
integrator DisplacementControl 2 1 0.002
analyze 55
integrator DisplacementControl 2 1 -0.002
analyze 30
wipe
