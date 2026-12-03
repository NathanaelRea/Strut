# QzSimple2 cyclic test in zeroLength for both qzType=1 (clay) and qzType=2 (sand).
wipe
model BasicBuilder -ndm 2 -ndf 2

# Independent spring 1: QzSimple2 qzType=1 (clay) with suction=0.05
node 1 0.0 0.0
node 2 0.0 0.0
fix 1 1 1
fix 2 0 1

# Independent spring 2: QzSimple2 qzType=2 (sand) with suction=0.08
node 3 1.0 0.0
node 4 1.0 0.0
fix 3 1 1
fix 4 0 1
equalDOF 2 4 1

uniaxialMaterial QzSimple2 1 1 500.0 0.020 0.05 0.0
uniaxialMaterial QzSimple2 2 2 800.0 0.025 0.08 0.0

element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 3 4 -mat 2 -dir 1

recorder Node -precision 16 -file disp.out -time -node 2 4 -dof 1 disp
recorder Element -precision 16 -file force_clay.out -time -ele 1 force
recorder Element -precision 16 -file def_clay.out -time -ele 1 deformation
recorder Element -precision 16 -file force_sand.out -time -ele 2 force
recorder Element -precision 16 -file def_sand.out -time -ele 2 deformation

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 30
algorithm Newton
# Compression -> unloading -> uplift/suction -> re-compression
integrator DisplacementControl 2 1 0.005
analysis Static
analyze 25
integrator DisplacementControl 2 1 -0.005
analyze 35
integrator DisplacementControl 2 1 0.005
analyze 45
integrator DisplacementControl 2 1 -0.005
analyze 35
wipe
