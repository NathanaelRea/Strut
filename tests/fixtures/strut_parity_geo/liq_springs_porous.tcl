wipe
model BasicBuilder -ndm 2 -ndf 2

for {set row 0} {$row <= 2} {incr row} {
    set left [expr {2 * $row + 1}]
    node $left 0.0 $row
    node [expr {$left + 1}] 1.0 $row
}
fix 1 1 1
fix 2 1 1
fix 3 1 0
fix 4 1 0
fix 5 1 0
fix 6 1 0

nDMaterial PressureDependMultiYield02 1 2 1.8 6.0e4 1.60e5 31.0 0.1 101.0 0.5 26.0 0.087 0.0 0.06 0.27 20 5.0 3.0 1.0 0.0 0.85 0.9 0.02 0.7 101.0
nDMaterial FluidSolidPorous 2 2 1 2500.0
element quad 1 1 2 4 3 1.0 PlaneStrain 2 0.0 0.0 0.0 -17.65
element SSPquad 2 3 4 6 5 2 PlaneStrain 1.0 0.0 -9.81

node 11 3.0 0.0
node 12 3.0 0.0
fix 11 1 1
fix 12 0 0
mass 12 0.8 0.8
uniaxialMaterial PyLiq1 11 2 100.0 0.02 0.1 0.4 15.0 2 1
uniaxialMaterial TzLiq1 12 2 90.0 0.02 0.3 2 1
element zeroLength 3 11 12 -mat 11 12 -dir 1 2

recorder Node -precision 16 -file spring_disp.out -node 12 -dof 1 2 disp
recorder Element -precision 16 -file spring_force.out -ele 3 force
recorder Node -precision 16 -file soil_disp.out -node 3 5 -dof 2 disp

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 60 0
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 8 0.5

updateMaterialStage -material 2 -stage 1
updateMaterialStage -material 11 -stage 1
updateMaterialStage -material 12 -stage 1

timeSeries Path 1 -dt 0.06 -startTime 4.0 -values {0 1 -1 0.75 -0.9 0.4 0}
pattern Plain 1 1 {
    load 12 44.0 40.0
    load 5 0.0 3.0
    load 6 0.0 3.0
}
analyze 50 0.01
