# A lumped isolated floor with five parallel interfaces, one per friction model.
wipe
model basic -ndm 2 -ndf 3
node 1 0.0 0.0
node 2 0.0 0.4 -mass 10.0 8.0 0.5
node 3 0.0 0.4
fix 1 1 1 1
fix 3 1 1 1

uniaxialMaterial Elastic 1 20000.0
uniaxialMaterial Elastic 2 2800.0
uniaxialMaterial Elastic 3 100.0
frictionModel Coulomb 1 0.055
frictionModel VelDependent 2 0.03 0.10 6.0
frictionModel VelPressureDep 3 0.035 0.12 0.07 0.045 0.0002 8.0
frictionModel VelNormalFrcDep 4 0.06 0.9 0.18 0.9 6.0 0.004 0.0 2.0
frictionModel VelDepMultiLinear 5 -vel 0.0 0.08 0.3 1.5 -frn 0.025 0.07 0.08 0.095

element flatSliderBearing 1 1 2 1 1200.0 -P 1 -Mz 2 -shearDist 0.25 -mass 0.2 -doRayleigh
foreach tag {2 3 4 5} {
    element flatSliderBearing $tag 1 2 $tag 1200.0 -P 1 -Mz 2 -shearDist 0.25 -mass 0.2
}
element zeroLength 6 3 2 -mat 3 -dir 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Node -precision 16 -file vel.out -node 2 -dof 1 2 3 vel
recorder Element -precision 16 -file force.out -ele 1 2 3 4 5 force
recorder Element -precision 16 -file localForce.out -ele 1 2 3 4 5 localForce
recorder Element -precision 16 -file basicForce.out -ele 1 2 3 4 5 basicForce
recorder Element -precision 16 -file basicDisplacement.out -ele 1 2 3 4 5 basicDisplacement

timeSeries Linear 1
pattern Plain 1 1 {load 2 0.0 -500.0 0.0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 60 0
algorithm Newton
integrator LoadControl 0.2
analysis Static
if {[analyze 5] != 0} {
    error "bearing preload failed"
}
loadConst -time 0.0

wipeAnalysis
timeSeries Path 2 -dt 0.06 -values {0 6 12 13 9 1 -8 -14 -11 -3 4 11 15 9 0 -8 -14 -10 -2 0 0}
pattern UniformExcitation 2 1 -accel 2
rayleigh 0.08 0.0001 0.0 0.0
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 50 0
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 60 0.02] != 0} {
    error "isolated floor transient failed"
}
