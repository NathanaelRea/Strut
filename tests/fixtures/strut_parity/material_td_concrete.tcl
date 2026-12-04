wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1

uniaxialMaterial TDConcrete 1 -35 3 30000 0.4 7 -0.0005 35 28 2.0 0.6 10 0
uniaxialMaterial TDConcreteEXP 2 -35 3 30000 0.4 7 -0.0005 35 28 2.0 24000 0.6 10 0
uniaxialMaterial TDConcreteNL 3 -35 -7 -0.006 3 30000 0.4 7 -0.0005 35 28 2.0 0.6 10 0
uniaxialMaterial TDConcreteMC10 4 -35 3 30000 31000 0.4 7 -0.0001 1 -0.0004 50 0.2 1 1.5 25 0 0.5
uniaxialMaterial TDConcreteMC10NL 5 -35 -7 -0.006 3 30000 31000 0.4 7 -0.0001 1 -0.0004 50 0.2 1 1.5 25 0 0.5
uniaxialMaterial Elastic 6 30000
foreach tag {1 2 3 4 5 6} {
    element truss $tag 1 2 1.0 $tag
}
recorder Node -time -precision 16 -file disp.out -node 2 -dof 1 disp
foreach tag {1 2 3 4 5} {
    recorder Element -precision 16 -file force_$tag.out -ele $tag force
    recorder Element -precision 16 -file tangent_$tag.out -ele $tag material CreepStressStrainTangent
}
timeSeries Constant 1
pattern Plain 1 1 {
    load 2 -70 0
}
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1.0e-10 20
algorithm Newton
integrator LoadControl 1
analysis Static
setTime 27
setCreep 0
analyze 1
integrator LoadControl 7
setCreep 1
analyze 3
setCreep 0
analyze 1
setCreep 1
analyze 3
