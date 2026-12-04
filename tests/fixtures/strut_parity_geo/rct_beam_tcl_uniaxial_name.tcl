wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
fix 1 1 1 1
nDMaterial ElasticIsotropic 1 30000 0.2
nDMaterial ElasticIsotropic 2 20000 0.3
uniaxialMaterial Steel01 3 95 45000 0.02
section RCTBeamSectionUniMat2d 1 1 2 3 .54 .28 .48 .15 .0012 .001 .03 .035 2 3 3 5 3 5
geomTransf Linear 1
element dispBeamColumn 1 1 2 1 Lobatto 1 5
recorder Node -precision 16 -file tip.out -time -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file section.out -time -ele 1 section 1 force
recorder Element -precision 16 -file curvature.out -time -ele 1 section 1 deformation
timeSeries Linear 1
pattern Plain 1 1 {load 2 -0.2 1 0}
constraints Plain
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 40
algorithm Newton
integrator DisplacementControl 2 2 0.0005
analysis Static
analyze 30
integrator DisplacementControl 2 2 -0.0005
analyze 60
wipe
