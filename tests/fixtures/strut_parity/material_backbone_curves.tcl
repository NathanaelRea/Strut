wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial Elastic 99 25
hystereticBackbone Bilinear 1 .006 7 .018 8
uniaxialMaterial Backbone 1 1 1.058823529
element truss 1 1 2 1.0 1
hystereticBackbone Trilinear 2 .006 7 .018 8 .029 5
uniaxialMaterial Backbone 2 2 1.117647059
element truss 2 1 2 1.0 2
hystereticBackbone Multilinear 3 .004 3 .008 5 .017 6 .024 4
uniaxialMaterial Backbone 3 3 1.176470588
element truss 3 1 2 1.0 3
hystereticBackbone Arctangent 4 1200 8
uniaxialMaterial Backbone 4 4 1.235294118
element truss 4 1 2 1.0 4
hystereticBackbone Arctangent 5 7 .013 .7
uniaxialMaterial Backbone 5 5 1.294117647
element truss 5 1 2 1.0 5
hystereticBackbone Raynor 6 1200 7 14 .012 .03 1.5 25
uniaxialMaterial Backbone 6 6 1.352941176
element truss 6 1 2 1.0 6
hystereticBackbone Mander 7 -9 -.016 -1200
uniaxialMaterial Backbone 7 7 1.411764706
element truss 7 1 2 1.0 7
hystereticBackbone WeakRock 8 2200 5 .003
uniaxialMaterial Backbone 8 8 1.470588235
element truss 8 1 2 1.0 8
hystereticBackbone VuggyLimestone 9 12 2.2
uniaxialMaterial Backbone 9 9 1.529411765
element truss 9 1 2 1.0 9
hystereticBackbone ReeseSoftClay 10 5 .002 3 0 0
uniaxialMaterial Backbone 10 10 1.588235294
element truss 10 1 2 1.0 10
hystereticBackbone ReeseSand 11 2100 .009 4.5 .032 6.1
uniaxialMaterial Backbone 11 11 1.647058824
element truss 11 1 2 1.0 11
hystereticBackbone ReeseStiffClayAboveWS 12 5.1 .0018 .23
uniaxialMaterial Backbone 12 12 1.705882353
element truss 12 1 2 1.0 12
hystereticBackbone ReeseStiffClayBelowWS 13 2400 .0021 .64 5.3
uniaxialMaterial Backbone 13 13 1.764705882
element truss 13 1 2 1.0 13
hystereticBackbone CementedSoil 14 4.2 6.2 2020 1.1 .76
uniaxialMaterial Backbone 14 14 1.823529412
element truss 14 1 2 1.0 14
hystereticBackbone LiquefiedSand 15 4 .7 1 .2
uniaxialMaterial Backbone 15 15 1.882352941
element truss 15 1 2 1.0 15
element truss 99 1 2 1.0 99
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 force
recorder Element -precision 16 -file stress.out -ele 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 material stress

recorder Element -precision 16 -file tangent.out -ele 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 material tangent
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40 0
algorithm Newton
integrator DisplacementControl 2 1 0.003
analysis Static

# Offset the cycle so solver roundoff at a piecewise corner cannot select the
# opposite one-sided tangent. The material tester exercises the exact breakpoints.
integrator DisplacementControl 2 1 0.00019
analyze 1
foreach {du nsteps} {
     0.003 14
    -0.003 30
     0.003 26
    -0.003 19
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
