wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

damageModel NormalizedPeak 1 .12 -.14 deformation
damageModel ParkAng 2 .24 .06 80
damageModel HystereticEnergy 4 150 .8
uniaxialMaterial Bilinear 11 1000 10 -9 .04 -.12 .032 -.028 1 .2 0 0 0
uniaxialMaterial Bilinear 12 1200 12 -13 .05 -.18 .036 -.04 0 .18 1 2 1
uniaxialMaterial Bilinear 13 900 11 -10 .04 -.12 .034 -.029 1 .22 4 1 1
uniaxialMaterial Elastic 14 25000

element truss 11 1 2 1.0 11
element truss 12 1 2 1.0 12
element truss 13 1 2 1.0 13
element truss 14 1 2 1.0 14
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
foreach ele {11 12 13} {
    recorder Element -precision 16 -file force_$ele.out -ele $ele force
    recorder Element -precision 16 -file stress_$ele.out -ele $ele material stress
    recorder Element -precision 16 -file tangent_$ele.out -ele $ele material stiffness
}

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 50 0
algorithm Newton
integrator DisplacementControl 2 1 0.001
analysis Static

foreach {du nsteps} {
     .001 49
    -.0013 76
     .0015 82
    -.001 109
     .002 45
} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $nsteps] != 0} {
        error "Bilinear cycling failed"
    }
}
