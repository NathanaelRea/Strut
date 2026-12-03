wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial Steel01 1 60 29000 .01
uniaxialMaterial DuctileFracture 2 1 -c_mono 25 -c_cycl 45 -c_symm 1.2 -esu .012 -k1 1.8 -k2 3 -db .625 -b1 .0003 -b2 .4 -c_dete .7 -FImax .7
uniaxialMaterial DuctileFracture 3 1 -c_mono 10 -c_cycl 10 -c_symm 1 -minStrain -.0211 -maxStrain .0251
uniaxialMaterial Elastic 4 100000
element truss 1 1 2 1.0 2
element truss 2 1 2 1.0 3
element truss 3 1 2 1.0 4

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
foreach ele {1 2} {
    foreach quantity {stress tangent damage failure vgm mvc} {
        recorder Element -precision 16 -file ${quantity}_${ele}.out -ele $ele material $quantity
    }
}

timeSeries Linear 1
pattern Plain 1 1 {
    # Keep the reference load larger than the residual from a fracture commit.
    load 2 1000.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-11 30 0
algorithm Newton
integrator DisplacementControl 2 1 0.0005
analysis Static

foreach {du nsteps} {
     0.0005 30
    -0.0005 76
     0.0005 106
    -0.001 45
     0.001 15
} {
    integrator DisplacementControl 2 1 $du
    if {[analyze $nsteps] != 0} {
        error "DuctileFracture cycling failed"
    }
}
