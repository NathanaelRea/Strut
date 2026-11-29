# Drive the two supports with different displacement histories.
foreach {name system method} {
    HHT BandGeneral {HHT 0.8 0.7 0.3025}
    GeneralizedAlpha UmfPack {GeneralizedAlpha 0.9 0.8 0.3 0.6}
    TRBDF2 SparseGeneral {TRBDF2}
    BackwardEuler BandGeneral {BackwardEuler}
    Houbolt BandGeneral {Houbolt}
    WilsonTheta BandGeneral {WilsonTheta 1.4}
    Collocation BandGeneral {Collocation 1.1 0.32 0.6}
    NewmarkD BandGeneral {Newmark 0.5 0.25 -form D}
    NewmarkV BandGeneral {Newmark 0.5 0.25 -form V}
    NewmarkA BandGeneral {Newmark 0.5 0.25 -form A}
} {
    wipe
    model BasicBuilder -ndm 2 -ndf 2
    node 1 0.0 0.0
    node 2 0.0 0.0
    node 3 0.0 0.0
    node 4 0.0 0.0
    foreach node {1 2 3 4} {
        fix $node 0 1
        mass $node 2.0 0.0
    }
    uniaxialMaterial Steel01 1 0.8 40.0 0.05
    element zeroLength 1 1 2 -mat 1 -dir 1 -doRayleigh 1
    element zeroLength 2 2 3 -mat 1 -dir 1 -doRayleigh 1
    element zeroLength 3 3 4 -mat 1 -dir 1 -doRayleigh 1
    rayleigh 0.14 0.001 0.002 0.003

    timeSeries Trig 1 0.0 2.0 0.31 -factor 0.08
    timeSeries Trig 2 0.0 2.0 0.47 -shift 0.1 -factor 0.07
    pattern MultipleSupport 1 {
        groundMotion 1 Plain -disp 1
        groundMotion 2 Plain -disp 2
        imposedSupportMotion 1 1 1
        imposedSupportMotion 4 1 2
    }
    recorder Node -precision 16 -time -file ${name}_disp.out -node 1 2 3 4 -dof 1 disp
    recorder Node -precision 16 -time -file ${name}_vel.out -node 1 2 3 4 -dof 1 vel
    recorder Node -precision 16 -time -file ${name}_accel.out -node 1 2 3 4 -dof 1 accel
    recorder Element -precision 16 -time -file ${name}_force.out -ele 1 2 3 force

    constraints Penalty 1200.0 1200.0
    numberer Plain
    system $system
    test NormDispIncr 1.0e-12 50
    if {$name eq "NewmarkV" || $name eq "NewmarkA"} {
        # Penalty tangents are unscaled for the velocity and acceleration forms.
        algorithm Linear
    } else {
        algorithm Newton
    }
    integrator {*}$method
    analysis Transient
    if {[analyze 180 0.005] != 0} {
        error "$method failed under multiple-support excitation"
    }
}
