# Drive the two supports with different displacement histories.
foreach {system method} {
    BandGeneral {CentralDifference}
    Diagonal {ExplicitDifference}
    SparseGeneral {NewmarkExplicit 0.6}
    UmfPack {HHTExplicit 0.85}
    FullGeneral {KRAlphaExplicit 0.65}
    BandGeneral {AlphaOS 0.85}
    UmfPack {AlphaOSGeneralized 0.65}
} {
    wipe
    set name [lindex $method 0]
    model BasicBuilder -ndm 2 -ndf 2
    node 1 0.0 0.0
    node 2 0.0 0.0
    node 3 0.0 0.0
    node 4 0.0 0.0
    foreach node {1 2 3 4} {
        fix $node 0 1
        # A massless DOF with only a penalty term makes KRAlphaExplicit's effective mass singular.
        mass $node 2.0 2.0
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
    algorithm Linear
    integrator {*}$method
    analysis Transient
    if {[analyze 180 0.005] != 0} {
        error "$method failed under multiple-support excitation"
    }
}
