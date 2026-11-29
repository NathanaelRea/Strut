# A large first shear update fails locally. Smaller trial updates fit the local iteration cap.
foreach mode {load displacement transient} {
    wipe
    model basic -ndm 2 -ndf 3
    node 1 0 0
    if {$mode eq "transient"} {
        node 2 0 0.4 -mass 1 1 0
    } else {
        node 2 0 0.4
    }
    fix 1 1 1 1
    fix 2 0 0 1
    uniaxialMaterial Elastic 1 20000
    uniaxialMaterial Elastic 2 3000
    frictionModel Coulomb 1 0.055
    element flatSliderBearing 1 1 2 1 1200 -P 1 -Mz 2 -iter 2 0.15

    recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 disp
    recorder Element -precision 16 -file force.out -ele 1 force
    recorder Element -precision 16 -file basicForce.out -ele 1 basicForce

    timeSeries Linear 1
    pattern Plain 1 1 {load 2 0 -300 0}
    constraints Plain
    numberer Plain
    system BandGeneral
    test NormDispIncr 1e-11 30 0
    algorithm Newton
    integrator LoadControl 0.2
    analysis Static
    if {[analyze 5] != 0} {error "bearing preload failed"}
    loadConst -time 0

    timeSeries Linear 2
    pattern Plain 2 2 {load 2 1 0 0}
    if {$mode eq "load"} {
        integrator LoadControl 1
        set status [analyze 1]
        set expected -3
    } elseif {$mode eq "displacement"} {
        integrator DisplacementControl 2 1 0.001
        set status [analyze 1]
        set expected -2
    } else {
        wipeAnalysis
        constraints Plain
        numberer Plain
        system BandGeneral
        test NormDispIncr 1e-11 30 0
        algorithm Newton
        integrator Newmark 0.5 0.25
        analysis Transient
        set status [analyze 1 1]
        set expected -3
    }
    if {$status != $expected} {error "expected $mode failure ($expected), got $status"}
    if {[getTime] != 0} {error "failed bearing step advanced domain time"}

    if {$mode eq "load"} {
        integrator LoadControl 0.05
    } elseif {$mode eq "displacement"} {
        integrator DisplacementControl 2 1 0.00005
    }
    if {$mode eq "transient"} {
        set status [analyze 20 0.05]
    } else {
        set status [analyze 20]
    }
    if {$status != 0} {error "$mode bearing retry failed"}
}
