# FixedNumIter exposes the effective damping matrix through the first
# correction even though the default hinge adds no damping to its residual.
foreach doRayleigh {0 1} {
    wipe
    model BasicBuilder -ndm 1 -ndf 1
    node 1 0.0
    node 2 0.0
    fix 1 1
    mass 2 1.0

    uniaxialMaterial ModIMKPeakOriented 1 15000.0 0.01 0.02 17.0 -14.0 0.3 0.4 0.5 0.6 1.0 1.0 1.0 1.0 0.04 0.05 0.06 0.07 0.2 0.25 0.3 0.3 1.0 1.0
    element zeroLength 1 1 2 -mat 1 -dir 1 -doRayleigh $doRayleigh

    constraints Plain
    numberer Plain
    system FullGeneral
    test NormUnbalance 1.0e-10 20
    algorithm Newton
    timeSeries Linear 1
    pattern Plain 1 1 { load 2 5.0 }
    integrator LoadControl 1.0
    analysis Static
    if {[analyze 1] != 0} { error "preload failed" }
    set u0 [nodeDisp 2 1]
    loadConst -time 0.0

    rayleigh 0.0 0.02 0.0 0.0
    timeSeries Path 2 -dt 0.02 -values {0.0 1.0 1.0 0.0}
    pattern Plain 2 2 { load 2 1.0 }

    recorder Node -file disp_$doRayleigh.out -time -precision 17 -node 2 -dof 1 disp
    recorder Node -file vel_$doRayleigh.out -time -precision 17 -node 2 -dof 1 vel
    recorder Node -file accel_$doRayleigh.out -time -precision 17 -node 2 -dof 1 accel
    wipeAnalysis
    constraints Plain
    numberer Plain
    system FullGeneral
    test FixedNumIter 1
    algorithm Newton
    integrator Newmark 0.5 0.25
    analysis Transient
    if {[analyze 2 0.02] != 0} { error "transient failed" }
    # The first correction sees zero velocity. Before the second solve the
    # Newmark predictors are v = -100*du and a = -30000*du.
    set k 15000.0
    set cEffective [expr {$doRayleigh ? 300.0 : $k}]
    set cResidual [expr {$doRayleigh ? 300.0 : 0.0}]
    set effective [expr {$k + 10000.0 + 100.0 * $cEffective}]
    set du [expr {1.0 / $effective}]
    set secondDu [expr {(1.0 + (30000.0 - $k + 100.0 * $cResidual) * $du) / $effective}]
    set expected [expr {$u0 + $du + $secondDu}]
    if {abs([nodeDisp 2 1] - $expected) > 1.0e-12} {
        error "unexpected displacement for -doRayleigh $doRayleigh"
    }
}
wipe
