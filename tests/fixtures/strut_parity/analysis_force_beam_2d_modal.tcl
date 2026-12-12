proc checkForceBeamModal {options} {
    wipe
    model basic -ndm 2 -ndf 3
    node 1 0 0
    node 2 0 120
    fix 1 1 1 1
    mass 2 1 1 1
    uniaxialMaterial Concrete02 1 -4 -0.002 -0.5 -0.006 0.1 0.35 200
    uniaxialMaterial Steel02 2 60 29000 0.01 18 0.925 0.15
    section Fiber 1 {
        patch rect 1 8 1 -8 -5 8 5
        fiber -7 0 1 2
        fiber 7 0 1 2
    }
    geomTransf PDelta 1
    element forceBeamColumn 1 1 2 1 Lobatto 1 5 {*}$options
    timeSeries Linear 1
    pattern Plain 1 1 {
        load 2 0 -80 0
        eleLoad -ele 1 -type -beamUniform 0.04
    }
    constraints Plain
    numberer Plain
    system BandGeneral
    # A nonzero compatibility residual makes an extra update observable.
    test FixedNumIter 1
    algorithm Newton
    integrator LoadControl 1.0
    analysis Static
    if {[analyze 1] != 0} {error "gravity failed"}
    loadConst -time 0
    set before [eleResponse 1 section 1 force]
    eigen -fullGenLapack 3
    if {[eleResponse 1 section 1 force] ne $before} {
        error "eigen changed the accepted force-beam section force"
    }
}

checkForceBeamModal {}
checkForceBeamModal {-iter 10 1.0e-3}
