# Continue OpenSees Example 5 after its gravity analysis.
# The source declares kip, inch, and second base units.
pattern Plain 202 Linear {
    load 21 20.0 0.0 0.0
    load 31 40.0 0.0 0.0
    load 41 60.0 0.0 0.0
}
test NormDispIncr 1.0e-8 40
algorithm Newton
foreach {increment count} {0.3 12 -0.3 24 0.3 36 -0.3 48 0.3 24} {
    integrator DisplacementControl 41 1 $increment
    if {[analyze $count] != 0} {
        error "Example 5 displacement cycle failed"
    }
}
