wipe
model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial ConcreteZBH_original 1 -30 -0.002 30000 200000 400 0.12 80 78.5 230000 0.014 0.15 400 360 1256 1 1 1 2
uniaxialMaterial ConcreteZBH_smoothed 2 -30 -0.002 30000 200000 400 0.12 80 78.5 230000 0.014 0.15 400 360 1256 1 1 1 2
uniaxialMaterial ConcreteZBH_fitted 3 -30 -0.002 30000 -41 -0.006 1.3 2 -0.5 0.3 0.2 0.15 0.5 1.2 0.3 0.2 1 4 1.55 7 1.2
uniaxialMaterial Elastic 4 140000
foreach tag {1 2 3 4} {
    element truss $tag 1 2 1.0 $tag
}
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
foreach tag {1 2 3} {
    recorder Element -precision 16 -file force_$tag.out -ele $tag force
    recorder Element -precision 16 -file stress_$tag.out -ele $tag material stress
    recorder Element -precision 16 -file tangent_$tag.out -ele $tag material tangent
}
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40
algorithm Newton
integrator DisplacementControl 2 1 -0.001
analysis Static

set previous 0.0
foreach target {-0.001 -0.0025 -0.0055 -0.011 -0.009 -0.007 -0.0115 0.002 -0.003 -0.020 -0.025 -0.030 -0.042 -0.060 -0.058 -0.052 -0.057 -0.062 -0.010 0.003 -0.005 -0.063} {
    integrator DisplacementControl 2 1 [expr {$target - $previous}]
    if {[analyze 1] != 0} {
        error "displacement target $target failed"
    }
    set previous $target
}
