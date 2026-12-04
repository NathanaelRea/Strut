wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

uniaxialMaterial HystereticSM 1 -posEnv 10 .007 14 .02 13 .04 7 .08 -negEnv -8 -.006 -12 -.022 -9 -.045 -5 -.085 -pinch 0.46 0.31 -damage 0.017 0.012 -beta 0.17 -degEnv 0 0 -rotY 0.002 -0.0015 -defoLimitStates .01 -.02 .05 -forceLimitStates 10 -12
element truss 1 1 2 1.0 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file stress.out -ele 1 material stress

foreach name {MUy MU1 defoPlastic thetaP defoDCR defoLimitStates defoLimitStatesDCR defoLimitStatesDCRMax defoLimitStatesDCRMaxAbs forceLimitStates forceLimitStatesDCR AllData} {recorder Element -precision 16 -file $name.out -ele 1 material $name}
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

foreach {du nsteps} {
     0.003 14
    -0.003 30
     0.003 26
    -0.003 19
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
