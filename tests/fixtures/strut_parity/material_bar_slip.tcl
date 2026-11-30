wipe
model basic -ndm 2 -ndf 2

node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1

if {![info exists barSlipOptions]} {set barSlipOptions {strong column damage1 MPa}}
uniaxialMaterial BarSlip 1 30 400 200000 600 12000 19 450 4 300 450 {*}$barSlipOptions
element truss 1 1 2 1.0 1

recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file stress.out -ele 1 material stress

timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.0 0.0
}

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 40 0
algorithm Newton
integrator DisplacementControl 2 1 0.18
analysis Static

foreach {du nsteps} {
     0.18 14
    -0.18 30
     0.18 26
    -0.18 19
} {
    integrator DisplacementControl 2 1 $du
    analyze $nsteps
}
