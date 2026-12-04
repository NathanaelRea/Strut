# Single 3D stdBrick with DruckerPragerThermal (non-associative + isotropic/kinematic hardening):
# Stage 1: vertical confinement; Stage 2: cyclic horizontal shear under displacement control.
wipe
model BasicBuilder -ndm 3 -ndf 3

node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
node 3 1.0 1.0 0.0
node 4 0.0 1.0 0.0
node 5 0.0 0.0 1.0
node 6 1.0 0.0 1.0
node 7 1.0 1.0 1.0
node 8 0.0 1.0 1.0

fix 1 1 1 1
fix 2 1 1 1
fix 3 1 1 1
fix 4 1 1 1
equalDOF 5 6 1 2 3
equalDOF 5 7 1 2 3
equalDOF 5 8 1 2 3

# DruckerPragerThermal: K G sigY rho rhoBar Kinf Ko delta1 delta2 H theta density atm
nDMaterial DruckerPragerThermal 1 30000.0 12000.0 5.0 0.35 0.20 10.0 2.0 5.0 0.0 500.0 0.5 1.8 101.0
element stdBrick 1 1 2 3 4 5 6 7 8 1 0.0 0.0 -18.0

recorder Node -file disp.out -time -node 5 -dof 1 2 3 disp
recorder Element -file stress_gp1.out -time -ele 1 material 1 stress
recorder Element -file strain_gp1.out -time -ele 1 material 1 strain
recorder Element -file state_gp1.out -time -ele 1 material 1 state

# Stage 1: Vertical overburden confinement
timeSeries Linear 1
pattern Plain 1 1 {
    load 5 0.0 0.0 -25.0
    load 6 0.0 0.0 -25.0
    load 7 0.0 0.0 -25.0
    load 8 0.0 0.0 -25.0
}

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 30
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 4] != 0} {error "confinement analysis failed"}
loadConst -time 0.0

# Stage 2: Cyclic shear in X under displacement control
timeSeries Linear 2
pattern Plain 2 2 {
    load 5 1.0 0.0 0.0
}

integrator DisplacementControl 5 1 0.0005
if {[analyze 20] != 0} {error "initial shear analysis failed"}
integrator DisplacementControl 5 1 -0.0005
if {[analyze 40] != 0} {error "reverse shear analysis failed"}
integrator DisplacementControl 5 1 0.0005
if {[analyze 40] != 0} {error "reload analysis failed"}
wipe
