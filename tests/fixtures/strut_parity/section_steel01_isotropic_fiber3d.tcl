# Biaxial steel section with isotropic and kinematic-only fiber materials.
wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
fix 1 1 1 1 1 1 1
uniaxialMaterial Steel01 1 32 10000 0.025 0.04 1.0 0.015 1.1
uniaxialMaterial Steel01 2 28 10000 0.03
section Fiber 1 -GJ 480 {
    patch rect 1 5 4 -0.35 -0.25 0.05 0.20
    patch rect 2 4 4 0.05 -0.25 0.35 0.20
}
geomTransf PDelta 1 0 0 1
element dispBeamColumn 1 1 2 1 Legendre 1 5
recorder Node -precision 16 -file disp.out -time -node 2 -dof 1 2 3 4 5 6 disp
recorder Element -precision 16 -file force.out -time -ele 1 force
recorder Element -precision 16 -file section_force.out -time -ele 1 section 1 force
recorder Element -precision 16 -file section_deformation.out -time -ele 1 section 1 deformation

timeSeries Linear 1
pattern Plain 1 1 {load 2 -0.85 0 0 0 0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 50
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
loadConst -time 0.0
timeSeries Linear 2
pattern Plain 2 2 {load 2 0 1 0.4 0.05 0 0}
foreach {increment steps} {0.002 16 -0.002 32 0.002 34} {
    integrator DisplacementControl 2 2 $increment
    analyze $steps
}
