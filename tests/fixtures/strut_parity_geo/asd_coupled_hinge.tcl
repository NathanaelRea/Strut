wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 0
fix 1 1 1 1 1 1 1
section ASDCoupledHinge3D 28 800 900 1000 11000 -initialFlexuralStiffness {600+abs(__N__)*2+__V__} {420+abs(__N__)*3-__M__*.1} -simpleStrengthDomain -90 82 13 8 -8 -thetaP {.047+0.0001*__Vy__} {.072+.00004*__N__} -thetaPC {.18+.001*abs(__Mz__)} {.15+.001*abs(__My__)} -hardening 1.045
element zeroLengthSection 6 1 2 28
# A parallel elastic spring continues to carry load through the descending bending branch.
uniaxialMaterial Elastic 201 400
element zeroLength 7 1 2 -mat 201 201 -dir 5 6
recorder Node -file disp.out -precision 16 -time -node 2 -dof 1 2 3 4 5 6 disp
recorder Element -file force.out -precision 16 -time -ele 6 force
recorder Element -file sec.out -precision 16 -time -ele 6 section 1 force
recorder Element -file strain.out -precision 16 -time -ele 6 section 1 deformation
timeSeries Linear 1
pattern Plain 1 1 {load 2 2.3 .35 -.12 .2 1.2 -.73}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 80
algorithm Newton
integrator LoadControl .5
analysis Static
foreach {increment steps} {.5 22 -.4 40 .6 18} {
    integrator LoadControl $increment
    if {[analyze $steps]} {error "coupled hinge analysis failed"}
}
