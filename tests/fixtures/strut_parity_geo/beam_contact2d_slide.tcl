# BeamContact2D + ContactMaterial2D: beam pressed onto a 2-quad elastic block and slid cyclically.
wipe

# Soil block nodes (ndm=2, ndf=2)
model BasicBuilder -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
node 3 2.0 0.0
node 4 0.0 1.0
node 5 1.0 1.0
node 6 2.0 1.0

fix 1 1 1
fix 2 1 1
fix 3 1 1

# Lagrange multiplier node for contact element (ndf=2)
node 201 1.0 1.0

# Beam nodes (ndm=2, ndf=3) at y = 1.1 (width = 0.2 -> radius = 0.1 -> initial gap = 0)
model BasicBuilder -ndm 2 -ndf 3
node 101 0.0 1.1
node 102 2.0 1.1
# Stabilizing anchor node for soft horizontal beam spring (ndf=3 to match node 101)
node 301 0.0 1.1
fix 301 1 1 1

# Prevent rigid rotation of the beam and tie vertical motion of beam ends
fix 101 0 0 1
fix 102 0 0 1
equalDOF 101 102 1 2

# Materials
nDMaterial ElasticIsotropic 1 50000.0 0.25 0.0
# ContactMaterial2D: tag mu G c t
nDMaterial ContactMaterial2D 2 0.25 10000.0 0.0 0.0
uniaxialMaterial Elastic 3 500.0

# Soil quad elements require active model ndf=2 in OpenSees
model BasicBuilder -ndm 2 -ndf 2
element quad 1 1 2 5 4 1.0 PlaneStrain 1
element quad 2 2 3 6 5 1.0 PlaneStrain 1

# Beam and contact elements
model BasicBuilder -ndm 2 -ndf 3
geomTransf Linear 1
element elasticBeamColumn 10 101 102 0.2 2.0e7 0.01 1

# Soft horizontal restraint on beam so full slip remains well-posed
element zeroLength 20 301 101 -mat 3 -dir 1

# BeamContact2D: tag iNode jNode sNode lNode matTag width gapTol forceTol
element BeamContact2D 101 101 102 5 201 2 0.2 1.0e-10 1.0e-10

recorder Node -file disp_beam.out -time -node 101 102 -dof 1 2 disp
recorder Node -file disp_soil.out -time -node 5 -dof 1 2 disp
recorder Element -file contact_force.out -time -ele 101 force
recorder Element -file contact_fric.out -time -ele 101 frictionforce
recorder Element -file contact_scalar.out -time -ele 101 forcescalar
recorder Element -file contact_master.out -time -ele 101 masterforce

constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 50
# Newton, not KrylovNewton: under LoadControl the stick/slip switch at the 32 -> 24
# unload makes KrylovNewton's OpenSees path depend on the OpenBLAS kernel (AVX2
# runners fail to converge after 8 steps, AVX-512 runners finish all 18).
algorithm Newton
integrator LoadControl 0.25
analysis Static

# Stage 1: Frictionless normal pressing of beam into quad block
setParameter -value 0 -ele 101 friction
timeSeries Linear 1
pattern Plain 1 1 {
    load 101 0.0 -25.0 0.0
    load 102 0.0 -25.0 0.0
}
analyze 4
loadConst -time 0.0

# Stage 2: Activate Coulomb friction and slide beam cyclically under LoadControl
# Normal force N ~ 50, mu = 0.25, beam length = 2 -> total slip threshold ~ 25; load reaches +-32 (stick -> slip -> reverse)
setParameter -value 1 -ele 101 friction
timeSeries Path 2 -dt 1.0 -values {0.0 10.0 20.0 28.0 32.0 24.0 10.0 0.0 -15.0 -28.0 -32.0 -20.0 -5.0 10.0 28.0}
pattern Plain 2 2 {
    load 101 1.0 0.0 0.0
}
integrator LoadControl 1.0
analyze 14
wipe
