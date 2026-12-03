wipe
model basic -ndm 3 -ndf 3
node 1 0 0 0
node 2 1 0 0
node 3 1 1 0
node 4 0 1 0
node 5 0 0 1
node 6 1 0 1
node 7 1 1 1
node 8 0 1 1
foreach node {1 2 3 4} {fix $node 1 1 1}
foreach node {5 6 7 8} {fix $node 0 1 0}
foreach node {6 7 8} {equalDOF 5 $node 1 3}
nDMaterial ASDPlasticMaterial3D 5 VonMises_YF DruckerPrager_PF LinearIsotropic3D_EL {BackStress(TensorLinearHardeningFunction):YieldStress(ScalarLinearHardeningFunction):DP_cohesion(ScalarLinearHardeningFunction):} \
    Begin_Internal_Variables BackStress 0 0 0 0 0 0 YieldStress 25 End_Internal_Variables \
    Begin_Model_Parameters YoungsModulus 30000 PoissonsRatio 0.2 MassDensity 0 ScalarLinearHardeningParameter 80 TensorLinearHardeningParameter 200 DP_etabar 0.08 End_Model_Parameters \
    Begin_Integration_Options integration_method Runge_Kutta_45_Error_Control f_absolute_tol 1e-10 tangent_type Secant return_to_yield_surface Iterative_Return n_max_iterations 40 End_Integration_Options
element stdBrick 1 1 2 3 4 5 6 7 8 5
recorder Element -precision 16 -file stress.out -ele 1 material 1 stress
recorder Element -precision 16 -file strain.out -ele 1 material 1 strain
recorder Element -precision 16 -file force.out -ele 1 forces
recorder Node -precision 16 -file disp.out -node 5 -dof 1 2 3 disp
timeSeries Linear 1
pattern Plain 1 1 {load 5 1 0 -0.30}
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.0e-10 500
algorithm Newton
integrator DisplacementControl 5 1 0.00025
analysis Static
foreach {du nsteps} {0.00025 16 -0.00025 24 0.00025 18} {
    integrator DisplacementControl 5 1 $du
    if {[analyze $nsteps] != 0} {error "cyclic shear failed"}
}
wipe
