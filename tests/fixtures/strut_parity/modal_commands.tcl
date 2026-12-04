wipe
model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
mass 1 7
mass 2 2
uniaxialMaterial Elastic 1 40
element zeroLength 1 1 2 -mat 1 -dir 1
eigen -fullGenLapack 1
set raw [modalProperties -return]
set normal [modalProperties -unorm -return]
foreach {key expected} {
    domainSize 1 eigenLambda 20 totalMass 9 totalFreeMass 2 centerOfMass 0
    partiFactorMX 1 partiMassMX 2 partiMassesCumuMX 2 partiMassRatiosMX 100
    partiMassRatiosCumuMX 100
} {
    if {abs([dict get $normal $key] - $expected) > 1e-9} {error "$key"}
}
if {abs([dict get $raw partiFactorMX] - sqrt(2)) > 1e-9} {error normalization}
responseSpectrumAnalysis 1 -Tn {0.1 0.5 2.0} -Sa {9.8 5.0 2.0} -mode 1 -scale 3
if {abs([nodeDisp 2 1] - 0.1595037053791855) > 1e-10} {error displacement}
if {abs([eleForce 1 2] - 6.38014821516742) > 1e-9} {error force}
if {abs([getTime]) > 1e-12} {error time}
timeSeries Constant 11 -factor 6
responseSpectrumAnalysis 11 1
if {abs([nodeDisp 2 1] - 0.3) > 1e-10} {error time-series-spectrum}
wipe
