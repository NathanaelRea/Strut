wipe
model Basic -ndm 1 -ndf 1
node 1 0
node 2 0.1
fix 1 1
uniaxialMaterial Elastic 4 5
element truss 1 1 2 1 4
timeSeries Linear 7 -factor 2
pattern Plain 4 7 {load 2 1}
if {[getLoadFactor 4] != 0 || ![catch {getLoadFactor 99}]} {error "new pattern"}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
test NormDispIncr 1e-10 10
integrator LoadControl 0.25
analysis Static
if {[analyze 2] != 0 || abs([getLoadFactor 4]-1.0)>1e-12} {error applied}
setTime 0.75
if {[getLoadFactor 4] != 1.0} {error retained}
loadConst -time 0
timeSeries Linear 8 -factor 3
pattern Plain 6 8 {load 2 1}
if {[analyze 2] != 0 || abs([getLoadFactor 4]-1.0)>1e-12 || abs([getLoadFactor 6]-1.5)>1e-12} {error frozen}
