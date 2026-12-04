wipe
model basic -ndm 1 -ndf 1
node 1 0
node 2 1
node 3 2
node 4 3
node 5 4
fix 1 1
uniaxialMaterial Elastic 1 10
element truss 1 1 2 1 1
element truss 2 1 3 2 1
element truss 3 1 4 3 1
element truss 4 1 5 4 1
timeSeries Path 1 -time {0 0.5 1} -values {0 1 2} -useLast
timeSeries Path 2 -dt 0.5 -values {0 1 2} -useLast
timeSeries Path 3 -filePath path_endpoint_values.dat -fileTime path_endpoint_times.dat -useLast
pattern Plain 1 1 { load 2 10 }
pattern Plain 2 2 { load 3 10 }
pattern Plain 3 3 { load 4 10 }
pattern Plain 4 {Path 4 -time {0 0.5 1} -values {0 1 2} -useLast} { load 5 10 }
recorder Node -precision 16 -file endpoint.out -node 2 3 4 5 -dof 1 disp
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1e-12 10
algorithm Newton
integrator LoadControl 0.5
analysis Static
if {[analyze 3] != 0} {error "Path test failed"}
wipe
