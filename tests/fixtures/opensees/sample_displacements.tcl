# Replay records nodeDisp queries on both engines. Sample after each analyze
# invocation for regressions that otherwise print a domain summary only.
proc strut_sample_displacements {command code result operation} {
    if {$code == 0} {
        foreach node $::strut_sample_nodes {
            nodeDisp $node
        }
    }
}
trace add execution analyze leave strut_sample_displacements
