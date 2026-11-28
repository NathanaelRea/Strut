# Apply the same text output precision after Tcl has expanded recorder arguments.
proc recorder {type args} {
    if {$type in {display plot plotDifferent}} {return}
    if {$type in {Node Element Drift EnvelopeNode EnvelopeElement EnvelopeDrift}} {
        set idx [lsearch -exact $args -precision]
        if {$idx < 0} {
            set args [linsert $args 0 -precision 17]
        }
        while {$idx >= 0} {
            set valueIdx [expr {$idx + 1}]
            if {[lindex $args $valueIdx] < 17} {
                set args [lreplace $args $valueIdx $valueIdx 17]
            }
            set idx [lsearch -start [expr {$idx + 2}] -exact $args -precision]
        }
    }
    return [uplevel 1 [list ::strut::_native_recorder $type {*}$args]]
}
