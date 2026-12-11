# Capture Tcl query results and recorder files without changing the sourced model.
namespace eval ::strut_replay {
    variable domain 0
    variable recorderFiles {}
    variable rockingElements {}
    proc noteModel {command code result op} {
        if {$code == 0 && [info commands ::element] ne "" &&
            {leave ::strut_replay::noteElement} ni [trace info execution ::element]} {
            trace add execution ::element leave ::strut_replay::noteElement
        }
    }
    proc noteElement {command code result op} {
        variable rockingElements
        if {$code == 0 && [lindex $command 1] eq "RockingBC"} {
            dict set rockingElements [lindex $command 2] 1
        }
    }
    proc noteRecorder {command code result op} {
        variable recorderFiles
        variable rockingElements
        if {$code != 0} {return}
        set idx [lsearch -exact $command -file]
        if {$idx >= 0} {
            set name [lindex $command [expr {$idx + 1}]]
            dict set recorderFiles $name 1
        }
        set selection [lsearch -exact $command -ele]
        if {$selection >= 0 && [lindex $command 1] eq "Element" &&
            [dict exists $rockingElements [lindex $command [expr {$selection + 1}]]]} {
            set response [lindex $command end]
            if {$response ni {force forces globalForce globalForces localForce localForces basicForce basicForces localDisplacements sL slip forceratioN forceratioT forceratioNmax forceratioTmax Dtmax}} {
                foreach component {Yup Up Ys S} {
                    dict set recorderFiles "${response}_${component}.txt" 1
                }
            }
        }
    }
    proc snapshot {} {
        variable domain
        variable recorderFiles
        incr domain
        foreach name [dict keys $recorderFiles] {
            set cwd [file normalize [pwd]]
            set source [file normalize $name]
            if {[string range $source 0 [string length $cwd]] ne "$cwd/"} {
                error "recorder output is outside the replay directory: $name"
            }
            if {[file isfile $source]} {
                set relative [string range $source [expr {[string length $cwd] + 1}] end]
                set output [file join __strut_domains $domain $relative]
                file mkdir [file dirname $output]
                # Tcl's file copy preserves timestamps, which the harness uses
                # to distinguish model inputs from generated output.
                set input [open $source rb]
                set stream [open $output wb]
                try {
                    fcopy $input $stream
                } finally {
                    close $input
                    close $stream
                }
            } else {
                error "missing OpenSees recorder output in domain $domain: $name"
            }
        }
        set recorderFiles {}
    }
    proc afterWipe {command code result op} {
        variable rockingElements
        if {$code == 0} {
            snapshot
            set rockingElements {}
        }
    }
    proc finish {} {
        remove recorders
        snapshot
        close [open __strut_replay_complete.out w]
    }
    proc beforeExit {command op} {
        if {[llength $command] == 1 || [lindex $command 1] eq "0"} {finish}
    }
    proc query {name command code result op} {
        if {$code != 0} {return}
        set stream [open "__strut_query_${name}.out" a]
        puts $stream [join $result " "]
        close $stream
    }
}
if {[info commands model] ne ""} {
    trace add execution model leave ::strut_replay::noteModel
}
trace add execution recorder leave ::strut_replay::noteRecorder
trace add execution wipe leave ::strut_replay::afterWipe
trace add execution exit enter ::strut_replay::beforeExit
