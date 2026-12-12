from std.ffi import external_call
from frontends.opensees.args import require
from .arguments import Raw, eval, result_string

comptime FILE_ALIASES = """
    set ::strut_io_cwd [pwd]
    foreach command {open read close puts glob fconfigure seek} {
        rename $command ::strut_io_$command
    }
"""

comptime FILE_PATH_HELPERS = """
namespace eval ::strut_io {}

proc ::strut_io::source_script {path} {
    # Select the encoding before evaluating the file. A Tcl error from the
    # script or anything it sources must not cause the script to run again.
    set channel [::strut_io_open [::strut_file normalize $path] rb]
    try {
        set bytes [::strut_io_read $channel]
    } finally {
        ::strut_io_close $channel
    }
    set charset utf-8
    if {[catch {encoding convertfrom -profile strict utf-8 $bytes}]} {
        set charset iso8859-1
    }
    tailcall ::strut_source -encoding $charset $path
}

proc ::strut_io::delete {base args} {
    set options {}
    while {[lindex $args 0] eq "-force"} {
        set options {-force}
        set args [lrange $args 1 end]
    }
    if {[lindex $args 0] eq "--"} {
        set args [lrange $args 1 end]
    } elseif {[string match -* [lindex $args 0]]} {
        return [::strut_file delete {*}$options {*}$args]
    }
    foreach name $args {
        if {$name ne {} && [::strut_file pathtype $name] eq "relative"} {
            set name [::strut_file join $base $name]
        }
        ::strut_file delete {*}$options -- [::strut_file normalize $name]
    }
    return {}
}

proc ::strut_io::follow_links {path} {
    for {set links 0} {$links < 40} {incr links} {
        if {[catch {::strut_file readlink $path} link]} {
            break
        }
        set path [::strut_file normalize [::strut_file join [::strut_file dirname $path] $link]]
    }
    return $path
}
"""


comptime FILE_COMMANDS = FILE_PATH_HELPERS + """
namespace eval ::strut_io {
    variable channels {}
}

proc ::strut_io::resolve_case {path} {
    if {[::strut_file exists $path]} {
        return $path
    }
    set parts [::strut_file split $path]
    set current [lindex $parts 0]
    foreach part [lrange $parts 1 end] {
        set candidate [::strut_file join $current $part]
        if {[::strut_file exists $candidate]} {
            set current $candidate
            continue
        }
        if {![::strut_file isdirectory $current]} {
            return $path
        }
        set matches {}
        foreach name [::strut_io_glob -nocomplain -directory $current -tails * .*] {
            if {[string equal -nocase $name $part]} {
                lappend matches $name
            }
        }
        if {[llength $matches] != 1} {
            return $path
        }
        set current [::strut_file join $current [lindex $matches 0]]
    }
    return $current
}

proc ::strut_io::peer_alias {path} {
    set extension [string tolower [::strut_file extension $path]]
    if {[::strut_file exists $path] || $extension ni {.at2 .dt2}} {
        return $path
    }
    if {$extension eq ".dt2"} {
        set at2 [resolve_case [::strut_file rootname $path].at2]
        if {[::strut_file exists $at2]} {
            return $at2
        }
    }
    set peers {}
    foreach candidate [::strut_io_glob -nocomplain -types f -directory [::strut_file dirname $path] *] {
        if {[string tolower [::strut_file extension $candidate]] in {.at2 .dt2}} {
            lappend peers $candidate
        }
    }
    if {[llength $peers] == 1} {
        return [lindex $peers 0]
    }
    return $path
}

proc ::strut_io::resolve_path {raw mode} {
    set entry [::strut_file dirname $::strut_io_entry]
    set current [::strut_file dirname [info script]]
    if {[info script] eq {}} {
        set current $entry
    }
    set path [resolve_case [::strut_file normalize [::strut_file join $current $raw]]]
    if {$mode eq "r"} {
        set path [peer_alias $path]
    }
    set path [follow_links $path]
    set pathParts [::strut_file split $path]
    set roots [list $entry $current]
    if {[string match __strut_*_entry.tcl [::strut_file tail $::strut_io_entry]]} {
        lappend roots [::strut_file dirname $entry]
    }
    if {[::strut_file exists [::strut_file join $::strut_io_cwd src mojo strut.mojo]]} {
        lappend roots $::strut_io_cwd
    }
    foreach root $roots {
        set rootParts [::strut_file split [::strut_file normalize $root]]
        if {[lrange $pathParts 0 [expr {[llength $rootParts] - 1}]] eq $rootParts} {
            return $path
        }
    }
    ::strut_unsupported_io open "path outside the Tcl roots"
}

proc open {args} {
    if {[llength $args] ni {1 2}} {
        return [::strut_unsupported_io open "argument form"]
    }
    lassign $args raw mode
    if {[llength $args] == 1} {
        set mode r
    }
    if {$mode ni {r w a a+}} {
        return [::strut_unsupported_io open "mode $mode"]
    }
    set path [::strut_io::resolve_path $raw $mode]
    if {$mode ne "r"} {
        ::strut_file mkdir [::strut_file dirname $path]
    }
    set channel [::strut_io_open $path $mode]
    dict set ::strut_io::channels $channel 1
    return $channel
}

proc read {args} {
    lassign $args first second
    set channel [expr {$first eq "-nonewline" ? $second : $first}]
    if {[llength $args] ni {1 2}} {
        return [::strut_unsupported_io read "argument form"]
    }
    if {![dict exists $::strut_io::channels $channel]} {
        return [::strut_unsupported_io read "untracked channel"]
    }
    tailcall ::strut_io_read {*}$args
}

proc close {args} {
    if {[llength $args] != 1} {
        return [::strut_unsupported_io close "argument form"]
    }
    set channel [lindex $args 0]
    if {![dict exists $::strut_io::channels $channel]} {
        return [::strut_unsupported_io close "untracked channel"]
    }
    ::strut_io_close $channel
    dict unset ::strut_io::channels $channel
    return {}
}

proc puts {args} {
    set count [llength $args]
    if {$count == 1 || ($count == 2 && [lindex $args 0] eq "-nonewline")} {
        tailcall ::strut_io_puts {*}$args
    }
    if {$count == 3 && [lindex $args 0] eq "-nonewline" && [lindex $args 1] in {stdout stderr}} {
        tailcall ::strut_io_puts {*}$args
    }
    if {$count != 2} {
        return [::strut_unsupported_io puts "argument form"]
    }
    lassign $args channel content
    if {$channel in {stdout stderr}} {
        tailcall ::strut_io_puts {*}$args
    }
    if {![dict exists $::strut_io::channels $channel]} {
        return [::strut_unsupported_io puts "untracked channel"]
    }
    tailcall ::strut_io_puts $channel $content
}

proc ::strut_io::read_script {path} {
    set channel [::strut_io_open $path r]
    try {
        ::strut_io_fconfigure $channel -encoding utf-8
        if {[catch {::strut_io_read $channel} result]} {
            ::strut_io_seek $channel 0
            ::strut_io_fconfigure $channel -encoding iso8859-1
            set result [::strut_io_read $channel]
        }
        return $result
    } finally {
        ::strut_io_close $channel
    }
}
"""


def set_file_context(interp: Raw, var entry: String) raises:
    var name = String("::strut_io_entry")
    var key = name.as_c_string_span()
    var bytes = entry.as_c_string_span()
    var object = external_call["Tcl_NewStringObj", Raw](bytes.ptr(), entry.byte_length())
    var written = external_call["Tcl_SetVar2Ex", Int](interp, key.ptr(), Int(0), object, Int32(0))
    require(Int(written) != 0, "Tcl file context")


def read_script_source(interp: Raw, var path: String) raises -> String:
    var name = String("::strut_io_source")
    var key = name.as_c_string_span()
    var bytes = path.as_c_string_span()
    var object = external_call["Tcl_NewStringObj", Raw](bytes.ptr(), path.byte_length())
    var written = external_call["Tcl_SetVar2Ex", Int](interp, key.ptr(), Int(0), object, Int32(0))
    require(Int(written) != 0, "Tcl source context")
    require(
        eval(interp, "::strut_io::read_script $::strut_io_source") == 0,
        "analyze with unreadable source " + path,
    )
    return result_string(interp)


comptime LOG_PUTS = """
if {![llength [info commands ::strut_before_log_puts]]} {
    rename ::puts ::strut_before_log_puts
    proc ::puts {args} {
        if {[llength $args] == 1} {
            return [::strut_log_puts [lindex $args 0] 1]
        }
        if {[llength $args] == 2 && [lindex $args 0] eq "-nonewline"} {
            return [::strut_log_puts [lindex $args 1] 0]
        }
        tailcall ::strut_before_log_puts {*}$args
    }
}
"""
