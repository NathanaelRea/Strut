from tuning.execution import (
    TCL_RETRY_BODY_CACHE_LIMIT,
    TCL_RETRY_BRANCH_CACHE_LIMIT,
)

# Inspect retry branches without evaluating their commands.
comptime STEP_RETRY_PARSER = """
namespace eval ::strut_retry {}

proc ::strut_retry::commands {script} {
    # Pure in the script text. Retry loops call analyze once per step, so
    # memoize the character scan instead of repeating it every step.
    variable command_cache
    if {[info exists command_cache($script)]} {
        return $command_cache($script)
    }
    set command_cache($script) [commands_uncached $script]
    return $command_cache($script)
}

proc ::strut_retry::has_retry {source pattern} {
    # The backreference pattern runs on Tcl's slow matcher. Its result is
    # pure in the source text, so match each script once.
    variable retry_cache
    if {![info exists retry_cache($source)]} {
        set retry_cache($source) [regexp -- $pattern $source]
    }
    return $retry_cache($source)
}

proc ::strut_retry::commands_uncached {script} {
    set commands {}
    set command {}
    foreach character [split $script {}] {
        if {$character in {"\\n" ";"}} {
            if {[info complete $command]} {
                set command [string trim $command]
                if {$command ne {} && ![string match #* $command]} {
                    lappend commands $command
                }
                set command {}
                continue
            }
        }
        append command $character
    }
    set command [string trim $command]
    if {$command ne {} && ![string match #* $command]} {
        lappend commands $command
    }
    return $commands
}

proc ::strut_retry::assignment {command} {
    if {[llength $command] < 3 || [lindex $command 0] ne "set"} {
        return {}
    }
    set rhs [join [lrange $command 2 end] " "]
    if {![regexp {^\\[\\s*analyze\\s+([^\\]]+)\\]$} $rhs -> args]} {
        return {}
    }
    return [list [lindex $command 1] [lrange $args 0 end]]
}

proc ::strut_retry::condition {condition name} {
    return [expr {
        [regexp {^\\s*\\$([[:alpha:]_][[:alnum:]_]*)\\s*!=\\s*0\\s*$} $condition -> variable]
        && $variable eq $name
    }]
}

proc ::strut_retry::resolve {word level} {
    if {[string match {$*} $word]} {
        if {![catch {uplevel #$level [list set [string range $word 1 end]]} value]} {
            return $value
        }
    }
    return $word
}

proc ::strut_retry::body {script name actual frame3d level locals} {
    dict for {key value} $locals {
        regsub -all [format {\\$%s\\M} $key] $script $value script
    }
    if {!$frame3d} {
        catch {set script [uplevel #$level [list subst -nocommands -nobackslashes $script]]}
    }
    # The probe runs on every analyze, so memoize the walk where that is exact. The walk
    # reads variables only through words that start with `$`, here or in nested bodies,
    # and list parsing can spell such a word from a backslash escape like \\x24. Text
    # with neither `$` nor a backslash reads no variable, so its walk depends only on
    # the key below.
    if {[string first {$} $script] >= 0 || [string first "\\\\" $script] >= 0} {
        return [walk $script $name $actual $frame3d $level $locals]
    }
    variable body_cache
    set key [list $name $actual $frame3d $script]
    if {![info exists body_cache($key)]} {
        if {[array size body_cache] >= """ + TCL_RETRY_BODY_CACHE_LIMIT + """} {
            array unset body_cache
        }
        set body_cache($key) [walk $script $name $actual $frame3d $level $locals]
    }
    return $body_cache($key)
}

proc ::strut_retry::walk {script name actual frame3d level locals} {
    set attempts {}
    set continue 0
    set algorithm {}
    set test {}
    foreach command [commands $script] {
        set kind [lindex $command 0]
        if {$kind in {if for while}} {
            set algorithm {}
            set test {}
            set nestedArgs $actual
            if {$kind eq "if"} {
                if {![condition [lindex $command 1] $name]} {
                    continue
                }
                set nested [lindex $command 2]
            } elseif {$kind eq "for"} {
                set nested [lindex $command 4]
            } else {
                set nested [lindex $command 2]
                set nestedArgs [list 1]
                if {$frame3d} {
                    lappend nestedArgs {*}[lrange $actual 1 end]
                }
                set found 0
                foreach entry [commands $nested] {
                    set assignment [assignment $entry]
                    if {[lindex $assignment 0] ne $name} {
                        continue
                    }
                    set args [lindex $assignment 1]
                    if {$frame3d} {
                        set args [lmap arg $args {resolve $arg $level}]
                    }
                    if {$args eq $nestedArgs} {
                        set found 1
                        break
                    }
                }
                if {!$found} {
                    continue
                }
                set continue 1
            }
            lassign [body $nested $name $nestedArgs $frame3d $level $locals] nestedContinue nestedAttempts
            set continue [expr {$continue || $nestedContinue}]
            lappend attempts {*}$nestedAttempts
        } elseif {$kind eq "algorithm"} {
            set algorithm [lmap word $command {resolve $word $level}]
        } elseif {$kind eq "test"} {
            set resolved [lmap word $command {resolve $word $level}]
            if {![regexp {[$\\[]} [join $resolved]]} {
                set test $resolved
            }
        } else {
            set assignment [assignment $command]
            if {[lindex $assignment 0] ne $name} {
                continue
            }
            set args [lindex $assignment 1]
            if {$frame3d} {
                set args [lmap arg $args {resolve $arg $level}]
            }
            if {$args eq $actual} {
                if {$algorithm ne {}} {
                    lappend attempts [list $algorithm $test]
                }
                set algorithm {}
                set test {}
            }
        }
    }
    return [list $continue $attempts]
}

proc ::strut_retry::branch {script line} {
    # The retry branch after the analyze call on `line`, as {name text locals}, or {}
    # when there is none. Pure in the script text, so memoized per call site.
    variable branch_cache
    set key "$line $script"
    if {[info exists branch_cache($key)]} {
        return $branch_cache($key)
    }
    set branch {}
    set commands [commands [join [lrange [split $script "\\n"] [expr {$line - 1}] end] "\\n"]]
    set assignment [assignment [lindex $commands 0]]
    if {$assignment ne {}} {
        lassign $assignment name args
        set locals {}
        foreach command [lrange $commands 1 end] {
            if {[assignment $command] ne {}} {
                break
            }
            if {[lindex $command 0] eq "set" && [llength $command] == 3} {
                dict set locals [lindex $command 1] [lindex $command 2]
            }
            if {[lindex $command 0] eq "if" && [condition [lindex $command 1] $name]} {
                set branch [list $name [lindex $command 2] $locals]
                break
            }
        }
    }
    if {[array size branch_cache] >= """ + TCL_RETRY_BRANCH_CACHE_LIMIT + """} {
        array unset branch_cache
    }
    set branch_cache($key) $branch
    return $branch
}

proc ::strut_retry::policy {script line actual frame3d level} {
    set branch [branch $script $line]
    if {$branch ne {}} {
        lassign $branch name text locals
        set policy [body $text $name $actual $frame3d $level $locals]
        if {[lindex $policy 0] || [llength [lindex $policy 1]]} {
            return $policy
        }
    }

    # Earlier calls can share the only literal retry signature in this file.
    set candidates {}
    set lines [split $script "\\n"]
    for {set i 0} {$i < [llength $lines]} {incr i} {
        set entry [string trim [lindex $lines $i]]
        if {![regexp {^set\\s+[[:alnum:]_]+\\s+\\[analyze\\s+[^\\]]+\\]$} $entry]} {
            continue
        }
        lassign [assignment $entry] name args
        if {$args ne $actual} {
            continue
        }
        set next [lindex [commands [join [lrange $lines [expr {$i + 1}] end] "\\n"]] 0]
        if {[lindex $next 0] eq "if" && [condition [lindex $next 1] $name]} {
            set policy [body [lindex $next 2] $name $actual $frame3d $level {}]
            if {[lindex $policy 0] || [llength [lindex $policy 1]]} {
                lappend candidates $policy
            }
        }
    }
    if {[llength $candidates] == 1} {
        return [lindex $candidates 0]
    }
    return {}
}

proc ::strut_retry::displacement_limit {outer node dof increasing level} {
    set command [lindex [commands $outer] 0]
    if {[llength $command] != 3} {
        return {}
    }
    set condition [string map {&& \\u0001} [lindex $command 1]]
    foreach comparison [split $condition \\u0001] {
        if {![regexp {^\\s*\\$(\\w+)\\s*([<>])\\s*(-?[\\d.]+|\\$\\w+)\\s*$} $comparison -> name direction bound]} {
            continue
        }
        if {($direction eq "<") != $increasing} {
            continue
        }
        set pattern [format {(?m)^\\s*set\\s+%s\\s+\\[nodeDisp\\s+(\\S+)\\s+([^\\s\\]]+)\\]} $name]
        if {![regexp $pattern [lindex $command 2] -> queryNode queryDof]} {
            continue
        }
        if {[resolve $queryNode $level] == $node && [resolve $queryDof $level] == $dof} {
            set value [resolve $bound $level]
            if {[string is double -strict $value]} {
                return $value
            }
        }
    }
    return {}
}

proc ::strut_retry::enclosing_loop {source line} {
    set lines [split $source "\\n"]
    for {set start [expr {$line - 2}]} {$start >= 0} {incr start -1} {
        set command [string trim [lindex $lines $start]]
        if {![string match {while *} $command]} {
            continue
        }
        for {set end $start} {![info complete $command] && $end + 1 < [llength $lines]} {} {
            incr end
            append command "\\n" [lindex $lines $end]
        }
        if {$end >= $line - 1} {
            return $command
        }
    }
    return {}
}
"""
