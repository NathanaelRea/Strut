"""The memoized retry probe against the same probe with its caches cleared.

`::strut_retry::policy` runs on every batch `analyze`. It memoizes each call site's
retry branch and each branch walk whose text reads no variable (`retry_parser.mojo`).
The scripts below call it as `step_retry` does while the variables its branches read
change between calls. Every call must return the same policy as a call that starts
from empty caches. They also check that the policy follows those variables, so a
stale cache entry cannot pass. The suite needs the Tcl-linked test binary
(`ci_solver.mojo`).
"""

from std.ffi import external_call
from std.testing import assert_equal

from frontends.tcl.arguments import create_interpreter, eval, result_string
from frontends.tcl.retry_parser import STEP_RETRY_PARSER

comptime _DRIVER = """
set ::calls 0
proc ::probe {script line actual frame3d level} {
    # The memoized policy, or its error, must match one computed from empty caches.
    # The memo caches then return to their state, so they build up over all calls as
    # they do in a script, and an entry stored under other variable values can surface.
    set code [catch {::strut_retry::policy $script $line $actual $frame3d $level} memoized]
    set bodies [array get ::strut_retry::body_cache]
    set branches [array get ::strut_retry::branch_cache]
    array unset ::strut_retry::body_cache
    array unset ::strut_retry::branch_cache
    set expected [catch {::strut_retry::policy $script $line $actual $frame3d $level} reference]
    array unset ::strut_retry::body_cache
    array unset ::strut_retry::branch_cache
    array set ::strut_retry::body_cache $bodies
    array set ::strut_retry::branch_cache $branches
    if {$code != $expected || $memoized ne $reference} {
        error "line $line, args {$actual}, frame3d $frame3d: memoized {$memoized}, reference {$reference}"
    }
    incr ::calls
    return $memoized
}
proc ::require_equal {label actual expected} {
    if {$actual ne $expected} {
        error "$label: got {$actual}, expected {$expected}"
    }
}

# S15: the RC frame earthquake example, at every analyze line and a few others.
set file [open tests/fixtures/opensees/OpenSeesExamplesBasic/reinforced_concrete_frame_earthquake_analysis/RCFrameEarthquake.tcl]
set rc [read $file]
close $file
set lines [llength [split $rc "\\n"]]
foreach ok {0 1 2} {
    set ::ok $ok
    set ::dt [expr {0.01 * ($ok + 1)}]
    set ::nPts 100
    foreach frame3d {0 1} {
        foreach line [list 74 79 80 86 1 2 $lines] {
            foreach actual {{1 .01} {1 .02} {1 1}} {
                ::probe $rc $line $actual $frame3d 0
            }
        }
    }
}
::require_equal "RC retry" [::probe $rc 79 {1 .01} 0 0] \\
    {0 {{{algorithm ModifiedNewton -initial} {test NormDispIncr 1.0e-12 100 0}}}}

# S15: the branch reads $tol, $flag and $dt, which change between calls. The last
# step changes $tol alone, so the call keeps its arguments.
set adversarial {
set ok 0
while {$ok == 0} {
  set ok [analyze 1 $dt]
  if {$ok != 0} {
    test NormDispIncr $tol 10
    algorithm Newton -initial
    set ok [analyze 1 $dt]
    if {$flag == 1} {algorithm ModifiedNewton}
  }
}
}
foreach tol {1e-6 1e-8 1e-6 1e-8} flag {0 1 1 0} dt {0.1 0.2 0.1 0.1} {
    set ::tol $tol
    set ::flag $flag
    set ::dt $dt
    foreach frame3d {0 1} {
        ::require_equal "tol $tol, frame3d $frame3d" [::probe $adversarial 4 [list 1 $dt] $frame3d 0] \\
            "0 {{{algorithm Newton -initial} {test NormDispIncr $tol 10}}}"
    }
}

# A backslash escape spells $tol only when the walk parses the command.
set escaped {
set ok [analyze 1 0.01]
if {$ok != 0} {
    test NormDispIncr \\x24tol 10
    algorithm Newton -initial
    set ok [analyze 1 0.01]
}
}
foreach tol {1e-6 1e-8 1e-6} {
    set ::tol $tol
    ::require_equal "escaped tol $tol" [::probe $escaped 2 {1 0.01} 0 0] \\
        "0 {{{algorithm Newton -initial} {test NormDispIncr $tol 10}}}"
}

# A local set between the analyze and its check feeds the branch.
set locals {
set ok [analyze 1 $dt]
set retryTol $tol
if {$ok != 0} {
    test NormDispIncr $retryTol 10
    algorithm Newton -initial
    set ok [analyze 1 $dt]
}
}
foreach tol {1e-5 1e-7} {
    set ::tol $tol
    set ::dt 0.01
    ::require_equal "local tol $tol" [::probe $locals 2 {1 0.01} 0 0] \\
        "0 {{{algorithm Newton -initial} {test NormDispIncr $tol 10}}}"
}

# Variables in a procedure frame, read at its level.
proc ::step_in_procedure {script tol} {
    set dt 0.02
    set flag 0
    return [::probe $script 4 [list 1 $dt] 0 [info level]]
}
foreach tol {1e-3 1e-4} {
    ::require_equal "procedure tol $tol" [::step_in_procedure $adversarial $tol] \\
        "0 {{{algorithm Newton -initial} {test NormDispIncr $tol 10}}}"
}

# The located branch has no attempt when its retry uses another step, so the probe
# falls back to the only other call site with the same arguments.
set fallback {
set ok [analyze 1 0.01]
if {$ok != 0} {
    algorithm ModifiedNewton
    set ok [analyze 1 $retryDt]
}
puts done
set ok [analyze 1 0.01]
if {$ok != 0} {
    algorithm KrylovNewton
    set ok [analyze 1 0.01]
}
}
foreach retryDt {0.01 0.02 0.01 0.02} expected {
    {0 {{{algorithm ModifiedNewton} {}}}}
    {0 {{{algorithm KrylovNewton} {}}}}
    {0 {{{algorithm ModifiedNewton} {}}}}
    {0 {{{algorithm KrylovNewton} {}}}}
} {
    set ::retryDt $retryDt
    ::require_equal "fallback retryDt $retryDt" [::probe $fallback 2 {1 0.01} 0 0] $expected
}

# The same branch text walks differently with frame3d, which keys the memo too.
set loop {
set ok [analyze 1 0.01]
if {$ok != 0} {
    algorithm ModifiedNewton
    while {1} {
        set ok [analyze 1 0.01]
        break
    }
}
}
foreach frame3d {0 1 0 1} expected {{} {1 {}} {} {1 {}}} {
    ::require_equal "loop frame3d $frame3d" [::probe $loop 2 {1 0.01} $frame3d 0] $expected
}

# The calls above went through the memo.
::require_equal "body cache used" [expr {[array size ::strut_retry::body_cache] > 0}] 1
::require_equal "branch cache used" [expr {[array size ::strut_retry::branch_cache] > 0}] 1
set ::calls
"""


def main() raises:
    var interp = create_interpreter()
    try:
        if eval(interp, STEP_RETRY_PARSER) != 0:
            raise Error("retry parser: " + result_string(interp))
        if eval(interp, _DRIVER) != 0:
            raise Error(result_string(interp))
        var calls = Int(result_string(interp))
        assert_equal(calls, 150, "probe calls")
    finally:
        external_call["Tcl_DeleteInterp", NoneType](interp)
