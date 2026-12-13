namespace eval ::strut_gui {
    variable domain 0
    variable coupons {}
    variable propertySources {}
    proc property_source {name cmd code result op} {
        variable propertySources
        set tag [lindex $cmd 2]
        if {$code != 0 || ![string is integer -strict $tag]} { return }
        # Tcl_GetIntFromObj passes a signed 32-bit tag to the solver.
        set tag [expr {(($tag + 0x80000000) & 0xffffffff) - 0x80000000}]
        set key [list $name $tag]
        # The trace invocation occupies the frame immediately above this one.
        set frame [info frame -2]
        if {[dict exists $frame file]} {
            dict set propertySources $key [list [dict get $frame file] [dict get $frame line]]
        } else {
            dict unset propertySources $key
        }
    }
    proc coupon {cmd code result op} {
        variable coupons
        if {$code != 0} return
        lassign $cmd _ kind tag
        if {$kind in {Steel01 Steel02 Concrete01 Concrete02 Hysteretic} && [string is integer -strict $tag]} {
            set params {}
            foreach v [lrange $cmd 3 end] {
                if {[catch {expr {double($v)}} number]} return
                lappend params $number
            }
            dict set coupons [expr {int($tag)}] [list $kind {*}$params]
        }
    }
    variable armed 0
    variable rearm 0
    variable guiRecorders {}
    variable eventPath {}
    variable sectionTag {}
    variable sectionBases {}
    variable shellSections {}
    variable wallElements {}
    variable planarElements {}
    variable shellLayers {}
    variable shellPlates {}
    variable recipes {}
    variable patterns {}
    variable literalLoads {}
    variable nativeLoad 1
    variable constraintTypes {}
    variable transient 0
    variable series {}
    variable regions {}
    variable springDirections {}
    variable call 0
    variable algorithm {}
    variable test {}
    variable excitationAxes {}

    variable fileRecorders {}
    proc recorder_removal {cmd code result op} {
        variable fileRecorders
        variable armed
        variable rearm
        if {$code != 0} { return }
        switch -- [lindex $cmd 1] {
            recorder {
                set tag [lindex $cmd 2]
                if {[dict exists $fileRecorders $tag]} { dict set fileRecorders $tag active 0 }
            }
            recorders {
                foreach tag [dict keys $fileRecorders] { dict set fileRecorders $tag active 0 }
                set rearm $armed
            }
        }
    }
    proc manual_record {cmd code result op} {
        variable workdir
        set path [file join $workdir __gui_manual_record.flag]
        close [open $path w]
    }
    proc file_recorder {cmd code result op} {
        variable fileRecorders
        if {$code == 0 && [string tolower [lindex $cmd 1]] in {element node} &&
            [lsearch -exact $cmd -file] >= 0} {
            dict set fileRecorders $result [dict create args [lrange $cmd 1 end] active 1]
        }
    }

    variable memberLoads {}
    variable activePattern {}
    variable frozenPatterns {}
    proc pattern_enter {cmd op} {
        variable activePattern
        lappend activePattern [lindex $cmd 2]
    }
    proc pattern_exit {cmd code result op} {
        variable activePattern
        set activePattern [lrange $activePattern 0 end-1]
    }
    proc member_load {cmd code result op} {
        variable memberLoads
        variable activePattern
        if {$code == 0} { dict lappend memberLoads [lindex $activePattern end] [lrange $cmd 1 end] }
    }
    proc freeze_loads {cmd code result op} {
        variable frozenPatterns
        variable patterns
        if {$code == 0} { set frozenPatterns [dict keys $patterns] }
    }
    proc removed_loads {cmd code result op} {
        variable memberLoads
        variable patterns
        variable excitationAxes
        if {$code == 0 && [lindex $cmd 1] eq "loadPattern"} {
            set tag [lindex $cmd 2]
            dict unset memberLoads $tag
            if {[string is integer -strict $tag]} {
                set tag [expr {int($tag)}]
                dict unset patterns $tag
                dict unset excitationAxes $tag
            }
        }
    }

    proc section_enter {cmd op} {
        variable sectionTag
        set sectionTag [lindex $cmd 2]
    }

    proc section_leave {cmd code result op} {
        variable sectionTag
        variable sectionBases
        variable shellLayers
        variable shellPlates
        if {$code == 0} {
            switch -exact -- [lindex $cmd 1] {
                LayeredShell - LayeredShellThermal {
                    dict set shellLayers $sectionTag [lrange $cmd 3 end]
                }
                ElasticMembranePlateSection {
                    dict set shellPlates $sectionTag [list [lindex $cmd 5]]
                }
                PlateFiber - PlateFiberThermal {
                    dict set shellPlates $sectionTag [list [lindex $cmd 4] [lindex $cmd 3]]
                }
            }
        }
        if {$code == 0 && [lindex $cmd 1] eq "Aggregator"} {
            set at [lsearch -exact $cmd -section]
            if {$at >= 0} {
                dict set sectionBases [lindex $cmd 2] [lindex $cmd [expr {$at + 1}]]
            }
        }
        set sectionTag {}
    }

    proc recipe {cmd code result op} {
        variable sectionTag
        variable recipes
        if {$code == 0 && $sectionTag ne ""} {
            dict lappend recipes $sectionTag $cmd
        }
    }

    proc pattern_created {cmd code result op} {
        variable patterns
        variable excitationAxes
        variable literalLoads
        variable nativeLoad
        if {$code != 0} { return }
        set tag [lindex $cmd 2]
        if {[string is integer -strict $tag]} { set tag [expr {int($tag)}] }
        set kind [lindex $cmd 1]
        set seriesTag {}
        dict unset excitationAxes $tag
        if {$kind eq "Plain"} {set seriesTag [lindex $cmd 3]}
        if {$kind eq "UniformExcitation"} {
            set at [lsearch -exact $cmd -accel]
            if {$at < 0} {set at [lsearch -exact $cmd -acceleration]}
            if {$at >= 0} {
                set seriesTag [lindex $cmd [expr {$at + 1}]]
            }
            set direction [lindex $cmd 3]
            if {[string is integer -strict $tag] && [string is integer -strict $direction]} {
                dict set excitationAxes $tag [expr {$direction - 1}]
            }
        }
        dict set patterns $tag [list $kind $seriesTag]
        dict unset literalLoads $tag
        set body [lindex $cmd end]
        # Small patterns are cheaper to query directly.
        if {[lindex $cmd 1] eq "Plain" && [string length $body] >= 8192 && $nativeLoad &&
            [uplevel 1 {namespace which -command load}] eq "::load"} {
            dict set literalLoads $tag $body
        }
    }

    proc definition {cmd code result op} {
        variable series
        variable regions
        if {$code != 0} { return }
        switch -- [namespace tail [lindex $cmd 0]] {
            timeSeries { dict set series [lindex $cmd 2] [lindex $cmd 1] }
            region {
                set tag [lindex $cmd 1]
                if {![string is integer -strict $tag] || [llength $cmd] < 3} {return}
                dict set regions $tag [list [lrange $cmd 2 end] [getNodeTags] [getEleTags]]
            }
        }
    }

    proc element_created {cmd code result op} {
        variable springDirections
        variable shellSections
        variable planarElements
        if {$code != 0} {return}
        set tag [lindex $cmd 2]
        dict unset shellSections $tag
        variable wallElements
        dict unset wallElements $tag
        dict unset planarElements $tag
        if {[string match -nocase *mvlem* [lindex $cmd 1]] || [lindex $cmd 1] eq "E_SFI"} {
            dict set wallElements $tag [lrange $cmd 3 end]
        }
        # Thickness and material argument indices from the OpenSees 3.8.0 parsers.
        set planar [switch -exact -- [lindex $cmd 1] {
            quad - stdQuad - enhancedQuad {list 7 9}
            bbarQuad - mixedQuad - quadUP - bbarQuadUP {list 7 8}
            quad8n {list 11 13}
            quad9n {list 12 14}
            tri6n {list 9 11}
            9_4_QuadUP {list 12 13}
            tri31 - Tri31 {list 6 8}
            SSPquad - SSPQuad {list 9 7}
            SSPquadUP - SSPQuadUP {list 8 7}
            default {list}
        }]
        if {[llength $planar]} {
            lassign $planar at material
            dict set planarElements $tag [list [lindex $cmd $at] [lindex $cmd $material]]
        }
        switch -nocase -- [lindex $cmd 1] {
            ShellDKGT - ShellNLDKGT - ShellNLDKGTThermal - ASDShellT3 {
                dict set shellSections $tag [lindex $cmd 6]
            }
            Shell - ShellMITC4 - ShellMITC4Thermal - ShellDKGQ - ShellNLDKGQ - ASDShellQ4 {
                dict set shellSections $tag [lindex $cmd 7]
            }
            ShellMITC9 {
                dict set shellSections $tag [lindex $cmd 12]
            }
        }
        if {[lindex $cmd 1] ni {zeroLength twoNodeLink}} {return}
        set start [lsearch -exact $cmd -dir]
        if {$start < 0} {return}
        set directions {}
        foreach value [lrange $cmd [expr {$start + 1}] end] {
            if {![string is integer -strict $value]} {break}
            lappend directions $value
        }
        dict set springDirections [lindex $cmd 2] $directions
    }

    proc definitions {stream} {
        variable memberLoads
        variable frozenPatterns
        dict for {pattern loads} $memberLoads {
            set kind ""
            if {[dict exists $::strut_gui::patterns $pattern]} {
                set seriesTag [lindex [dict get $::strut_gui::patterns $pattern] 1]
                if {[dict exists $::strut_gui::series $seriesTag]} {
                    set kind [dict get $::strut_gui::series $seriesTag]
                } elseif {[lindex $seriesTag 0] in {Linear Constant}} {
                    set kind [lindex $seriesTag 0]
                }
                if {$pattern in $frozenPatterns} { set kind Constant }
            }
            foreach args $loads { puts $stream "memberLoad\t$pattern\t$kind\t[join $args { }]" }
        }
        variable fileRecorders
        dict for {tag recorder} $fileRecorders {
            set args [dict get $recorder args]
            puts $stream "fileRecorderHex	[join [lmap arg $args {hex $arg}] { }]	[dict get $recorder active]	$tag"
        }
        variable patterns
        variable series
        variable regions
        dict for {tag kind} $series {puts $stream "series\t$tag\t$kind"}
        dict for {tag values} $patterns {
            lassign $values kind seriesTag
            if {[string is integer -strict $tag]} {
                puts $stream "pattern\t$tag\t$kind\t$seriesTag"
            }
        }
        dict for {tag specification} $regions {
            lassign $specification args nodes elements
            puts $stream "region\t$tag\t[join $args { }]\t$nodes\t$elements"
        }
    }

    # Use literal vectors only if the entire pattern consists of simple load
    # commands and the engine confirms the exact sequence of loaded node tags.
    # Other Tcl bodies use the engine's load-data query.
    proc literal_vectors {body tags} {
        set number {[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?}
        set row [format {^[ \t]*load[ \t]+(0|-?[1-9][0-9]*)[ \t]+(%s(?:[ \t]+%s)*)[ \t]*;?[ \t]*$} $number $number]
        set at 0
        set values {}
        foreach line [split $body \n] {
            set line [string trim $line]
            if {$line eq ""} { continue }
            if {![regexp $row $line -> tag vector] || $tag ne [lindex $tags $at]} { return {} }
            incr at
            lappend values $vector
        }
        if {$at != [llength $tags]} { return {} }
        return [string map [list "\t" " "] [join $values { }]]
    }

    proc load_replaced {oldName newName op} {
        variable nativeLoad
        variable literalLoads
        set nativeLoad 0
        set literalLoads {}
    }

    proc loads_changed {cmd code result op} {
        # A removal may change the vectors recorded against existing tags.
        variable literalLoads
        if {$code == 0} { set literalLoads {} }
    }

    proc constrained {cmd code result op} {
        variable constraintTypes
        if {$code != 0} { return }
        set kind [namespace tail [lindex $cmd 0]]
        set at [expr {$kind eq "equalDOF" || $kind eq "equalDOF_Mixed" ? 1 : 2}]
        set retained [expr {int([lindex $cmd $at])}]
        set followers [lrange $cmd [expr {$at + 1}] end]
        if {$kind ne "rigidDiaphragm"} { set followers [lrange $followers 0 0] }
        if {$kind eq "equalDOF_Mixed"} {set kind equalDOF}
        foreach follower $followers {
            dict set constraintTypes $retained [expr {int($follower)}] $kind
        }
    }

    proc analysis_type {cmd code result op} {
        variable transient
        if {$code == 0} {
            set transient [string match {*Transient} [lindex $cmd 1]]
        }
    }

    proc metadata {path} {
        variable recipes
        variable patterns
        variable literalLoads
        variable constraintTypes
        variable springDirections
        variable sectionBases
        set stream [open $path w]
        dict for {tag commands} $recipes {
            foreach cmd $commands {
                puts $stream [join [list fiber $tag {*}[lrange $cmd 0 end]] "\t"]
            }
        }
        if {![catch {getRetainedNodes} retainedNodes]} {
            foreach retained $retainedNodes {
                if {[catch {getConstrainedNodes $retained} followers]} { continue }
                foreach follower $followers {
                    set kind constraint
                    if {[dict exists $constraintTypes $retained $follower]} {
                        set kind [dict get $constraintTypes $retained $follower]
                    }
                    puts $stream "constraint\t$kind\t$retained\t$follower"
                }
            }
        }
        variable shellSections
        variable shellLayers
        dict for {tag section} $shellSections {puts $stream "shell-section\t$tag\t$section"}
        dict for {tag layers} $shellLayers {puts $stream "shell-layers\t$tag\t[join $layers \t]"}
        variable shellPlates
        dict for {tag plate} $shellPlates {puts $stream "shell-plate\t$tag\t[join $plate \t]"}
        variable planarElements
        variable wallElements
        dict for {tag args} $wallElements {puts $stream "wall\t$tag\t[join $args \t]"}
        dict for {tag planar} $planarElements {puts $stream "planar\t$tag\t[join $planar \t]"}
        dict for {tag base} $sectionBases {puts $stream "section-base\t$tag\t$base"}
        dict for {tag directions} $springDirections {
            puts $stream "spring\t$tag\t$directions"
        }
        variable coupons
        dict for {tag args} $coupons {puts $stream "coupon\t$tag\t[join $args \t]"}
        variable propertySources
        dict for {key location} $propertySources {
            lassign $key name tag
            lassign $location file line
            puts $stream "property-source\t$name\t$tag\t[hex $file]\t$line"
        }
        definitions $stream
        dict for {pattern _} $patterns {
            if {[catch {getNodeLoadTags $pattern} tags] || ![llength $tags]} { continue }
            set values {}
            if {[dict exists $literalLoads $pattern]} {
                set values [literal_vectors [dict get $literalLoads $pattern] $tags]
            }
            if {$values eq "" && [catch {getNodeLoadData $pattern} values]} { continue }
            puts $stream "load\t$pattern\t$tags\t$values"
        }
        close $stream
    }

    proc modes {ndm count} {
        variable workdir
        if {!$count || !$ndm} { return }
        set eigenvalues [eigen $count]
        if {[llength $eigenvalues] != $count} { error "eigen returned $eigenvalues" }
        catch {modalProperties -file [file join $workdir __gui_modal.txt]}
        set tags [getNodeTags]
        for {set index 1} {$index <= $count} {incr index} {
            set stream [open [file join $workdir __gui_mode_${index}.txt] w]
            puts $stream [lindex $eigenvalues [expr {$index - 1}]]
            foreach tag $tags {
                puts $stream [lrange [nodeEigenvector $tag $index] 0 [expr {$ndm - 1}]]
            }
            close $stream
        }
    }

    proc is_exit {message options} {
        # Strut implements exit by setting the process status and unwinding Tcl
        # with an empty error. The exit command is the innermost trace frame.
        return [expr {$message eq "" &&
            [regexp {^\s*while executing\n"(?:::)?(?:exit|quit)(?:\s[^"\n]*)?"} [dict get $options -errorinfo]]}]
    }

    # Some examples catch a failed exec and then fail inside the handler.
    # Keep only the program name, never the arguments.
    variable blockedProgram {}
    proc exec_result {cmd code result op} {
        variable blockedProgram
        if {$code == 1} { set blockedProgram [file tail [lindex $cmd 1]] }
    }
    proc report_error {message options} {
        variable blockedProgram
        if {$blockedProgram ne "" && [string length $blockedProgram] < 128} {
            append message " (earlier, Strut could not run exec for $blockedProgram)"
        }
        set trace [dict get $options -errorinfo]
        set file null
        set line null
        # Tcl lists frames from the innermost sourced file to the probe.
        if {[regexp -line {^ +\(file "(.+)" line ([0-9]+)\)$} $trace -> path number]} {
            set file [format {"%s"} [hex $path]]
            set line $number
        }
        puts [format {@@gui {"kind":"error","messageHex":"%s","traceHex":"%s","fileHex":%s,"line":%s,"errorLine":%s}} \
            [hex $message] [hex $trace] $file $line [dict get $options -errorline]]
        flush stdout
    }

    proc hex {text} {
        return [binary encode hex [encoding convertto utf-8 $text]]
    }

    proc numbers {values} {
        return "\[[join $values ,]\]"
    }

    proc model {} {
        variable domain
        variable workdir
        variable transient
        if {[catch {getNodeTags} tags] || ![llength $tags]} { return 0 }
        set ndm [lindex [getNDM] 0]
        print -JSON -file [file join $workdir __gui_model_${domain}.json]
        metadata [file join $workdir __gui_metadata_${domain}.txt]
        set fixed {}
        if {![catch {getFixedNodes} nodes]} {
            foreach node $nodes {
                if {![catch {getFixedDOFs $node} dofs]} {
                    lappend fixed [format {{"node":%s,"dofs":%s}} $node [numbers $dofs]]
                }
            }
        }
        puts [format {@@gui {"kind":"model","domain":%s,"ndm":%s,"tags":%s,"fixed":[%s],"transient":%s}} \
            $domain $ndm [numbers $tags] [join $fixed ,] $transient]
        flush stdout
        return $ndm
    }

    # The adapter opens the FIFO before the recorder starts. Both control
    # messages and rows use it, so rows cannot cross analyze call boundaries.
    proc event {message} {
        variable eventPath
        if {$eventPath eq ""} {
            puts $message
            flush stdout
        } else {
            set stream [open $eventPath w]
            puts $stream $message
            close $stream
        }
    }

    proc load_factors {} {
        set factors {}
        foreach tag [dict keys $::strut_gui::patterns] {
            if {[string is integer -strict $tag] && ![catch {getLoadFactor $tag} value]} {
                set value [finite_number $value]
                if {$value ne ""} {
                    lappend factors [format {"%d":%s} $tag $value]
                }
            }
        }
        return [join $factors ,]
    }

    proc finite_number {value} {
        if {![catch {expr {abs(double($value)) < Inf}} finite] && $finite} {
            return [format %.17g $value]
        }
        return {}
    }

    proc analysis_config {cmd code result op} {
        variable algorithm
        variable test
        if {$code != 0} { return }
        switch -- [namespace tail [lindex $cmd 0]] {
            algorithm { set algorithm [lrange $cmd 1 end] }
            test { set test [lrange $cmd 1 end] }
            wipeAnalysis { set algorithm {}; set test {} }
        }
    }

    proc convergence {cmd code rc} {
        variable algorithm
        variable test
        set fields {}
        if {[llength $algorithm]} {
            lappend fields [format {"algorithmHex":"%s"} [hex [lindex $algorithm 0]]]
        }
        if {[llength $test]} {
            set kind [lindex $test 0]
            lappend fields [format {"testHex":"%s"} [hex $kind]]
            set tolerance [finite_number [lindex $test 1]]
            if {$kind ne "FixedNumIter" && $tolerance ne ""} {
                lappend fields [format {"tolerance":%s} $tolerance]
            }
        }
        set steps [lindex $cmd 1]
        if {$code == 0 && $rc ni {-1 -2} && [string is integer -strict $steps] && $steps > 0 &&
            [lindex $algorithm 0] ne "Linear" &&
            ![catch {testIter} iterations] &&
            [string is integer -strict $iterations] && $iterations > 0} {
            lappend fields [format {"iterations":%d} $iterations]
            if {![catch {
                set norms [lmap value [testNorm] {
                    set value [finite_number $value]
                    if {$value eq ""} { error "Non-finite convergence norm" }
                    set value
                }]
            }]} {
                lappend fields [format {"norms":%s} [numbers $norms]]
            }
        }
        return [join $fields ,]
    }

    proc before {inspect modeCount cmd op} {
        variable domain
        variable armed
        variable rearm
        variable guiRecorders
        variable workdir
        variable eventPath
        variable call
        set resetReaction $rearm
        if {!$armed} {
            set ndm [model]
            if {$inspect} {
                if {[catch {modes $ndm $modeCount} message options]} {
                    report_error $message $options
                    puts stderr $message
                    exit 1
                }
                exit 0
            }
            if {$ndm} {
                set armed 1
                set recorderPath [file join $workdir __gui_disp_${domain}.pipe]
                set eventPath [file join $workdir __gui_events_${domain}.pipe]
                # The model message lets Python create and open the pipe.
                while {![file exists $eventPath]} { ::after 5 }
                set dofs [lrange {1 2 3} 0 [expr {$ndm - 1}]]
                if {$::strut_gui::legacyReactions && ![catch {getFixedNodes} fixed] && [llength $fixed]} {
                    lappend guiRecorders [list Node -file [file join $workdir __gui_reaction_${domain}.out] -closeOnWrite -precision 17 -time -node {*}$fixed -dof {*}$dofs reaction]
                }
                lappend guiRecorders [list Node -file $recorderPath -closeOnWrite -precision 17 -time -node {*}[getNodeTags] -dof {*}$dofs disp]
                set rearm 1
            }
        }
        if {$rearm} {
            # Keep the existing model, recorder pipes and frame counters.
            foreach args $guiRecorders { recorder {*}$args }
            source [file join $workdir __gui_capture_${domain}.tcl]
            set rearm 0
        }
        incr call
        set stream [open [file join $workdir __gui_definitions_${call}.txt] w]
        definitions $stream
        close $stream
        set command [binary encode hex [encoding convertto utf-8 $cmd]]
        set steps [lindex $cmd 1]
        if {[string is integer -strict $steps]} {
            set steps [expr {int($steps)}]
        } else {
            set steps null
        }
        set axes {}
        dict for {tag axis} $::strut_gui::excitationAxes {
            lappend axes [format {"%d":%d} $tag $axis]
        }
        event [format {@@gui {"kind":"analyze-start","commandHex":"%s","steps":%s,"definitions":%s,"time":%s,"loadFactors":{%s},"resetReaction":%s,"excitationAxes":{%s}}} $command $steps $call [getTime] [load_factors] $resetReaction [join $axes ,]]
    }

    proc after {cmd code result op} {
        variable eventPath
        variable workdir
        variable call
        if {![string is integer -strict $result]} { set result -1 }
        event [format {@@gui {"kind":"analyze","rc":%s,"time":%s,"call":%s,"loadFactors":{%s},"convergence":{%s}}} $result [getTime] $call [load_factors] [convergence $cmd $code $result]]
        if {$eventPath ne ""} {
            set ack [file join $workdir __gui_stage_${call}.ack]
            while {![file exists $ack]} { ::after 2 }
        }
    }

    proc wiped {cmd code result op} {
        variable domain
        variable armed
        variable rearm
        variable guiRecorders
        variable eventPath
        variable recipes
        variable patterns
        variable literalLoads
        variable constraintTypes
        variable transient
        variable series
        variable regions
        variable springDirections
        variable sectionBases
        variable shellSections
        variable shellLayers
        set shellSections {}
        set shellLayers {}
        set ::strut_gui::shellPlates {}
        set ::strut_gui::wallElements {}
        set ::strut_gui::planarElements {}
        set ::strut_gui::coupons {}
        set ::strut_gui::propertySources {}
        set sectionBases {}
        set springDirections {}
        set series {}
        set regions {}
        set recipes {}
        set patterns {}
        set ::strut_gui::excitationAxes {}
        set ::strut_gui::algorithm {}
        set ::strut_gui::test {}
        set ::strut_gui::memberLoads {}
        set ::strut_gui::fileRecorders {}
        set ::strut_gui::activePattern {}
        set ::strut_gui::frozenPatterns {}
        set literalLoads {}
        set constraintTypes {}
        set transient 0
        set eventPath {}
        incr domain
        set armed 0
        set rearm 0
        set guiRecorders {}
    }
}

proc ::strut_gui::sourced {cmd op} {
    set parent [info script]
    if {$parent eq "" || $parent eq [file join $::strut_gui::workdir __gui_probe.tcl]} {return}
    set target [lindex $cmd end]
    if {[llength [info commands ::strut_io::resolve_path]]} {
        set target [::strut_io::resolve_path $target r]
    } else {
        set target [file normalize [file join [file dirname $parent] $target]]
    }
    set line null
    set frame [info frame -2]
    if {[dict exists $frame file] && [dict get $frame file] eq $parent} {
        set line [dict get $frame line]
    }
    puts [format {@@gui {"kind":"source","parent":"%s","target":"%s","line":%s}} \
        [hex $parent] [hex $target] $line]
}

fconfigure stdout -buffering line
puts {@@gui {"kind":"dependencies","edges":[]}}
trace add execution exec leave ::strut_gui::exec_result
trace add execution source enter ::strut_gui::sourced
trace add execution analyze enter [list ::strut_gui::before $::strut_gui::inspect $::strut_gui::modeCount]
trace add execution analyze leave ::strut_gui::after
trace add execution wipe leave ::strut_gui::wiped
trace add execution analysis leave ::strut_gui::analysis_type
foreach command {algorithm test wipeAnalysis} {
    if {[llength [info commands $command]]} {
        trace add execution $command leave ::strut_gui::analysis_config
    }
}
trace add execution uniaxialMaterial leave ::strut_gui::coupon
foreach command {uniaxialMaterial nDMaterial section geomTransf} {
    if {[llength [info commands $command]]} {
        trace add execution $command leave [list ::strut_gui::property_source $command]
    }
}
trace add execution section enter ::strut_gui::section_enter
trace add execution section leave ::strut_gui::section_leave
trace add execution pattern enter ::strut_gui::pattern_enter
trace add execution pattern leave ::strut_gui::pattern_exit
trace add execution pattern leave ::strut_gui::pattern_created
trace add execution eleLoad leave ::strut_gui::member_load
trace add execution loadConst leave ::strut_gui::freeze_loads
trace add execution remove leave ::strut_gui::removed_loads
trace add execution element leave ::strut_gui::element_created
trace add execution recorder leave ::strut_gui::file_recorder
trace add execution remove leave ::strut_gui::recorder_removal
if {[llength [info commands record]]} {
    trace add execution record leave ::strut_gui::manual_record
}
foreach command {timeSeries region} {
    if {[llength [info commands $command]]} {
        trace add execution $command leave ::strut_gui::definition
    }
}
trace add command ::load {rename delete} ::strut_gui::load_replaced
trace add execution remove leave ::strut_gui::loads_changed
foreach command {patch layer rigidDiaphragm rigidLink equalDOF equalDOF_Mixed} {
    if {![llength [info commands $command]]} { continue }
    set handler [expr {$command in {patch layer} ? "recipe" : "constrained"}]
    trace add execution $command leave ::strut_gui::$handler
}
set ::strut_gui::code [catch {source $::strut_gui::script} ::strut_gui::message ::strut_gui::options]
if {$::strut_gui::code == 1 &&
    ![::strut_gui::is_exit $::strut_gui::message $::strut_gui::options]} {
    ::strut_gui::report_error $::strut_gui::message $::strut_gui::options
}
if {$::strut_gui::code != 0} { return -options $::strut_gui::options $::strut_gui::message }
if {$::strut_gui::inspect} { ::strut_gui::modes [::strut_gui::model] $::strut_gui::modeCount }
