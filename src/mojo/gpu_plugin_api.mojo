"""Private, versioned interface between the solver and its locally built plugin.

Both sides use the same pinned Mojo compiler. List references are borrowed for
one synchronous call. The plugin owns the device objects and pinned host lists
until CLOSE, including while the solver is accessing the returned data.
"""
from solver.panel_update import PanelUpdate

comptime CHECK = 0
comptime PREPARE = 1
comptime ANALYZE = 2
comptime BEGIN = 3
comptime FINISH = 4
comptime FIBERS = 5
comptime TRIAL = 6
comptime COLLECT = 7
comptime COMMIT = 8
comptime CLOSE = 9
comptime REVERT = 10
comptime SHELLS = 11

comptime Raw = Pointer[UInt8, MutUntrackedOrigin]
comptime Data = Pointer[Float64, MutUntrackedOrigin]


@fieldwise_init
struct Analysis(Movable):
    var count: Int
    var value_count: Int
    var starts: Pointer[List[Int], ImmUntrackedOrigin]
    var order: Pointer[List[Int], ImmUntrackedOrigin]
    var scale_row: Pointer[List[Int32], ImmUntrackedOrigin]
    var panels: Pointer[List[Int], ImmUntrackedOrigin]
    var row_ptr: Pointer[List[Int], ImmUntrackedOrigin]
    var rows: Pointer[List[Int32], ImmUntrackedOrigin]
    var columns: Pointer[List[Int], ImmUntrackedOrigin]
    var incoming_ptr: Pointer[List[Int], ImmUntrackedOrigin]
    var incoming: Pointer[List[PanelUpdate], ImmUntrackedOrigin]
    var input: Pointer[List[UInt32], ImmUntrackedOrigin]
    var scatter: Pointer[List[UInt32], ImmUntrackedOrigin]


@fieldwise_init
struct Sweep(Movable):
    var count: Int
    var stride: Int
    var family: Int
    var groups: Pointer[List[Int32], ImmUntrackedOrigin]
    var params: Pointer[List[Float64], ImmUntrackedOrigin]
    var geometry: Pointer[List[Float64], ImmUntrackedOrigin]


@fieldwise_init
struct ShellSweep(Movable):
    var count: Int
    var groups: Pointer[List[Int32], ImmUntrackedOrigin]
    var layer_counts: Pointer[List[Int32], ImmUntrackedOrigin]
    var concrete: Pointer[List[Float64], ImmUntrackedOrigin]
    var rebar: Pointer[List[Float64], ImmUntrackedOrigin]


@fieldwise_init
struct Factor(Movable):
    var values: Pointer[List[Float64], ImmUntrackedOrigin]
    var scale: Pointer[List[Float64], MutUntrackedOrigin]


struct Result(Movable):
    var state: Optional[Raw]
    var data: Data
    var error: String

    def __init__(out self):
        self.state = None
        self.data = Data.unsafe_dangling()
        self.error = ""
