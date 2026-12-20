"""The OpenSees commands that Strut's frontends dispatch by integer id.

`COMMANDS` is the one place that names a command, gives it an id and states
how sessions dispatch it and how Tcl renders its reply. Frontends resolve a
name to its `CommandSpec` once (Tcl when it registers the command) and then
branch on integers. Names missing from the table keep their spec's `Other` id
and dispatch by name through the model builder.
"""


struct CommandId:
    comptime Other = 0
    comptime Analyze = 1
    comptime GetTime = 2
    comptime NodeDisp = 3
    comptime NodeVel = 4
    comptime NodeAccel = 5
    comptime NodeReaction = 6
    comptime EleForce = 7
    comptime EleResponse = 8
    comptime NodePressure = 9
    comptime Eigen = 10
    comptime NumIter = 11
    comptime NumFact = 12
    comptime SolveCPU = 13
    comptime AccelCPU = 14
    comptime TotalCPU = 15
    comptime PrintA = 16
    comptime PrintB = 17
    comptime PrintX = 18
    comptime SystemSize = 19
    comptime NodeDOFs = 20
    comptime FindNodeWithID = 21
    comptime TestIter = 22
    comptime TestNorm = 23
    comptime TestNorms = 24
    comptime ModalProperties = 25
    comptime ResponseSpectrumAnalysis = 26
    comptime NodeEigenvector = 27
    comptime Exit = 28
    comptime Quit = 29
    comptime SetParameter = 30
    comptime Reset = 31
    comptime Initialize = 32
    comptime Record = 33
    comptime SetNodePressure = 34
    comptime NodeResponse = 35
    comptime NodeUnbalance = 36
    comptime SetNodeDisp = 37
    comptime SetNodeVel = 38
    comptime SetNodeAccel = 39
    comptime Reliability = 40
    comptime WipeReliability = 41
    comptime SensitivityAlgorithm = 42
    comptime ComputeGradients = 43
    comptime SensNodeDisp = 44
    comptime SensNodeVel = 45
    comptime SensNodeAccel = 46
    comptime SensNodePressure = 47
    comptime SensLambda = 48
    comptime SensSectionForce = 49
    comptime Reactions = 50
    comptime DomainChange = 51
    comptime UpdateElementDomain = 52
    comptime GetPID = 53
    comptime GetNP = 54
    # The display commands, which a session accepts and ignores.
    comptime Display = 55
    comptime SetTime = 56
    comptime LoadConst = 57
    comptime EleDynamicalForce = 58
    comptime Remove = 59
    comptime BasicForce = 60
    comptime BasicDeformation = 61
    comptime LocalForce = 62
    comptime SectionForce = 63
    comptime SectionDeformation = 64
    comptime BasicStiffness = 65
    comptime SectionStiffness = 66
    comptime SectionFlexibility = 67
    comptime SectionResponseType = 68
    comptime NodeCoord = 69
    comptime NodeMass = 70
    comptime GetParamValue = 71
    comptime GetLoadFactor = 72
    comptime SectionLocation = 73
    comptime SectionWeight = 74
    comptime SectionDisplacement = 75


struct ReplyFormat:
    """How Tcl renders a command's numeric reply (`render_query_reply`)."""

    comptime Default = 0
    # %35.20f, falling back to the shortest repr when that does not round-trip.
    comptime Fixed35_20 = 1
    # As Fixed35_20, with two spaces after each value.
    comptime Eigen35_20 = 2
    # %12.8f with a space after each value, for lists only.
    comptime Matrix12_8f = 3
    comptime General12_8g = 4
    comptime Sci35_20e = 5
    # %f, falling back to the shortest repr.
    comptime Cpu = 6
    # Load data rows (`render_load_data`), for lists only.
    comptime LoadData = 7


# `OpenSeesSession.dispatch_session` answers the command.
comptime SESSION = 1
# The command reads and changes none of the element load query state that
# `OpenSeesSession` refreshes lazily after `analyze` (`flush_load_queries`).
comptime KEEPS_LOAD_QUERIES = 2
# An element output query (`element_output_query`).
comptime ELEMENT_OUTPUT = 4
# An element output query that returns a beam matrix.
comptime BEAM_MATRIX = 8

comptime QUERY_LOG_SLOTS = 10


@fieldwise_init
struct CommandSpec(ImplicitlyCopyable, Movable):
    var name: StaticString
    var id: Int
    var flags: Int
    var reply: Int
    # Index of the live Tcl session's `__strut_query_<name>.out` log, or -1.
    var log_slot: Int

    def session(self) -> Bool:
        return self.flags & SESSION != 0

    def keeps_load_queries(self) -> Bool:
        return self.flags & KEEPS_LOAD_QUERIES != 0

    def element_output(self) -> Bool:
        return self.flags & ELEMENT_OUTPUT != 0

    def beam_matrix(self) -> Bool:
        return self.flags & BEAM_MATRIX != 0


comptime _S = SESSION
comptime _SK = SESSION | KEEPS_LOAD_QUERIES
comptime _OUT = SESSION | ELEMENT_OUTPUT
comptime _MAT = SESSION | ELEMENT_OUTPUT | BEAM_MATRIX
comptime _D = ReplyFormat.Default
comptime _F35 = ReplyFormat.Fixed35_20

comptime COMMANDS: Array[CommandSpec, 85] = [
    CommandSpec("analyze", CommandId.Analyze, _SK, _D, 0),
    CommandSpec("getTime", CommandId.GetTime, _SK, _D, 1),
    CommandSpec("nodeDisp", CommandId.NodeDisp, _SK, _F35, 2),
    CommandSpec("nodeVel", CommandId.NodeVel, _SK, _F35, 3),
    CommandSpec("nodeAccel", CommandId.NodeAccel, _SK, _F35, 4),
    CommandSpec("nodeReaction", CommandId.NodeReaction, _SK, _F35, 5),
    CommandSpec("eleForce", CommandId.EleForce, _SK, _F35, 6),
    CommandSpec("eleResponse", CommandId.EleResponse, _SK, _F35, 7),
    CommandSpec("nodePressure", CommandId.NodePressure, _SK, _F35, 8),
    CommandSpec("eigen", CommandId.Eigen, _S, ReplyFormat.Eigen35_20, 9),
    CommandSpec("numIter", CommandId.NumIter, _SK, _D, -1),
    CommandSpec("numFact", CommandId.NumFact, _SK, _D, -1),
    CommandSpec("solveCPU", CommandId.SolveCPU, _SK, ReplyFormat.Cpu, -1),
    CommandSpec("accelCPU", CommandId.AccelCPU, _SK, ReplyFormat.Cpu, -1),
    CommandSpec("totalCPU", CommandId.TotalCPU, _SK, ReplyFormat.Cpu, -1),
    CommandSpec("printA", CommandId.PrintA, _S, _D, -1),
    CommandSpec("printB", CommandId.PrintB, _S, _D, -1),
    CommandSpec("printX", CommandId.PrintX, _S, _D, -1),
    CommandSpec("systemSize", CommandId.SystemSize, _S, _D, -1),
    CommandSpec("nodeDOFs", CommandId.NodeDOFs, _S, _D, -1),
    CommandSpec("findNodeWithID", CommandId.FindNodeWithID, _S, _D, -1),
    CommandSpec("testIter", CommandId.TestIter, _SK, _D, -1),
    CommandSpec("testNorm", CommandId.TestNorm, _SK, ReplyFormat.Sci35_20e, -1),
    CommandSpec("testNorms", CommandId.TestNorms, _SK, ReplyFormat.Sci35_20e, -1),
    CommandSpec("modalProperties", CommandId.ModalProperties, _S, _D, -1),
    CommandSpec("responseSpectrumAnalysis", CommandId.ResponseSpectrumAnalysis, _S, _D, -1),
    CommandSpec("nodeEigenvector", CommandId.NodeEigenvector, _S, _F35, -1),
    CommandSpec("exit", CommandId.Exit, _S, _D, -1),
    CommandSpec("quit", CommandId.Quit, 0, _D, -1),
    CommandSpec("setParameter", CommandId.SetParameter, _S, _D, -1),
    CommandSpec("reset", CommandId.Reset, _S, _D, -1),
    CommandSpec("initialize", CommandId.Initialize, _S, _D, -1),
    CommandSpec("record", CommandId.Record, _S, _D, -1),
    CommandSpec("setNodePressure", CommandId.SetNodePressure, _S, _D, -1),
    CommandSpec("nodeResponse", CommandId.NodeResponse, _S, _F35, -1),
    CommandSpec("nodeUnbalance", CommandId.NodeUnbalance, _S, _F35, -1),
    CommandSpec("setNodeDisp", CommandId.SetNodeDisp, _SK, _D, -1),
    CommandSpec("setNodeVel", CommandId.SetNodeVel, _SK, _D, -1),
    CommandSpec("setNodeAccel", CommandId.SetNodeAccel, _SK, _D, -1),
    CommandSpec("reliability", CommandId.Reliability, _S, _D, -1),
    CommandSpec("wipeReliability", CommandId.WipeReliability, 0, _D, -1),
    CommandSpec("sensitivityAlgorithm", CommandId.SensitivityAlgorithm, _S, _D, -1),
    CommandSpec("computeGradients", CommandId.ComputeGradients, _S, _D, -1),
    CommandSpec("sensNodeDisp", CommandId.SensNodeDisp, _S, _F35, -1),
    CommandSpec("sensNodeVel", CommandId.SensNodeVel, 0, _F35, -1),
    CommandSpec("sensNodeAccel", CommandId.SensNodeAccel, 0, _F35, -1),
    CommandSpec("sensNodePressure", CommandId.SensNodePressure, 0, _F35, -1),
    CommandSpec("sensLambda", CommandId.SensLambda, 0, _F35, -1),
    CommandSpec("sensSectionForce", CommandId.SensSectionForce, _S, ReplyFormat.General12_8g, -1),
    CommandSpec("reactions", CommandId.Reactions, _S, _D, -1),
    CommandSpec("domainChange", CommandId.DomainChange, _S, _D, -1),
    CommandSpec("updateElementDomain", CommandId.UpdateElementDomain, _S, _D, -1),
    CommandSpec("getPID", CommandId.GetPID, _S, _D, -1),
    CommandSpec("getNP", CommandId.GetNP, _S, _D, -1),
    CommandSpec("prp", CommandId.Display, _S, _D, -1),
    CommandSpec("vup", CommandId.Display, _S, _D, -1),
    CommandSpec("vpn", CommandId.Display, _S, _D, -1),
    CommandSpec("vrp", CommandId.Display, _S, _D, -1),
    CommandSpec("projection", CommandId.Display, _S, _D, -1),
    CommandSpec("plane", CommandId.Display, _S, _D, -1),
    CommandSpec("port", CommandId.Display, _S, _D, -1),
    CommandSpec("fill", CommandId.Display, _S, _D, -1),
    CommandSpec("viewWindow", CommandId.Display, _S, _D, -1),
    CommandSpec("display", CommandId.Display, _S, _D, -1),
    CommandSpec("viewPort", CommandId.Display, _S, _D, -1),
    CommandSpec("setTime", CommandId.SetTime, _S, _D, -1),
    CommandSpec("loadConst", CommandId.LoadConst, _S, _D, -1),
    CommandSpec("eleDynamicalForce", CommandId.EleDynamicalForce, _S, _F35, -1),
    CommandSpec("remove", CommandId.Remove, _S, _D, -1),
    CommandSpec("basicForce", CommandId.BasicForce, _OUT, ReplyFormat.Matrix12_8f, -1),
    CommandSpec("basicDeformation", CommandId.BasicDeformation, _OUT, ReplyFormat.Matrix12_8f, -1),
    CommandSpec("localForce", CommandId.LocalForce, _OUT, _F35, -1),
    CommandSpec("sectionForce", CommandId.SectionForce, _OUT, ReplyFormat.General12_8g, -1),
    CommandSpec(
        "sectionDeformation", CommandId.SectionDeformation, _OUT, ReplyFormat.General12_8g, -1
    ),
    CommandSpec("basicStiffness", CommandId.BasicStiffness, _MAT, ReplyFormat.Matrix12_8f, -1),
    CommandSpec("sectionStiffness", CommandId.SectionStiffness, _MAT, ReplyFormat.Matrix12_8f, -1),
    CommandSpec(
        "sectionFlexibility", CommandId.SectionFlexibility, _MAT, ReplyFormat.Matrix12_8f, -1
    ),
    CommandSpec("sectionResponseType", CommandId.SectionResponseType, _MAT, _D, -1),
    CommandSpec("nodeCoord", CommandId.NodeCoord, 0, _F35, -1),
    CommandSpec("nodeMass", CommandId.NodeMass, 0, _F35, -1),
    CommandSpec("getParamValue", CommandId.GetParamValue, 0, _F35, -1),
    CommandSpec("getLoadFactor", CommandId.GetLoadFactor, 0, _F35, -1),
    CommandSpec("sectionLocation", CommandId.SectionLocation, 0, ReplyFormat.LoadData, -1),
    CommandSpec("sectionWeight", CommandId.SectionWeight, 0, ReplyFormat.LoadData, -1),
    CommandSpec("sectionDisplacement", CommandId.SectionDisplacement, 0, ReplyFormat.LoadData, -1),
]


def _table_is_consistent() -> Bool:
    # Names and log slots are unique; each log slot names one command; only
    # the display commands share an id.
    var slots = 0
    comptime for i in range(len(COMMANDS)):
        comptime row = COMMANDS[i]
        if row.id == CommandId.Other:
            return False
        if row.log_slot >= QUERY_LOG_SLOTS:
            return False
        if row.log_slot >= 0:
            slots += 1
        comptime for j in range(i + 1, len(COMMANDS)):
            comptime other = COMMANDS[j]
            if row.name == other.name:
                return False
            if row.log_slot >= 0 and row.log_slot == other.log_slot:
                return False
            if row.id == other.id and row.id != CommandId.Display:
                return False
    return slots == QUERY_LOG_SLOTS


def command_spec(name: StringSlice) -> CommandSpec:
    """The table row for `name`, or an `Other` row for builder commands."""
    comptime assert _table_is_consistent(), "inconsistent command table"
    comptime for i in range(len(COMMANDS)):
        comptime row = COMMANDS[i]
        if name == row.name:
            return row
    # Analysis loops often restate both after every step. They only replace
    # solver settings.
    if name == "test" or name == "algorithm":
        return CommandSpec("", CommandId.Other, KEEPS_LOAD_QUERIES, ReplyFormat.Default, -1)
    return CommandSpec("", CommandId.Other, 0, ReplyFormat.Default, -1)


def command_id(name: StringSlice) -> Int:
    return command_spec(name).id


def query_log_name(slot: Int) -> StaticString:
    """The command whose live query log has index `slot`."""
    comptime for i in range(len(COMMANDS)):
        comptime row = COMMANDS[i]
        if row.log_slot == slot:
            return row.name
    return ""
