comptime TFPVector = Array[Float64, 8]
comptime TFPMatrix = Array[TFPVector, 8]
comptime TFPEnds = Array[Float64, 4]


@fieldwise_init
struct TFPParameters(Copyable, Movable):
    var radii: TFPEnds
    var outside: TFPEnds
    var inside: TFPEnds
    var friction: TFPEnds
    var heights: TFPEnds
    var initial_height: Float64
    var preload: Float64
    var yield_displacement: Float64
    var vertical_stiffness: Float64


struct TFPResponse(Copyable, Movable):
    var force: TFPEnds
    var horizontal: TFPEnds
    var rim: TFPVector
    var plastic: TFPVector
    var interface_displacement: TFPVector
    var last_rim_increment: TFPVector
    var compression: Float64

    def __init__(out self, compression: Float64):
        self.force = TFPEnds(fill=0.0)
        self.horizontal = TFPEnds(fill=0.0)
        self.rim = TFPVector(fill=0.0)
        self.plastic = TFPVector(fill=0.0)
        self.interface_displacement = TFPVector(fill=0.0)
        self.last_rim_increment = TFPVector(fill=0.0)
        self.compression = compression


struct TFPHistory(Copyable, Movable):
    var trial: TFPResponse
    var committed: TFPResponse
    var tangent: TFPMatrix

    def __init__(out self, preload: Float64):
        self.trial = TFPResponse(preload)
        self.committed = TFPResponse(preload)
        self.tangent = TFPMatrix(fill=TFPVector(fill=0.0))

    def commit(mut self):
        self.committed = self.trial.copy()
