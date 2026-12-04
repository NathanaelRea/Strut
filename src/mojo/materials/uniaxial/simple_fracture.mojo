struct SimpleFractureHistory(ImplicitlyCopyable, Movable):
    var start_compression: Float64
    var committed_start_compression: Float64
    var failed: Bool
    var committed_failed: Bool

    def __init__(out self):
        self.start_compression = 0.0
        self.committed_start_compression = 0.0
        self.failed = False
        self.committed_failed = False

    def commit(mut self):
        self.committed_start_compression = self.start_compression
        self.committed_failed = self.failed

    def revert(mut self):
        self.start_compression = self.committed_start_compression
        self.failed = self.committed_failed
