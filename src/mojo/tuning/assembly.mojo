"""Batch sizes and work estimates for element assembly."""

comptime FIBER3D_WORK_PER_WORKER = 8192
comptime SHELL_REBAR_SLOTS_PER_WORKER = 16384

comptime FRAME2D_BATCH = 2048

comptime FRAME2D_MINIMUM_WORK = 384

# Elements computed per parallel batch; bounds the result buffers to about
# 2.5 MB per batch. A sweep of several batches keeps two, so it can scatter one
# while the next computes.
comptime FRAME3D_BATCH: Int = 2048

# A fiber trial is the unit of work. Elastic elements contribute a small fixed
# equivalent for their geometry and global response.
comptime FRAME3D_MINIMUM_WORK: Int = 512

comptime FRAME3D_BASE_WORK = 16

# Bound result storage to about 2.5 MB per batch, even for very large models.
# A sweep of several batches keeps two, so it can scatter one while the next
# computes.
comptime SHELL_BATCH_SIZE = 512

# The estimate charges for each Gauss point and its nonlinear layers, plus
# the force and tangent work. Cached elastic shells only apply a matrix.
comptime SHELL_MINIMUM_WORK = 1024

comptime SHELL_ELASTIC_FORCE_MINIMUM_WORK = 16384
comptime SHELL_ASD_TRIANGLE_WORK = 256
comptime SHELL_MITC9_WORK = 512
comptime SHELL_LAYERED_BASE_WORK = 32
comptime SHELL_LAYER_WORK = 8
comptime SHELL_NONLINEAR_WORK = 128
comptime SHELL_ELASTIC_WORK = 8

comptime CONTINUUM_BATCH_SIZE = 512
comptime CONTINUUM_MINIMUM_WORK = 4096
comptime CONTINUUM_NONLINEAR_POINT_WORK = 6

comptime SURFACE_BATCH_SIZE = 256
# Bound a batch of u-p matrices to about 2 MB. A sweep of several
# batches keeps two, so it can scatter one while the next computes.
comptime SURFACE_BATCH_MATRIX_ENTRIES = 262144
comptime SURFACE_MINIMUM_WORK = 512
comptime SURFACE_MATRIX_WORK_DIVISOR = 4
comptime SURFACE_NONLINEAR_POINT_WORK = 256
