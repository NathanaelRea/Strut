"""Port of the RC build and analysis for ex6_genericframe2d_analyze_static_push."""

from benchmark_models.advanced_frames import planar_frame

if "ops" not in globals():
    import openseespy.opensees as ops

planar_frame(ops, generic=True)
ops.wipe()
