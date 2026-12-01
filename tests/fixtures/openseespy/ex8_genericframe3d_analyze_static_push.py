"""Port of the RC build and analysis for ex8_genericframe3d_analyze_static_push."""

from benchmark_models.advanced_frames import run_spatial

if "ops" not in globals():
    import openseespy.opensees as ops

run_spatial(ops, generic=True, push=True)
