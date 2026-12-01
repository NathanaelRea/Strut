"""Port of the RC build and analysis for ex7_frame3d_analyze_dynamic_eq_bidirect."""

from benchmark_models.advanced_frames import run_spatial

if "ops" not in globals():
    import openseespy.opensees as ops

run_spatial(ops, bidirect=True)
