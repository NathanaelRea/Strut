"""Port of the generated 5×5×8 RC frame (disp_pdelta)."""

from benchmark_models.synthetic_frames import run_rc_frame

if "ops" not in globals():
    import openseespy.opensees as ops

run_rc_frame(ops, pdelta=True)
