from solver.run_case.main import run_typed_case, run_case_session as run_session_stdio
from solver.run_case.input_types import CaseInput
from solver.run_case.recorder_sink import RecorderStageCallback
from solver.run_case.session import SessionProgress
from strut_io import CaseSourceInfo


def submit_case(
    var input: CaseInput,
    source: CaseSourceInfo,
    output: String,
    profile: String,
    load_us: Int,
    backend: String = "",
    explain_backend: Bool = False,
    session: Bool = False,
    recorder_stage: Optional[RecorderStageCallback] = None,
) raises:
    var progress = SessionProgress(session)
    run_typed_case(
        input^, source, output, profile, load_us, progress, backend, explain_backend, recorder_stage
    )
    if session:
        progress.protocol.reply('{"status":0}')
