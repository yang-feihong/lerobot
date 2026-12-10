from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from test_engine_output_pipeline import engine, packet


@pytest.mark.skipif(not torch.cuda.is_available(), reason='local CUDA tensor check')
def test_prepared_rtc_is_complete_on_private_stream_before_advertising_ready():
    p = engine()
    p.device = torch.device('cuda:0')
    p._preparation_stream = torch.cuda.Stream(device=p.device)
    p.b2_action_representation = 'pose_delta'
    p._rtc_reanchor_status = (True,False,(),'')
    previous = NS(sequence=7,source_step=0,control_epoch=7,
        original=torch.zeros(50,13),b2_anchor=np.zeros(3),ee_anchor=np.zeros(9))
    p._latest_record = previous
    p._records[7] = previous
    p._last_predicted_sequence = 7
    completed = torch.cuda.Event()
    def reanchor(prefix, record, source):
        assert torch.cuda.current_stream(p.device).cuda_stream == p._preparation_stream.cuda_stream
        torch.cuda._sleep(1_000_000)
        result = prefix+1
        completed.record(torch.cuda.current_stream(p.device))
        return result
    p._reanchor_rtc_prefix = reanchor
    source = packet(1)
    source.rtc_reference_sequence,source.rtc_reference_offset = 7,1
    try:
        p.submit(source,preparation_only=True)
        with p._input_pipeline.condition:
            assert p._input_pipeline.condition.wait_for(lambda:p._input_pipeline.ready is not None,5)
            ready = p._input_pipeline.ready
        assert ready.error is None
        assert completed.query(), 'RTC prefix readiness preceded its GPU completion'
        prefix = p._rtc_conditioning(source,0,ready.value.rtc_prefix)['prev_chunk_left_over']
        assert prefix.device == p.device and prefix.shape == (49,13)
        assert prefix.eq(1).all()
        assert not p.calls
    finally:
        p.stop()
        torch.cuda.synchronize(p.device)
