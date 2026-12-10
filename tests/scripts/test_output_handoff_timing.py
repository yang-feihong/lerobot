"""Public recorder retains model release and native timings without a rollout directory."""
import json
from threading import Event, current_thread
from types import SimpleNamespace as NS

import pytest

from lerobot.scripts import pi05_vla_server as api
from lerobot.scripts.pi05_array_wire import load_arrays
from test_engine_output_pipeline import engine, packet, wait_calls, wait_record


def test_model_release_is_before_output_worker_and_blocked_consumer_preserves_next_output():
    entered,release=Event(),Event()
    def slow(actions):
        assert current_thread().name=='model-result-processing'
        if float(actions[0,0,0])==1:
            entered.set()
            assert release.wait(3)
        return actions
    p=engine(postprocessor=slow)
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        p.submit(packet(2))
        wait_calls(p,2)
        assert not p._records
        assert p._model_lock.acquire(timeout=.2), 'Result work retained the model lock'
        p._model_lock.release()
        release.set()
        wait_record(p,2)
        for seq,record in p._records.items():
            assert (record.inference_started_ns<=record.model_call_returned_ns
                    <=record.output_owned_ns<=record.prediction_finished_ns
                    <=record.model_released_ns<=record.result_submit_started_ns
                    <=record.result_processing_started_ns<=record.postprocess_lock_acquired_ns
                    <=record.output_event_ready_ns<=record.postprocess_started_ns
                    <=record.inference_finished_ns)
            assert record.model_thread_cpu_seconds>=0
            assert record.postprocess_thread_cpu_seconds>=0
            assert record.original.eq(seq).all()
    finally:
        release.set()
        p.stop()


def test_native_metrics_reach_public_worker_output_without_optional_recorder():
    p=engine()
    forward=p.policy.predict_action_chunk_in_eval
    p.policy.runner=NS()
    def predict(batch,**kwargs):
        p.policy.runner.native_rpc_metrics=dict(call=batch['source'],mode='infer_prepared',
            api_ms=1.0,rpc_ms=2.0,owner_pid=123,request_sent_ns=10,owner_received_ns=11,
            api_started_ns=12,api_finished_ns=13,response_received_ns=14)
        return forward(batch,**kwargs)
    p.policy.predict_action_chunk_in_eval=predict
    try:
        assert p.recorder.root is None
        for sequence in (1,2):
            p.submit(packet(sequence))
            wait_record(p,sequence)
        for sequence in (1,2):
            record=p._records[sequence]
            wire=api.encode_action_packet(record,binary_arrays=True)
            # This is the same packet format persisted by WholebodyService's audit.
            values=load_arrays(wire)
            metrics=json.loads(values['native_rpc_metrics'].item())
            assert metrics['call']==sequence
            assert metrics['api_started_ns']==12 and metrics['api_finished_ns']==13
            for key in ['model_call_returned_ns','output_owned_ns','model_released_ns',
                        'result_submit_started_ns','result_processing_started_ns',
                        'postprocess_lock_acquired_ns','output_event_ready_ns']:
                assert values[key].dtype.kind=='i' and values[key].item()==getattr(record,key)>0
            for key in ['model_thread_cpu_seconds','postprocess_thread_cpu_seconds']:
                assert values[key].item()==getattr(record,key)>=0
    finally:
        p.stop()


def test_non_native_output_reports_absent_metrics_not_zero_native_latency():
    p=engine()
    try:
        p.submit(packet(1))
        wait_record(p,1)
        values=api.action_packet_values(p._records[1])
        assert json.loads(values['native_rpc_metrics'].item()) is None
    finally:
        p.stop()


@pytest.mark.parametrize('raw',[False,True])
def test_owned_outputs_are_transferred_without_a_second_snapshot(raw):
    entered,release=Event(),Event()
    def slow(actions):
        if float(actions[0,0,0])==1:
            entered.set()
            assert release.wait(3)
        return actions
    p=engine(postprocessor=slow)
    forward=p.policy.predict_action_chunk_in_eval
    returned={}
    p.policy.output_storage_owned=True
    def owned(batch,**kwargs):
        actions=forward(batch,**kwargs).clone()
        logits={'head':actions[:,:,:1].clone()}
        returned[batch['source']]=(actions,logits)
        return (actions,logits) if raw else actions
    if raw:
        p.policy.predict_action_chunk_raw_in_eval=owned
        p._model_output_decoder=lambda sampled,**kwargs:sampled[0]
    else:
        p.policy.predict_action_chunk_in_eval=owned
    finish=p._finish_prediction
    observed=[]
    def check_pending(pending):
        source=pending['packet'].sim_step
        actions,logits=returned[source]
        assert pending['actions'].data_ptr()==actions.data_ptr()
        if raw:
            assert pending['raw_logits']['head'].data_ptr()==logits['head'].data_ptr()
        observed.append(source)
        return finish(pending)
    p._result_pipeline.finish=check_pending
    try:
        p.submit(packet(1))
        assert entered.wait(2)
        p.submit(packet(2))
        wait_calls(p,2)
        assert returned[1][0].eq(1).all()
        release.set()
        wait_record(p,2)
        assert observed==[1,2]
        assert p._records[1].original.eq(1).all()
        assert p._records[2].original.eq(2).all()
    finally:
        release.set()
        p.stop()
