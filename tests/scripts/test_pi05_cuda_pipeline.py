"""Tiny local CUDA Graph ownership test; no model/weights/robot/clock changes."""
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from test_engine_output_pipeline import engine,packet,wait_calls,wait_record


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires local CUDA tensor device')
@pytest.mark.parametrize('raw',[False,True])
def test_graph_replay_cannot_overwrite_output_under_blocked_postprocessor(raw):
    entered,release=Event(),Event()
    def finish(actions):
        assert actions.device.type == 'cpu'
        if not entered.is_set():
            entered.set();assert release.wait(5)
        return actions
    p=engine(postprocessor=finish)
    p.device=torch.device('cuda:0')
    width=len(p.model_action_names)
    with torch.inference_mode():
        source=torch.zeros((1,2,width),device=p.device)
        output=torch.empty_like(source)
        torch.cuda.synchronize(p.device)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):output.copy_(source)
    def forward(batch,**kwargs):
        source.fill_(batch['source'])
        graph.replay()
        with p.called:
            p.calls.append((batch['source'],'cuda-graph'));p.called.notify_all()
        return (output,{'head':output[:,:,:1]}) if raw else output
    if raw:
        def decode(sampled,**kwargs):
            actions,logits=sampled
            assert actions.device.type==logits['head'].device.type=='cpu'
            assert actions[:,:,:1].eq(logits['head']).all()
            return actions
        p._model_output_decoder=decode
        p.policy.predict_action_chunk_raw_in_eval=forward
    else:
        p.policy.predict_action_chunk_in_eval=forward
    try:
        p.submit(packet(1));assert entered.wait(5)
        p.submit(packet(2));wait_calls(p,2)
        assert not p._records
        release.set();wait_record(p,2)
        grip=p.action_names.index('gripper_target')
        for sequence in (1,2):
            record=p._records[sequence]
            assert record.original.eq(sequence).all()
            assert record.unsmoothed[:,grip].eq(sequence).all()
    finally:
        release.set();p.stop();torch.cuda.synchronize(p.device)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires local CUDA tensor device')
def test_gpu_ready_is_complete_on_preparation_stream_and_newer_preparation_cannot_delay_it():
    entered,release,first_ready=Event(),Event(),Event();events={};values={};streams=[]
    p=engine();p.device=torch.device('cuda:0')
    p._preparation_stream=torch.cuda.Stream(device=p.device)
    predict=p.policy.predict_action_chunk_in_eval
    class Policy:
        config=SimpleNamespace(normalization_mapping={})
        def prepare_inference_inputs(self,batch,*,prepared_images=None):
            source=batch['source']
            if source==2:entered.set();assert release.wait(5)
            streams.append(torch.cuda.current_stream(p.device).cuda_stream)
            value=torch.empty(4096,device=p.device)
            torch.cuda._sleep(1_000_000)
            value.fill_(source)
            event=torch.cuda.Event();event.record(torch.cuda.current_stream(p.device))
            events[source]=event;values[source]=value
            return value
        def predict_action_chunk_in_eval(self,batch,**kwargs):
            assert events[batch['source']].query(), 'GPU input advertised ready before transfer/preparation finished'
            assert kwargs['prepared_images'] is values[batch['source']]
            return predict(batch,**kwargs)
    p.policy=Policy()
    prepare=p._input_pipeline.prepare
    def prepared(source):
        result=prepare(source)
        if source.sim_step==1:first_ready.set()
        return result
    p._input_pipeline.prepare=prepared
    p._model_lock.acquire()
    try:
        p.submit(packet(1));assert first_ready.wait(5)
        p.submit(packet(2));assert entered.wait(5)
        p._model_lock.release()
        wait_calls(p,1);wait_record(p,1)
        assert p.calls[0][0]==1 and values[1].eq(1).all()
        release.set();wait_record(p,2)
        assert streams==[p._preparation_stream.cuda_stream]*2
    finally:
        if p._model_lock.locked():p._model_lock.release()
        release.set();p.stop();torch.cuda.synchronize(p.device)
