"""Use production method bodies, with no model or hardware imports."""
import ast
from dataclasses import dataclass,replace
from pathlib import Path
from threading import Condition,Event,RLock
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from test_split_admission import LatestReadyInput,ready

@dataclass(frozen=True)
class Packet:
    control_epoch:int=7
    sim_step:int=12
    active_sequence:int=-1
    active_index:int=0
    state:object=None
    image:object=None
    history:object=None
    inference_delay_steps:int=0
    rtc_reference_sequence:int=-1
    rtc_reference_offset:int=0
    rtc_execution_horizon:int=0
    request_id:int=0

def engine(prepare):
    path=Path(__file__).parents[2]/"src/lerobot/scripts/pi05_vla_server.py"
    tree=ast.parse(path.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="AsyncRTCPolicy")
    cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ("submit","reserve_ready_input","commit_ready_input")]
    tree.body=[cls]
    scope=dict(ObservationPacket=Packet,replace=replace,InferenceBusyError=RuntimeError)
    exec(compile(tree,str(path),"exec"),scope)
    e=scope["AsyncRTCPolicy"]()
    e._stop=Event()
    e.stop_on_model_task_complete=False
    e._mailbox_condition=Condition(RLock())
    e._records_lock=Condition()
    e._control_epoch=7
    e._mailbox=None
    e._mailbox_version=0
    e._records={}
    e.recorder=SimpleNamespace(observation=Mock())
    e._result_pipeline=SimpleNamespace(reset=Mock())
    e._input_pipeline=LatestReadyInput(prepare)
    e._input_pipeline.start()
    return e

def test_full_inputs_reused_and_only_rtc_context_is_late_bound():
    prepared=object();calls=[]
    e=engine(lambda p:calls.append(p) or prepared)
    p=Packet(state=object(),image=object(),history=object(),active_sequence=10,active_index=5)
    try:
        assert e.submit(p,preparation_only=True)
        ready(e._input_pipeline,1)
        assert e._input_pipeline.take(0) is None
        e.recorder.observation.assert_not_called()
        selected=e.reserve_ready_input()
        assert selected.packet is p
        committed=e.commit_ready_input(selected.version,request_id=8,rtc=dict(reference_sequence=11,reference_offset=3,delay_steps=7,execution_horizon=10))
        result=e._input_pipeline.take(0)
        assert result is committed and result.value is prepared
        assert result.packet.state is p.state and result.packet.image is p.image and result.packet.history is p.history
        assert result.packet.active_sequence==10 and result.packet.active_index==5
        assert result.packet.rtc_reference_sequence==11 and result.packet.inference_delay_steps==7
        assert result.packet.request_id==8 and p.rtc_reference_sequence==-1
        assert calls==[p]
        e.recorder.observation.assert_called_once_with(result.packet)
    finally:e._input_pipeline.close()

def test_new_source_epoch_cancels_old_reserved_input():
    e=engine(lambda p:p)
    try:
        e.submit(Packet(),preparation_only=True);ready(e._input_pipeline,1)
        selected=e.reserve_ready_input()
        e.submit(Packet(control_epoch=8),preparation_only=True)
        with pytest.raises(ValueError,match="reservation"):
            e.commit_ready_input(selected.version,request_id=1,rtc=dict(reference_sequence=-1,reference_offset=0,delay_steps=0,execution_horizon=0))
        e.recorder.observation.assert_not_called()
        assert e._input_pipeline.take(0) is None
    finally:e._input_pipeline.close()

def test_commit_does_not_wait_for_newer_preparation():
    entered,release=Event(),Event()
    def prepare(p):
        if p.sim_step==13:entered.set();assert release.wait(2)
        return ("ready",p.sim_step)
    e=engine(prepare)
    try:
        e.submit(Packet(),preparation_only=True);ready(e._input_pipeline,1)
        e.submit(Packet(sim_step=13),preparation_only=True);assert entered.wait(2)
        selected=e.reserve_ready_input()
        e.commit_ready_input(selected.version,request_id=1,rtc=dict(reference_sequence=-1,reference_offset=0,delay_steps=0,execution_horizon=0))
        assert e._input_pipeline.take(0).value==("ready",12)
    finally:release.set();e._input_pipeline.close()
