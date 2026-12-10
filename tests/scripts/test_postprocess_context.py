from types import SimpleNamespace
import pytest
torch=pytest.importorskip("torch")
from lerobot.processor.relative_action_processor import RelativeActionsProcessorStep,AbsoluteActionsProcessorStep
from lerobot.scripts.pi05_processor_cache import PostprocessInputContext
from lerobot.types import TransitionKey
from lerobot.utils.constants import OBS_STATE

def test_output_reference_stays_with_selected_input_while_preparation_advances():
    source=RelativeActionsProcessorStep(enabled=True)
    output=AbsoluteActionsProcessorStep(enabled=True,relative_step=source)
    contexts=PostprocessInputContext(SimpleNamespace(steps=[output]))
    source({TransitionKey.OBSERVATION:{OBS_STATE:torch.tensor([[1.,2.,3.]])}})
    old=contexts.capture()
    contexts.bind(old)
    source({TransitionKey.OBSERVATION:{OBS_STATE:torch.tensor([[10.,20.,30.]])}})
    new=contexts.capture()
    actions=torch.tensor([[[.5,.5,.5]]])
    result=output({TransitionKey.ACTION:actions})[TransitionKey.ACTION]
    torch.testing.assert_close(result,torch.tensor([[[1.5,2.5,3.5]]]),rtol=0,atol=0)
    contexts.bind(new)
    result=output({TransitionKey.ACTION:actions})[TransitionKey.ACTION]
    torch.testing.assert_close(result,torch.tensor([[[10.5,20.5,30.5]]]),rtol=0,atol=0)
    assert source.get_cached_state().tolist()==[[10.,20.,30.]]

def test_context_owns_state_snapshot_and_empty_context_is_supported():
    source=RelativeActionsProcessorStep(enabled=True)
    output=AbsoluteActionsProcessorStep(enabled=True,relative_step=source)
    contexts=PostprocessInputContext(SimpleNamespace(steps=[output]))
    state=torch.tensor([[1.,2.,3.]])
    source({TransitionKey.OBSERVATION:{OBS_STATE:state}})
    saved=contexts.capture()
    state.zero_()
    contexts.bind(saved)
    assert output.relative_step.get_cached_state().tolist()==[[1.,2.,3.]]
    empty=PostprocessInputContext(SimpleNamespace(steps=[]))
    assert empty.capture()==()
    empty.bind(())


def test_full_preprocessor_does_not_wait_for_busy_model_lock():
    from threading import Event, Lock, Thread
    from lerobot.scripts.pi05_vla_server import AsyncRTCPolicy
    policy = AsyncRTCPolicy.__new__(AsyncRTCPolicy)
    policy._model_lock = Lock()
    policy._preparation_lock = Lock()
    policy.chunk_scheduling_mode = 'SYNC'
    policy.policy = SimpleNamespace()
    raw = {'history': object(), 'source_state': object(), 'images': object()}
    policy._make_batch = lambda packet: raw
    def preprocess(batch):
        assert batch is raw
        return dict(tokens='complete', normalized_state=batch['source_state'],
                    selected_history=batch['history'], processed_images=batch['images'])
    policy.preprocessor = preprocess
    policy._postprocess_input_context = SimpleNamespace(capture=lambda: ())
    completed = Event()
    results = []
    def prepare():
        results.append(policy._prepare_input(SimpleNamespace(scheduling_mode='SYNC')))
        completed.set()
    with policy._model_lock:
        worker = Thread(target=prepare)
        worker.start()
        independent = completed.wait(1)
    worker.join(2)
    assert independent, 'Complete input preparation waited for model inference'
    assert results[0].batch['tokens'] == 'complete'
    assert results[0].batch['selected_history'] is raw['history']
