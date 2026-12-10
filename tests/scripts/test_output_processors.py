from threading import Barrier, Thread
from types import SimpleNamespace as NS

import pytest
import torch

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.processor import UnnormalizerProcessorStep
from lerobot.processor.relative_action_processor import RelativeActionsProcessorStep, AbsoluteActionsProcessorStep
from lerobot.scripts.pi05_processor_cache import isolate_action_unnormalizers, PostprocessInputContext
from lerobot.types import TransitionKey
from lerobot.utils.constants import OBS_STATE
from lerobot.scripts import pi05_vla_server as api
from test_engine_output_pipeline import engine, packet, wait_record


def normalizer():
    return UnnormalizerProcessorStep(
        features={'action':PolicyFeature(FeatureType.ACTION,(3,))},
        norm_map={FeatureType.ACTION:NormalizationMode.MEAN_STD},
        stats={'action':{'mean':torch.tensor([.1,.2,.3]),'std':torch.tensor([.4,.5,.6])}})


def test_output_and_rtc_own_independent_movable_tensor_statistics():
    step = normalizer()
    processor = NS(steps=[step])
    output,rtc = isolate_action_unnormalizers(processor,'cpu')
    assert processor.steps[0] is output and rtc is not output
    assert output._tensor_stats is not rtc._tensor_stats
    assert output._tensor_stats['action'] is not rtc._tensor_stats['action']
    value = torch.ones(50,3)
    expected = output({TransitionKey.ACTION:value})[TransitionKey.ACTION]
    actual = rtc({TransitionKey.ACTION:value.double()})[TransitionKey.ACTION]
    assert output._tensor_stats['action']['mean'].dtype == torch.float32
    assert rtc._tensor_stats['action']['mean'].dtype == torch.float64
    torch.testing.assert_close(actual.float(),expected,rtol=1e-6,atol=1e-6)


@pytest.mark.parametrize('count',[0,2])
def test_ambiguous_action_processor_is_rejected_at_initialization(count):
    with pytest.raises(ValueError,match='Expected one action unnormalizer'):
        isolate_action_unnormalizers(NS(steps=[normalizer() for _ in range(count)]),'cpu')


@pytest.mark.skipif(not torch.cuda.is_available(),reason='local CUDA tensor ownership check')
def test_cpu_output_and_gpu_rtc_do_not_migrate_shared_statistics():
    output,rtc = isolate_action_unnormalizers(NS(steps=[normalizer()]),'cuda:0')
    barrier = Barrier(2)
    errors = []
    def run(step,device):
        try:
            value = torch.ones(50,3,device=device)
            barrier.wait(timeout=3)
            for _ in range(16):
                result = step({TransitionKey.ACTION:value})[TransitionKey.ACTION]
                assert result.device == torch.device(device)
                assert all(x.device==torch.device(device) for x in step._tensor_stats['action'].values())
        except BaseException as exc:
            errors.append(exc)
    workers = [Thread(target=run,args=(output,'cpu')),Thread(target=run,args=(rtc,'cuda:0'))]
    for worker in workers:worker.start()
    for worker in workers:worker.join(5)
    assert all(not worker.is_alive() for worker in workers)
    assert not errors


@pytest.mark.skipif(not torch.cuda.is_available(),reason='local CUDA source snapshot check')
def test_output_anchor_is_cpu_owned_before_source_can_change():
    relative = RelativeActionsProcessorStep(enabled=True)
    absolute = AbsoluteActionsProcessorStep(enabled=True,relative_step=relative)
    context = PostprocessInputContext(NS(steps=[absolute]))
    state = torch.tensor([[1.,2.,3.]],device='cuda:0')
    relative({TransitionKey.OBSERVATION:{OBS_STATE:state}})
    snapshot = context.capture()
    assert snapshot[0][1].get_cached_state().device.type == 'cpu'
    state.zero_()
    context.bind(snapshot)
    result = absolute({TransitionKey.ACTION:torch.ones(1,1,3)})[TransitionKey.ACTION]
    torch.testing.assert_close(result,torch.tensor([[[2.,3.,4.]]]),rtol=0,atol=0)


def test_publication_has_no_duplicate_synchronous_log_sink(monkeypatch):
    p = engine()
    metrics = dict(call=1,mode='infer_prepared',api_ms=.1,rpc_ms=.2,owner_pid=1)
    p.policy.runner = NS(native_rpc_metrics=metrics)
    monkeypatch.setattr(api.LOG,'info',lambda *a,**k:pytest.fail('synchronous publication log'))
    try:
        p.submit(packet(1))
        wait_record(p,1)
        p.submit(packet(2))
        wait_record(p,2)
        assert p._records[2].native_rpc_metrics == metrics
        assert len(p.calls) == 2
    finally:
        p.stop()
