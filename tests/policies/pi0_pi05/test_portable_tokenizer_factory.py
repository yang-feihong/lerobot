from types import SimpleNamespace

import pytest

from lerobot.policies import factory
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05 import processor_pi05


@pytest.mark.parametrize('explicit', [False, True])
def test_factory_relocates_serialized_tokenizer_without_mutating_overrides(monkeypatch, explicit):
    calls = []

    def load(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(steps=[])

    monkeypatch.setattr(factory.PolicyProcessorPipeline, 'from_pretrained', load)
    monkeypatch.setattr(factory, '_reconnect_relative_absolute_steps', lambda *args: None)
    monkeypatch.setattr(processor_pi05, 'reconcile_pi05_action_representation_processors',
                        lambda cfg, pre, post, *args: (pre, post))
    monkeypatch.setattr(processor_pi05, 'validate_action_history_normalizer', lambda *args: None)
    cfg = PI05Config(device='cpu', policy_tokenizer_artifact_id='local_tokenizer',
                     policy_tokenizer_sha256='a'*64)
    overrides = {'tokenizer_processor': {'max_length': 200}}
    if explicit:
        overrides['tokenizer_processor']['tokenizer_name'] = '/explicit/tokenizer'
    factory.make_pre_post_processors(cfg, pretrained_path='/base', preprocessor_overrides=overrides)
    actual = calls[0]['overrides']['tokenizer_processor']
    assert actual['tokenizer_name'] == ('/explicit/tokenizer' if explicit else 'artifact://local_tokenizer')
    assert actual['max_length'] == 200
    if not explicit:
        assert 'tokenizer_name' not in overrides['tokenizer_processor']
