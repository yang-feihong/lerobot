"""EE-only migration keeps learned geometry without historical command context."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lerobot.policies.pi05.action_history import action_history_schema
from lerobot.policies.pi05.b2_action_transform import DATASET_ACTION_NAMES
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.ee_reference_contract import (
    EE_ONLY, assert_checkpoint_inference_supported, is_reference_only_migration,
)
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, PI05Pytorch, _mem_temporal_pos_emb
from lerobot.policies.pi05.processor_pi05 import (
    OBS_ACTION_HISTORY, _action_history_steps, _ee_reference_kwargs,
    Pi05ActionRepresentationProcessorStep,
)
from lerobot.types import TransitionKey
from lerobot.utils.command_reference import MOUNT_DELTA_KEY


def config():
    cfg=PI05Config(device='cpu',state_action_encoding='continuous',state_num_frames=3,
        action_history_enabled=False,ee_reference_input_mode=EE_ONLY,
        z1_action_representation='ee_state_delta',ee_delta_reference='previous_command',
        ee_delta_rotation_representation='rotvec',ee_supervision_source='recorded_action',
        ee_reference_fallback='supervision_mount_v1',chunk_size=2,n_action_steps=2)
    cfg.ee_state_anchor_indices=list(range(49,58))
    cfg.dataset_state_feature_names=[f's{i}' for i in range(58)]
    cfg.dataset_state_feature_names[:2]=['b2_trunk_roll','b2_trunk_pitch']
    cfg.control_frequency_hz=50.
    return cfg


@pytest.mark.parametrize('mode',['active','inactive','reset','missing'])
def test_reference_and_supervision_share_the_same_anchor_without_changing_expert(mode):
    cfg=config();split,_=_action_history_steps(cfg,None)
    assert split.history_length==1
    raw=torch.zeros(1,3,25)
    raw[...,5:11]=torch.tensor([1.,0.,0.,0.,1.,0.])
    raw[...,11]=torch.tensor([.2,.4,.5])
    pad=torch.zeros(1,3,dtype=torch.bool)
    if mode=='inactive':raw[0,0,3]=1
    if mode=='reset':raw[0,0,4]=1
    if mode=='missing':pad[0,0]=True
    original=raw.clone()
    state=torch.zeros(1,3,58)
    state[...,49:55]=torch.tensor([1.,0.,0.,0.,1.,0.])
    state[...,55]=.3
    transition={TransitionKey.ACTION:raw,TransitionKey.OBSERVATION:{
        'observation.state':state,MOUNT_DELTA_KEY:torch.tensor([[-.06,0.,.03]])},
        TransitionKey.COMPLEMENTARY_DATA:{'action_is_pad':pad}}
    result=split(transition)
    history=result[TransitionKey.OBSERVATION][OBS_ACTION_HISTORY]
    extra=result[TransitionKey.COMPLEMENTARY_DATA]
    names=action_history_schema(cfg)[0]
    ee=[i for i,n in enumerate(names) if n.startswith('height_invariant_ee_')]
    expected=original[:,0,5:14].clone() if mode=='active' else state[:,-1,49:58].clone()
    if mode!='active':expected[:,6:]+=torch.tensor([-.06,0.,.03])
    torch.testing.assert_close(history[:,0,ee],expected)
    assert not extra[OBS_ACTION_HISTORY+'_is_pad'].any()
    assert not extra[OBS_ACTION_HISTORY+'_feature_is_pad'][...,ee].any()
    assert extra[OBS_ACTION_HISTORY+'_feature_is_pad'].sum()==len(names)-9
    torch.testing.assert_close(result[TransitionKey.ACTION],original[:,1:])
    step=Pi05ActionRepresentationProcessorStep(dt=.02,z1_representation='ee_state_delta',
        ee_delta_rotation_representation='rotvec',ee_supervision_source='recorded_action',
        state_history_length=3,ee_state_anchor_indices=tuple(range(49,58)),**_ee_reference_kwargs(cfg))
    step.record_reference_anchor=True
    encoded=step(result)
    torch.testing.assert_close(encoded[TransitionKey.COMPLEMENTARY_DATA]['ee_reference_anchor'],expected)
    torch.testing.assert_close(raw,original)
    # Deliberately nonzero normalized values: only the explicit feature mask
    # removes context; a physical zero before normalization is insufficient.
    policy=PI05Policy.__new__(PI05Policy);policy.config=cfg
    normalized=history+7
    batch={OBS_ACTION_HISTORY:normalized,OBS_ACTION_HISTORY+'_feature_is_pad':extra[OBS_ACTION_HISTORY+'_feature_is_pad']}
    value=policy._prepare_action_history(batch,1)
    torch.testing.assert_close(value[...,ee],normalized[...,ee])
    assert not value.masked_select(extra[OBS_ACTION_HISTORY+'_feature_is_pad']).any()
    batch[OBS_ACTION_HISTORY+'_feature_is_pad']=torch.zeros_like(history,dtype=torch.bool)
    forced=policy._prepare_action_history(batch,1)
    non_ee=[i for i in range(len(names)) if i not in ee]
    assert not forced[...,non_ee].any(), 'A client cannot re-enable non-EE command context'


def test_legacy_keeps_all_tokens_and_original_temporal_encoding():
    cfg=PI05Config(device='cpu',state_action_encoding='continuous',action_history_enabled=True)
    policy=PI05Policy.__new__(PI05Policy);policy.config=cfg
    history=torch.randn(2,12,21);mask=torch.ones(2,12,dtype=torch.bool)
    selected,valid=policy._select_command_memory({},history,mask)
    assert selected is history and valid is mask
    model=PI05Pytorch.__new__(PI05Pytorch);torch.nn.Module.__init__(model)
    model.config=cfg;model.gradient_checkpointing_enabled=False
    model.action_memory_proj=torch.nn.Linear(32,24)
    padded=torch.nn.functional.pad(history,(0,11))
    expected=model.action_memory_proj(padded)+_mem_temporal_pos_emb(
        12,24,'cpu',torch.float32,step_scale=.04,include_current=False)[None]
    torch.testing.assert_close(model.embed_action_memory(history,mask),expected)


def test_real_1106_1108_content_admission_and_recent_rejection():
    root=Path('/models/trained/pi05')
    if not root.exists():pytest.skip('Requires read-only local checkpoint mount')
    prefixes=['20261106_180412','20261108_193934','20261108_194101']
    for prefix in prefixes:
        run=next(root.glob(prefix+'*'))
        for path in (run/'checkpoints').glob('[0-9]*/pretrained_model'):
            assert_checkpoint_inference_supported(path)
    recent=list(root.glob('20261130*/checkpoints/*/pretrained_model'))+list(root.glob('202612*/checkpoints/*/pretrained_model'))
    assert recent
    for path in recent:
        if not (path/'config.json').exists():continue
        with pytest.raises(ValueError,match='Unsupported historical full-command'):
            assert_checkpoint_inference_supported(path)


def test_migration_metadata_does_not_allow_unrelated_changes():
    old={'memory':{'action_history':{'enabled':True,'feature_names':['ee'],
        'projection_input_dim':32,'ee_semantics':'v2','source_representation':'recorded'}},'action':{'chunk_size':50}}
    new=copy.deepcopy(old);new['memory']['action_history'].update(input_mode=EE_ONLY,historical_commands_enabled=False)
    assert is_reference_only_migration(old,new)
    new['action']['chunk_size']=100
    assert not is_reference_only_migration(old,new)


def test_explicit_resume_migration_preserves_source_and_records_optimizer_step(tmp_path,monkeypatch):
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    cfg=config()
    cfg.ee_reference_input_mode='legacy_history'
    cfg.action_history_enabled=True
    cfg.io_schema_resolved=True
    root=tmp_path/'old/checkpoints/061500/pretrained_model'
    root.mkdir(parents=True)
    cfg._save_pretrained(root)
    data=DatasetConfig(repo_id='test')
    saved={'output_dir':str(tmp_path/'old'),'dataset':{
        'semantic_task_namespaces':[], 'semantic_task_source_groups':{},
        'semantic_domain_weights':data.semantic_domain_weights,
        'semantic_instruction_domain_weights':data.semantic_instruction_domain_weights}}
    (root/'train_config.json').write_text(json.dumps(saved))
    state=root.parent/'training_state'
    state.mkdir()
    (state/'training_step.json').write_text('{"step":61500}')
    original={path.name:path.read_bytes() for path in root.iterdir() if path.is_file()}
    monkeypatch.setattr('lerobot.configs.train.parser.parse_arg',lambda key:
        str(root/'train_config.json') if key=='config_path' else None)
    train=TrainPipelineConfig(dataset=data,policy=cfg,resume=True,resume_ee_reference_only=True,
        output_dir=tmp_path/'new')
    train.wandb.resume_training_run=False
    train._resolve_resume_checkpoint()
    assert train.policy.ee_reference_input_mode==EE_ONLY
    assert not train.policy.action_history_enabled
    assert train.checkpoint_path==root.parent
    assert train.ee_reference_migration['source_step']==61500
    assert train.resume_with_updated_training_objective
    assert {path.name:path.read_bytes() for path in root.iterdir() if path.is_file()}==original


def test_new_checkpoint_inference_requires_matching_persisted_processors_and_statistics(tmp_path):
    cfg=config();cfg.io_schema_resolved=True
    cfg._save_pretrained(tmp_path)
    stats={'schema':{'ee_reference_input_mode':EE_ONLY}}
    processor={'steps':[{'registry_name':'pi05_split_action_history_processor',
        'config':{'ee_reference_input_mode':EE_ONLY,'history_length':1}}]}
    (tmp_path/'pi05_transformed_action_stats.json').write_text(json.dumps(stats))
    (tmp_path/'policy_preprocessor.json').write_text(json.dumps(processor))
    assert_checkpoint_inference_supported(tmp_path)
    stats['schema'].pop('ee_reference_input_mode')
    (tmp_path/'pi05_transformed_action_stats.json').write_text(json.dumps(stats))
    with pytest.raises(ValueError,match='trained statistics and processors'):
        assert_checkpoint_inference_supported(tmp_path)


def test_checkpoint_save_consumes_migration_flag_but_retains_provenance(tmp_path,monkeypatch):
    from lerobot.common.train_utils import save_checkpoint
    from unittest.mock import Mock
    cfg=config()
    train=SimpleNamespace(peft=None,policy=cfg,resume_ee_reference_only=True,
        resume_with_updated_training_objective=True,
        ee_reference_migration={'source_step':61500},save_pretrained=Mock())
    # Observe the COPY passed to saving, not the original in-memory cfg.
    class Train(SimpleNamespace):
        def save_pretrained(self,path):
            path.mkdir(parents=True,exist_ok=True)
            (path/'train_config.json').write_text(json.dumps({
                'resume_ee_reference_only':self.resume_ee_reference_only,
                'resume_with_updated_training_objective':self.resume_with_updated_training_objective}))
    train=Train(**{k:v for k,v in train.__dict__.items() if k!='save_pretrained'})
    policy=Mock(config=cfg)
    monkeypatch.setattr('lerobot.common.train_utils.save_training_state',lambda *args,**kwargs:None)
    save_checkpoint(tmp_path/'062000',62000,train,policy,optimizer=None)
    saved=json.loads((tmp_path/'062000/pretrained_model/train_config.json').read_text())
    assert saved=={'resume_ee_reference_only':False,'resume_with_updated_training_objective':False}
    assert json.loads((tmp_path/'062000/pretrained_model/ee_reference_migration.json').read_text())=={'source_step':61500}
    assert train.resume_ee_reference_only is True


def test_fresh_base_initialization_is_not_a_legacy_command_checkpoint(tmp_path):
    from lerobot.policies.pi05.ee_reference_contract import assert_policy_inference_supported
    (tmp_path/'config.json').write_text('{"action_history_enabled":false}')
    cfg=config();cfg.pretrained_path=tmp_path
    assert_policy_inference_supported(cfg)
    (tmp_path/'config.json').write_text('{"action_history_enabled":true}')
    with pytest.raises(ValueError,match='before explicit migration training'):
        assert_policy_inference_supported(cfg)


def test_migration_flag_is_not_a_fresh_training_shortcut():
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    cfg=TrainPipelineConfig(dataset=DatasetConfig(repo_id='test'),policy=config(),resume_ee_reference_only=True)
    with pytest.raises(ValueError,match='requires resume'):
        cfg.validate()


def test_saved_ee_protocol_cannot_be_disabled_or_reinterpreted(tmp_path):
    from lerobot.policies.pi05.ee_reference_contract import assert_policy_inference_supported
    (tmp_path/'config.json').write_text('{"ee_reference_input_mode":"ee_reference_only_v1","action_history_enabled":false}')
    cfg=PI05Config(device='cpu');cfg.pretrained_path=tmp_path
    with pytest.raises(ValueError,match='cannot infer with a legacy'):
        assert_policy_inference_supported(cfg)
