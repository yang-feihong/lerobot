import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from datasets import Dataset
from lerobot.policies.pi05.b2_action_transform import (
    CONTROL_EXTENDED_DATASET_ACTION_NAMES, DATASET_ACTION_NAMES,
    action_schema_kwargs, b2_execution_action_names,
)
from lerobot.policies.pi05.transformed_action_stats import (
    compute_transformed_action_stats, restore_immutable_resume_statistics,
    restore_immutable_initialization_statistics,
    save_transformed_action_stats,
)


class ResumeStatisticsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        root = self.base/'release_history/recipe'/('a'*64)
        root.mkdir(parents=True)
        actions = np.zeros((6, 25), dtype=np.float32)
        actions[:,5] = actions[:,9] = 1
        actions[:,11] = np.arange(6)*.01
        actions[:,14] = [-1,0,-1,0,-1,0]
        actions[:,16:25] = actions[:,5:14]
        self.dataset = SimpleNamespace(root=root,repo_id='local/test',num_frames=6,num_episodes=2,
            meta=SimpleNamespace(fps=50.,features={'action':{'names':list(CONTROL_EXTENDED_DATASET_ACTION_NAMES)}}),
            hf_dataset=Dataset.from_dict({'action':actions.tolist(),'episode_index':[0,0,0,1,1,1],'frame_index':[0,1,2,0,1,2]}))
        self.policy = SimpleNamespace(model_ee_frame=None,io_schema_resolved=True,
            action_dt_seconds=.02,control_frequency_hz=50.,chunk_size=50,
            b2_action_representation='velocity',z1_action_representation='ee_delta',
            ee_delta_rotation_representation='rotvec',action_predict_arm_teleop_inactive=True,
            action_predict_arm_reset=True,action_predict_ee_pose=True,action_predict_gripper=True,
            action_predict_task_complete=True,action_predict_task_blocked=False,
            dataset_action_feature_names=list(CONTROL_EXTENDED_DATASET_ACTION_NAMES),
            b2_global_pose_state_indices=None,ee_supervision_source='recorded_action',
            ee_target_dataset_semantics='joint_control_inactive_interpolated',
            ee_delta_supervision_mode='active_only',gripper_target_representation='continuous_position')
        self.policy.action_feature_names = b2_execution_action_names(list(DATASET_ACTION_NAMES),**action_schema_kwargs(self.policy))
        payload = compute_transformed_action_stats(self.dataset,self.policy)
        self.path = self.base/'checkpoint/pi05_transformed_action_stats.json'
        save_transformed_action_stats(payload,self.path)
        self.saved = json.loads(self.path.read_text())
        self.current = {'seed':1000,'policy':{'chunk_size':50},'dataset':dict(
            episodes=[0,1],eval_split=.1,random_semantic_view=True,
            semantic_exclude_incomplete_static_starts=True,semantic_phase_weights={},
            semantic_source_weights={},semantic_domain_weights={'simulation':3,'real':1},
            semantic_instruction_domain_weights={})}
        self.path.with_name('train_config.json').write_text(json.dumps(self.current))
        self.training = SimpleNamespace(resume=True,resume_with_updated_dataset=False,
            resume_with_updated_training_objective=False,to_dict=lambda:copy.deepcopy(self.current))
        self.semantic = dict(semantic_views=None,semantic_phases=[],semantic_view_kind_weights={},semantic_state_instruction_matrix={})

    def restore(self):
        return restore_immutable_resume_statistics(self.path,self.dataset,self.policy,self.training,**self.semantic)

    def test_exact_reuse_without_episode_traversal(self):
        self.dataset.hf_dataset = None
        before = self.path.read_bytes()
        self.assertEqual(self.restore(),self.saved)
        self.assertEqual(before,self.path.read_bytes())

    def test_new_or_updated_training_does_not_reuse(self):
        for key,value in [('resume',False),('resume_with_updated_dataset',True),('resume_with_updated_training_objective',True)]:
            with self.subTest(key=key):
                old=getattr(self.training,key);setattr(self.training,key,value)
                self.assertIsNone(self.restore());setattr(self.training,key,old)

    def test_mutable_dataset_keeps_measurement_path(self):
        self.dataset.root = self.base/'mutable'
        self.assertIsNone(self.restore())

    def test_different_immutable_release_is_rejected(self):
        self.dataset.root = self.dataset.root.with_name('b'*64)
        with self.assertRaisesRegex(ValueError,'identity changed'):self.restore()

    def test_repo_change_is_rejected(self):
        self.dataset.repo_id='local/other'
        with self.assertRaises(ValueError):self.restore()

    def test_task_identity_change_cannot_reuse_statistics(self):
        self.current['dataset']['semantic_task_namespaces'] = ['push_door']
        with self.assertRaisesRegex(ValueError, 'task namespaces'):self.restore()

    def test_task_source_mapping_change_cannot_reuse_statistics(self):
        self.current['dataset']['semantic_task_source_groups'] = {'push_door': ['accepted_source']}
        with self.assertRaisesRegex(ValueError, 'task source groups'):self.restore()

    def test_semantic_hash_or_matrix_change_is_rejected(self):
        for key,value in [('semantic_views',SimpleNamespace(sha256='new')),('semantic_phases',['other']),('semantic_view_kind_weights',{'x':1}),('semantic_state_instruction_matrix',{'x':{}})]:
            with self.subTest(key=key):
                old=self.semantic[key];self.semantic[key]=value
                with self.assertRaisesRegex(ValueError,'provenance changed'):self.restore()
                self.semantic[key]=old

    def test_sampling_change_is_rejected(self):
        for key,value in [('episodes',[1]),('eval_split',.2),('semantic_domain_weights',{'real':1}),('semantic_exclude_incomplete_static_starts',False)]:
            with self.subTest(key=key):
                old=self.current['dataset'][key];self.current['dataset'][key]=value
                with self.assertRaisesRegex(ValueError,'sampling identity'):self.restore()
                self.current['dataset'][key]=old

    def test_seed_change_is_rejected(self):
        self.current['seed']=99
        with self.assertRaisesRegex(ValueError,'seed changed'):self.restore()

    def test_chunk_change_is_rejected(self):
        self.policy.chunk_size=25
        with self.assertRaisesRegex(ValueError,'chunk size'):self.restore()

    def test_supervision_change_is_rejected(self):
        self.policy.ee_supervision_source='control_action'
        with self.assertRaisesRegex(ValueError,'ee_supervision_source'):self.restore()

    def test_frame_count_change_is_rejected(self):
        self.dataset.num_frames=7
        with self.assertRaisesRegex(ValueError,'num_frames'):self.restore()

    def test_corrupted_numeric_statistics_are_rejected(self):
        for key,value in [('q01',[float('nan')]*13),('std',[-1]*13),('count',[0])]:
            with self.subTest(key=key):
                payload=copy.deepcopy(self.saved);payload['stats']['action'][key]=value
                self.path.write_text(json.dumps(payload))
                with self.assertRaises(ValueError):self.restore()
        self.path.write_text(json.dumps(self.saved))

    def test_missing_statistics_are_not_silently_ignored(self):
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):self.restore()

    def test_fresh_initialization_reuses_only_complete_locked_statistics(self):
        self.training.resume = False
        self.path.with_name('initialization_config.json').write_text(json.dumps(self.current))
        self.dataset.hf_dataset = None
        actual = restore_immutable_initialization_statistics(
            self.path, self.dataset, self.policy, self.training, **self.semantic)
        self.assertEqual(actual, self.saved)
        self.current['dataset']['eval_split'] = .2
        with self.assertRaisesRegex(ValueError, 'sampling identity'):
            restore_immutable_initialization_statistics(
                self.path, self.dataset, self.policy, self.training, **self.semantic)

    def test_initialization_reuse_rejects_resume_missing_snapshot_and_mutable_data(self):
        with self.assertRaisesRegex(ValueError, 'only for a fresh'):
            restore_immutable_initialization_statistics(
                self.path, self.dataset, self.policy, self.training, **self.semantic)
        self.training.resume = False
        with self.assertRaises(FileNotFoundError):
            restore_immutable_initialization_statistics(
                self.path, self.dataset, self.policy, self.training, **self.semantic)
        self.dataset.root = self.base/'mutable'
        with self.assertRaisesRegex(ValueError, 'immutable release'):
            restore_immutable_initialization_statistics(
                self.path, self.dataset, self.policy, self.training, **self.semantic)


if __name__=='__main__':unittest.main()
