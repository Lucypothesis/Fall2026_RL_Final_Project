"""Regression tests use actual cached records. Mocks are never image evidence."""
import copy
import csv
from contextlib import redirect_stdout
import io
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from rl_count_control import core
from rl_count_control.data import ROOT,GraphDataset,read_json,verify_integrity
from rl_count_control.experiment import check_reference,evaluate_models,summarize
from rl_count_control.images import action_prompt,count_prompt,parse_count


class FinalProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = GraphDataset.load(4)

    def obs(self,count=3,goal=4,remaining=2):
        return core.Observation('apple','clean',count,goal,remaining,0)

    def test_frozen_artifacts_and_split(self):
        self.assertEqual(verify_integrity()['measured_images'],976)
        self.assertEqual(len(self.graph.tasks('train')),80)
        self.assertEqual(len(self.graph.tasks('test')),80)
        train = {s['physical_source_id'] for s in self.graph.sources.values() if s['split']=='train'}
        test = {s['physical_source_id'] for s in self.graph.sources.values() if s['split']=='test'}
        self.assertEqual((len(train),len(test),train&test),(8,8,set()))

    def test_all_saved_policy_results_reproduce(self):
        rows = evaluate_models()
        self.assertEqual(len(rows),7200)
        check_reference(ROOT,rows,summarize(rows))

    def test_q_learning_and_sarsa_targets(self):
        for algorithm,expected in [('q_learning',2.1),('sarsa',.6)]:
            table = core.QTable(core.LearnerConfig(algorithm=algorithm,alpha=1,gamma=.5))
            table.q[self.obs(4,4,1).key()] = [2,4,1]
            self.assertAlmostEqual(table.update(self.obs(),'add',.1,self.obs(4,4,1),False,'stop'),expected)

    def test_terminal_never_bootstraps(self):
        table = core.QTable(core.LearnerConfig(alpha=1))
        table.q[self.obs().key()] = [1e9]*3
        table.update(self.obs(),'stop',1,None,True)
        self.assertEqual(table.values(self.obs())[2],1)

    def test_sarsa_needs_next_sampled_action(self):
        table = core.QTable(core.LearnerConfig(algorithm='sarsa'))
        with self.assertRaises(ValueError):
            table.update(self.obs(),'add',0,self.obs(4),False)

    def test_state_has_no_ids_labels_or_absolute_counts_in_delta(self):
        self.assertEqual(self.obs(3,5).key('delta'),self.obs(4,6).key('delta'))
        self.assertNotEqual(self.obs(3,5).key(),self.obs(4,6).key())
        self.assertEqual(self.obs(3,5).key('delta'),('apple','clean',-2,2,0))

    def test_evaluation_and_unknown_states_do_not_modify_model(self):
        table = core.QTable.restore(read_json(ROOT/'artifacts/models/horizon4.json')['q_delta__seed11'])
        before = copy.deepcopy(table.snapshot())
        core.evaluate(self.graph,table.select,'test',300011)
        table.select(self.obs(100,101),random.Random(1))
        self.assertEqual(table.snapshot(),before)

    def test_training_does_not_access_test_tasks_or_human_labels(self):
        original = self.graph.tasks
        def only_train(split):
            self.assertEqual(split,'train')
            return original(split)
        with patch.object(self.graph,'tasks',side_effect=only_train),patch(
                'rl_count_control.experiment.load_human_labels',side_effect=AssertionError('Human leakage')):
            core.train(self.graph,core.LearnerConfig(episodes=20),11,checkpoint_every=10)

    def test_actual_add_does_not_assume_plus_one(self):
        task = next(t for t in self.graph.tasks('test') if t.source_id=='test01_apple_n2_clean__r01' and t.goal==0)
        env = core.GraphEnv(self.graph)
        env.reset(task)
        parent = self.graph.nodes[env.node_id]
        after,_,_ = env.step('add')
        self.assertEqual(after.count,self.graph.nodes[parent['children']['add']]['predicted_count'])
        # At least one actual add fails to increment exactly one in this dataset.
        self.assertTrue(any(n['predicted_count'] is not None and 'add' in n['children'] and
            self.graph.nodes[n['children']['add']]['predicted_count']!=n['predicted_count']+1
            for n in self.graph.nodes.values()))

    def test_stop_is_a_learned_choice_and_is_free(self):
        task = next(t for t in self.graph.tasks('train') if
            t.goal==self.graph.nodes[self.graph.sources[t.source_id]['root_node']]['predicted_count'])
        env = core.GraphEnv(self.graph)
        env.reset(task)
        self.assertFalse(env.done)
        _,reward,done = env.step('stop')
        self.assertEqual((reward,done,env.edits),(1,True,0))

    def test_episode_limit_and_reward(self):
        data = GraphDataset.load(2)
        task = next(t for t in data.tasks('train') if t.source_id=='train01_apple_n2_clean__r01' and t.goal==4)
        env = core.GraphEnv(data)
        env.reset(task)
        _,first,_ = env.step('add')
        _,last,done = env.step('add')
        expected = -.05+int(env.success())
        self.assertAlmostEqual(first,-.05)
        self.assertAlmostEqual(last,expected)
        self.assertTrue(done)
        with self.assertRaises(ValueError):
            env.step('stop')

    def test_missing_measured_branch_rejected(self):
        doc = copy.deepcopy(self.graph.document)
        del doc['nodes'][doc['sources'][0]['root_node']]['children']['add']
        with self.assertRaises(ValueError):
            GraphDataset(doc)

    def test_parser_and_null_are_not_silently_zero(self):
        self.assertEqual(parse_count('```json\n{"count":3}\n```'),3)
        self.assertEqual(parse_count('{"count":0}'),0)
        self.assertIsNone(parse_count('{"count":null}'))
        for raw in ['{"count":true}','{"count":-1}','{"count":2,"goal":2}','three']:
            with self.assertRaises(ValueError):
                parse_count(raw)

    def test_final_prompts_match_every_actual_edit_record(self):
        nodes = {n['node_id']:n for n in read_json(ROOT/'data/collection.json')['nodes']}
        categories = {s['source_id']:s['category'] for s in read_json(ROOT/'configs/experiment.json')['sources']}
        for node in nodes.values():
            if node['depth']:
                parent = nodes[node['parent_node']]
                self.assertEqual(action_prompt(node['incoming_action'],categories[node['source_id']],
                    parent['predicted_count'],parent['additions']),node['prompt'])
        for row in read_json(ROOT/'data/counter_predictions.json'):
            self.assertEqual(count_prompt(categories[nodes[row['node_id']]['source_id']]),row['counter_prompt'])
            self.assertEqual(parse_count(row['raw_response']),row['predicted_count'])

    def test_collection_dry_run_has_no_import_or_gpu_call(self):
        from rl_count_control.collection import collect_images
        with patch('rl_count_control.collection.FrozenModels',side_effect=AssertionError('GPU load')):
            self.assertEqual(collect_images('not_created')['image_calls'],0)

    def test_mock_collection_has_blank_labels_and_no_retry(self):
        from rl_count_control.collection import collect_images
        class FakeModels:
            def __init__(self,*args,**kwargs):
                pass
            def generate(self,prompt,seed,destination,image=None):
                destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_bytes(b'test-only mock; not experimental image evidence')
                return {'seed':seed}
            def count(self,image,category):
                return dict(predicted_count=3,parse_error=None)
        with tempfile.TemporaryDirectory() as temp,patch('rl_count_control.collection.FrozenModels',FakeModels),redirect_stdout(io.StringIO()):
            out = Path(temp)/'collection'
            result = collect_images(out,execute=True)
            self.assertEqual(result['images'],976)
            with (out/'human_review.csv').open() as stream:
                labels = list(csv.DictReader(stream))
            self.assertEqual(len(labels),976)
            self.assertTrue(all(not r['observed_count'] and not r['quality_ok'] for r in labels))
            # A completed journal replays without loading any GPU models.
            with patch('rl_count_control.collection.FrozenModels',side_effect=AssertionError('Duplicate GPU call')):
                self.assertEqual(collect_images(out,execute=True)['images'],976)
            (out/'attempts'/'interrupted.json').write_text('{}')
            with self.assertRaises(RuntimeError):
                collect_images(out,execute=True)


if __name__=='__main__':
    unittest.main()
