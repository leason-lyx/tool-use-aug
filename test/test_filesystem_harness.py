"""Check observation provenance, tool availability, and unchanged raw results."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from filesystem_harness import install


class HarnessTest(unittest.TestCase):
    def test_observations_and_results(self):
        class Handler:
            model_name_underline_replaced = 'test'
            def _pre_query_processing_prompting(self, e):
                return {'message':[{'role':'user','content':'create directory'}], 'function':e['function']}
            def _query_prompting(self, d):
                return d['message']
            def _add_execution_results_prompting(self,d,r,m):
                d['message'].append({'role':'tool','content':r[0]})
                return d
        install(Handler,'guard')
        h = Handler()
        entry = {'id':'test_0','involved_classes':['GorillaFileSystem'],
                 'initial_config':{'secret':'HIDDEN_SENTINEL'}, 'function':[{'name':'pwd'}]}
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'BFCL_PROJECT_ROOT':folder}), patch(
            'bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils.execute_multi_turn_func_call',
            return_value=(["{'current_working_directory':'/actual'}"], {})) as executor:
            data = h._pre_query_processing_prompting(entry)
            messages = h._query_prompting(data)
            self.assertEqual(executor.call_args.args[0], ['pwd()'])
            self.assertNotIn('HIDDEN_SENTINEL', str(messages))
            self.assertIn('/actual', messages[0]['content'])
            h._query_prompting(data)
            self.assertEqual(executor.call_count,1)
            h._add_execution_results_prompting(data,['None'],{})
            h._query_prompting(data)
            self.assertEqual(executor.call_count,2)
            self.assertEqual(data['message'][-1]['content'],'None')
            self.assertEqual(sum(m['role']=='system' for m in data['message']),1)

    def test_scoring_view_preserves_model_output(self):
        import json
        from harness_scoring_view import build
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'result').mkdir();(root/'harness_observations').mkdir()
            row={'id':'test_0','result':[['original write','done'],['answer']],
                 'inference_log':[{'begin_of_turn_query':[], 'step_0':[{'role':'tool','content':'None'}],
                                   'step_1':[]},{'begin_of_turn_query':[],'step_0':[]}]}
            source=root/'result'/'example_result.json'
            source.write_text(json.dumps(row)+'\n')
            (root/'harness_observations'/'test_0.json').write_text(json.dumps([
                {'calls':['pwd()'],'results':['/a']},{'calls':['pwd()','ls()'],'results':['/a','x']}]))
            output=json.loads((build(root)/'example_result.json').read_text())
            self.assertEqual(json.loads(source.read_text()),row)
            self.assertTrue(output['result'][0][0].endswith('original write'))
            self.assertEqual(output['result'][1][0],'answer')
            self.assertEqual(len(output['harness_observation_mapping']),2)

if __name__ == '__main__':
    unittest.main()
