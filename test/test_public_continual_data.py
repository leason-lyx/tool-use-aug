"""Verify target masking, split isolation, state context, and no think tools."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
from sft_common import read_jsonl, make_prompt

class DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer=AutoTokenizer.from_pretrained('/data/public_models/Qwen3-1.7B',local_files_only=True)
        cls.splits={s:read_jsonl(Path('data/public_continual_v1')/(s+'.jsonl')) for s in ['train','validation']}
    def test_labels_and_context(self):
        for split,rows in self.splits.items():
            for r in rows:
                ids,labels=r['input_ids'],r['labels']
                self.assertEqual(len(ids),len(labels));self.assertLessEqual(len(ids),8192)
                first=next(i for i,t in enumerate(labels) if t!=-100)
                self.assertEqual(labels[:first],[-100]*first)
                self.assertEqual(ids[first:],labels[first:])
                expected=self.tokenizer.encode(r['target']+'<|im_end|>',add_special_tokens=False)
                self.assertEqual(ids[first:],expected)
                if r['source']=='apigen_mt':
                    self.assertTrue(any(m['role']=='tool' for m in r['messages']))
                    self.assertNotIn('think',[t['name'] for t in r['tools']])
                    prefix=self.tokenizer.encode(make_prompt(r['messages'],r['tools']),add_special_tokens=False)
                    self.assertEqual(ids[:first],prefix)
    def test_split_isolation(self):
        group=lambda s:{(r['source'],r['source_id']) for r in self.splits[s]}
        self.assertFalse(group('train')&group('validation'))
        self.assertEqual(len(self.splits['train']),3072)
        self.assertEqual(len(self.splits['validation']),192)

if __name__=='__main__':unittest.main()
