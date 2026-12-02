"""Prepare public-data continuation with full-history assistant decision windows.

No test split is downloaded. APIGen conversations are split by source dialogue;
observations and preceding assistant turns are context, only the selected next
assistant response is supervised. Original source IDs and all filtering counts
are retained. This is not synthetic filesystem training.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib,json,random
from pathlib import Path
import jsonschema
from prepare_sft import normalize,grams
from sft_common import read_jsonl,write_jsonl,make_prompt

ROOT=Path('/nvme5/public_data/tool-use-continual')
DATA=Path('/data/public_data/BFCL/bfcl-eval-2026.3.23/source/bfcl_eval/data')


def call_text(call):
    return '<tool_call>\n'+json.dumps(call,ensure_ascii=False)+'\n</tool_call>'


def apigen_windows(row):
    tools=[t for t in json.loads(row['tools']) if t['name']!='think']
    schemas={t['name']:t['parameters'] for t in tools}
    history=[{'role':'system','content':row['system']}] if row.get('system') else []
    windows=[];skip_observation=False;last_call=None
    for index,m in enumerate(row['conversations']):
        role,value=m['from'],m['value']
        if role=='human':history.append({'role':'user','content':value})
        elif role=='function_call':
            call=json.loads(value)
            if call['name']=='think':
                skip_observation=True
                continue
            assert not skip_observation,'think missing observation'
            if call['name'] not in schemas:raise ValueError('unknown_tool')
            if isinstance(call['arguments'],str):call['arguments']=json.loads(call['arguments'])
            jsonschema.validate(call['arguments'],schemas[call['name']])
            call={'name':call['name'],'arguments':call['arguments']}
            windows.append({'messages':deepcopy(history),'tools':tools,'target':call_text(call),'kind':'call','source_turn':index,
                            'after_tool':any(x['role']=='tool' for x in history),'immediate_tool':bool(history and history[-1]['role']=='tool')})
            history.append({'role':'assistant','content':'','tool_calls':[call]});last_call=call['name']
        elif role=='observation':
            if skip_observation:skip_observation=False;continue
            if last_call is None:raise ValueError('unmatched_observation')
            history.append({'role':'tool','name':last_call,'content':value})
            last_call=None
        elif role=='gpt':
            if '<tool_call>' in value or '<think>' in value:raise ValueError('embedded_tags')
            windows.append({'messages':deepcopy(history),'tools':tools,'target':value,'kind':'no_call','source_turn':index,
                            'after_tool':any(x['role']=='tool' for x in history),'immediate_tool':bool(history and history[-1]['role']=='tool')})
            history.append({'role':'assistant','content':value})
        else:raise ValueError('unknown_role')
    assert not skip_observation
    return windows


def main():
    from transformers import AutoTokenizer
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/public_continual_sft.json');args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text());rng=random.Random(cfg['seed'])
    tok=AutoTokenizer.from_pretrained(cfg['model_path'],local_files_only=True)
    eval_exact=set();eval_grams=set()
    for path in DATA.glob('BFCL_v4_*.json'):
        if 'format_sensitivity' in path.name:continue
        for row in read_jsonl(path):
            for turn in row.get('question',[]):
                for msg in turn:
                    if isinstance(msg,dict) and msg.get('role')=='user' and isinstance(msg.get('content'),str):
                        text=msg['content'];eval_exact.add(normalize(text));eval_grams.update(grams(text))
    old_train=read_jsonl('data/glaive_sft_v2/train.jsonl');old_val=read_jsonl('data/glaive_sft_v2/validation.jsonl')
    old_train_queries={normalize(r['query']) for r in old_train}
    old_val_queries={normalize(r['query']) for r in old_val}
    splits={'train':[],'validation':[]};stats=Counter();groups={'train':set(),'validation':set()};seen_queries=set()

    def encode(row,source,index):
        if not row['target'].strip():stats[source+':empty_target']+=1;return None
        prefix=tok.encode(make_prompt(row['messages'],row['tools']),add_special_tokens=False)
        target=tok.encode(row['target']+'<|im_end|>',add_special_tokens=False)
        if len(prefix)+len(target)>cfg['max_length']:stats[source+':overlength_window']+=1;return None
        return {**row,'source':source,'source_id':index,'input_ids':prefix+target,'labels':[-100]*len(prefix)+target}

    sources=[('apigen_mt',json.loads((ROOT/'apigen_mt/apigen-mt_5k.json').read_text())),
             ('when2call',read_jsonl(ROOT/'when2call/train/when2call_train_sft.jsonl')),
             ('hammer_irrelevance',json.loads((ROOT/'hammer_irrelevance/xlam-7.5k-irrelevancek.json').read_text()))]
    for source,raw in sources:
        stats[source+':raw_rows']=len(raw);pool=[]
        for index,r in enumerate(raw):
            if source=='apigen_mt':users=[m['value'] for m in r['conversations'] if m['from']=='human']
            elif source=='when2call':users=[m['content'] for m in r['messages'] if m['role']=='user']
            else:users=[r['query']]
            normalized=[normalize(t) for t in users]
            # Short generic phrases such as "thanks" are not decontamination evidence.
            if any((len(t.split())>=8 and t in eval_exact) or grams(q)&eval_grams for t,q in zip(normalized,users)):
                stats[source+':bfcl_overlap']+=1;continue
            if set(normalized)&old_val_queries:
                stats[source+':prior_validation_overlap']+=1;continue
            key=' | '.join(normalized)
            if key in seen_queries:stats[source+':duplicate_user_sequence']+=1;continue
            seen_queries.add(key)
            pool.append((index,r,normalized,key))
        stats[source+':eligible_before_schema_length']=len(pool);rng.shuffle(pool)
        needs={s:cfg['source_sizes'][source][s] for s in splits}
        for index,r,normalized,key in pool:
            if not any(needs.values()):break
            split='validation' if needs['validation']>0 else 'train'
            if split=='validation' and set(normalized)&old_train_queries:
                stats[source+':prior_training_overlap_validation']+=1;continue
            try:
                if source=='apigen_mt':
                    windows=apigen_windows(r)
                    calls=[w for w in windows if w['kind']=='call' and w['after_tool']]
                    replies=[w for w in windows if w['kind']=='no_call' and w['immediate_tool']]
                    if not calls or not replies:stats[source+':no_call_response_pair']+=1;continue
                    rng.shuffle(calls);rng.shuffle(replies)
                    selected=[]
                    for candidates in [calls,replies]:
                        for window in candidates:
                            encoded=encode(window,source,index)
                            if encoded is not None:selected.append(encoded);break
                    if len(selected)!=2:stats[source+':no_fitting_pair']+=1;continue
                else:
                    tools=json.loads(r['tools']) if isinstance(r['tools'],str) else r['tools']
                    tools=[json.loads(t) if isinstance(t,str) else t for t in tools]
                    assert all(isinstance(t,dict) and 'name' in t and 'parameters' in t for t in tools)
                    if source=='when2call':
                        messages=r['messages'];assert messages[-1]['role']=='assistant'
                        assert not any(m.get('tool_calls') or '<tool_call>' in (m.get('content') or '') for m in messages)
                        history=messages[:-1];target=messages[-1]['content']
                    else:
                        assert json.loads(r['answers'])==[]
                        history=[{'role':'user','content':r['query']}]
                        target='The available tools do not support this request.'
                    encoded=encode({'messages':history,'tools':tools,'target':target,'kind':'no_call','source_turn':len(history),'after_tool':False},source,index)
                    selected=[encoded] if encoded is not None else []
                if not selected:continue
            except Exception as e:
                stats[source+':invalid:'+type(e).__name__]+=1;continue
            selected=selected[:needs[split]]
            splits[split].extend(selected);needs[split]-=len(selected);groups[split].add((source,index))
        assert not any(needs.values()),(source,needs,stats)
        print(source,'prepared',flush=True)
    for split,rows in [('train',old_train),('validation',old_val)]:
        rng.shuffle(rows)
        for row in rows[:cfg['source_sizes']['glaive_replay'][split]]:
            splits[split].append({**row,'source':'glaive_replay','after_tool':False,'source_turn':0})
            groups[split].add(('glaive_replay',row['source_id']))
    assert not groups['train']&groups['validation']
    out=Path(cfg['prepared_dir']);out.mkdir(parents=True,exist_ok=True)
    for split,rows in splits.items():rng.shuffle(rows);write_jsonl(out/(split+'.jsonl'),rows)
    manifest={'config':cfg,'filters':dict(stats),'source_files':json.loads(Path('artifacts/public_continual_download.json').read_text()),
        'method':'Full-prefix next-assistant decision windows, no history truncation. Two APIGen windows per source dialogue: post-observation call and immediate post-observation natural-language reply. Remove think tool and its empty observation to preserve non-thinking mode. All source dialogues split before window selection. Hammer empty answers mapped to explicit no-tool explanation.',
        'contamination_check':'All BFCL user texts: exact normalized match for >=8 words or shared contiguous 13-word span; no semantic decontamination guarantee. BFCL scores and traces never used as training labels.',
        'limitations':'APIGen public subset is retail/airline, not filesystem; this tests cross-domain transfer. Public annotations are not re-executed against their original external environments. Not a data-source ablation.',
        'splits':{s:{'examples':len(rows),'sources':dict(Counter(r['source'] for r in rows)),'kinds':dict(Counter(r['kind'] for r in rows)),
             'unique_source_dialogues':len(groups[s]),'tokens':sum(len(r['input_ids']) for r in rows),'supervised_tokens':sum(sum(t!=-100 for t in r['labels']) for r in rows),
             'max_length':max(len(r['input_ids']) for r in rows),'after_tool':sum(r['after_tool'] for r in rows),
             'source_windows':[{'source':r['source'],'id':r['source_id'],'turn':r.get('source_turn',0)} for r in rows],
             'sha256':hashlib.sha256((out/(s+'.jsonl')).read_bytes()).hexdigest()} for s,rows in splits.items()}}
    Path('artifacts/public_continual_data_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'preparation.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({s:{k:v for k,v in r.items() if k!='source_windows'} for s,r in manifest['splits'].items()},indent=2),flush=True)

if __name__=='__main__':main()
