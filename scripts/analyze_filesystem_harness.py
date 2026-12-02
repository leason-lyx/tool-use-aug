"""Paired full-conversation scores and costs for the filesystem harness study."""
import ast
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from audit_multiturn_filesystem import jsonl, executed_calls, replay, DATA


def total(x):
    return sum(total(v) for v in x) if isinstance(x,list) else (x if isinstance(x,(int,float)) else 0)


def analyze(run):
    manifest=json.loads((run/'test_case_ids_to_generate.json').read_text())['multi_turn_base']
    rows={r['id']:r for r in jsonl(next((run/'result').rglob('*multi_turn_base_result.json')))}
    score=jsonl(next((run/'score').rglob('*multi_turn_base_score.json')))
    failures={r['id']:r for r in score[1:]}
    assert len(manifest)==len(rows)==score[0]['total_count']==50
    cases=[]
    for key in manifest:
        row=rows[key]; counts=Counter()
        for turn in row.get('inference_log',[]):
            if not isinstance(turn,dict) or 'begin_of_turn_query' not in turn:continue
            previous=None
            for step,items in turn.items():
                if not step.startswith('step_'):continue
                calls=next((v['model_response_decoded'] for v in items if v.get('content')=='Successfully decoded model response.'),[])
                results=[v['content'] for v in items if v.get('role')=='tool']
                if results:assert len(calls)==len(results)
                for call,result in zip(calls,results):
                    canonical=ast.dump(ast.parse(call,mode='eval'))
                    counts['consecutive_identical_calls']+=canonical==previous
                    previous=canonical
                    counts['model_calls']+=1
                    try: parsed=json.loads(result)
                    except (ValueError,TypeError):parsed=None
                    counts['execution_errors']+=bool((isinstance(parsed,dict) and 'error' in parsed) or str(result).startswith('Error during execution:'))
        obs=run/'harness_observations'/f'{key}.json'
        counts['observer_calls']=sum(len(e['calls']) for e in json.loads(obs.read_text())) if obs.exists() else 0
        counts['total_calls']=counts['model_calls']+counts['observer_calls']
        for field in ['input_token_count','output_token_count']:
            counts[field]=total(row.get(field,[]))
        cases.append({'id':key,'complete_trace':bool(row.get('inference_log')),'correct':key not in failures,'failure_type':failures.get(key,{}).get('error',{}).get('error_type'),**dict(counts)})
    sums={k:sum(r.get(k,0) for r in cases) for k in ['model_calls','observer_calls','total_calls','execution_errors','consecutive_identical_calls','input_token_count','output_token_count']}
    return {'run':str(run),'correct':sum(r['correct'] for r in cases),'n':50,'totals':sums,'cases':cases}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--include-feedback',action='store_true');args=parser.parse_args()
    names=['baseline','state','guard']+(['feedback'] if args.include_feedback else [])
    arms={a:analyze(Path(f'runs/harness_sft_{a}_v1')) for a in names}
    common_cost_ids=sorted(set.intersection(*[{c['id'] for c in a['cases'] if c['complete_trace']} for a in arms.values()]))
    for a in arms.values():
        a['matched_cost_totals']={k:sum(c.get(k,0) for c in a['cases'] if c['id'] in common_cost_ids) for k in a['totals']}
        a['cost_missing_trace_ids']=[c['id'] for c in a['cases'] if not c['complete_trace']]
    rng=np.random.default_rng(42); comparisons={}
    pairs=[('baseline','state'),('baseline','guard'),('state','guard')]
    if args.include_feedback:pairs += [('baseline','feedback'),('guard','feedback')]
    for a,b in pairs:
        assert [r['id'] for r in arms[a]['cases']]==[r['id'] for r in arms[b]['cases']]
        delta=np.array([int(y['correct'])-int(x['correct']) for x,y in zip(arms[a]['cases'],arms[b]['cases'])])
        comparisons[a+'_to_'+b]={'delta_pp':float(delta.mean()*100),'improved':int((delta==1).sum()),'regressed':int((delta==-1).sum()),
            'paired_bootstrap_95ci_pp':np.percentile(rng.choice(delta,(20000,50)).mean(1)*100,[2.5,97.5]).tolist()}
    data={r['id']:r for r in jsonl(DATA/'BFCL_v4_multi_turn_base.json')}
    gt={r['id']:r['ground_truth'] for r in jsonl(DATA/'possible_answer/BFCL_v4_multi_turn_base.json')}
    mkdir_cases={}
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    decoder=QwenFCHandler.__new__(QwenFCHandler)
    for arm in arms:
        rows={r['id']:r for r in jsonl(next((Path(arms[arm]['run'])/'result').rglob('*multi_turn_base_result.json')))}
        records=[]
        evaluation_dir=Path(arms[arm]['run']) / ('result' if arm=='baseline' else 'result_with_observers')
        scored_rows={r['id']:r for r in jsonl(next(evaluation_dir.rglob('*multi_turn_base_result.json')))}
        first_turn=[]
        for key,row in scored_rows.items():
            try:
                decoded=[[decoder.decode_execute(text,False) for text in row['result'][0]]]
                verdict=multi_turn_checker(decoded,gt[key][:1],data[key],'multi_turn_base','harness_first_turn_'+arm)
                first_turn.append({'id':key,'correct':verdict['valid']})
            except Exception as e:
                first_turn.append({'id':key,'correct':False,'exception':str(e)})
        arms[arm]['first_turn_correct']=sum(r['correct'] for r in first_turn)
        arms[arm]['first_turn_diagnostic']=first_turn
        for key in rows:
            if not any(c.startswith('mkdir(') for c in gt[key][0]):continue
            calls,_,_=executed_calls(rows[key]); scenario=data[key]['initial_config']['GorillaFileSystem']
            try:events=replay(scenario,calls or [])
            except Exception as e:events=[{'replay_error':str(e)}]
            records.append({'id':key,'reference_mkdir':replay(scenario,gt[key][0]),'model_mkdir':events,'first_turn_calls':calls})
        mkdir_cases[arm]=records
    out=Path('artifacts/filesystem_harness');out.mkdir(exist_ok=True)
    report={'scope':'Exploratory SFT-only filesystem subset, all 50 multi_turn_base cases; not BFCL overall',
            'common_cost_ids':common_cost_ids,'arms':arms,'paired_comparisons':comparisons,'first_turn_mkdir_cases':mkdir_cases}
    (out/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'arms':{a:{k:v for k,v in r.items() if k not in ('cases','first_turn_diagnostic')} for a,r in arms.items()},'comparisons':comparisons},indent=2))

if __name__=='__main__':main()
