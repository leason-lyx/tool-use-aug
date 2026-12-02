"""Compare unchanged official single/multi-turn tasks before and after continuation."""
import argparse,ast
from collections import Counter
import json
from pathlib import Path
import numpy as np
from sft_common import read_jsonl


def sum_nested(x):
    return sum(sum_nested(v) for v in x) if isinstance(x,list) else x if isinstance(x,(int,float)) else 0


def trajectory(row):
    c=Counter();c['complete_trace']=bool(row.get('inference_log'))
    for turn in row.get('inference_log',[]):
        if not isinstance(turn,dict) or 'begin_of_turn_query' not in turn:continue
        previous=None
        for key,items in turn.items():
            if not key.startswith('step_'):continue
            calls=next((x['model_response_decoded'] for x in items if x.get('content')=='Successfully decoded model response.'),[])
            results=[x['content'] for x in items if x.get('role')=='tool']
            if results:assert len(results)==len(calls)
            for call,result in zip(calls,results):
                parsed_call=ast.dump(ast.parse(call,mode='eval'))
                c['model_calls']+=1;c['consecutive_identical_calls']+=parsed_call==previous;previous=parsed_call
                try:parsed=json.loads(result)
                except (TypeError,ValueError):parsed=None
                c['execution_errors']+=bool((isinstance(parsed,dict) and 'error' in parsed) or str(result).startswith('Error during execution:'))
    for field in ['input_token_count','output_token_count']:c[field]=sum_nested(row.get(field,[]))
    return dict(c)


def main():
    p=argparse.ArgumentParser();p.add_argument('--before',type=Path,default=Path('runs/extended_sft_v1'));p.add_argument('--after',type=Path,default=Path('runs/public_continual_eval_v1'));p.add_argument('--out',type=Path,default=Path('artifacts/public_continual_comparison'));args=p.parse_args()
    cfgs=[json.loads((run/'config.resolved.json').read_text()) for run in [args.before,args.after]]
    assert cfgs[0]['generation']==cfgs[1]['generation']
    assert all(json.loads((r/'status.json').read_text())['state']=='complete' for r in [args.before,args.after])
    manifests=[json.loads((r/'test_case_ids_to_generate.json').read_text()) for r in [args.before,args.after]]
    categories=list(manifests[1]);assert len(categories)==17
    rng=np.random.default_rng(42);summaries=[];pairs=[];fs_rows={};multi_rows={}
    for category in categories:
        ids=manifests[1][category];assert ids==manifests[0][category]
        scores=[];rows=[]
        for run in [args.before,args.after]:
            score=read_jsonl(next((run/'score').rglob(f'BFCL_v4_{category}_score.json')))
            data=read_jsonl(next((run/'result').rglob(f'BFCL_v4_{category}_result.json')))
            byid={r['id']:r for r in data};failures={r['id']:r for r in score[1:]}
            assert len(data)==len(byid)==len(ids)==score[0]['total_count']
            assert score[0]['correct_count']==len(ids)-len(failures)
            assert set(byid)==set(ids)
            scores.append(failures);rows.append(byid)
        delta=np.array([int(i not in scores[1])-int(i not in scores[0]) for i in ids])
        summaries.append({'category':category,'n':len(ids),'before_correct':len(ids)-len(scores[0]),'after_correct':len(ids)-len(scores[1]),
            'delta_pp':float(delta.mean()*100),'improved':int((delta==1).sum()),'regressed':int((delta==-1).sum()),
            'paired_bootstrap_95ci_pp':np.percentile(rng.choice(delta,(20000,len(delta))).mean(1)*100,[2.5,97.5]).tolist()})
        pairs.extend({'id':i,'category':category,'before_correct':i not in scores[0],'after_correct':i not in scores[1]} for i in ids)
        if category.startswith('multi_turn_'):
            multi_rows[category]=[{i:{'correct':i not in failures,**trajectory(data[i])} for i in ids} for data,failures in zip(rows,scores)]
        if category=='multi_turn_base':fs_rows={'data':rows,'failures':scores}
    from audit_multiturn_filesystem import DATA,executed_calls,replay
    source={r['id']:r for r in read_jsonl(DATA/'BFCL_v4_multi_turn_base.json')}
    gt={r['id']:r['ground_truth'] for r in read_jsonl(DATA/'possible_answer/BFCL_v4_multi_turn_base.json')}
    ids=[i for i,r in source.items() if 'GorillaFileSystem' in r['involved_classes']]
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    decoder=QwenFCHandler.__new__(QwenFCHandler);fs={}
    for index,name in enumerate(['before','after']):
        rows=fs_rows['data'][index];diagnostics=[]
        for key in ids:
            row=rows[key]
            try:
                decoded=[[decoder.decode_execute(text,False) for text in row['result'][0]]]
                verdict=multi_turn_checker(decoded,gt[key][:1],source[key],'multi_turn_base','public_continual_first_'+name)
                first=verdict['valid']
            except Exception:first=False
            calls,_,_=executed_calls(row)
            try:events=replay(source[key]['initial_config']['GorillaFileSystem'],calls or [])
            except Exception as e:events=[{'replay_error':str(e)}]
            diagnostics.append({'id':key,'correct':key not in fs_rows['failures'][index],'first_turn_correct':first,
                'mkdir_events':events,'first_turn_calls':calls,**trajectory(row)})
        fs[name]={'n':50,'correct':sum(r['correct'] for r in diagnostics),'first_turn_correct':sum(r['first_turn_correct'] for r in diagnostics),'cases':diagnostics}
    common=set(r['id'] for r in fs['before']['cases'] if r['complete_trace'])&set(r['id'] for r in fs['after']['cases'] if r['complete_trace'])
    for name in fs:
        fs[name]['common_trace_n']=len(common)
        fs[name]['matched_cost_totals']={k:sum(r.get(k,0) for r in fs[name]['cases'] if r['id'] in common) for k in ['model_calls','execution_errors','consecutive_identical_calls','input_token_count','output_token_count']}
    grouped={}
    for name,selected in {
        'multi_turn':[p for p in pairs if p['category'].startswith('multi_turn_')],
        'applicable_single':[p for p in pairs if not p['category'].startswith('multi_turn_') and 'irrelevance' not in p['category']],
        'irrelevance':[p for p in pairs if 'irrelevance' in p['category']],
    }.items():
        delta=np.array([int(p['after_correct'])-int(p['before_correct']) for p in selected])
        grouped[name]={'n':len(selected),'before_correct':sum(p['before_correct'] for p in selected),'after_correct':sum(p['after_correct'] for p in selected),
          'delta_pp':float(delta.mean()*100),'improved':int((delta==1).sum()),'regressed':int((delta==-1).sum()),
          'paired_bootstrap_95ci_pp':np.percentile(rng.choice(delta,(20000,len(delta))).mean(1)*100,[2.5,97.5]).tolist()}
    selected_ids={p['id'] for p in pairs}
    inference_errors={}
    for name,run in [('before',args.before),('after',args.after)]:
        all_errors=json.loads((run/'score/inference_errors.json').read_text())
        selected=[e for e in all_errors['cases'] if e['id'] in selected_ids]
        inference_errors[name]={'count':len(selected),'cases':selected,'scope':'Only the 4441 compared test cases'}
    output={'before_run':str(args.before),'after_run':str(args.after),'scope':'All 3641 single-turn and 800 multi-turn cases; no Memory/Web/Format or official overall score.',
        'generation':cfgs[1]['generation'],'grouped':grouped,'categories':summaries,'filesystem_subset':fs,'paired_cases':pairs,'multi_turn_diagnostics':multi_rows,
        'inference_errors':inference_errors}
    args.out.mkdir(parents=True,exist_ok=True);(args.out/'comparison.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    for s in summaries:print(s['category'],s['before_correct'],s['after_correct'],s['n'])
    print('filesystem',[(name,fs[name]['correct'],fs[name]['first_turn_correct']) for name in fs])

if __name__=='__main__':main()
