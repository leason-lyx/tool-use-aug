"""Include actual observer calls in a separately labelled system trajectory.

Original model results and inference logs remain untouched. Read-only observations
are prepended to the same step where they occurred, so no extra model steps are
invented. Every observation is matched to a recorded execution event.
"""
import json
from pathlib import Path


def build(run):
    target=run/'result_with_observers'
    for source in (run/'result').rglob('*_result.json'):
        dest=target/source.relative_to(run/'result');dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('w') as out, source.open() as source_stream:
            for line in source_stream:
                row=json.loads(line)
                observer=run/'harness_observations'/f"{row['id']}.json"
                if not observer.exists():
                    out.write(json.dumps(row)+'\n');continue
                events=json.loads(observer.read_text());event_index=0;dirty=True;mapping=[]
                turns=[t for t in row.get('inference_log',[]) if isinstance(t,dict) and 'begin_of_turn_query' in t]
                if len(turns)!=len(row['result']):
                    # Inference exceptions have no reconstructable model trace; retain as failures.
                    row['harness_scoring_note']='No complete trace; observer calls not inserted.'
                    out.write(json.dumps(row)+'\n');continue
                for ti,turn in enumerate(turns):
                    for si,response in enumerate(row['result'][ti]):
                        if dirty:
                            event=events[event_index];event_index+=1
                            tags=[]
                            for call in event['calls']:
                                assert call in ('pwd()', 'ls()')
                                tags.append('<tool_call>\n'+json.dumps({'name':call[:-2],'arguments':{}})+'\n</tool_call>')
                            row['result'][ti][si]='\n'.join(tags+[response])
                            mapping.append({'turn':ti,'step':si,'observation_event':event_index-1})
                            dirty=False
                        step=turn[f'step_{si}']
                        if any(item.get('role')=='tool' for item in step):dirty=True
                assert event_index==len(events),(row['id'],event_index,len(events))
                row['harness_scoring_note']='System trajectory: raw model output plus actual read-only observer calls; see result/ for unchanged model output.'
                row['harness_observation_mapping']=mapping
                out.write(json.dumps(row)+'\n')
    return target
