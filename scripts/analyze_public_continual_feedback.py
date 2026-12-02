"""Post-hoc same-harness comparison; kept separate from the primary experiment."""
import json
from pathlib import Path
import numpy as np
from analyze_filesystem_harness import analyze


def main():
    before=analyze(Path('runs/harness_sft_feedback_v1'))
    after=analyze(Path('runs/public_continual_feedback_eval_v1'))
    b={r['id']:r for r in before['cases']};a={r['id']:r for r in after['cases']};assert b.keys()==a.keys()
    delta=np.array([int(a[i]['correct'])-int(b[i]['correct']) for i in b]);rng=np.random.default_rng(42)
    report={'scope':'Post-hoc follow-up after the mixed-data continuation failed on the primary benchmark. Same feedback harness and all 50 filesystem tasks; not independent confirmation.',
       'before':before,'after':after,'delta_pp':float(delta.mean()*100),'improved':int((delta==1).sum()),'regressed':int((delta==-1).sum()),
       'paired_bootstrap_95ci_pp':np.percentile(rng.choice(delta,(20000,50)).mean(1)*100,[2.5,97.5]).tolist()}
    Path('artifacts/public_continual_comparison/feedback_followup.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['before','after']},indent=2))
    print('correct',before['correct'],after['correct'],'cost',before['totals'],after['totals'])

if __name__=='__main__':main()
