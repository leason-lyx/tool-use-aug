"""Package reproducible public-data experiment records, excluding all weights."""
import gzip,hashlib,json,tarfile
from pathlib import Path
from package_experiment_records import ROOT,BLOCKED,digest


def main():
    out=ROOT/'artifacts/public_continual_comparison';out.mkdir(exist_ok=True)
    files=[]
    for name in ['public_continual_sft_v1_smoke','public_continual_sft_v1','public_continual_eval_v1','public_continual_feedback_eval_v1']:
        base=ROOT/'runs'/name
        for p in sorted(base.rglob('*')):
            if not p.is_file() or p.is_symlink() or p.suffix in BLOCKED or p.name.startswith('.'):continue
            if any(part.startswith('checkpoint-') or part=='adapter' for part in p.relative_to(base).parts):continue
            files.append(p)
    files += [p for p in sorted((ROOT/'artifacts').glob('public_continual_*')) if p.is_file()]
    code=['train/download_public_continual_data.py','train/prepare_public_continual.py','test/test_public_continual_data.py',
          'train/train_lora.py','eval/merge_lora_for_eval.py','eval/run_extended_eval.py','eval/bfcl_extended_cli.py','eval/bfcl_cli.py',
          'eval/run_public_continual_after_training.py','analyze/compare_public_continual.py','analyze/diagnose_call_decisions.py','analyze/compare_sft.py',
          'analyze/audit_multiturn_filesystem.py','analyze/sft_common.py','eval/sft_common.py','train/sft_common.py','train/prepare_sft.py','analyze/build_public_continual_report.py',
          'analyze/public_continual_diagnosis_section.py','analyze/build_preliminary_report.py','analyze/analyze_public_continual_feedback.py',
          'analyze/analyze_filesystem_harness.py','eval/harness_scoring_view.py','eval/filesystem_harness.py',
          'eval/check_results.py','analyze/package_public_continual.py','analyze/package_experiment_records.py',
          'configs/public_continual_sft.json','configs/public_continual_protocol.json','configs/extended_eval.json','docs/public_continual_sft.html']
    files += [ROOT/p for p in code]
    files=sorted(set(files))
    target=out/'run_records.tar.gz';temp=target.with_suffix('.tmp')
    with temp.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as gz,tarfile.open(fileobj=gz,mode='w|') as tar:
        for p in files:tar.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
    temp.replace(target)
    adapters=['runs/lora_sft_v2/adapter/adapter_model.safetensors','runs/public_continual_sft_v1/adapter/adapter_model.safetensors']
    manifest={'description':'Experiment logs, code snapshot and configurations; no weights or prepared copies of public data. Reproduce using pinned sources and sample IDs.',
        'archive':str(target.relative_to(ROOT)),'bytes':target.stat().st_size,'sha256':digest(target),
        'members':[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':digest(p)} for p in files],
        'local_adapter_sha256':{p:digest(ROOT/p) for p in adapters},'git_uploaded':False}
    (out/'repro_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(len(files),'files',round(target.stat().st_size/1024**2,2),'MiB')

if __name__=='__main__':main()
