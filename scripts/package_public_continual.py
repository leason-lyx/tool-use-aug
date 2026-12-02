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
    code=['scripts/download_public_continual_data.py','scripts/prepare_public_continual.py','scripts/test_public_continual_data.py',
          'scripts/train_lora.py','scripts/merge_lora_for_eval.py','scripts/run_extended_eval.py','scripts/bfcl_extended_cli.py','scripts/bfcl_cli.py',
          'scripts/run_public_continual_after_training.py','scripts/compare_public_continual.py','scripts/diagnose_call_decisions.py','scripts/compare_sft.py',
          'scripts/audit_multiturn_filesystem.py','scripts/sft_common.py','scripts/prepare_sft.py','scripts/build_public_continual_report.py',
          'scripts/public_continual_diagnosis_section.py','scripts/build_preliminary_report.py','scripts/analyze_public_continual_feedback.py',
          'scripts/analyze_filesystem_harness.py','scripts/harness_scoring_view.py','scripts/filesystem_harness.py',
          'scripts/check_results.py','scripts/package_public_continual.py','scripts/package_experiment_records.py',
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
