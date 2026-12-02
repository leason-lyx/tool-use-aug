"""Archive only this experiment's logs, manifests and result records; no weights."""
import gzip
import json
from pathlib import Path
import tarfile
from package_experiment_records import digest, BLOCKED, ROOT


def main():
    out=ROOT/'artifacts/filesystem_harness';out.mkdir(exist_ok=True)
    names=['harness_smoke_state']+[f'harness_sft_{a}_v1' for a in ['baseline','state','guard','feedback']]
    files=[]
    for name in names:
        run=ROOT/'runs'/name
        assert json.loads((run/'status.json').read_text())['state']=='complete',name
        files += [p for p in sorted(run.rglob('*')) if p.is_file() and not p.is_symlink()
                  and p.suffix not in BLOCKED and not p.name.startswith('.')]
    target=out/'run_records.tar.gz'
    with target.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as gz,tarfile.open(fileobj=gz,mode='w|') as archive:
        for p in files:archive.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
    code=['scripts/filesystem_harness.py','scripts/harness_scoring_view.py','scripts/run_extended_eval.py',
          'scripts/bfcl_extended_cli.py','scripts/analyze_filesystem_harness.py','scripts/test_filesystem_harness.py',
          'configs/filesystem_harness_protocol.json','docs/filesystem_harness_experiment.html',
          'scripts/build_harness_report.py','scripts/harness_report_section.py','scripts/package_filesystem_harness.py']
    manifest={'archive':str(target.relative_to(ROOT)),'archive_sha256':digest(target),'bytes':target.stat().st_size,
              'files':[{'path':str(p.relative_to(ROOT)),'sha256':digest(p),'bytes':p.stat().st_size} for p in files],
              'code_sha256':{p:digest(ROOT/p) for p in code},
              'note':'Local experiment only. No Git commit or remote upload performed.'}
    (out/'repro_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(len(files),'files;',round(target.stat().st_size/1024**2,2),'MiB')

if __name__=='__main__':main()
