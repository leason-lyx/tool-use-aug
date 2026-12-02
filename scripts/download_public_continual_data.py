"""Download pinned public training splits only; exclude benchmark/test splits."""
import hashlib,json,os
from pathlib import Path
import requests

ROOT=Path('/nvme5/public_data/tool-use-continual')
SOURCES={
 'apigen_mt':('Salesforce/APIGen-MT-5k','abc4a517d67c541f85f6470cbd8fd3186b36830e',['README.md','apigen-mt_5k.json']),
 'when2call':('nvidia/When2Call','0582f7749df63a96fdc3070932e83e72396ace53',['README.md','train/when2call_train_sft.jsonl']),
 'hammer_irrelevance':('MadeAgents/xlam-irrelevance-7.5k','34323bf09efc7e4a394998a0fa91ff997617c369',['README.md','xlam-7.5k-irrelevancek.json'])}

def main():
 s=requests.Session();s.trust_env=False
 s.proxies={'http':'http://127.0.0.1:17890','https':'http://127.0.0.1:17890'}
 records=[]
 for name,(repo,revision,files) in SOURCES.items():
  for file in files:
   target=ROOT/name/file;target.parent.mkdir(parents=True,exist_ok=True)
   url=f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}'
   if not target.exists():
    with s.get(url,stream=True,timeout=(30,120)) as response:
     response.raise_for_status()
     tmp=target.with_suffix(target.suffix+'.part')
     with tmp.open('wb') as out:
      for block in response.iter_content(1024*1024):out.write(block)
     tmp.replace(target)
   record={'source':name,'repo':repo,'revision':revision,'file':file,'path':str(target),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'url':url}
   records.append(record);print(name,file,record['bytes'],flush=True)
 Path('artifacts/public_continual_download.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':main()
