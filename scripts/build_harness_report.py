"""Standalone report of the exploratory harness trials; leave main report intact."""
import json
from pathlib import Path
from weasyprint import HTML
from build_preliminary_report import CSS, page, table
from harness_report_section import sections

ROOT=Path(__file__).resolve().parents[1]
report=json.loads((ROOT/'artifacts/filesystem_harness/comparison.json').read_text())
css=CSS.replace('可复核结果 · 深入探索待开展','Harness 对照实验 · 含负面结果')
parts=sections(report,lambda title,body:page(title.removeprefix('5 '),body),table)
html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>文件系统 Harness 探索实验</title><style>'+css+'</style><body>'+''.join(parts)+'</body></html>'
output=ROOT/'reports/filesystem_harness_experiment_zh.html'
output.write_text(html)
HTML(filename=str(output)).write_pdf(str(output.with_suffix('.pdf')))
print(output.with_suffix('.pdf'))
