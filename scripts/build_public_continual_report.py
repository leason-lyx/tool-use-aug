"""Build an evidence-based Chinese report of public-data continuation."""
import hashlib,json
from pathlib import Path
from weasyprint import HTML
from build_preliminary_report import CSS,page,table

ROOT=Path(__file__).resolve().parents[1]

def read(p):return json.loads((ROOT/p).read_text())
def percent(n,d):return f'{n}/{d} ({n/d*100:.2f}%)'

def main():
 r=read('artifacts/public_continual_comparison/comparison.json');decision=read('artifacts/public_continual_comparison/call_decisions.json')
 train=read('runs/public_continual_sft_v1/training_summary.json');data=read('artifacts/public_continual_data_manifest.json')
 parts=[]
 parts.append(page('公开多轮与调用决策数据增训', '''
<h2>1 问题与实验设计</h2>
<p>前期 Glaive SFT 只监督首轮调用决策，多轮工具结果解释和停止行为缺少直接训练。此前 harness 能修复个别首轮路径错误，但没有稳定提高整段成功率。本实验检验：补充公开多轮与无调用数据，能否在不增加 harness 的情况下改善现有模型？</p>
<p>从原 LoRA SFT 适配器继续训练，基础权重保持 Qwen3-1.7B，旧权重不覆盖。只做一个混合数据方案，无来源消融。保留原 SFT 为对照，推理维持 BF16、非思考、temperature=0、seed=42、每步 4096 新 token、40960 上下文，使用同一官方 FC handler。</p>
<h2>2 数据与处理</h2>
''' + table(['来源','训练样本','验证样本','监督内容'],[
 ['APIGen-MT-5k',1024,64,'完整历史后的调用与工具返回后的回答'],['When2Call train_sft',512,32,'追问 / 无法调用等决策'],
 ['Hammer irrelevance',512,32,'无适用工具时不调用'],['Glaive 原划分回放',1024,64,'保留原有调用与不调用能力']], 'dense') + '''
<p>APIGen 每个源对话取两个位置；训练来自 512 个对话，验证来自另 32 个。每条保留完整历史，工具返回和历史回复仅作上下文，只监督下一条 assistant 输出；超过 8192 token 的位置过滤，不截断。移除 think 工具及配对返回以保持非思考设置。APIGen 工具调用经 schema 检查；没有重新执行公开商业领域环境。</p>
<p>按用户序列去重，与 BFCL 做至少 8 词精确重合或连续 13 词过滤，排除 When2Call 3 条、Hammer 24 条候选；按原始对话隔离验证集。仅文本过滤，不能保证无语义污染。Hammer 的空调用标签转换为固定无适用工具说明，自动负例标签未逐条人工复核。</p>
<h2>3 训练设置</h2>
''' + table(['项目','设置'],[['LoRA','继续原 r=16 / alpha=32 / dropout=0.05，七类线性层'],['训练','3072 样本，1 epoch，192 steps；LR=3e-5，micro=1，累积=16'],
 ['长度 / 标签',f"上限 8192；训练输入 {data['splits']['train']['tokens']:,} token；监督 {data['splits']['train']['supervised_tokens']:,} token"],
 ['模型选择',f"每 48 步验证；选择 {Path(train['best_checkpoint']).name}，仅依据验证 loss"],
 ['验证 loss',f"{train['initial_validation']['eval_loss']:.4f} → {train['final_validation']['eval_loss']:.4f}"],
 ['训练资源',f"A100 80GB；实测峰值分配 {train['peak_allocated_gib']:.2f} GiB；恢复后计时 {train['wall_seconds']/60:.1f} 分钟（不含迁移前）"]],'dense')))
 rows=[]
 for c in r['categories']:
  rows.append([c['category'],c['n'],percent(c['before_correct'],c['n']),percent(c['after_correct'],c['n']),f"{c['delta_pp']:+.2f}"])
 parts.append(page('公开数据增训：同题完整分类评测','''
<h2>4 分类结果</h2>
<p>完整单轮 3641 条与四类多轮 800 条，共 4441 条。测试样本与原 SFT 相同；不含本轮未评测的 Memory、Web 和格式敏感性，不报告官方总分。</p>
''' + table(['类别','N','原 SFT','增训后','变化 pp'],rows,'dense') + '''
<p>成绩遵循官方类别评分；调用匹配与多轮状态/执行检查是不同指标。对照复用原完整评测输出，解码配置保持一致，但 vLLM 批处理数值差异仍可能影响贪心输出。</p>
''' + f"<p>在相同 4441 条范围内，推理异常：原 SFT {r['inference_errors']['before']['count']} 条，增训后 {r['inference_errors']['after']['count']} 条；均保留并计入分母。</p>"))
 groups=r['grouped'];summary=[]
 for name,label in [('multi_turn','四类多轮'),('applicable_single','适用工具单轮'),('irrelevance','无适用工具逐题通过率')]:
  g=groups[name];summary.append([label,percent(g['before_correct'],g['n']),percent(g['after_correct'],g['n']),f"{g['delta_pp']:+.2f}"])
 before,after=decision['base'],decision['sft'];fb,fa=r['filesystem_subset']['before'],r['filesystem_subset']['after']
 summary.append(['无适用工具调用率（低为好）',f"{before['irrelevant_parsed_call_rate']*100:.2f}%",f"{after['irrelevant_parsed_call_rate']*100:.2f}%",'解析指标'])
 parts.append(page('公开数据增训：能力收益与过度调用','''
<h2>5 汇总与副作用</h2>
''' + table(['指标','原 SFT','增训后','变化 pp'],summary,'dense') +
 '<p>'+ '；'.join(f"{label}差值的配对 bootstrap 95% 区间 [{groups[name]['paired_bootstrap_95ci_pp'][0]:+.2f}, {groups[name]['paired_bootstrap_95ci_pp'][1]:+.2f}] pp" for name,label in [('multi_turn','多轮'),('applicable_single','适用工具单轮')])+ '。seed=42，20,000 次按题重采样；不反映训练种子不确定性。</p>'+f'''
<p>可解析调用率不是执行成功率，也不等同于官方 irrelevance 得分。非法调用被官方计对的样本数：{len(before['malformed_call_credited_ids'])} → {len(after['malformed_call_credited_ids'])}。必须同时检查正常调用成功率，避免把一律拒绝当作改善。</p>
<h2>6 文件系统诊断</h2>
''' + table(['50 条文件系统任务','原 SFT','增训后'],[['整段通过',fb['correct'],fa['correct']],['首轮通过（附加诊断）',fb['first_turn_correct'],fa['first_turn_correct']],
 [f"模型调用（共同 {fb['common_trace_n']} 条轨迹）",fb['matched_cost_totals']['model_calls'],fa['matched_cost_totals']['model_calls']],
 ['执行错误',fb['matched_cost_totals']['execution_errors'],fa['matched_cost_totals']['execution_errors']],
 ['连续相同调用',fb['matched_cost_totals']['consecutive_identical_calls'],fa['matched_cost_totals']['consecutive_identical_calls']]],'dense')+'''
<p>首轮通过不代表整段完成。连续重复按同一用户轮内相邻调用 AST 相同计数，不意味着每次重复都不合理。相同轨迹子集用于成本比较，推理异常仍纳入 50 条主指标。</p>
<h2>7 适用边界与可复现材料</h2>
<p>本轮是跨航空/零售与其他工具数据的混合迁移实验，没有训练专门文件系统轨迹。一个种子、一个配比、一次增训不能说明哪个来源有效，也不能声称任意多轮环境都已解决。BFCL 已用于前期诊断，仍需要独立留出任务确认泛化。</p>
<p class="small">配置：configs/public_continual_sft.json、public_continual_protocol.json；数据清单：artifacts/public_continual_data_manifest.json；结果：artifacts/public_continual_comparison/；复现：docs/public_continual_sft.html；适配器：runs/public_continual_sft_v1/adapter。来源：huggingface.co/datasets/Salesforce/APIGen-MT-5k、nvidia/When2Call、MadeAgents/xlam-irrelevance-7.5k，固定 revision 与 SHA 见数据清单。仅本地保存，无权重上传或 Git 推送。</p>
'''))
 from public_continual_diagnosis_section import render
 parts.append(render(r,read('artifacts/public_continual_comparison/feedback_followup.json'),read('artifacts/public_continual_comparison/overclarification_examples.json'),page,table))
 css=CSS.replace('可复核结果 · 深入探索待开展','公开数据增训 · 同题对照').replace('2026-12-01','2026-12-02')
 html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>公开数据增训实验</title><style>'+css+'</style><body>'+''.join(parts)+'</body></html>'
 out=ROOT/'reports/public_continual_sft_zh.html';out.write_text(html);HTML(filename=str(out)).write_pdf(str(out.with_suffix('.pdf')))
 print(out.with_suffix('.pdf'))

if __name__=='__main__':main()
