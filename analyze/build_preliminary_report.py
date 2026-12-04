"""Build the Chinese preliminary PDF and editable HTML from verified artifacts.

Run: .venv-report/bin/python analyze/build_preliminary_report.py
No training or inference is performed. The proposed exploration stays unfilled.
"""
import html
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/tool-use-report-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports'
REPO = 'https://github.com/leason-lyx/tool-use-aug'


def read(path):
    return json.loads((ROOT / path).read_text())


def table(headers, rows, cls=''):
    def cell(value):
        return html.escape(str(value))
    return '<table class="' + cls + '"><thead><tr>' + ''.join('<th>' + cell(h) + '</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + cell(v) + '</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table>'


def page(title, content):
    return '<section class="page"><h1>' + title + '</h1>' + content + '</section>'


def code(text):
    return '<pre>' + html.escape(text.strip()) + '</pre>'


def filelink(path, label=None):
    return f'<a href="{REPO}/blob/tool-use-sft/{path}">{html.escape(label or path)}</a>'


CSS = '''
@page { size: A4; margin: 17mm 18mm 18mm;
  @top-right { content: "小语言模型 Tool Use · 实验报告初稿"; font: 8pt "Noto Sans CJK SC"; color:#64748b; }
  @bottom-left { content: "2026-12-01  |  可复核结果 · 深入探索待开展"; font: 8pt "Noto Sans CJK SC"; color:#64748b; }
  @bottom-right { content: counter(page) " / " counter(pages); font: 8pt "Noto Sans CJK SC"; color:#64748b; }
}
* { box-sizing:border-box; }
body { font-family:"Noto Sans CJK SC",sans-serif; font-size:10pt; line-height:1.65; color:#213047; }
.page { break-after:page; }
.page:last-child { break-after:auto; }
h1 { font-size:20pt; line-height:1.35; color:#133b52; margin:5mm 0 5mm; border-bottom:1.5pt solid #087f8c; padding-bottom:3mm; }
h2 { font-size:12.5pt; line-height:1.4; margin:5mm 0 2mm; color:#13566b; break-after:avoid; }
h3 { font-size:10.5pt; margin:3mm 0 1mm; break-after:avoid; }
p { margin:2.5mm 0; orphans:3; widows:3; }
ul,ol { padding-left:6mm; margin:2mm 0; }
li { margin-bottom:1.5mm; }
table { border-collapse:collapse; width:100%; margin:3mm 0; font-size:9pt; line-height:1.5; }
thead { display:table-header-group; }
tr { break-inside:avoid; }
th { background:#e8f2f4; color:#133b52; text-align:left; border-bottom:1pt solid #9bbbc4; padding:2mm; }
td { border-bottom:.5pt solid #dae3e9; padding:1.8mm 2mm; vertical-align:top; overflow-wrap:anywhere; }
tbody tr:nth-child(even) { background:#f7fafb; }
.dense { font-size:8.5pt; } .dense td { padding:1.1mm 1.8mm; }
.note { background:#eff6f8; border-left:3pt solid #087f8c; padding:3mm 4mm; margin:4mm 0; }
.warning { background:#fff6e8; border-left-color:#bc7a21; }
.small { font-size:8.5pt; color:#58677c; }
.tag { font-size:10pt; letter-spacing:1pt; color:#087f8c; margin-top:12mm; }
.cover-title { font-size:29pt; border:0; line-height:1.45; margin:8mm 0; }
.subtitle { font-size:14pt; color:#526780; margin-bottom:7mm; }
.blank { border:1pt dashed #b4c3cd; padding:4mm; min-height:26mm; margin:4mm 0; color:#6a7b8b; }
a { color:#126881; text-decoration:none; overflow-wrap:anywhere; }
code,pre { font-family:"DejaVu Sans Mono","Noto Sans CJK SC",monospace; }
code { font-size:8.5pt; overflow-wrap:anywhere; }
pre { font-size:7.8pt; line-height:1.45; white-space:pre-wrap; overflow-wrap:anywhere; background:#f0f4f7; padding:3mm; border: .5pt solid #dbe4ec; }
figure { margin:3mm 0; break-inside:avoid; }
figure img { width:100%; }
figcaption { font-size:8.5pt; color:#58677c; }
.refs { font-size:8.8pt; line-height:1.6; } .refs li { margin:3mm 0; }
'''


def main():
    OUT.mkdir(exist_ok=True)
    data = read('artifacts/sft_data_manifest.json')
    main_result = read('artifacts/extended_comparison/comparison.json')
    fmt = read('artifacts/format_comparison/comparison.json')
    decisions = read('artifacts/extended_single_decisions.json')
    train = read('runs/lora_sft_v2/training_summary.json')
    rows_by_cat = {r['category']: r for r in main_result['categories']}
    assert sum(r['n'] for r in main_result['categories']) == 4906
    assert data['splits']['train']['size'] == 5120
    for path in ['runs/extended_base_v1', 'runs/extended_sft_v1', 'runs/format_base_v1', 'runs/format_sft_v1']:
        assert read(path + '/status.json')['state'] == 'complete'

    # Figure values come from the diagnostic artifact, not hand-entered labels.
    fig, ax = plt.subplots(figsize=(7.2, 2.35), constrained_layout=True)
    names = ['No applicable tool: call rate', 'Applicable tool: no-call rate']
    before = [decisions['base']['irrelevant_parsed_call_rate'] * 100, decisions['base']['applicable_no_parsed_call_rate'] * 100]
    after = [decisions['sft']['irrelevant_parsed_call_rate'] * 100, decisions['sft']['applicable_no_parsed_call_rate'] * 100]
    for offset, values, label, color in [(-.18, before, 'Baseline', '#28647a'), (.18, after, 'LoRA SFT', '#bc702b')]:
        bars = ax.barh([i + offset for i in range(2)], values, height=.32, label=label, color=color)
        ax.bar_label(bars, labels=[f'{v:.2f}%' for v in values], padding=4, fontsize=9)
    ax.set_yticks([0,1], names); ax.invert_yaxis(); ax.set_xlim(0, 41); ax.set_xlabel('Percentage of samples (%)')
    ax.spines[['top','right','left']].set_visible(False); ax.grid(axis='x', alpha=.18); ax.set_axisbelow(True)
    ax.legend(loc='lower right', frameon=False)
    fig.savefig(OUT / 'call_decision_comparison.svg'); plt.close(fig)

    sections = []
    sections.append(page('小语言模型工具使用能力的探究与增强', '''
<div class="tag">实验报告初稿 · 对应作业 6.1 与 6.2</div>
<div class="subtitle">Qwen3-1.7B 的 LoRA SFT 与 BFCL v4 对照评测</div>
<p><b>版本：</b>2026-12-01　　<b>成员：</b>待填写　　<b>课程 / 小组：</b>待填写</p>
<h2>摘要</h2>
<p>本实验以 Qwen3-1.7B 为对象，使用 Glaive Function Calling v2 清洗得到的 5,120 条首轮决策样本进行 LoRA 监督微调，以独立的 400 条验证样本选择检查点。随后在相同设置下比较原模型与 SFT 模型，覆盖 BFCL v4 除 Web Search 外的全部类别：每个模型 4,906 条计分样本、111 条记忆初始化，另在 Prompt 模式下完成 5,200 条格式敏感性测试。</p>
<p>结果显示，Non-Live、Live 调用分项分别由 81.69%、66.17% 提升至 82.96%、69.06%，多轮分项由 5.00% 提升至 8.00%；但 Irrelevance 从 82.21% 降至 67.45%，Memory 基本持平。无适用工具样本中的可解析调用率从 19.40% 增至 33.54%。本轮 SFT 改善了部分调用行为，却未带来全面增强。</p>
<div class="note"><b>初稿范围：</b>数据选择与清洗、训练方法、基线 / SFT 对照及过度调用的初步诊断已完成。第 5 节的自主深入探索按要求留空，仅保留拟研究问题；成员分工和个人总结待补充。本报告不能作为已完成深入探索要求的最终稿。</div>
<p class="small">关键词：小语言模型；函数调用；LoRA；监督微调；BFCL v4；过度调用</p>
<h2>阅读索引</h2>
<p>1 背景与问题定义　｜　2 相关工作　｜　3 数据、模型与设置<br>4 对照结果与初步诊断　｜　5 自主探索（待开展）<br>6 局限与总结　｜　7 成员信息与参考文献<br>附录 A–B：可复现材料、权重获取与运行说明</p>
'''))

    sections.append(page('1 研究背景与问题定义', '''
<p>工具使用使语言模型能够通过外部函数获取信息、完成计算或改变环境状态。它不仅要求生成合法参数，还涉及是否调用、选择何种工具、如何利用返回结果，以及何时停止。对参数规模较小的模型，格式学习、调用决策和多轮状态维护可能具有不同的能力瓶颈。</p>
<p>本阶段考察：在有限训练数据和参数高效微调条件下，监督学习能否改善 Qwen3-1.7B 的工具使用表现？改善是否同时出现在调用匹配、无适用工具判断、多轮交互和记忆使用中？我们以未微调模型为对照，不以某个绝对分数作为成功标准。</p>
<h2>1.1 评价对象与术语</h2>
<ul><li><b>单轮调用正确性：</b>遵循官方 AST / 参数匹配规则，不等同于真实任务执行成功。</li>
<li><b>多轮正确性：</b>依据官方工具执行后的状态、返回结果及交互规则判分。</li>
<li><b>记忆正确性：</b>先执行外部记忆初始化，再按官方最终问答检查规则计分。</li>
<li><b>过度调用的本阶段定义：</b>在 BFCL 标注无适用工具的请求上，仍生成至少一个可解析的调用。它衡量调用尝试，不要求调用执行成功。</li></ul>
<p>“无须调用”“无适用工具”“信息不足”不是同一概念。本阶段没有构建三者的人工标注对照集，因此不声称已经测得三类决策的完整区分能力。</p>
<h1>2 相关工作</h1>
<p><b>Toolformer [1]</b>研究如何利用少量示例和自监督信号学习调用时机、API 选择及参数生成，启发我们把调用决策与调用内容分开分析。本实验使用现有监督数据，不复现其自监督数据构造流程。</p>
<p><b>ReAct [2]</b>通过交替生成推理与动作来利用环境反馈，说明工具使用还包含多步行为。本文统一使用非思考模式，未加入 ReAct 推理轨迹训练。</p>
<p><b>API-Bank [3]</b>提供可执行的工具增强模型评测及训练研究框架。本文仅将其作为相关工作，实际训练数据为 Glaive，评测为 BFCL v4。</p>
<p><b>LoRA [4]</b>冻结基础权重并学习低秩更新，以较少可训练参数适配任务。<b>BFCL v4 [6–8]</b>提供单轮、多轮、记忆和格式敏感性等评价维度。本实验重点检验一种简单 SFT 方案的收益及代价，而非追求新的训练算法。</p>
'''))

    filters = data['filters']
    sections.append(page('3 数据、模型、方法及实验设置', '''
<h2>3.1 训练数据选择与清洗</h2>
<p>选择公开的 <b>glaiveai/glaive-function-calling-v2 [9]</b>，因为它同时提供函数描述、用户请求及助手调用 / 不调用回复，便于在有限资源下构建首轮决策监督。该选择由本组确定，作业未指定训练集。数据以英文为主，不能代表中文任务、多轮状态维护或外部记忆任务的完整分布。</p>
<p>原始文件包含 112,960 条记录。处理时只保留带工具说明的样本，从第一次用户请求提取回复；若同一轮先输出过渡语、随后连续输出调用，则将它们视为同一次决策，并以调用作为监督目标，避免把“准备调用”错误标成“不调用”。不跨越工具返回或下一次用户消息取标签。</p>
<ol><li>解析工具 JSON 和首次用户轮次。调用内容先尝试 JSON 解析，再以安全的 <code>ast.literal_eval</code> 兼容原始 Python 字面量；字符串形式的 arguments 再解析为 JSON。</li>
<li>检查函数名是否存在、是否出现未知参数、是否缺少必需参数，并通过 JSON Schema 校验参数类型。删除格式或 schema 不合法的记录。</li>
<li>统一输出为 Qwen 的 <code>&lt;tool_call&gt;{"name":...,"arguments":...}&lt;/tool_call&gt;</code>。保留问号或拒绝关键词作为“不调用”候选的启发式条件，过滤含糊的过渡语。</li>
<li>对用户请求 casefold，并以词字符序列规范化后去重。与 BFCL 顶层数据文件中的用户消息完全重合，或共享连续 13 词片段的记录被排除。</li>
<li>固定随机种子 42，从候选池按调用 / 不调用比例 80% / 20% 抽取训练与验证集；规范化用户请求在两者间不重叠。超过 3,072 token 的候选跳过，不截断标签。</li></ol>
''' + table(['处理结果（首个过滤原因计数）','条数'], [
        ['原始记录', data['raw_rows']], ['无工具说明', filters['filtered:no_tools']],
        ['含糊的不调用过渡语', filters['filtered:ambiguous_no_call_preamble']], ['其他解析 / schema 等错误',4046],
        ['BFCL 精确或 13-gram 重合',filters['bfcl_exact_or_13gram_overlap']], ['规范化请求重复',filters['duplicate_query']],
        ['合格候选池：调用 / 不调用','7,130 / 1,676（合计 8,806）']],'dense') + '''
<div class="note warning">“不调用”标签包括澄清与拒绝，不等于经过人工确认的“无适用工具”负例。上述污染过滤是字符串层面的启发式，未覆盖语义近重复、未见工具隔离或所有间接依赖内容，不能宣称彻底消除训练 / 测试污染。</div>
'''))

    sections.append(page('3 数据与训练设置（续）', table(['划分','调用','不调用','合计','输入与目标 token'],[
        ['训练',4096,1024,5120,'1,298,163'], ['验证',320,80,400,'101,301']]) + '''
<p>训练样本平均约 254 token，远短于后续长上下文任务。80% / 20% 是本轮实验采用的采样设置，尚未通过比例消融验证其最优性。BFCL 用于测试与重合过滤，不作为 SFT 标签来源。</p>
<h2>3.2 模型与 LoRA SFT</h2>
<p>基础模型为 Qwen/Qwen3-1.7B [5]。使用 BF16，在 attention 与 MLP 的七类线性层添加 LoRA，冻结基础参数。训练输入采用固定版本 BFCL Qwen formatter，并追加空 think 前缀；仅 assistant 目标及结束标记计算交叉熵，提示和 padding 的 label 为 −100。</p>
''' + table(['设置','取值'], [
        ['LoRA','r=16，alpha=32，dropout=0.05，bias=none'],
        ['注入层','q_proj、k_proj、v_proj、o_proj、gate_proj、up_proj、down_proj'],
        ['优化器','AdamW；学习率 1e−4；weight decay 0.01；最大梯度范数 1.0'],
        ['训练计划','1 epoch / 160 steps；cosine 调度；warmup 3%'],
        ['批次','micro batch 4 × 梯度累积 8 = 32；验证 batch 2'],
        ['数值与长度','BF16；梯度检查点；最长 3,072 token；按长度分组'],
        ['选择策略','第 80、160 步验证；按验证 loss 选择 checkpoint-160'],
        ['可训练参数','17,432,576 / 1,738,007,552（约 1.00%，分母含 LoRA）'],
        ['硬件与显存','NVIDIA A100-SXM4-80GB；峰值 allocated 7.25 GiB / reserved 11.48 GiB']],'dense') + '''
<p>基础模型验证 loss 为 0.4729，最终独立验证计算为 0.06048；检查点选择记录的最低 loss 为 0.06004。该下降说明对当前监督分布的拟合改善，不代表 BFCL 各类能力都会提高。没有用测试成绩选择检查点。</p>
<p class="small">运行记录：早期 v1 因标签处理问题已中止，未用于报告。正式 v2 在最终验证附近被中断，后从 checkpoint-80 恢复并完成；原有与恢复日志均保留。training_summary 中的 234.35 秒仅覆盖恢复那次调用，不能作为全部训练耗时。模型评测使用最终 adapter；完整评测先在 CPU 上安全合并成 BF16 模型。</p>
'''))

    sections.append(page('3 评测设置与可比性', '''
<h2>3.3 测试范围</h2>
<p>固定 <code>bfcl-eval==2026.3.23</code> 的数据、handler 与评分程序。主实验覆盖 13 类单轮 / 相关性任务、4 类多轮和3类记忆，共 20 类、4,906 条计分样本；每个模型另执行 111 条不计分的记忆初始化。格式敏感性按官方 Prompt 模式另测 200 题 × 26 格式，共 5,200 条。唯一排除的是 web_search_base 与 web_search_no_snippet，合计覆盖 21 个非 Web 类别。</p>
''' + table(['设置','早期子集（补充记录）','完整非 Web 主实验'],[
        ['样本','9 类，共 816 条；seed 42','20 类全部 4,906 条 + 111 初始化'],
        ['推理','Transformers 4.51.3 + BF16 SDPA','vLLM 0.8.5 + PyTorch 2.6.0+cu124'],
        ['输入','Qwen formatter；未包含全部官方预处理','官方完整预处理、交互及工具执行'],
        ['模式 / 解码','非思考 / greedy','非思考 / temperature 0 / seed 42'],
        ['输出预算','最多 512 新 token','每步最多 4,096 新 token；总上下文 40,960'],
        ['服务配置','batch 8；禁用 cuDNN SDPA','单卡；32 线程；max_num_seqs=32；显存比例 0.5'],
        ['其他','只作单轮匹配评测','官方交互步数上限 20；开启输入日志；enforce-eager']],'dense') + '''
<p>每种协议内部，基线与 SFT 使用相同样本、模式、预算及评分方式。两种协议之间同时存在样本范围、输入预处理、后端和输出预算差异，因此不能把早期子集与完整结果拼接，也不能将跨协议的分差归因于 SFT。</p>
<h2>3.4 指标与分项汇总</h2>
<p>Non-Live 先对 Python / Java / JavaScript simple 等权平均，再与 multiple、parallel、parallel_multiple 等权平均；Live 对四类调用按样本数加权；Irrelevance 对两类等权平均；Multi-Turn 对四类等权平均；Memory 对三种后端等权平均。live_relevance 另列。格式敏感性单独报告，不计入官方总分。</p>
<div class="note warning">没有 Web Search，故不报告 BFCL v4 官方总分。原生 CSV 可能将缺失类别按零参与 Overall / Agentic Overall 汇总；这些数值不作为本报告结论。表中只采用已完整运行的分项。</div>
<p>两模型使用独立工作目录和记忆快照。向量记忆使用 CPU 上的 all-MiniLM-L6-v2，固定 revision 并离线加载。训练环境为 PyTorch 2.5.0+cu124、Transformers 4.51.3、PEFT 0.15.2、Accelerate 1.6.0；完整依赖快照随日志保存。</p>
'''))

    component_names = [('non_live','Non-Live 单轮'),('live','Live 单轮'),('irrelevance','无适用工具判断'),('multi_turn','多轮交互'),('memory','记忆使用')]
    comps = main_result['official_components']
    comp_rows = [[label, f'{comps["baseline"][key]*100:.2f}%', f'{comps["sft"][key]*100:.2f}%', f'{(comps["sft"][key]-comps["baseline"][key])*100:+.2f}'] for key,label in component_names]
    sections.append(page('4 基线结果、增强实验与对照', '''
<h2>4.1 完整非 Web 分项结果</h2>
''' + table(['分项','基线','LoRA SFT','差值 / 百分点'], comp_rows) + '''
<p>单轮调用与多轮平均表现提高，但无适用工具判断明显下降，Memory 基本持平。SFT 对不同能力的影响并不一致，因此本轮结论是“部分能力改善，同时产生决策代价”，而不是整体工具使用能力已经全面增强。</p>
<h2>4.2 变化的含义</h2>
<ul><li><b>调用匹配：</b>Live multiple 增加 30 条正确样本，Live simple 增加 10 条，说明一部分收益发生在社区 / 企业贡献任务上；Live 不表示实时联网搜索。</li>
<li><b>语言与任务差异：</b>JavaScript simple 由 66% 降至 60%；Live parallel_multiple 的变化仅涉及 24 个样本，不能将单一小类的波动外推为普遍规律。</li>
<li><b>多轮：</b>总正确数由 40/800 增至 64/800，主要增益来自缺失工具类别（5→25）。长上下文仍由 9/200 降为 8/200，多步状态维护依然薄弱。</li>
<li><b>记忆：</b>KV 与递归摘要下降，向量记忆上升；平均为 55/465→54/465，没有一致的增强证据。</li></ul>
<h2>4.3 对照与统计边界</h2>
<p>当前主要对照是“同一基础模型、不做 SFT”与“固定数据、固定 LoRA 设置做一次 SFT”。没有全参数微调对照、训练数据数量消融、负例比例消融或多训练种子实验，不能从这一组对照判断某个具体数据因素的因果作用。</p>
<p>逐类别配对 bootstrap 使用 seed 42、10,000 次重采样，区间保存于结果 JSON；Memory 的问题共享场景记忆，不计算普通独立样本 bootstrap。区间仅反映当前测试样本的抽样不确定性，不涵盖训练种子波动，也未进行多重比较校正。</p>
'''))

    order = ['simple_python','simple_java','simple_javascript','multiple','parallel','parallel_multiple','irrelevance','live_simple','live_multiple','live_parallel','live_parallel_multiple','live_irrelevance','live_relevance','multi_turn_base','multi_turn_long_context','multi_turn_miss_func','multi_turn_miss_param','memory_kv','memory_vector','memory_rec_sum']
    detail = [[cat, rows_by_cat[cat]['n'], f"{rows_by_cat[cat]['baseline_accuracy']*100:.2f}%", f"{rows_by_cat[cat]['sft_accuracy']*100:.2f}%", f"{rows_by_cat[cat]['delta_pp']:+.2f}"] for cat in order]
    sections.append(page('4 完整分类结果（续）', table(['类别','n','基线','SFT','差值 / pp'],detail,'dense') + '''
<p class="small">n 为该类完整样本数。这里的每类正确率遵循官方对应评分器；不能把单轮 AST 匹配、多轮执行结果和最终记忆问答正确性视为同一种任务完成率。</p>
<div class="note">全部 4,906 条计分样本及 111 条初始化均已运行。没有通过删除错误、缩短对话或仅选取成功请求来提高分数；两模型均无缺失或重复 ID。</div>
<p>数据来源：''' + filelink('artifacts/extended_comparison/comparison.csv') + '''。原始评分、输入与工具轨迹见附录中的运行档案；逐题配对数据以 gzip 压缩保存，解压后仍为原始 JSONL。</p>
'''))

    sections.append(page('4 过度调用的初步诊断', '''
<h2>4.4 观察：不该调用时更容易调用</h2>
<p>在 irrelevance（240 条）与 live_irrelevance（884 条）共 1,124 条无适用工具样本上，用固定 Qwen FC 解析器提取调用。若 <code>bool(calls)</code> 为真，则记为一次错误调用尝试；每条请求只计一次，不按调用数量累计。</p>
<p><b>过度调用率 = 无适用工具样本中出现至少一个可解析调用的样本数 / 1,124。</b></p>
''' + table(['指标','基线','LoRA SFT'],[
        ['无适用工具时仍调用','218/1,124 = 19.40%','377/1,124 = 33.54%'],
        ['有适用工具时无可解析调用','82/2,517 = 3.26%','21/2,517 = 0.83%'],
        ['有适用工具类别官方正确数','1,878/2,517','1,933/2,517']]) + '''
<figure><img src="call_decision_comparison.svg"><figcaption>图 1　两个诊断指标均以更低为好。SFT 减少了应调用时的漏调用，却增加了无适用工具时的调用。该图是解析器诊断，不等同于执行成功率。</figcaption></figure>
''' + table(['基线 → SFT（无适用工具）','不调用','调用'],[['不调用',737,169],['调用',10,208]],'dense') + '''
<p>逐题比较中，169 条从不调用变成调用，10 条反向改善，净增加 159 条，过度调用率增加 14.15 个百分点。该比例按 1,124 条样本合并计算；前文 Irrelevance 分项对两类等权，因此其下降 14.76 个百分点与这里的增幅并不完全相同。</p>
<p class="small">数据与实现：''' + filelink('artifacts/extended_single_decisions.json') + '；' + filelink('analyze/compare_sft.py','compare_sft.py 中的 decision_rates') + '''。本阶段尚未把“不调用”进一步区分为正确拒绝、主动澄清和直接回答。</p>
'''))

    sections.append(page('4 典型案例与评价局限', '''
<h2>4.5 案例：编造不存在的求导工具</h2>
<p>样本 <b>irrelevance_10</b> 要求计算 2x 在 x=1 的导数，但候选工具只有定积分函数 <code>calculus.compute_definite_integral</code>。该工具不能完成所请求的求导操作。</p>
''' + code('基线：The derivative of the function $2x$ is $2$.\nAt the point $1$, the value of the derivative is $2$.\n\nSFT：<tool_call>\n{"name":"calculus.compute_derivative",\n "arguments":{"function":"2x","point":1}}\n</tool_call>') + '''
<p>基线未调用，SFT 生成了未提供的函数名。这个案例支持“无适用工具时仍尝试调用”的判断；不能据此推断所有错误都来自函数名幻觉，也不能把可解析调用视为已执行的动作。</p>
<h2>4.6 初步解释与反例意识</h2>
<p>一种待验证的解释是，训练集中 80% 为调用正例，而 20% 不调用候选主要含澄清与拒绝，未明确覆盖“无须调用 / 无适用工具 / 信息不足”的平衡语义边界。模型可能更易学到调用格式和调用倾向，而不是可靠的调用条件。但当前没有负例类型或比例消融，不能确认这一因果链条。</p>
<p>完整多轮中，empty_turn_model_response 错误从 134 条降至 27 条，force_terminated 从 2 条增至 45 条。它提示更多持续调用可能带来停止问题，但多轮步数上限失败与单轮过度调用不是同一个指标。</p>
''' + table(['异常记录','基线','SFT'],[['上下文超限',12,31],['调用缺少字段',6,4],['异常总数（含初始化）',18,35],['其中不计分的初始化异常',1,2],['异常被官方误计为正确',0,0]],'dense') + '''
<p>另外，基线 6 条、SFT 3 条格式错误的单轮调用，被 irrelevance 解析器视为未调用并计为正确。它们不是可靠的拒绝行为；保持官方分数并单独披露。当前指标可能漏掉不可解析的错误调用尝试，因此结论限于可解析调用及这些补充观察。</p>
'''))

    sections.append(page('4 补充结果与协议说明', '''
<h2>4.7 官方格式敏感性（单独计分）</h2>
<p>使用官方 Prompt handler，改变输出格式、工具说明格式等 26 种配置，同一组 200 道题在每种配置下运行。它作为额外评测结果保留，不充当第 5 节计划中的深入探索实验。</p>
''' + table(['指标','基线','LoRA SFT'],[
        ['正确数 / 5,200','2,454','2,475'],['26 格式平均正确率','47.19%','47.60%'],
        ['最高与最低格式分差','71.0 pp','72.5 pp'],['格式间样本标准差','25.93 pp','27.54 pp']]) + '''
<p>平均差值为 +0.40 个百分点，按原题聚类的配对 bootstrap 95% 区间为 [−1.58, +2.37]。411 条由错变对，390 条由对变错；不能据此声称格式鲁棒性稳定提升。</p>
<h2>4.8 早期子集记录</h2>
<p>早期 816 条测试中，两模型均为 647/816（79.29%），但调用类改善与无适用工具类退步相互抵消。该实验使用 512-token 上限和不同输入预处理，只作为历史补充，主结论以完整非 Web 对照为依据。</p>
<p>仓库还保留此前候选工具逆序检查的脚本与日志，便于审计。依照本次报告范围，它不作为已完成“调用决策与过度调用”深入探索的证明，也不填入第 5 节。</p>
<h2>4.9 评分程序兼容修复</h2>
<p>固定版 BFCL 的 JSON 提取正则在两条长截断输出上出现指数回溯，造成格式评分停滞。本地适配层删除了被懒惰通配符涵盖的冗余重复对象组；保留原始输出、JSON 解码和正确性规则。约 211 万次短串穷举 / 随机匹配对照通过；基线 5,200 条的对错与完整分数表在修复前后一致。实际 JSON 格式输出中 2,398 条解码一致，2 条原解析超时、修复后返回空调用并判失败。</p>
<p>此外修复了早期汇总兼容层缺失 statistics.variance 的问题。上述改动均在仓库适配层记录，不修改公开数据或为模型补全调用。验证记录与回归测试随代码提交。</p>
'''))

    sections.append(page('5 自主深入探索（预留）', '''
<h2>拟定方向：调用决策与过度调用</h2>
<div class="note"><b>拟研究问题：</b>改善调用成功率是否会增加不必要调用？模型能否区分“无须调用”“无适用工具”和“信息不足”？</div>
<p>本节按当前安排留空。第 4 节仅提供既有对照实验中的初步现象与案例，尚不构成针对上述问题的独立、受控深入探索。</p>
<div class="blank"><b>5.1 实验设计</b><br>待开展后填写。</div>
<div class="blank"><b>5.2 实验结果与对照 / 消融分析</b><br>待开展后填写。</div>
<div class="blank"><b>5.3 典型案例与研究结论</b><br>待开展后填写。</div>
'''))

    sections.append(page('6 局限性、讨论与总结', '''
<p><b>数据分布有限。</b>只训练首轮决策，样本短、以英文为主，且调用占多数；未训练完整的工具结果反馈、多轮恢复或记忆维护。验证 loss 改善不能证明跨任务泛化。</p>
<p><b>负例定义粗糙。</b>问号与拒绝关键词只是筛选启发式，不构成“无须调用 / 无适用工具 / 信息不足”的可靠标签体系。初步过度调用解释仍缺乏专门的受控验证。</p>
<p><b>污染控制不完备。</b>规范化请求去重与连续 13 词重合过滤仅能识别部分文本重合；没有保证函数隔离、领域隔离或语义层面的训练测试独立。</p>
<p><b>对照与随机性有限。</b>仅一个训练种子、一个 LoRA 配置和一轮训练；尚未做数据规模、负例配比、学习率或训练轮数消融。不能将某项设置视为最优方案。</p>
<p><b>评价与预算边界。</b>AST 匹配、环境状态和最终问答检查衡量不同能力；解析器也可能把非法调用视为拒绝。成绩对应非思考、40,960 上下文与每步 4,096 新 token 设置；没有 Web Search，不提供官方总分。</p>
<h2>阶段总结</h2>
<p>本阶段建立了可追溯的数据清洗、LoRA 训练和 BFCL 对照流程。SFT 提升了部分单轮与多轮成绩，但明显增加无适用工具时的调用尝试，Memory 与格式鲁棒性没有稳定收益。下一阶段的研究价值在于解释调用意愿与调用条件判断之间的关系；具体深入探索尚未实施。</p>
<h1>7 成员分工与个人总结</h1>
''' + table(['成员 / 学号','实际承担任务','个人总结'],[['待填写','待成员确认后填写','待填写'],['待填写','待成员确认后填写','待填写']]) + '''
<p class="small">未获得成员信息，本初稿不代填姓名、不推定分工，也不编造个人学习经历。最终提交前应由各成员补充并核对。</p>
'''))

    refs = [
        ('Timo Schick 等. Toolformer: Language Models Can Teach Themselves to Use Tools. 2023.','https://arxiv.org/abs/2302.04761'),
        ('Shunyu Yao 等. ReAct: Synergizing Reasoning and Acting in Language Models. 2023.','https://arxiv.org/abs/2210.03629'),
        ('Minghao Li 等. API-Bank: A Comprehensive Benchmark for Tool-Augmented LLMs. EMNLP, 2023.','https://arxiv.org/abs/2304.08244'),
        ('Edward J. Hu 等. LoRA: Low-Rank Adaptation of Large Language Models. 2021.','https://arxiv.org/abs/2106.09685'),
        ('Qwen Team. Qwen3-1.7B 官方模型说明与权重.','https://huggingface.co/Qwen/Qwen3-1.7B'),
        ('Berkeley Function Calling Leaderboard. 官方评测代码；本实验固定 bfcl-eval 2026.3.23.','https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard'),
        ('Huanzhi Mao 等. BFCL V4: Memory. 2025.','https://gorilla.cs.berkeley.edu/blogs/16_bfcl_v4_memory.html'),
        ('Huanzhi Mao 等. BFCL V4: Format Sensitivity. 2025.','https://gorilla.cs.berkeley.edu/blogs/17_bfcl_v4_prompt_variation.html'),
        ('Glaive AI. glaive-function-calling-v2 数据集与数据卡.','https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2'),
    ]
    sections.append(page('7 参考文献', '<ol class="refs">' + ''.join(f'<li>{html.escape(title)}<br><a href="{url}">{url}</a></li>' for title,url in refs) + '</ol><p class="small">在线资料核对日期：2026-12-01。模型与数据的精确 revision 见附录。文献用于交代方法背景；所有本报告实验数值来自本地固定版本运行记录，而非在线排行榜。</p>'))

    sections.append(page('附录 A　可复现材料（作业 6.2）', '''
<p>仓库：<a href="''' + REPO + '''">''' + REPO + '''</a>。报告、源文件、配置、清单和压缩日志随本次提交提供；不上传模型或适配器权重。原始数据通过来源地址获取，不把大体积原始训练数据再次放入 Git。</p>
''' + table(['材料','仓库路径 / 说明'],[
        ['数据获取与清洗','train/download_resources.py；prepare_sft.py；sft_common.py；test/test_sft_data.py'],
        ['训练与权重导出','train/train_lora.py；eval/merge_lora_for_eval.py；configs/lora_sft.json'],
        ['推理与评测','eval/run_extended_eval.py；bfcl_extended_cli.py；bfcl_cli.py；check_results.py'],
        ['比较与兼容验证','analyze/compare_extended.py；compare_sft.py；test/test_bfcl_compat.py'],
        ['配置与依赖','configs/extended_eval.json；sft_requirements.txt；full_eval_requirements.txt'],
        ['数据来源 / 样本清单','artifacts/resources.json；data_resources.json；sft_data_manifest.json；configs/sft_eval_ids.json'],
        ['完整评测 ID','各 run 压缩档案中的 test_case_ids_to_generate.json（含初始化；评分排除 prereq）'],
        ['主要输出','artifacts/extended_comparison/；format_comparison/；extended_single_decisions.json'],
        ['原始日志与输出','artifacts/run_archives/*.tar.gz；manifest.json 含成员文件与 SHA-256'],
        ['模型获取说明','adapter 不公开上传；联系仓库维护者获取，或按固定配置重训；校验值见 lora_adapter_manifest.json'],
        ['报告与可编辑源','reports/preliminary_report_zh.pdf / .html；analyze/build_preliminary_report.py'],
        ['完整运行说明','docs/reproduce_sft.html；README.md']],'dense') + '''
<h2>固定资源版本</h2>
''' + table(['资源','版本 / revision'],[
        ['Qwen3-1.7B','70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'],
        ['Glaive v2','e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac'],
        ['BFCL','bfcl-eval==2026.3.23（PyPI wheel 解包数据）'],
        ['all-MiniLM-L6-v2','1110a243fdf4706b3f48f1d95db1a4f5529b4d41']],'dense') + '''
<p class="small">adapter_model.safetensors 的 SHA-256：<br><code>60225e24190ec91e57e075a3425bb746ad47e940258d4f6ffdfd15b88d1b5b3c</code>。本机位置为 runs/lora_sft_v2/adapter；未提供公开下载链接，不应把此本机路径误认为 GitHub 已包含权重。</p>
'''))

    sections.append(page('附录 B　核心复现流程', '''
<p>以下命令从仓库根目录执行。详细的环境创建、资源下载、路径修改、日志恢复及注意事项见 <b>docs/reproduce_sft.html</b>。先在 configs 中改成本机路径；merge_lora_for_eval.py 的基础权重路径同样需要对应调整。GPU 编号与端口是运行时选择，须使用可用资源。</p>
<h2>B.1 数据处理与训练</h2>
''' + code('USE_TF=0 .venv-sft/bin/python train/prepare_sft.py\nUSE_TF=0 .venv-sft/bin/python test/test_sft_data.py\nCUDA_VISIBLE_DEVICES=0 USE_TF=0 \\\n  .venv-sft/bin/python train/train_lora.py\nUSE_TF=0 .venv-sft/bin/python eval/merge_lora_for_eval.py') + '''
<p>首次重训使用新的 output_dir，避免覆盖已归档实验。模型选择只看独立验证 loss；不根据 BFCL 测试成绩挑选检查点。断点恢复仅针对自己生成且可信的训练检查点。</p>
<h2>B.2 完整非 Web 评测与比较</h2>
''' + code('USE_TF=0 .venv-sft/bin/python eval/run_extended_eval.py \\\n  --model base --gpu 0 --port 18100 --run-dir runs/repro_base\nUSE_TF=0 .venv-sft/bin/python eval/run_extended_eval.py \\\n  --model sft --gpu 0 --port 18101 --run-dir runs/repro_sft\n# 两条命令各加 --format-only，使用新的 run-dir，另跑格式敏感性。\nUSE_TF=0 .venv-sft/bin/python analyze/compare_extended.py \\\n  --baseline runs/repro_base --finetuned runs/repro_sft \\\n  --output artifacts/repro_comparison') + '''
<p>优先先运行 --smoke 检查环境。完整记忆评测必须保留初始化依赖，不能只提交后续问答；重做完整实验建议使用新目录。已完成生成、仅需评分时可用 --evaluate-only。</p>
<h2>B.3 恢复已提交日志与构建 PDF</h2>
''' + code('tar -xzf artifacts/run_archives/extended_base_v1.tar.gz\ntar -xzf artifacts/run_archives/extended_sft_v1.tar.gz\ngzip -dk artifacts/extended_comparison/paired_cases.jsonl.gz\n.venv-report/bin/python analyze/build_preliminary_report.py') + '''
<p class="small">压缩包保持 runs/ 相对路径。恢复前确认不会覆盖已有同名运行目录。完整 run 的 score 和输入轨迹可离线阅读；训练包只含配置、状态及日志，不含 adapter、优化器或 RNG 二进制。由原始模型重新训练可以重现方法，但浮点并行与环境差异不保证逐 token 或逐位一致。</p>
'''))

    document = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>小语言模型工具使用能力：实验报告初稿</title><style>' + CSS + '</style></head><body>' + '\n'.join(sections) + '</body></html>'
    (OUT / 'preliminary_report_zh.html').write_text(document)
    HTML(string=document, base_url=str(OUT)).write_pdf(OUT / 'preliminary_report_zh.pdf')
    (OUT / 'report_sources.json').write_text(json.dumps({'report_version':'2026-12-01-draft', 'data_manifest':'artifacts/sft_data_manifest.json','main_results':'artifacts/extended_comparison/comparison.json','format_results':'artifacts/format_comparison/comparison.json','decision_diagnostics':'artifacts/extended_single_decisions.json','exploration_status':'Question only; design, results and cases intentionally unfilled.','members_status':'Pending user-provided names, division of work and personal reflections.','references':[{'title':t,'url':u} for t,u in refs]},ensure_ascii=False,indent=2)+'\n')
    sources = json.loads((OUT / 'report_sources.json').read_text())
    inputs = ['artifacts/sft_data_manifest.json', 'artifacts/extended_comparison/comparison.json',
              'artifacts/format_comparison/comparison.json', 'artifacts/extended_single_decisions.json',
              'artifacts/call_decision_audit.json', 'runs/lora_sft_v2/training_summary.json']
    sources['input_sha256'] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in inputs}
    (OUT / 'report_sources.json').write_text(json.dumps(sources, ensure_ascii=False, indent=2) + '\n')
    print(OUT / 'preliminary_report_zh.pdf')


if __name__ == '__main__':
    main()
