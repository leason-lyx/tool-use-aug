"""Render the completed exploratory harness study from its machine-readable results."""

def sections(report, page, table):
    arms=report['arms']; names=['baseline','state','guard','feedback']
    labels={'baseline':'原始流程','state':'状态前缀','guard':'状态前缀 + 停止提示','feedback':'最近工具反馈（后续探索）'}
    comparison=report['paired_comparisons']['baseline_to_feedback']
    lo,hi=comparison['paired_bootstrap_95ci_pp']
    b,f=arms['baseline'],arms['feedback']
    result=[]
    result.append(page('5 自主深入探索：环境反馈与调用决策', '''
<p class="small">独立实验记录。尚未证明完整任务表现稳定改善，主报告第 5 节暂不替换；以下保留全部对照与负面结果。</p>
<h2>5.1 问题与诊断依据</h2>
<div class="note">在固定 SFT 权重下，显式环境观察和工具执行反馈，能否改善多轮文件操作，并减少无效重试？</div>
<p>从“调用决策与过度调用”方向收敛到可检验的子问题：模型是否知道自己所在目录、是否能正确解释成功返回、是否知道何时停止。本研究不把重复调用与单轮无适用工具时仍调用混为一谈。</p>
<p>既有 trace 显示，初始当前目录不会自动出现在模型提示中，而 pwd/ls 可用。案例 multi_turn_base_10 实际位于 /alex；用户要求在 workspace 下创建 Projects，SFT 却直接 mkdir，随后因返回 None 再次创建。案例 _0 也把 temp 创建在错误的父目录。这提示环境观测、反馈解释与决策策略可能共同构成瓶颈。</p>
<h2>5.2 受控设置</h2>
<p>选择 multi_turn_base 中全部 50 条包含 GorillaFileSystem 的任务，保留所有轮次，按类别属性选择而非按成败筛选。固定同一 SFT 检查点与原评测推理设置，重新运行原始对照。不重新训练、不使用标准答案或私有模拟器字段作为提示。</p>
''' + table(['实验组','改动'],[
    ['原始流程','与原评测相同；无自动观察。'],
    ['状态前缀','首次查询前及每批工具执行后，通过可用 pwd/ls 观察；更新开头的 system 状态摘要。'],
    ['状态前缀 + 停止提示','额外提示成功写入可返回 None，不重复成功写入或条件未改变的失败调用，任务完成则停止。属于软提示，无硬拦截。'],
    ['最近工具反馈','观察放到最近的工具返回位置；提示先比较请求父目录与 pwd；返回中注明调用名称，保留原始结果，并解释部分写操作的 None。']],'dense') + '''
<p class="small">前三组为首轮对照；最后一组是在检查前几组后设计的后续探索，不能当作独立留出验证，也不能把收益单独归因于提示位置。首次两条 smoke 仅用于运行检查，全部结果保留。</p>
'''))
    rows=[]
    for name in names:
        a=arms[name];t=a['matched_cost_totals']
        rows.append([labels[name],f"{a['correct']}/50 ({a['correct']*2:.0f}%)",f"{a['first_turn_correct']}/50",t['model_calls'],t['observer_calls']])
    detail=[]
    for name in names:
        t=arms[name]['matched_cost_totals']
        detail.append([labels[name],t['total_calls'],t['execution_errors'],t['consecutive_identical_calls'],f"{t['input_token_count']/1e6:.2f}M"])
    result.append(page('5 自主深入探索：结果与成本', '''
<h2>5.3 任务完成率与对照</h2>
<p>主指标为官方 checker 判定整段对话通过；首轮通过仅作为附加诊断。系统评分轨迹包含 harness 真实执行的只读观察，原始模型输出单独保留，不能把观察调用称为模型生成。以下成功率基于全部 50 条任务，不是 BFCL 总分。基线 _48 因缺少 arguments 字段发生推理异常，按失败计入；其轨迹缺失，因此各组调用、错误与 token 成本统一只统计共同有轨迹的 49 条任务。</p>
''' + table(['组别','整段通过','首轮通过','模型调用','观察调用'],rows,'dense') +
        f'''<p>最近工具反馈相对原始流程：整段成功率变化 {comparison['delta_pp']:+.1f} 个百分点；{comparison['improved']} 条由错变对、{comparison['regressed']} 条由对变错。按任务配对 bootstrap（seed=42，20,000 次）95% 区间为 [{lo:+.1f}, {hi:+.1f}] 个百分点。''' +
        ('区间仍包含零，尚不能认定稳定总体提升。' if lo<=0<=hi else '本子集的区间不含零，但提示设计复用了这些样本，仍需独立验证。') + '''</p>
<p>状态前缀 + 停止提示的数值最好：4/50，对原始流程为 +4 个百分点；配对 95% 区间为 [−4, +12]，仍不足以证明稳定收益。</p>
<h2>5.4 无效调用与计算成本</h2>
''' + table(['组别','总工具调用','执行错误','连续重复','输入 token'],detail,'dense') + '''
<p>总调用 = 模型调用 + 额外观察。保持相同模型步数上限，不意味着相同总工具预算。每批调用后自动观察也可能重复收集未变化的信息，因此必须把观察成本计入。</p>
<p>“连续重复”指同一用户轮内相邻模型执行调用的 AST 相同，不计 harness 观察；重复本身不一定不合理。“执行错误”指 error 字段或执行异常。上述指标并不衡量无适用工具时的拒绝能力。</p>
''' + f'''<p>原始流程到最近工具反馈，总调用由 {b['matched_cost_totals']['total_calls']} 变为 {f['matched_cost_totals']['total_calls']}；连续重复由 {b['matched_cost_totals']['consecutive_identical_calls']} 变为 {f['matched_cost_totals']['consecutive_identical_calls']}。应联合评价成功率与成本，不能仅凭少数目录修复就声称全面减少过度调用。</p>'''))
    case_rows=[]
    for key in ['multi_turn_base_0','multi_turn_base_10']:
        states=[]
        for name in ['baseline','feedback']:
            x=next(r for r in report['first_turn_mkdir_cases'][name] if r['id']==key)
            paths=[r['path'] for r in x['model_mkdir'] if r.get('success')]
            full=next(r['correct'] for r in arms[name]['cases'] if r['id']==key)
            states.append('；'.join(paths)+('；整段通过' if full else '；整段未通过'))
        case_rows.append([key.replace('multi_turn_base_','_'),*states])
    result.append(page('5 自主深入探索：案例与适用边界', '''
<h2>5.5 典型案例</h2>
''' + table(['案例','原始流程创建路径','最近工具反馈创建路径'],case_rows,'dense') + '''
<p>案例 _0 中，反馈版先 cd(document)，再 mkdir(temp)，最后把 final_report.pdf 移入 temp。案例 _10 中，反馈版先 cd(workspace)，再 mkdir(Projects)，不再因 None 返回重建目录。这说明更明确的观测与执行语义能修复部分起始目录错误。但案例 _0 第二轮仍在 document 中直接 grep(final_report.pdf)，文件实际已在 temp 中；模型口头建议进入 temp，却没有执行。案例 _10 第二轮只将 proposal.docx 原地改名，遗漏了先移入 Projects。两例因此都未通过整段评分，说明状态观察尚未转化为持续正确的行动计划。</p>
<h2>5.6 研究结论与局限</h2>
<p>“工具可用”与“模型理解当前环境”之间仍有距离。把状态放入开头提示仅带来有限提升，并增加调用；固定停止提示也未可靠抑制重复。最近工具反馈同时改变反馈位置、路径决策提示和成功语义，修复了所关注的首轮案例，但整段成功率仍为 2/50，没有端到端收益。本实验也不能隔离各成分的因果贡献。</p>
<p>只测试 SFT 模型的一个文件系统子集，未验证缺失参数、缺失工具、长上下文、记忆及单轮 irrelevance。没有独立留出集，没有重复推理种子；vLLM 批处理数值差异也可能影响贪心解码。不能据此宣称普遍解决“无须调用 / 无适用工具 / 信息不足”的区分。</p>
<p>后续可在独立任务上固定提示，分别消融近期观察、成功反馈与停止策略，并比较按状态变化触发观察和固定总调用预算。只有在成功率与无效调用成本两方面均获益，才能称为更高效的 harness。</p>
<h2>5.7 可复现材料</h2>
<p class="small">协议：configs/filesystem_harness_protocol.json；实现：scripts/filesystem_harness.py、harness_scoring_view.py；运行入口：run_extended_eval.py --filesystem-harness；分析：analyze_filesystem_harness.py --include-feedback。数据与案例：artifacts/filesystem_harness/comparison.json；运行说明：docs/filesystem_harness_experiment.html；压缩原始记录及校验和位于 artifacts/filesystem_harness/。权重未上传，改动仅保存在本地。</p>
'''))
    return result
