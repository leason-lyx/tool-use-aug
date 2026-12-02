"""Negative findings and post-hoc harness control, rendered from experiment data."""
def render(report,follow,samples,page,table):
    b,a=follow['before'],follow['after']
    rows=[[x['id'],'\n'.join(m['content'] for turn in x['question'] for m in turn if m.get('role')=='user'),x['new_response']] for x in samples]
    return page('公开数据增训：失败机制与补充对照','''
<h2>8 本轮结论</h2>
<p>这套混合增训配方未达到增强目标。无适用工具时的调用明显减少，但正常工具任务和多轮任务显著退步。适用工具任务中没有可解析调用的比例从 0.83% 升至 37.58%（21 → 946 条），表现为过度追问或拒绝，不能将少调用直接解释为效率提升。</p>
<p>1733/3072（56.4%）训练目标为无工具调用的自然语言回答，其中包含正常执行后的汇报，并非全部负例；原首轮训练的无调用目标占 20%。两者对应不同交互阶段，不能直接作因果解释。拒绝/追问占比、领域迁移差异、调用能力遗忘均是待消融验证的解释。</p>
''' + table(['案例','请求','增训后回答'],rows,'dense') + '''
<p>目录案例 _0 中，有 pwd/ls 可用却直接向用户索要当前目录和文件名；案例 _10 仍在错误父目录 mkdir，虽然不再重复创建。“停止”行为有所变化，但查询信息和跟踪状态的能力没有同步改善。</p>
<h2>9 相同反馈 harness 的补充对照</h2>
<p>主实验发现退化后，对增训模型使用之前固定的 feedback harness。比较相同 50 条文件系统任务；这是后续探索，不替换主实验结果，也未用于选择检查点。</p>
''' + table(['相同 feedback harness','原 SFT','增训后'],[['完整对话通过',f"{b['correct']}/50",f"{a['correct']}/50"],['模型调用',b['totals']['model_calls'],a['totals']['model_calls']],['额外观察调用',b['totals']['observer_calls'],a['totals']['observer_calls']],['连续重复模型调用',b['totals']['consecutive_identical_calls'],a['totals']['consecutive_identical_calls']]],'dense') + f'''
<p>完整对话成功率变化 {follow['delta_pp']:+.1f} pp；配对 bootstrap 95% 区间 [{follow['paired_bootstrap_95ci_pp'][0]:+.1f}, {follow['paired_bootstrap_95ci_pp'][1]:+.1f}]。本轮没有观察到增训与状态反馈的互补收益。</p>
<p>旧模型保留，不用本次检查点替换。下一步可在独立开发集上对照更低的无调用数据占比、更多正向调用回放，以及“需工具查询 / 需用户补充”的成对数据；不能只靠增加拒绝样本优化 irrelevance 分数。</p>''')
