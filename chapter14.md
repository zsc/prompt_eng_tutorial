# 第14章 - 评估与基准测试

> 科学的评估体系是prompt工程从艺术走向工程的关键。本章将深入探讨如何构建严谨的评估框架，设计有效的基准测试，并通过统计学方法确保结果的可靠性。

## 学习目标

完成本章学习后，您将能够：
- 设计多维度的prompt评估指标体系
- 构建领域特定的基准数据集
- 实施科学的A/B测试流程
- 进行严谨的统计显著性分析
- 建立实时性能监控与预警系统
- 运用贝叶斯优化方法进行超参数调优

## 14.1 评估指标设计

### 14.1.1 指标体系架构

评估prompt性能需要从多个维度构建综合指标体系。传统的单一指标往往无法全面反映prompt的实际表现。

```
指标层次结构：
┌─────────────────────────────────────┐
│         综合评估指标                 │
├─────────────┬───────────┬──────────┤
│  功能指标   │  质量指标  │ 效率指标 │
├──────┬──────┼─────┬─────┼────┬────┤
│准确率│召回率│流畅度│相关性│延迟│成本│
└──────┴──────┴─────┴─────┴────┴────┘
```

### 14.1.2 核心指标定义

**1. 任务完成率 (Task Completion Rate, TCR)**

$$TCR = \frac{N_{success}}{N_{total}}$$

其中 $N_{success}$ 是成功完成任务的prompt次数，$N_{total}$ 是总尝试次数。

**2. 语义相似度 (Semantic Similarity Score, SSS)**

使用余弦相似度衡量输出与期望结果的语义接近程度：

$$SSS = \frac{\vec{v}_{output} \cdot \vec{v}_{expected}}{|\vec{v}_{output}| \times |\vec{v}_{expected}|}$$

**3. 信息增益 (Information Gain, IG)**

衡量prompt产生的信息量：

$$IG = H(Y) - H(Y|X)$$

其中 $H(Y)$ 是输出的熵，$H(Y|X)$ 是给定输入条件下输出的条件熵。

### 14.1.3 复合指标设计

**F-Score变体用于平衡多个指标：**

$$F_{\beta} = (1 + \beta^2) \cdot \frac{precision \cdot recall}{\beta^2 \cdot precision + recall}$$

通过调整 $\beta$ 值，可以控制对准确率和召回率的偏好。

**加权综合评分：**

$$Score_{composite} = \sum_{i=1}^{n} w_i \cdot normalize(metric_i)$$

其中 $w_i$ 是各指标权重，$\sum w_i = 1$。

### 14.1.4 领域特定指标

不同应用场景需要定制化的评估指标：

- **代码生成**：语法正确率、执行成功率、代码质量评分
- **创意写作**：多样性指数、新颖度评分、情感一致性
- **数据分析**：洞察深度、可解释性评分、可视化质量
- **对话系统**：响应相关性、对话连贯性、用户满意度

## 14.2 基准数据集构建

### 14.2.1 数据集设计原则

构建高质量基准数据集需要遵循以下原则：

1. **代表性 (Representativeness)**
   - 覆盖目标任务的主要场景
   - 包含边界案例和异常情况
   - 反映真实世界的数据分布

2. **多样性 (Diversity)**
   - 输入长度分布：短文本、中等长度、长文档
   - 复杂度层次：简单、中等、困难
   - 领域覆盖：通用知识、专业领域、跨领域

3. **可验证性 (Verifiability)**
   - 明确的正确答案或评判标准
   - 多人标注的一致性验证
   - 自动化验证机制

### 14.2.2 数据集构建流程

```
数据集构建管道：
┌──────────┐    ┌──────────┐    ┌──────────┐
│ 数据收集 │ -> │ 数据清洗 │ -> │ 标注验证 │
└──────────┘    └──────────┘    └──────────┘
      ↓               ↓               ↓
┌──────────┐    ┌──────────┐    ┌──────────┐
│ 分层采样 │ <- │ 质量控制 │ <- │ 一致性检查│
└──────────┘    └──────────┘    └──────────┘
```

### 14.2.3 数据增强策略

**1. 对抗样本生成**

通过微小扰动创建挑战性测试用例：
- 同义词替换
- 语序调整
- 添加干扰信息
- 引入歧义表达

**2. 合成数据生成**

使用模板和规则生成大规模测试数据：
```python
# 伪代码示例
template = "将{数字}转换为{进制}表示"
numbers = range(1, 1000)
bases = [2, 8, 10, 16]
test_cases = generate_combinations(template, numbers, bases)
```

### 14.2.4 基准数据集版本管理

维护数据集的版本历史和变更记录：

```yaml
dataset_version: 2.1.0
changes:
  - added: 500 edge cases for numerical reasoning
  - fixed: annotation errors in v2.0.3
  - updated: difficulty scoring algorithm
compatibility: "prompt_framework >= 1.5.0"
statistics:
  total_samples: 10000
  difficulty_distribution:
    easy: 0.3
    medium: 0.5
    hard: 0.2
```

## 14.3 A/B测试方法论

### 14.3.1 实验设计框架

A/B测试是评估prompt改进效果的金标准方法。

**实验设计要素：**
1. 控制变量：仅改变待测试的prompt组件
2. 随机分组：确保测试组和对照组的统计等价性
3. 样本量计算：基于效应量和统计功效确定样本大小

**最小样本量计算：**

$$n = \frac{2(Z_{\alpha/2} + Z_{\beta})^2 \sigma^2}{\delta^2}$$

其中：
- $Z_{\alpha/2}$：显著性水平对应的Z值
- $Z_{\beta}$：统计功效对应的Z值
- $\sigma$：总体标准差
- $\delta$：最小可检测效应量

### 14.3.2 实验执行流程

```
A/B测试执行步骤：
1. 假设定义
   H0: prompt_A效果 = prompt_B效果
   H1: prompt_A效果 ≠ prompt_B效果

2. 流量分配
   50/50分流 或 多臂老虎机动态分配

3. 数据收集
   记录每个样本的：
   - prompt版本
   - 输入特征
   - 输出结果
   - 评估指标

4. 统计分析
   - t检验或Mann-Whitney U检验
   - 效应量计算
   - 置信区间估计

5. 决策制定
   基于统计显著性和业务影响做出选择
```

### 14.3.3 多变量测试

当需要同时测试多个prompt变体时，使用多变量测试设计：

**正交实验设计：**
```
因素A: 指令风格 (正式/非正式)
因素B: 示例数量 (0/3/5)
因素C: 输出格式 (JSON/文本)

L8(2^3) 正交表：
┌───┬───┬───┬───┐
│实验│ A │ B │ C │
├───┼───┼───┼───┤
│ 1 │ 1 │ 1 │ 1 │
│ 2 │ 1 │ 2 │ 2 │
│ 3 │ 1 │ 3 │ 3 │
│ 4 │ 2 │ 1 │ 2 │
│ 5 │ 2 │ 2 │ 3 │
│ 6 │ 2 │ 3 │ 1 │
└───┴───┴───┴───┘
```

## 14.4 统计显著性分析

### 14.4.1 假设检验基础

在prompt工程中，统计显著性分析帮助我们区分真实改进和随机波动。

**参数检验 vs 非参数检验：**
- 参数检验（如t检验）：假设数据服从特定分布
- 非参数检验（如Wilcoxon检验）：不依赖分布假设，更稳健

**选择检验方法的决策树：**
```
数据类型？
├─ 连续型
│  ├─ 正态分布？
│  │  ├─ 是 → t检验
│  │  └─ 否 → Mann-Whitney U检验
│  └─ 配对样本？
│     ├─ 是 → 配对t检验/Wilcoxon符号秩检验
│     └─ 否 → 独立样本检验
└─ 分类型
   ├─ 二分类 → 卡方检验/Fisher精确检验
   └─ 多分类 → 多项卡方检验
```

### 14.4.2 多重比较校正

当同时测试多个prompt变体时，需要控制假阳性率：

**Bonferroni校正：**
$$\alpha_{adjusted} = \frac{\alpha}{m}$$

其中 $m$ 是比较次数。

**False Discovery Rate (FDR) 控制：**
Benjamini-Hochberg方法：
1. 将p值从小到大排序：$p_1 \leq p_2 \leq ... \leq p_m$
2. 找到最大的 $i$ 使得 $p_i \leq \frac{i}{m} \cdot \alpha$
3. 拒绝前 $i$ 个原假设

### 14.4.3 效应量与实际显著性

统计显著性不等同于实际重要性，需要结合效应量评估：

**Cohen's d（标准化均值差）：**
$$d = \frac{\mu_1 - \mu_2}{\sigma_{pooled}}$$

效应量解释：
- |d| < 0.2：微小效应
- 0.2 ≤ |d| < 0.5：小效应
- 0.5 ≤ |d| < 0.8：中等效应
- |d| ≥ 0.8：大效应

### 14.4.4 贝叶斯分析方法

贝叶斯方法提供了更直观的概率解释：

**贝叶斯A/B测试：**
$$P(p_A > p_B | data) = \int_0^1 \int_0^{p_A} Beta(p_A|\alpha_A, \beta_A) \cdot Beta(p_B|\alpha_B, \beta_B) \, dp_B \, dp_A$$

优势：
- 可以计算"A优于B的概率"
- 提供置信区间的概率解释
- 支持序贯分析，可提前停止实验

## 14.5 性能监控体系

### 14.5.1 实时监控架构

```
监控系统架构：
┌────────────────────────────────────────┐
│            应用层                       │
│  ┌──────────┐  ┌──────────┐  ┌───────┐│
│  │Prompt执行│  │结果收集  │  │日志记录││
│  └──────────┘  └──────────┘  └───────┘│
└────────────────────────────────────────┘
                    ↓
┌────────────────────────────────────────┐
│            数据处理层                   │
│  ┌──────────┐  ┌──────────┐  ┌───────┐│
│  │指标计算  │  │异常检测  │  │趋势分析││
│  └──────────┘  └──────────┘  └───────┘│
└────────────────────────────────────────┘
                    ↓
┌────────────────────────────────────────┐
│            展示层                       │
│  ┌──────────┐  ┌──────────┐  ┌───────┐│
│  │实时仪表盘│  │告警系统  │  │报表生成││
│  └──────────┘  └──────────┘  └───────┘│
└────────────────────────────────────────┘
```

### 14.5.2 关键性能指标 (KPIs)

**实时监控指标：**
1. **响应时间分布**
   - P50, P90, P95, P99 延迟
   - 时间序列趋势图
   - 异常峰值检测

2. **成功率追踪**
   - 滑动窗口成功率
   - 错误类型分布
   - 失败模式分析

3. **资源使用情况**
   - Token消耗率
   - API调用频率
   - 成本追踪

### 14.5.3 异常检测算法

**基于统计的异常检测：**

使用移动平均和标准差检测异常：
$$anomaly = |x_t - \mu_{window}| > k \cdot \sigma_{window}$$

**基于机器学习的异常检测：**
- Isolation Forest：适用于高维特征空间
- LSTM Autoencoder：捕捉时序模式异常
- One-Class SVM：识别偏离正常模式的样本

### 14.5.4 性能衰减预警

监控prompt性能随时间的变化：

**衰减检测算法：**
```python
# 伪代码
def detect_performance_decay(metrics_history, window_size=100):
    baseline = metrics_history[:window_size].mean()
    recent = metrics_history[-window_size:].mean()
    
    decay_ratio = (baseline - recent) / baseline
    if decay_ratio > threshold:
        trigger_alert("Performance decay detected: {:.2%}".format(decay_ratio))
    
    # 趋势分析
    trend = linear_regression(timestamps, metrics_history)
    if trend.slope < -slope_threshold:
        trigger_alert("Negative trend detected")
```

## 14.6 高级话题：基于贝叶斯优化的超参数调优

### 14.6.1 贝叶斯优化原理

贝叶斯优化是一种高效的黑盒优化方法，特别适合prompt超参数调优：

**核心组件：**
1. **代理模型 (Surrogate Model)**：通常使用高斯过程(GP)
   $$f(x) \sim GP(\mu(x), k(x, x'))$$

2. **采集函数 (Acquisition Function)**：平衡探索与利用
   - Expected Improvement (EI)
   - Upper Confidence Bound (UCB)
   - Probability of Improvement (PI)

**Expected Improvement 公式：**
$$EI(x) = \mathbb{E}[\max(f(x) - f^*, 0)]$$

其中 $f^*$ 是当前最优值。

### 14.6.2 Prompt超参数空间定义

定义需要优化的prompt超参数：

```python
# 超参数空间示例
hyperparameter_space = {
    'temperature': (0.0, 2.0, 'continuous'),
    'max_tokens': (50, 500, 'integer'),
    'top_p': (0.1, 1.0, 'continuous'),
    'instruction_style': ['formal', 'casual', 'technical'],
    'num_examples': (0, 10, 'integer'),
    'chain_of_thought': [True, False]
}
```

### 14.6.3 贝叶斯优化实现流程

```
优化循环：
1. 初始化：随机采样n个点
2. while 未达到停止条件:
   a. 更新GP模型
   b. 计算采集函数
   c. 选择下一个测试点
   d. 评估prompt性能
   e. 更新历史记录
3. 返回最优配置
```

**置信区间估计：**

利用GP的预测分布提供置信区间：
$$\mu(x) \pm z_{\alpha/2} \cdot \sigma(x)$$

其中 $\mu(x)$ 是预测均值，$\sigma(x)$ 是预测标准差。

### 14.6.4 多目标优化

实际应用中常需同时优化多个目标（如准确率和成本）：

**Pareto前沿：**
```
准确率
  ↑
  │     ○ Pareto最优解
  │   ○   ○
  │ ○   ×   ○
  │   ×   ×
  │ ×   ×
  └──────────→ 成本
```

使用加权和方法或ε-约束方法处理多目标：
$$f_{combined} = w_1 \cdot accuracy - w_2 \cdot cost$$

## 14.7 精彩示例：构建Prompt性能画像系统

### 14.7.1 系统架构设计

我们将构建一个多维度评估prompt性能的画像系统，能够：
- 自动收集性能数据
- 多维度性能分析
- 智能推荐优化方向
- 可视化性能画像

```
系统组件：
┌─────────────────────────────────────────────┐
│              数据收集层                      │
├──────────┬──────────┬──────────┬───────────┤
│任务执行器│结果解析器│指标计算器│日志收集器 │
└──────────┴──────────┴──────────┴───────────┘
                     ↓
┌─────────────────────────────────────────────┐
│              分析引擎                        │
├──────────┬──────────┬──────────┬───────────┤
│维度分解  │相关性分析│异常诊断  │趋势预测   │
└──────────┴──────────┴──────────┴───────────┘
                     ↓
┌─────────────────────────────────────────────┐
│              画像生成                        │
├──────────┬──────────┬──────────┬───────────┤
│雷达图生成│热力图绘制│时序图表  │报告生成   │
└──────────┴──────────┴──────────┴───────────┘
```

### 14.7.2 多维度性能指标体系

**八维性能模型：**
```
        准确性
           ↑
    鲁棒性 │ 一致性
        ＼│／
多样性──○──效率
        ／│＼
   创新性 │ 可解释性
           ↓
        成本效益
```

每个维度的量化指标：
1. **准确性**：任务完成率、语义相似度
2. **一致性**：输出稳定性、格式符合率
3. **效率**：响应时间、Token使用率
4. **可解释性**：推理步骤清晰度、逻辑连贯性
5. **创新性**：答案多样性、新颖度评分
6. **鲁棒性**：对抗样本抵抗力、噪声容忍度
7. **多样性**：输出分布熵、词汇丰富度
8. **成本效益**：单位成本性能比、ROI

### 14.7.3 性能诊断与优化建议

**自动诊断规则引擎：**

```python
# 伪代码示例
class PerformanceDiagnostics:
    def analyze(self, metrics):
        issues = []
        recommendations = []
        
        # 准确性诊断
        if metrics['accuracy'] < 0.7:
            issues.append("准确率低于预期")
            if metrics['few_shot_examples'] == 0:
                recommendations.append("增加few-shot示例")
            if metrics['instruction_clarity'] < 0.5:
                recommendations.append("优化指令清晰度")
        
        # 一致性诊断
        if metrics['output_variance'] > 0.3:
            issues.append("输出一致性差")
            recommendations.append("降低temperature参数")
            recommendations.append("增加格式约束")
        
        # 效率诊断
        if metrics['avg_tokens'] > 1000:
            issues.append("Token使用过多")
            recommendations.append("添加长度限制")
            recommendations.append("优化prompt简洁性")
        
        return issues, recommendations
```

### 14.7.4 实时性能仪表板

**可视化设计：**

1. **性能雷达图**：直观展示八维性能
2. **时间序列图**：追踪性能变化趋势
3. **热力图矩阵**：展示不同场景下的性能表现
4. **Sankey图**：展示错误流向和分布

**告警规则配置：**
```yaml
alert_rules:
  - name: "准确率下降"
    condition: "accuracy < baseline * 0.9"
    severity: "high"
    action: "email + slack"
  
  - name: "成本超支"
    condition: "daily_cost > budget * 1.2"
    severity: "medium"
    action: "email"
  
  - name: "响应时间异常"
    condition: "p99_latency > 5000ms"
    severity: "critical"
    action: "pagerduty"
```

## 本章小结

本章深入探讨了prompt工程中的评估与基准测试体系，主要内容包括：

### 核心概念回顾

1. **多维度评估指标**：从功能、质量、效率等多个角度构建综合评估体系，避免单一指标的片面性

2. **科学的基准测试**：通过代表性、多样性、可验证性原则构建高质量数据集，确保评估结果的可靠性

3. **严谨的统计分析**：运用假设检验、效应量分析、贝叶斯方法等统计工具，区分真实改进与随机波动

4. **实时监控体系**：建立多层次的监控架构，及时发现性能异常和衰减趋势

5. **智能优化方法**：利用贝叶斯优化等先进算法，高效探索prompt超参数空间

### 关键公式总结

- 任务完成率：$TCR = \frac{N_{success}}{N_{total}}$
- 语义相似度：$SSS = \cos(\vec{v}_{output}, \vec{v}_{expected})$
- 效应量：$d = \frac{\mu_1 - \mu_2}{\sigma_{pooled}}$
- 贝叶斯优化采集函数：$EI(x) = \mathbb{E}[\max(f(x) - f^*, 0)]$
- 异常检测：$|x_t - \mu_{window}| > k \cdot \sigma_{window}$

### 实践要点

1. 评估体系应当与业务目标紧密结合，避免为了指标而优化
2. A/B测试需要充分的样本量和严格的实验设计
3. 监控系统要平衡实时性和资源消耗
4. 贝叶斯优化特别适合昂贵的黑盒优化场景
5. 性能画像系统帮助全面理解prompt的优劣势

## 练习题

### 基础题

**练习 14.1：评估指标设计**
为一个客服对话系统设计评估指标体系，要求至少包含5个维度的指标。

💡 **提示**：考虑用户满意度、响应准确性、处理效率等方面。

<details>
<summary>📝 参考答案</summary>

评估指标体系：
1. **响应准确性**
   - 问题理解准确率：85%以上
   - 答案相关性评分：0-1分制
   
2. **用户满意度**
   - 对话结束满意度评分：1-5分
   - 问题解决率：首次解决率>70%
   
3. **处理效率**
   - 平均响应时间：<2秒
   - 平均对话轮数：<5轮解决问题
   
4. **语言质量**
   - 语法正确率：>95%
   - 专业术语使用准确性
   
5. **情感适配**
   - 情感识别准确率
   - 回复语气恰当性评分

</details>

**练习 14.2：样本量计算**
计算A/B测试所需的最小样本量。已知：期望检测的最小效应量为5%提升（从70%到75%），显著性水平α=0.05，统计功效1-β=0.8。

💡 **提示**：使用比例差异的样本量计算公式。

<details>
<summary>📝 参考答案</summary>

使用比例检验的样本量公式：
- p1 = 0.70（控制组）
- p2 = 0.75（实验组）
- p_pooled = (p1 + p2) / 2 = 0.725
- Z_α/2 = 1.96（双尾检验）
- Z_β = 0.84

n = 2 × p_pooled × (1 - p_pooled) × ((Z_α/2 + Z_β)² / (p2 - p1)²)
n = 2 × 0.725 × 0.275 × (2.8² / 0.05²)
n = 2 × 0.199 × 3136
n ≈ 1249

每组需要约1249个样本，总计约2498个样本。

</details>

**练习 14.3：异常检测阈值设置**
某prompt系统的响应时间正常情况下均值为500ms，标准差为100ms。设计一个基于3-sigma规则的异常检测阈值。

💡 **提示**：考虑正态分布的性质。

<details>
<summary>📝 参考答案</summary>

基于3-sigma规则：
- 均值 μ = 500ms
- 标准差 σ = 100ms
- 上限阈值 = μ + 3σ = 500 + 300 = 800ms
- 下限阈值 = μ - 3σ = 500 - 300 = 200ms

判定规则：
- 响应时间 > 800ms：异常偏慢
- 响应时间 < 200ms：异常偏快（可能是缓存命中或错误）
- 200ms ≤ 响应时间 ≤ 800ms：正常范围

在正态分布下，99.7%的正常数据应该落在这个范围内。

</details>

**练习 14.4：F-Score权重选择**
在评估代码生成prompt时，准确率（precision）为0.85，召回率（recall）为0.70。分别计算β=0.5、1、2时的F-Score。

💡 **提示**：F_β = (1 + β²) × (precision × recall) / (β² × precision + recall)

<details>
<summary>📝 参考答案</summary>

给定：precision = 0.85, recall = 0.70

1. β = 0.5（更重视准确率）：
   F_0.5 = (1 + 0.25) × (0.85 × 0.70) / (0.25 × 0.85 + 0.70)
   F_0.5 = 1.25 × 0.595 / 0.9125
   F_0.5 ≈ 0.815

2. β = 1（平衡）：
   F_1 = 2 × (0.85 × 0.70) / (0.85 + 0.70)
   F_1 = 2 × 0.595 / 1.55
   F_1 ≈ 0.768

3. β = 2（更重视召回率）：
   F_2 = 5 × (0.85 × 0.70) / (4 × 0.85 + 0.70)
   F_2 = 5 × 0.595 / 4.10
   F_2 ≈ 0.726

结论：当更重视准确率时选择较小的β值，更重视召回率时选择较大的β值。

</details>

### 挑战题

**练习 14.5：设计多臂老虎机算法**
设计一个Thompson Sampling算法来动态分配A/B测试流量，使表现更好的prompt版本获得更多流量。

💡 **提示**：使用贝塔分布建模每个版本的成功率。

<details>
<summary>📝 参考答案</summary>

Thompson Sampling实现思路：

```python
# 伪代码
class ThompsonSampling:
    def __init__(self, n_variants):
        # 初始化每个变体的贝塔分布参数
        self.alpha = [1] * n_variants  # 成功次数+1
        self.beta = [1] * n_variants   # 失败次数+1
    
    def select_variant(self):
        # 从每个变体的贝塔分布中采样
        samples = []
        for i in range(len(self.alpha)):
            sample = random.beta(self.alpha[i], self.beta[i])
            samples.append(sample)
        
        # 选择采样值最大的变体
        return argmax(samples)
    
    def update(self, variant_id, success):
        # 更新选中变体的分布参数
        if success:
            self.alpha[variant_id] += 1
        else:
            self.beta[variant_id] += 1
    
    def get_selection_probability(self):
        # 计算每个变体被选中的概率
        total_samples = 10000
        counts = [0] * len(self.alpha)
        
        for _ in range(total_samples):
            selected = self.select_variant()
            counts[selected] += 1
        
        return [c / total_samples for c in counts]
```

优势：
1. 自动平衡探索与利用
2. 收敛到最优方案
3. 可以提前停止实验
4. 提供概率解释

</details>

**练习 14.6：构建性能衰减检测系统**
设计一个算法，能够检测prompt性能的渐进式衰减，区分正常波动和真实衰减。

💡 **提示**：考虑使用CUSUM或EWMA等方法。

<details>
<summary>📝 参考答案</summary>

使用EWMA（指数加权移动平均）检测性能衰减：

```python
# 伪代码
class PerformanceDecayDetector:
    def __init__(self, lambda_param=0.2, L=3):
        self.lambda_param = lambda_param  # 平滑参数
        self.L = L  # 控制限系数
        self.ewma = None
        self.sigma = None
        self.baseline_data = []
        
    def calibrate(self, baseline_metrics):
        # 使用基线数据校准
        self.baseline_data = baseline_metrics
        self.ewma = mean(baseline_metrics)
        self.sigma = std(baseline_metrics)
        
    def detect(self, new_metric):
        # 更新EWMA
        if self.ewma is None:
            self.ewma = new_metric
        else:
            self.ewma = self.lambda_param * new_metric + \
                       (1 - self.lambda_param) * self.ewma
        
        # 计算控制限
        sigma_ewma = self.sigma * sqrt(
            self.lambda_param / (2 - self.lambda_param)
        )
        
        UCL = mean(self.baseline_data) + self.L * sigma_ewma
        LCL = mean(self.baseline_data) - self.L * sigma_ewma
        
        # 检测异常
        if self.ewma > UCL:
            return "Performance Improvement"
        elif self.ewma < LCL:
            return "Performance Decay"
        else:
            return "Normal"
    
    def get_trend(self, window_size=20):
        # 计算趋势
        if len(self.baseline_data) < window_size:
            return None
            
        recent = self.baseline_data[-window_size:]
        slope = linear_regression_slope(recent)
        
        return {
            'slope': slope,
            'direction': 'declining' if slope < 0 else 'improving',
            'significance': abs(slope) / self.sigma
        }
```

关键特性：
1. 区分短期波动和长期趋势
2. 自适应调整检测灵敏度
3. 提供趋势方向和强度
4. 支持实时检测

</details>

**练习 14.7：设计多目标优化方案**
为一个需要同时优化准确率、延迟和成本的prompt系统设计Pareto优化方案。

💡 **提示**：使用NSGA-II或类似的多目标优化算法。

<details>
<summary>📝 参考答案</summary>

多目标优化框架设计：

```python
# 伪代码
class ParetoOptimizer:
    def __init__(self):
        self.population = []
        self.pareto_front = []
        
    def dominates(self, solution1, solution2):
        # 检查solution1是否支配solution2
        better_in_any = False
        for i in range(len(solution1.objectives)):
            if solution1.objectives[i] < solution2.objectives[i]:
                return False  # solution1在某个目标上更差
            elif solution1.objectives[i] > solution2.objectives[i]:
                better_in_any = True
        return better_in_any
    
    def find_pareto_front(self, solutions):
        pareto_front = []
        for candidate in solutions:
            dominated = False
            for other in solutions:
                if other != candidate and self.dominates(other, candidate):
                    dominated = True
                    break
            if not dominated:
                pareto_front.append(candidate)
        return pareto_front
    
    def weighted_sum_selection(self, pareto_front, weights):
        # 加权和方法选择最终方案
        best_score = -inf
        best_solution = None
        
        for solution in pareto_front:
            # 归一化目标值
            normalized = self.normalize_objectives(solution.objectives)
            
            # 计算加权分数
            score = sum(w * obj for w, obj in zip(weights, normalized))
            
            if score > best_score:
                best_score = score
                best_solution = solution
                
        return best_solution
    
    def normalize_objectives(self, objectives):
        # Min-Max归一化
        return [(obj - min_val) / (max_val - min_val)
                for obj, min_val, max_val in 
                zip(objectives, self.min_values, self.max_values)]
```

实施策略：
1. 定义目标函数：accuracy（最大化）、latency（最小化）、cost（最小化）
2. 生成初始prompt配置种群
3. 评估每个配置的三个目标
4. 找出Pareto前沿
5. 根据业务需求选择权重
6. 从Pareto前沿中选择最优方案

</details>

**练习 14.8：实现增量学习评估系统**
设计一个能够随着新数据不断更新评估结果的增量学习系统，避免重复计算历史数据。

💡 **提示**：使用在线算法和滑动窗口技术。

<details>
<summary>📝 参考答案</summary>

增量学习评估系统设计：

```python
# 伪代码
class IncrementalEvaluator:
    def __init__(self, window_size=1000):
        self.window_size = window_size
        self.metrics_buffer = CircularBuffer(window_size)
        self.running_stats = {
            'count': 0,
            'sum': 0,
            'sum_squares': 0,
            'min': float('inf'),
            'max': float('-inf')
        }
        
    def update(self, new_value):
        # 如果窗口已满，移除最旧的值
        if self.metrics_buffer.is_full():
            old_value = self.metrics_buffer.get_oldest()
            self.remove_from_stats(old_value)
        
        # 添加新值
        self.metrics_buffer.add(new_value)
        self.add_to_stats(new_value)
        
    def add_to_stats(self, value):
        self.running_stats['count'] += 1
        self.running_stats['sum'] += value
        self.running_stats['sum_squares'] += value ** 2
        self.running_stats['min'] = min(self.running_stats['min'], value)
        self.running_stats['max'] = max(self.running_stats['max'], value)
        
    def remove_from_stats(self, value):
        self.running_stats['count'] -= 1
        self.running_stats['sum'] -= value
        self.running_stats['sum_squares'] -= value ** 2
        # 注意：min和max需要重新计算
        
    def get_statistics(self):
        n = self.running_stats['count']
        if n == 0:
            return None
            
        mean = self.running_stats['sum'] / n
        variance = (self.running_stats['sum_squares'] / n) - mean ** 2
        std_dev = sqrt(max(0, variance))  # 防止数值误差
        
        return {
            'mean': mean,
            'std_dev': std_dev,
            'min': self.running_stats['min'],
            'max': self.running_stats['max'],
            'count': n
        }
    
    def get_percentiles(self, percentiles=[25, 50, 75, 90, 95, 99]):
        # 使用t-digest或类似算法近似计算
        return self.tdigest.percentiles(percentiles)
```

优势：
1. O(1)时间复杂度更新
2. 固定内存使用
3. 支持实时查询统计信息
4. 可扩展到分布式场景

</details>

## 常见陷阱与错误

### 1. 评估指标设计陷阱

**陷阱：过度优化单一指标**
- 问题：只关注准确率，忽视其他维度
- 后果：模型可能产生高准确但无用的输出
- 解决：构建多维度平衡的指标体系

**陷阱：使用不合适的平均方法**
- 问题：对不同规模的数据集使用算术平均
- 后果：小数据集的异常值过度影响整体评估
- 解决：使用加权平均或调和平均

### 2. A/B测试常见错误

**陷阱：过早停止实验**
- 问题：看到初步正向结果就停止测试
- 后果：结果可能是随机波动，不具统计显著性
- 解决：预先确定样本量和实验时长

**陷阱：多重窥视问题**
- 问题：频繁查看结果并根据中间结果做决策
- 后果：增加假阳性率
- 解决：使用序贯分析方法或Bonferroni校正

### 3. 数据集构建误区

**陷阱：数据泄露**
- 问题：测试集信息泄露到训练或优化过程
- 后果：过高估计实际性能
- 解决：严格隔离数据集，使用时间切分

**陷阱：分布偏移**
- 问题：测试数据分布与实际应用场景不匹配
- 后果：线上性能远低于测试性能
- 解决：定期更新测试集，监控分布变化

### 4. 统计分析谬误

**陷阱：忽视效应量**
- 问题：只看p值，不看实际改进幅度
- 后果：统计显著但实际无意义的"改进"
- 解决：同时报告效应量和置信区间

**陷阱：Simpson悖论**
- 问题：分组数据的趋势与整体趋势相反
- 后果：错误的决策
- 解决：分层分析，理解数据结构

### 5. 监控系统设计缺陷

**陷阱：告警疲劳**
- 问题：过多的假告警导致真实问题被忽视
- 后果：关键问题未及时发现
- 解决：动态调整阈值，使用智能告警算法

**陷阱：采样偏差**
- 问题：只监控部分流量或特定时段
- 后果：错过重要问题
- 解决：分层采样，确保代表性

### 6. 优化过程陷阱

**陷阱：局部最优**
- 问题：贝叶斯优化陷入局部最优
- 后果：错过更好的配置
- 解决：增加探索参数，使用多起始点

**陷阱：过拟合评估集**
- 问题：反复在同一评估集上优化
- 后果：泛化性能差
- 解决：使用交叉验证，保留最终测试集

## 最佳实践检查清单

### 评估体系设计

- [ ] **定义清晰的成功标准**
  - 与业务目标对齐
  - 可量化、可追踪
  - 设定合理的目标值

- [ ] **构建全面的指标体系**
  - 覆盖功能、质量、效率多个维度
  - 包含领先指标和滞后指标
  - 定义指标间的权重和优先级

- [ ] **建立基线和对照组**
  - 记录当前性能基线
  - 设置合理的对照组
  - 定期更新基线值

### 数据集管理

- [ ] **确保数据质量**
  - 多人标注验证
  - 定期审查和清洗
  - 记录数据来源和处理过程

- [ ] **维护数据多样性**
  - 覆盖各种边界情况
  - 平衡简单和困难样本
  - 包含对抗性测试用例

- [ ] **版本控制和文档**
  - 使用版本管理系统
  - 记录每次变更
  - 提供详细的数据集文档

### 实验执行

- [ ] **科学的实验设计**
  - 计算所需样本量
  - 随机分配实验单元
  - 控制混杂变量

- [ ] **严格的执行流程**
  - 预注册实验假设
  - 避免中途修改规则
  - 完整记录实验过程

- [ ] **充分的统计分析**
  - 检验统计假设
  - 计算效应量和置信区间
  - 进行敏感性分析

### 监控和告警

- [ ] **实时性能追踪**
  - 监控关键指标
  - 设置合理的采样率
  - 保留历史数据

- [ ] **智能告警机制**
  - 分级告警策略
  - 避免告警疲劳
  - 定期回顾告警准确性

- [ ] **问题诊断能力**
  - 保留详细日志
  - 支持问题回溯
  - 提供根因分析工具

### 持续优化

- [ ] **迭代改进流程**
  - 定期评审性能
  - 收集用户反馈
  - 快速实验迭代

- [ ] **知识积累机制**
  - 记录实验结果
  - 总结最佳实践
  - 分享经验教训

- [ ] **自动化和工具化**
  - 自动化评估流程
  - 构建评估工具链
  - 集成到CI/CD流程

---

通过本章的学习，您应该已经掌握了构建科学、全面的prompt评估体系所需的知识和工具。记住，好的评估体系不仅能帮助我们了解当前性能，更重要的是指导我们持续改进。在实践中，要根据具体场景灵活运用这些方法，并不断优化评估流程本身。