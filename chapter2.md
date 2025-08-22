# 第2章 - Few-Shot Learning与示例工程

在上一章中，我们探讨了prompt engineering的基础概念和理论框架。本章将深入研究few-shot learning这一核心技术，它让语言模型能够通过少量示例快速适应新任务。我们将从信息论和认知科学的角度理解示例学习的本质，掌握示例选择和组织的工程方法，并构建能够处理海量示例的智能检索系统。通过本章学习，您将能够设计出既高效又鲁棒的few-shot prompt系统。

## 2.1 Few-Shot、One-Shot与Zero-Shot的本质区别

### 2.1.1 定义与边界

从形式化角度，我们可以将不同的shot设置定义为：

$$P(y|x, \theta) = \begin{cases}
f_\theta(x) & \text{zero-shot} \\
f_\theta(x | \{(x_1, y_1)\}) & \text{one-shot} \\
f_\theta(x | \{(x_i, y_i)\}_{i=1}^k) & \text{k-shot}
\end{cases}$$

其中 $\theta$ 表示模型参数，$(x_i, y_i)$ 为示例对。

### 2.1.2 信息论视角

从信息论角度，示例提供的信息量可以用互信息(Mutual Information)衡量：

$$I(Y; E) = H(Y) - H(Y|E)$$

其中 $E$ 表示示例集合，$H(Y)$ 是输出的熵，$H(Y|E)$ 是给定示例后的条件熵。

**Zero-Shot的挑战**：
- 完全依赖预训练知识
- 任务定义必须极其清晰
- 适合well-defined的标准任务

**One-Shot的平衡**：
- 提供最小化的任务示范
- 减少过拟合单一模式的风险
- 适合概念清晰但需要格式示例的任务

**Few-Shot的优势**：
- 覆盖任务空间的多个模式
- 隐式学习任务的分布特征
- 通过多样性提高泛化能力

### 2.1.3 认知负荷与示例数量

```
认知负荷曲线：
性能↑
    │     ╱─────── 饱和区
    │   ╱ 
    │ ╱   最优区间
    │╱
    └────────────→ 示例数量
    0  1  3-5  10+
```

研究表明，3-5个示例通常达到性能收益的拐点，这与人类的工作记忆容量(7±2)理论相吻合。

## 2.2 示例选择策略：从随机到智能

### 2.2.1 示例质量的多维评估

优质示例应该满足以下特征矩阵：

| 维度 | 权重 | 评估指标 |
|------|------|----------|
| 代表性 | 0.3 | 与任务分布的KL散度 |
| 多样性 | 0.25 | 示例间的平均余弦距离 |
| 清晰度 | 0.2 | 输入输出的互信息 |
| 简洁性 | 0.15 | Token长度的倒数 |
| 边界性 | 0.1 | 包含边界情况的数量 |

### 2.2.2 主动学习策略

**不确定性采样**：
选择模型最不确定的样本作为示例：

$$x^* = \arg\max_x H(P(y|x))$$

**多样性采样**：
最大化示例集合的多样性：

$$\mathcal{E}^* = \arg\max_{\mathcal{E}} \sum_{i,j \in \mathcal{E}, i \neq j} d(x_i, x_j)$$

### 2.2.3 对抗性示例的价值

策略性地包含"反例"可以显著提升模型的判别能力：

```
正例：输入："这部电影真是太精彩了！" → 输出："正面"
反例：输入："这部电影真是太糟糕了！" → 输出："负面"
边界：输入："这部电影还行吧。" → 输出："中性"
```

## 2.3 示例顺序的影响：顺序偏差与优化

### 2.3.1 序列位置效应

实验数据显示，示例位置对模型影响的权重分布近似为：

$$w_i = \alpha \cdot e^{-\beta \cdot i} + \gamma \cdot \mathbb{1}_{i \in \{1, n\}}$$

其中首位效应(primacy)和近因效应(recency)最为显著。

### 2.3.2 渐进式难度设计

采用课程学习(Curriculum Learning)思想组织示例：

```
Level 1: 基础模式识别
示例1: 简单直接的案例
↓
Level 2: 变体处理
示例2-3: 包含常见变化
↓  
Level 3: 边界情况
示例4-5: 复杂或异常案例
```

### 2.3.3 交错式布局优化

通过交错不同类型的示例，防止模型陷入局部模式：

```python
# 伪代码风格的示例排序
def optimize_example_order(examples):
    clusters = cluster_by_similarity(examples)
    ordered = []
    while any(clusters):
        for cluster in clusters:
            if cluster:
                ordered.append(cluster.pop(0))
    return ordered
```

## 2.4 大规模示例管理的工程实践

### 2.4.1 分层示例库架构

```
示例库架构：
┌─────────────────────────────┐
│      元示例 (Meta)          │ ← 任务定义模板
├─────────────────────────────┤
│      核心示例 (Core)        │ ← 高质量标注
├─────────────────────────────┤
│    领域示例 (Domain)        │ ← 特定领域
├─────────────────────────────┤
│    长尾示例 (Long-tail)     │ ← 边缘案例
└─────────────────────────────┘
```

### 2.4.2 示例版本控制

采用Git-like的版本管理机制：

```yaml
example_v2.1:
  parent: example_v2.0
  changes:
    - field: output_format
      reason: "添加结构化字段"
    - field: explanation  
      reason: "增强可解释性"
  performance_delta: +3.2%
  tested_models: [gpt-4, claude-3]
```

### 2.4.3 缓存与预计算策略

**层级缓存系统**：
- L1: 热点示例的embedding缓存
- L2: 常用组合的预计算结果
- L3: 完整示例库的索引结构

缓存命中率优化公式：
$$\text{Hit Rate} = \frac{\sum_{i} f_i \cdot \mathbb{1}_{i \in cache}}{\sum_{i} f_i}$$

其中 $f_i$ 为示例 $i$ 的访问频率。

## 2.5 动态示例检索系统设计

### 2.5.1 向量化与索引构建

**多粒度向量表示**：

```python
# 示例的多层次编码
class ExampleEmbedding:
    semantic_vec: np.array     # 语义向量 (768d)
    syntactic_vec: np.array    # 句法特征 (128d)  
    task_vec: np.array         # 任务特征 (64d)
    quality_score: float       # 质量分数
```

**混合索引策略**：

```
查询流程：
输入查询 → 粗筛(LSH) → 精排(HNSW) → 重排序(Cross-Encoder)
   ↓           ↓              ↓                ↓
 10ms      候选1000个      Top-100          Top-K
```

### 2.5.2 相似度度量的选择

不同场景下的度量函数：

| 场景 | 度量函数 | 计算复杂度 | 适用性 |
|------|----------|------------|--------|
| 语义匹配 | 余弦相似度 | O(d) | 通用 |
| 精确匹配 | 欧氏距离 | O(d) | 数值任务 |
| 分布匹配 | JS散度 | O(d log d) | 概率任务 |
| 结构匹配 | 编辑距离 | O(n²) | 代码/公式 |

### 2.5.3 k-NN检索的优化

**自适应k值选择**：

$$k^* = \arg\min_k \lambda \cdot k + (1-\lambda) \cdot \text{Uncertainty}(k)$$

其中不确定性定义为：
$$\text{Uncertainty}(k) = -\sum_{i=1}^k \frac{s_i}{\sum_j s_j} \log \frac{s_i}{\sum_j s_j}$$

$s_i$ 为第 $i$ 个近邻的相似度分数。

### 2.5.4 实时检索管道

```
检索管道架构：
┌──────────┐    ┌──────────┐    ┌──────────┐
│  请求队列  │───▶│ 向量检索  │───▶│  后处理   │
└──────────┘    └──────────┘    └──────────┘
      │              │               │
      ▼              ▼               ▼
  批处理优化      GPU加速        去重&排序
```

**性能基准**：
- P50延迟: < 20ms
- P99延迟: < 100ms  
- QPS: > 10000
- 召回率: > 95%

### 2.5.5 增量学习与反馈循环

```python
# 伪代码：在线学习流程
def update_retrieval_model(query, selected_examples, feedback):
    # 1. 收集反馈信号
    reward = compute_reward(feedback)
    
    # 2. 更新示例权重
    for example in selected_examples:
        example.weight *= (1 + learning_rate * reward)
    
    # 3. 更新检索模型
    if reward < threshold:
        negative_samples.add((query, selected_examples))
        retrain_encoder(negative_samples)
    
    # 4. 更新索引
    if index_staleness > max_staleness:
        rebuild_index()
```

## 本章小结

本章深入探讨了few-shot learning在prompt engineering中的核心地位。我们从信息论角度理解了不同shot设置的本质区别，掌握了示例选择的多种策略，分析了示例顺序对模型性能的影响，并构建了可扩展的示例管理和检索系统。

**关键要点**：
1. **Shot数量选择**：3-5个示例通常是性价比最优的选择，过多示例带来边际收益递减
2. **示例质量 > 数量**：一个高质量示例胜过多个平庸示例
3. **顺序影响显著**：首尾示例权重最高，应放置最重要的模式
4. **动态检索价值**：基于上下文的示例选择可提升20-40%的任务性能
5. **工程化思维**：大规模示例管理需要系统化的架构设计

**核心公式回顾**：
- 互信息度量：$I(Y; E) = H(Y) - H(Y|E)$
- 位置权重：$w_i = \alpha \cdot e^{-\beta \cdot i} + \gamma \cdot \mathbb{1}_{i \in \{1, n\}}$
- 自适应k值：$k^* = \arg\min_k \lambda \cdot k + (1-\lambda) \cdot \text{Uncertainty}(k)$

## 练习题

### 基础题

**练习2.1** 给定一个情感分析任务，设计一组3-shot示例，要求覆盖正面、负面和中性情感。

💡 **提示**：考虑选择情感表达明确且具有代表性的例子。

<details>
<summary>📝 参考答案</summary>

```
示例1 (正面)：
输入："今天收到了心仪已久的工作offer，整个团队都很专业，期待未来的合作！"
输出："正面"

示例2 (负面)：
输入："产品质量太差了，客服态度还特别恶劣，完全不推荐购买。"  
输出："负面"

示例3 (中性)：
输入："这家餐厅的位置在市中心，营业时间是早上9点到晚上10点。"
输出："中性"
```

关键点：
- 正负例子情感词明确
- 中性例子纯陈述事实
- 长度适中，避免过长影响模型注意力
</details>

**练习2.2** 计算以下示例集合的多样性分数（使用平均余弦距离）。

给定三个示例的向量表示：
- E1: [0.8, 0.6, 0.0]
- E2: [0.6, 0.8, 0.0]  
- E3: [0.0, 0.0, 1.0]

💡 **提示**：余弦相似度 = $\frac{a \cdot b}{||a|| \cdot ||b||}$，距离 = 1 - 相似度

<details>
<summary>📝 参考答案</summary>

计算过程：

1. 归一化向量（已经是单位向量）
2. 计算两两余弦相似度：
   - sim(E1, E2) = 0.8×0.6 + 0.6×0.8 + 0×0 = 0.96
   - sim(E1, E3) = 0.8×0 + 0.6×0 + 0×1 = 0
   - sim(E2, E3) = 0.6×0 + 0.8×0 + 0×1 = 0

3. 转换为距离：
   - d(E1, E2) = 1 - 0.96 = 0.04
   - d(E1, E3) = 1 - 0 = 1.0
   - d(E2, E3) = 1 - 0 = 1.0

4. 平均距离 = (0.04 + 1.0 + 1.0) / 3 = 0.68

多样性分数：0.68（较高，说明示例覆盖不同模式）
</details>

**练习2.3** 设计一个简单的示例缓存策略，支持LRU(Least Recently Used)淘汰。

💡 **提示**：考虑使用双向链表和哈希表的组合。

<details>
<summary>📝 参考答案</summary>

```python
class ExampleCache:
    def __init__(self, capacity=100):
        self.capacity = capacity
        self.cache = {}  # query_hash -> (examples, timestamp)
        self.access_order = []  # 访问顺序队列
    
    def get(self, query_hash):
        if query_hash in self.cache:
            # 更新访问顺序
            self.access_order.remove(query_hash)
            self.access_order.append(query_hash)
            return self.cache[query_hash][0]
        return None
    
    def put(self, query_hash, examples):
        if len(self.cache) >= self.capacity:
            # LRU淘汰
            oldest = self.access_order.pop(0)
            del self.cache[oldest]
        
        self.cache[query_hash] = (examples, time.time())
        self.access_order.append(query_hash)
```

优化点：
- 使用OrderedDict可以简化实现
- 添加TTL机制防止过期数据
- 考虑热点数据的特殊处理
</details>

### 挑战题

**练习2.4** 设计一个自适应的few-shot示例选择算法，能够根据输入的复杂度动态调整示例数量和类型。

💡 **提示**：考虑定义"复杂度"指标，如句子长度、词汇多样性、语法复杂度等。

<details>
<summary>📝 参考答案</summary>

```python
class AdaptiveFewShotSelector:
    def __init__(self, example_bank):
        self.example_bank = example_bank
        self.complexity_weights = {
            'length': 0.2,
            'vocabulary': 0.3,
            'syntax': 0.3,
            'ambiguity': 0.2
        }
    
    def compute_complexity(self, input_text):
        scores = {
            'length': min(len(input_text.split()) / 50, 1.0),
            'vocabulary': len(set(input_text.split())) / len(input_text.split()),
            'syntax': self.syntax_complexity(input_text),
            'ambiguity': self.semantic_ambiguity(input_text)
        }
        return sum(w * scores[k] for k, w in self.complexity_weights.items())
    
    def select_examples(self, input_text, base_k=3):
        complexity = self.compute_complexity(input_text)
        
        # 动态调整k值
        k = base_k + int(complexity * 3)  # 复杂输入需要更多示例
        
        # 选择策略
        if complexity < 0.3:
            # 简单情况：选择最典型的示例
            return self.example_bank.get_prototypes(k)
        elif complexity < 0.7:
            # 中等复杂：混合典型和相似示例
            prototypes = self.example_bank.get_prototypes(k//2)
            similar = self.example_bank.get_similar(input_text, k - k//2)
            return prototypes + similar
        else:
            # 高复杂度：优先选择相似的复杂示例
            candidates = self.example_bank.get_complex_examples()
            return self.rank_by_similarity(input_text, candidates)[:k]
```

关键创新：
- 复杂度感知的k值调整
- 分层选择策略
- 混合原型和实例检索
</details>

**练习2.5** 实现一个基于强化学习的示例顺序优化器，通过用户反馈不断改进示例排列。

💡 **提示**：将示例排序建模为多臂老虎机(Multi-Armed Bandit)问题。

<details>
<summary>📝 参考答案</summary>

```python
class RLExampleOrderOptimizer:
    def __init__(self, n_examples, learning_rate=0.1):
        self.n_examples = n_examples
        self.lr = learning_rate
        # 位置价值矩阵: position -> example -> value
        self.Q = np.zeros((n_examples, n_examples))
        self.counts = np.zeros((n_examples, n_examples))
        
    def select_order(self, epsilon=0.1):
        """ε-贪婪策略选择顺序"""
        order = []
        available = list(range(self.n_examples))
        
        for position in range(self.n_examples):
            if np.random.random() < epsilon:
                # 探索：随机选择
                choice = np.random.choice(available)
            else:
                # 利用：选择当前位置最优
                values = [self.Q[position][ex] for ex in available]
                choice = available[np.argmax(values)]
            
            order.append(choice)
            available.remove(choice)
        
        return order
    
    def update(self, order, reward):
        """根据反馈更新价值函数"""
        for position, example in enumerate(order):
            # 使用时序差分学习
            self.counts[position][example] += 1
            alpha = self.lr / np.sqrt(self.counts[position][example])
            
            # 位置权重：首尾位置权重更高
            position_weight = 1.5 if position in [0, len(order)-1] else 1.0
            
            # 更新Q值
            old_q = self.Q[position][example]
            self.Q[position][example] = old_q + alpha * (reward * position_weight - old_q)
    
    def get_optimal_order(self):
        """返回当前最优顺序"""
        order = []
        available = list(range(self.n_examples))
        
        for position in range(self.n_examples):
            values = [(ex, self.Q[position][ex]) for ex in available]
            best_ex = max(values, key=lambda x: x[1])[0]
            order.append(best_ex)
            available.remove(best_ex)
        
        return order
```

算法特点：
- 在线学习，持续优化
- 平衡探索与利用
- 考虑位置特定的价值
- 收敛到局部最优排序
</details>

**练习2.6** 设计一个能处理100万+示例的检索系统架构，要求P99延迟<50ms。

💡 **提示**：考虑分片、多级索引、异步处理等技术。

<details>
<summary>📝 参考答案</summary>

```yaml
# 系统架构设计
architecture:
  ingestion_layer:
    - async_queue: Redis Stream
    - batch_processor: 
        batch_size: 1000
        encoding: Sentence-BERT
    - vector_db: Milvus/Weaviate
  
  indexing_layer:
    - primary_index: 
        type: IVF-PQ  # 倒排文件+乘积量化
        nlist: 1024
        nprobe: 32
    - secondary_index:
        type: HNSW  # 分层导航小世界
        M: 16
        ef_construction: 200
    
  retrieval_layer:
    - load_balancer: 
        strategy: consistent_hashing
        replicas: 3
    - cache:
        L1: Redis (热点查询)
        L2: Local memory (LRU)
    - sharding:
        strategy: semantic_clustering
        shards: 16
  
  serving_layer:
    - api_gateway:
        rate_limit: 10000/s
        timeout: 100ms
    - result_merger:
        strategy: reciprocal_rank_fusion
    
performance_optimizations:
  - GPU加速向量运算
  - 预计算常见查询
  - 增量索引更新
  - 查询剪枝(early termination)
  - 批量查询合并

monitoring:
  - metrics: Prometheus
  - tracing: Jaeger
  - alerts:
      p99_latency: > 50ms
      error_rate: > 0.1%
```

关键设计决策：
1. 分层索引减少搜索空间
2. 多副本提高可用性
3. 缓存降低热点压力
4. 异步处理避免阻塞
5. 语义分片提高局部性
</details>

**练习2.7** 构建一个few-shot prompt自动优化系统，能够通过A/B测试持续改进示例质量。

💡 **提示**：结合贝叶斯优化和多臂老虎机算法。

<details>
<summary>📝 参考答案</summary>

```python
class AutoPromptOptimizer:
    def __init__(self, initial_examples):
        self.example_pool = initial_examples
        self.performance_history = defaultdict(list)
        self.thompson_sampler = ThompsonSampling()
        
    def generate_variant(self, base_examples):
        """生成prompt变体"""
        strategies = [
            self.mutate_order,
            self.replace_example,
            self.paraphrase_example,
            self.add_example,
            self.remove_example
        ]
        
        strategy = np.random.choice(strategies)
        return strategy(base_examples)
    
    def run_ab_test(self, variant_a, variant_b, test_size=100):
        """执行A/B测试"""
        results_a = []
        results_b = []
        
        for _ in range(test_size):
            # Thompson采样决定分配
            if self.thompson_sampler.should_explore():
                chosen = np.random.choice([variant_a, variant_b])
            else:
                # 选择历史表现更好的
                score_a = np.mean(self.performance_history[hash(variant_a)])
                score_b = np.mean(self.performance_history[hash(variant_b)])
                chosen = variant_a if score_a > score_b else variant_b
            
            # 执行测试
            result = self.evaluate_variant(chosen)
            if chosen == variant_a:
                results_a.append(result)
            else:
                results_b.append(result)
        
        # 统计显著性检验
        p_value = scipy.stats.ttest_ind(results_a, results_b).pvalue
        
        return {
            'variant_a': {'mean': np.mean(results_a), 'std': np.std(results_a)},
            'variant_b': {'mean': np.mean(results_b), 'std': np.std(results_b)},
            'significant': p_value < 0.05,
            'winner': 'a' if np.mean(results_a) > np.mean(results_b) else 'b'
        }
    
    def bayesian_optimize(self, n_iterations=50):
        """贝叶斯优化主循环"""
        from skopt import gp_minimize
        
        def objective(params):
            # 将参数转换为示例配置
            config = self.params_to_config(params)
            examples = self.generate_examples_from_config(config)
            
            # 评估性能
            score = self.evaluate_variant(examples, n_trials=20)
            return -score  # 最小化负分数
        
        # 定义搜索空间
        space = [
            (3, 10),  # 示例数量
            (0.0, 1.0),  # 多样性权重
            (0.0, 1.0),  # 相似度阈值
            ['random', 'similarity', 'diversity', 'hybrid']  # 选择策略
        ]
        
        # 执行优化
        result = gp_minimize(objective, space, n_calls=n_iterations)
        
        return self.params_to_config(result.x)
```

系统特性：
- 自动生成和测试变体
- 统计显著性验证
- 探索-利用平衡
- 持续学习和改进
</details>

## 常见陷阱与错误 (Gotchas)

### 1. 示例污染
**问题**：包含错误或矛盾的示例导致模型混淆
**解决**：建立严格的示例审核流程，使用自动化一致性检查

### 2. 过拟合少量示例
**问题**：模型过度拟合给定示例的表面模式
**解决**：增加示例多样性，使用数据增强技术

### 3. 顺序依赖陷阱  
**问题**：模型对示例顺序过度敏感
**解决**：随机化示例顺序进行多次测试，取平均性能

### 4. 长度偏差
**问题**：模型倾向于生成与示例长度相似的输出
**解决**：提供不同长度的示例，明确指定期望的输出长度

### 5. 语义漂移
**问题**：检索的示例语义与当前任务不匹配
**解决**：定期更新embedding模型，引入人工反馈循环

## 最佳实践检查清单

### 示例设计阶段
- [ ] 示例覆盖主要用例和边界情况
- [ ] 每个示例都有清晰的输入输出对应关系
- [ ] 示例之间没有矛盾或歧义
- [ ] 示例复杂度呈梯度分布

### 示例选择阶段  
- [ ] 实施多维度的示例质量评估
- [ ] 平衡代表性和多样性
- [ ] 包含必要的反例和边界案例
- [ ] 验证选择的示例与任务相关性

### 系统实现阶段
- [ ] 建立示例版本控制机制
- [ ] 实现高效的缓存策略
- [ ] 设计可扩展的检索架构
- [ ] 添加性能监控和报警

### 优化迭代阶段
- [ ] 收集用户反馈并更新示例库
- [ ] 定期进行A/B测试
- [ ] 监控示例使用频率和效果
- [ ] 保持示例库的时效性和准确性

### 部署运维阶段
- [ ] 确保检索延迟满足SLA要求
- [ ] 实现优雅降级策略
- [ ] 建立示例质量审计机制
- [ ] 准备回滚方案和应急预案