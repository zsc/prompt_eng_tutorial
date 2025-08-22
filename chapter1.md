# 第1章 - 基础概念与原理

## 章节大纲

1. **开篇段落**
2. **1.1 语言模型的工作机制**
   - Transformer架构基础
   - 自回归生成原理
   - 概率分布与采样策略
3. **1.2 Prompt的本质与信息传递**
   - Prompt作为条件概率的约束
   - 语境窗口与信息密度
   - 指令跟随的数学基础
4. **1.3 Token化过程详解**
   - BPE算法原理
   - Token边界对prompt的影响
   - 多语言token化挑战
5. **1.4 注意力机制对prompt设计的影响**
   - 位置编码与顺序敏感性
   - 注意力权重分布分析
   - 长距离依赖问题
6. **1.5 信息论视角下的prompt优化**
   - 困惑度与信息熵
   - 互信息最大化
   - 冗余与压缩权衡
7. **本章小结**
8. **练习题**
9. **常见陷阱与错误**
10. **最佳实践检查清单**

---

## 开篇段落

在与大语言模型交互的过程中，prompt不仅仅是一个简单的输入文本——它是一个精心设计的信息载体，决定着模型输出的质量、准确性和可控性。本章将从底层原理出发，深入剖析语言模型的工作机制、prompt的信息论本质，以及如何从数学和工程角度优化prompt设计。通过理解这些基础概念，您将建立起坚实的理论基础，为后续的高级技术铺平道路。

我们将探讨五个核心主题：语言模型的概率生成机制、prompt作为条件约束的本质、token化对prompt设计的深远影响、注意力机制如何塑造模型的"理解"，以及如何用信息论的工具量化和优化prompt。每个主题都配有数学推导和实际案例，帮助您建立直觉并掌握实用技巧。

## 1.1 语言模型的工作机制

### Transformer架构基础

现代大语言模型基于Transformer架构，其核心是自注意力机制（self-attention）。从数学角度看，模型处理输入序列 $X = (x_1, x_2, ..., x_n)$ 时，每个位置的表示都会考虑所有其他位置的信息：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

其中 $Q$（Query）、$K$（Key）、$V$（Value）是输入的线性变换，$d_k$ 是键向量的维度。这个机制让模型能够建立长距离依赖关系，但也意味着prompt中每个词的位置和上下文都至关重要。

```
     [输入层]
         ↓
    [Token嵌入 + 位置编码]
         ↓
    ┌─────────────┐
    │  自注意力层  │ ←── 计算所有token之间的关联
    └─────────────┘
         ↓
    ┌─────────────┐
    │  前馈网络   │ ←── 非线性变换
    └─────────────┘
         ↓
      × N 层
         ↓
    [输出概率分布]
```

### 自回归生成原理

语言模型的生成过程是自回归的（autoregressive），即：

$$P(x_{t+1} | x_1, x_2, ..., x_t) = \text{softmax}(W_o \cdot h_t)$$

这意味着每个新token的生成都依赖于之前的所有token。从prompt工程角度，这解释了为什么：

1. **顺序敏感性**：改变prompt中词语的顺序可能导致完全不同的输出
2. **累积效应**：早期的prompt内容对整个生成过程有持续影响
3. **路径依赖**：一旦生成了某个token，它会影响后续所有token的概率分布

### 概率分布与采样策略

模型输出的是词表上的概率分布，实际生成需要采样策略：

**贪婪解码（Greedy Decoding）**：
$$x_{t+1} = \arg\max_{x \in V} P(x | x_1, ..., x_t)$$

**Top-k采样**：
只从概率最高的k个token中采样

**Top-p（核采样）**：
选择累积概率达到p的最小token集合

**温度调节**：
$$P'(x_i) = \frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}$$

其中 $T$ 是温度参数，$z_i$ 是logit值。$T < 1$ 使分布更尖锐（更确定），$T > 1$ 使分布更平坦（更随机）。

### 实际意义

理解这些机制对prompt设计有直接指导意义：

1. **明确性优于隐含性**：由于模型的概率本质，明确的指令比隐含的暗示更可靠
2. **结构化prompt**：利用模型的pattern recognition能力，使用一致的格式
3. **温度控制**：创造性任务使用较高温度，精确任务使用较低温度

## 1.2 Prompt的本质与信息传递

### Prompt作为条件概率的约束

从数学角度看，prompt本质上是为语言模型的条件概率分布设置初始条件。给定prompt $P$，模型生成响应 $R$ 的过程可以表示为：

$$P(R|P) = \prod_{i=1}^{|R|} P(r_i | P, r_1, ..., r_{i-1})$$

这个公式揭示了几个关键洞察：

1. **Prompt是概率空间的锚点**：它将模型的输出空间从整个语言空间缩小到特定的子空间
2. **信息的级联传递**：prompt中的每个信息片段都会影响后续所有生成
3. **条件独立性假设的局限**：模型并不真正"理解"，而是基于统计相关性

### 语境窗口与信息密度

语境窗口（context window）是模型能够同时处理的最大token数。信息密度的优化至关重要：

**信息密度定义**：
$$\rho = \frac{I(P;R)}{|P|}$$

其中 $I(P;R)$ 是prompt和响应之间的互信息，$|P|$ 是prompt的长度。

**优化策略**：

1. **压缩冗余**：去除不影响输出质量的冗余信息
2. **关键词前置**：将最重要的信息放在prompt开头和结尾（利用primacy和recency效应）
3. **结构化表达**：使用列表、标记等结构化元素提高信息组织效率

```
低密度prompt（冗余）：
"我想要你帮我写一个函数，这个函数是用来计算的，
计算什么呢，是计算斐波那契数列的，要用Python写"

高密度prompt（精炼）：
"写一个Python函数计算斐波那契数列第n项，要求：
1. 使用动态规划
2. 时间复杂度O(n)"
```

### 指令跟随的数学基础

模型的指令跟随能力源于训练时的目标函数优化。对于指令微调（instruction tuning），目标是最小化：

$$L = -\sum_{(P,R) \in D} \log P(R|P;\theta)$$

其中 $D$ 是指令-响应对的数据集，$\theta$ 是模型参数。

这导致了几个实用原则：

1. **明确的任务边界**：使用清晰的开始和结束标记
2. **一致的格式约定**：遵循模型训练时见过的格式模式
3. **渐进式复杂度**：从简单指令开始，逐步增加复杂度

### 信息理论视角的Prompt设计

从信息论角度，好的prompt应该最大化与期望输出的互信息：

$$I(P;R) = H(R) - H(R|P)$$

这意味着：
- $H(R)$ 高：输出有足够的多样性和信息量
- $H(R|P)$ 低：给定prompt后，输出的不确定性降低

**实践技巧**：

1. **消歧策略**：明确排除不想要的解释
   ```
   不好："解释递归"
   更好："用Python代码解释递归的概念，包含基本情况和递归情况"
   ```

2. **约束空间**：通过示例和反例定义输出空间
   ```
   "生成JSON格式输出，格式如下：
   {\"name\": string, \"age\": number}
   不要包含其他字段"
   ```

3. **信息增益最大化**：每个prompt组件都应该增加有用信息
   ```
   原始："总结这篇文章"
   优化："用3个要点总结这篇文章，每点不超过20字，重点关注技术创新"
   ```

## 1.3 Token化过程详解

### BPE算法原理

Byte Pair Encoding（BPE）是大多数现代语言模型使用的分词算法。它通过迭代合并最频繁的字节对来构建词表：

```
初始状态: ['h', 'e', 'l', 'l', 'o', ' ', 'w', 'o', 'r', 'l', 'd']
第1次合并: 'll' → ['h', 'e', 'll', 'o', ' ', 'w', 'o', 'r', 'l', 'd']  
第2次合并: 'he' → ['he', 'll', 'o', ' ', 'w', 'o', 'r', 'l', 'd']
...最终: ['hello', ' ', 'world']
```

**算法复杂度**：
- 时间复杂度：$O(n \log n)$，其中n是文本长度
- 空间复杂度：$O(V)$，其中V是词表大小

### Token边界对Prompt的影响

Token边界的不可见性常常导致意外行为：

**示例1：空格敏感性**
```python
# 这两个prompt可能产生不同结果
prompt1 = "翻译：Hello"      # ['翻译', '：', 'Hello']
prompt2 = "翻译： Hello"     # ['翻译', '：', ' Hello']
```

**示例2：数字处理**
```python
# 长数字可能被分割成多个token
"1234567890" → ['123', '456', '7890']
# 影响数学计算的准确性
```

### 多语言Token化挑战

不同语言的token化效率差异巨大：

| 语言 | 平均字符/token | 相对效率 |
|------|----------------|----------|
| 英语 | 4.0 | 1.00 |
| 中文 | 1.5 | 0.38 |
| 日语 | 1.8 | 0.45 |
| 阿拉伯语 | 2.3 | 0.58 |

这意味着：
1. **中文prompt消耗更多token**：同样含义的中文指令可能需要2-3倍的token
2. **混合语言的复杂性**：中英混合文本的token边界更难预测
3. **上下文窗口利用率**：需要根据语言调整prompt长度策略

### Token级别的Prompt优化

**1. 利用常见token组合**
```python
# 使用模型词表中的完整token
好: "function"  # 1个token
差: "func" + "tion"  # 2个token
```

**2. 避免罕见字符组合**
```python
# 特殊符号可能导致低效的token化
差: "≈≈≈分隔符≈≈≈"  # 可能产生10+个token
好: "---分隔符---"   # 通常3-5个token
```

**3. 数字格式优化**
```python
# 使用常见的数字格式
好: "1000", "1,000", "1k"
差: "1000.00000"  # 不必要的精度增加token
```

### 实战技巧：Token计数与优化

```python
def estimate_tokens(text, avg_chars_per_token=4):
    """估算文本的token数（英文）"""
    # 基础估算
    base_estimate = len(text) / avg_chars_per_token
    
    # 调整因子
    adjustments = {
        'punctuation': text.count('.') + text.count(',') * 0.5,
        'numbers': sum(c.isdigit() for c in text) * 0.3,
        'special_chars': sum(not c.isalnum() and not c.isspace() for c in text) * 0.5
    }
    
    return int(base_estimate + sum(adjustments.values()))

# Prompt压缩示例
def compress_prompt(prompt, max_tokens=100):
    """压缩prompt到指定token数"""
    strategies = [
        lambda x: x.replace("请你", "请"),  # 去除冗余
        lambda x: x.replace("，", ","),      # 使用英文标点
        lambda x: re.sub(r'\s+', ' ', x),   # 压缩空白
    ]
    
    compressed = prompt
    for strategy in strategies:
        if estimate_tokens(compressed) <= max_tokens:
            break
        compressed = strategy(compressed)
    
    return compressed
```

## 1.4 注意力机制对prompt设计的影响

### 位置编码与顺序敏感性

Transformer使用位置编码（Position Encoding）来注入序列信息：

$$PE_{(pos, 2i)} = \sin(pos/10000^{2i/d_{model}})$$
$$PE_{(pos, 2i+1)} = \cos(pos/10000^{2i/d_{model}})$$

这种编码方式导致：

1. **相对位置的重要性**：模型更容易学习相对位置关系而非绝对位置
2. **周期性模式**：某些位置间隔可能表现出相似的注意力模式
3. **长序列退化**：超长prompt的末尾部分可能受到位置编码饱和的影响

**实践意义**：
```python
# 位置敏感的prompt设计
差: "总结以下内容...（1000字内容）...重点关注技术创新"
好: "重点关注技术创新，总结以下内容：...（1000字内容）"

# 利用相对位置
好: "第一步：分析问题\n第二步：设计方案\n第三步：实施"
```

### 注意力权重分布分析

注意力权重矩阵揭示了模型如何"关注"输入的不同部分：

```
注意力模式示例 (8×8 矩阵，颜色深度表示权重)
    T1  T2  T3  T4  T5  T6  T7  T8
T1  ███ ▓▓▓ ░░░ ░░░ ░░░ ░░░ ░░░ ░░░  ← 关注自身和邻近
T2  ▓▓▓ ███ ▓▓▓ ░░░ ░░░ ░░░ ░░░ ░░░
T3  ░░░ ▓▓▓ ███ ▓▓▓ ░░░ ░░░ ░░░ ░░░
T4  ░░░ ░░░ ▓▓▓ ███ ▓▓▓ ░░░ ░░░ ███  ← 长距离依赖
T5  ░░░ ░░░ ░░░ ▓▓▓ ███ ▓▓▓ ░░░ ░░░
T6  ░░░ ░░░ ░░░ ░░░ ▓▓▓ ███ ▓▓▓ ░░░
T7  ░░░ ░░░ ░░░ ░░░ ░░░ ▓▓▓ ███ ▓▓▓
T8  ███ ░░░ ░░░ ███ ░░░ ░░░ ▓▓▓ ███  ← 特殊token关联
```

**关键观察**：
1. **局部性偏好**：相邻token通常有更强的注意力权重
2. **特殊token吸引**：标点符号、分隔符等常获得异常高的注意力
3. **稀疏性**：大部分注意力集中在少数关键位置

### 长距离依赖问题

随着序列长度增加，注意力机制面临挑战：

**注意力稀释**：
$$\text{avg\_attention} \propto \frac{1}{n}$$

当序列长度n增加时，平均注意力权重降低，导致：
1. 关键信息可能被忽视
2. 模型倾向于依赖局部上下文
3. 早期prompt内容的影响减弱

**缓解策略**：

```python
def structure_long_prompt(content, key_points):
    """结构化长prompt以保持注意力焦点"""
    sections = []
    
    # 1. 开头锚点
    sections.append(f"关键任务：{key_points[0]}")
    
    # 2. 分段组织，每段有明确标记
    for i, chunk in enumerate(split_content(content, 500)):
        sections.append(f"\n[第{i+1}部分]\n{chunk}")
    
    # 3. 中间提醒
    if len(sections) > 5:
        mid = len(sections) // 2
        sections.insert(mid, f"\n>>> 记住：{key_points[1]} <<<\n")
    
    # 4. 结尾强化
    sections.append(f"\n最终要求：{key_points[-1]}")
    
    return "\n".join(sections)
```

### 注意力引导技术

**1. 格式化增强注意力**
```
使用特殊标记引导注意力：
【重要】这是关键信息
===分隔线===
>>> 核心概念 <<<
```

**2. 重复强化**
```python
# 关键信息的策略性重复
prompt = f"""
任务：{task}
...
（长内容）
...
再次提醒，任务是：{task}
"""
```

**3. 层次化结构**
```
主任务：
├── 子任务1：具体要求
│   ├── 细节A
│   └── 细节B
└── 子任务2：具体要求
    └── 细节C
```

## 1.5 信息论视角下的prompt优化

### 困惑度与信息熵

困惑度（Perplexity）是评估语言模型性能的核心指标，定义为：

$$PPL = \exp\left(-\frac{1}{N}\sum_{i=1}^{N}\log P(x_i|x_{<i})\right)$$

从prompt设计角度，低困惑度意味着：
1. 模型对下一个token的预测更确定
2. Prompt与模型的训练分布更一致
3. 生成结果的可预测性更高

**信息熵与prompt质量**：

$$H(X) = -\sum_{i=1}^{n} P(x_i) \log P(x_i)$$

理想的prompt应该在以下两者间平衡：
- **低熵指令部分**：明确、无歧义的任务描述
- **适度熵内容部分**：允许创造性但有边界的生成空间

### 互信息最大化

Prompt优化的目标是最大化输入和期望输出之间的互信息：

$$I(X;Y) = \sum_{x,y} P(x,y) \log \frac{P(x,y)}{P(x)P(y)}$$

**实践策略**：

```python
def optimize_prompt_mi(base_prompt, examples, model):
    """基于互信息优化prompt"""
    candidates = []
    
    for example in examples:
        # 计算每个示例与目标的互信息
        mi_score = compute_mutual_information(
            prompt=base_prompt + example,
            target=expected_output,
            model=model
        )
        candidates.append((example, mi_score))
    
    # 选择互信息最高的示例
    best_examples = sorted(candidates, key=lambda x: x[1], reverse=True)[:3]
    
    return base_prompt + "\n".join([ex[0] for ex in best_examples])
```

### 冗余与压缩权衡

信息论中的数据压缩原理同样适用于prompt设计：

**冗余度定义**：
$$R = 1 - \frac{H(X)}{H_{max}(X)}$$

其中$H_{max}(X) = \log |X|$是最大可能熵。

**压缩策略**：

1. **去除冗余但保留关键信息**
```python
原始: "请你帮我写一个Python函数，这个函数的功能是计算列表中所有数字的和"
压缩: "写Python函数：计算列表元素和"
```

2. **使用信息密度高的词汇**
```python
低密度: "找出文本中出现次数最多的那个单词"
高密度: "找出文本中的最频繁词"
```

3. **利用上下文隐含信息**
```python
# 如果已经在Python环境中
冗余: "用Python语言编写一个Python函数"
精简: "编写函数"
```

### 基于困惑度的Prompt评估

```python
def evaluate_prompt_quality(prompt, model, test_cases):
    """评估prompt质量的综合指标"""
    metrics = {
        'perplexity': [],
        'entropy': [],
        'mi_score': []
    }
    
    for test in test_cases:
        # 计算困惑度
        ppl = model.perplexity(prompt + test['input'])
        metrics['perplexity'].append(ppl)
        
        # 计算输出熵
        output_dist = model.get_distribution(prompt + test['input'])
        entropy = -sum(p * np.log(p) for p in output_dist if p > 0)
        metrics['entropy'].append(entropy)
        
        # 计算互信息
        mi = mutual_information(test['input'], test['expected_output'])
        metrics['mi_score'].append(mi)
    
    # 综合评分
    quality_score = (
        1.0 / np.mean(metrics['perplexity']) * 0.3 +  # 低困惑度好
        (1.0 - np.mean(metrics['entropy']) / np.log(vocab_size)) * 0.3 +  # 适度熵
        np.mean(metrics['mi_score']) * 0.4  # 高互信息好
    )
    
    return quality_score, metrics
```

### 自适应Prompt系统

基于信息论指标动态调整prompt：

```python
class AdaptivePromptSystem:
    def __init__(self, base_prompt, model):
        self.base_prompt = base_prompt
        self.model = model
        self.history = []
    
    def generate(self, input_text, target_perplexity=10.0):
        """根据困惑度动态调整prompt详细度"""
        current_prompt = self.base_prompt
        
        # 测量初始困惑度
        ppl = self.model.perplexity(current_prompt + input_text)
        
        if ppl > target_perplexity * 1.5:
            # 困惑度太高，增加更多指导
            current_prompt = self.add_examples(current_prompt)
            current_prompt = self.add_constraints(current_prompt)
        elif ppl < target_perplexity * 0.5:
            # 困惑度太低，可能过度约束
            current_prompt = self.reduce_constraints(current_prompt)
        
        return self.model.generate(current_prompt + input_text)
    
    def add_examples(self, prompt):
        """添加示例降低困惑度"""
        return prompt + "\n示例：" + self.get_relevant_example()
    
    def add_constraints(self, prompt):
        """添加约束条件"""
        return prompt + "\n注意：严格按照格式输出"
```

## 本章小结

本章深入探讨了prompt工程的理论基础，建立了从底层原理到实践应用的完整知识体系。我们学习了五个核心概念：

### 关键要点回顾

1. **语言模型的概率本质**：理解了Transformer架构、自回归生成和采样策略，认识到prompt本质上是在约束条件概率分布。

2. **信息传递机制**：掌握了prompt作为信息载体的工作原理，学会了优化信息密度和最大化互信息的技术。

3. **Token化的深远影响**：理解了BPE算法和token边界如何影响prompt设计，掌握了针对不同语言优化token使用的策略。

4. **注意力机制的作用**：学习了位置编码、注意力分布和长距离依赖问题，掌握了引导模型注意力的技术。

5. **信息论优化工具**：运用困惑度、信息熵等指标量化评估prompt质量，实现了自适应prompt系统。

### 核心公式速查

- 注意力机制：$\text{Attention}(Q,K,V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$
- 条件生成概率：$P(R|P) = \prod_{i=1}^{|R|} P(r_i|P,r_1,...,r_{i-1})$
- 信息密度：$\rho = \frac{I(P;R)}{|P|}$
- 困惑度：$PPL = \exp(-\frac{1}{N}\sum_{i=1}^{N}\log P(x_i|x_{<i}))$
- 互信息：$I(X;Y) = H(Y) - H(Y|X)$

### 实践智慧

通过本章学习，您应该能够：
- 根据模型架构特点设计更有效的prompt
- 优化token使用效率，特别是在多语言场景
- 利用注意力机制特性改善长文本处理
- 使用信息论指标定量评估和优化prompt
- 构建自适应的prompt系统

下一章我们将深入Few-Shot Learning，探讨如何通过示例工程进一步提升prompt效果。

## 练习题

### 基础题（巩固概念）

**练习1.1：Token化分析**
给定文本"Hello, 世界! 123"，分析其可能的token化结果，并解释为什么中英混合文本会消耗更多token。

<details>
<summary>💡 提示</summary>
考虑不同字符类型（英文、中文、标点、数字）的token化特点。
</details>

<details>
<summary>📝 参考答案</summary>

可能的token化结果：
- "Hello" → 1 token (常见英文词)
- "," → 1 token (标点)
- " " → 通常与下一个词合并
- "世" → 1-2 tokens (取决于词表)
- "界" → 1-2 tokens
- "!" → 1 token
- " " → 可能独立或合并
- "123" → 1-2 tokens

总计：约7-10个tokens

中英混合消耗更多token的原因：
1. 中文字符平均需要1.5-2个tokens
2. 语言切换处可能产生额外的边界tokens
3. 混合文本降低了BPE算法的压缩效率
</details>

**练习1.2：注意力权重预测**
对于prompt "重要：完成任务A。[1000字内容]。再次提醒：完成任务A。"，预测模型的注意力会主要集中在哪些部分？

<details>
<summary>💡 提示</summary>
考虑特殊标记、位置效应和重复的作用。
</details>

<details>
<summary>📝 参考答案</summary>

注意力主要集中区域：
1. "重要："- 特殊标记获得高注意力权重
2. "任务A"的首次出现 - 关键信息
3. 标点符号"。"- 结构分隔符
4. "再次提醒："- 强调标记
5. "任务A"的第二次出现 - 重复强化

中间1000字内容会出现注意力稀释，但结构化标记和重复可以有效维持焦点。
</details>

**练习1.3：采样策略选择**
为以下任务选择合适的采样策略（贪婪/Top-k/Top-p）和温度参数：
a) 生成精确的API文档
b) 创作诗歌
c) 翻译技术文档

<details>
<summary>💡 提示</summary>
考虑任务对准确性vs创造性的需求。
</details>

<details>
<summary>📝 参考答案</summary>

a) API文档：贪婪解码或低温度(T=0.1-0.3)，确保准确性
b) 诗歌创作：Top-p=0.9, T=0.8-1.2，鼓励创造性
c) 技术翻译：Top-k=5, T=0.3-0.5，平衡准确性和流畅性
</details>

### 挑战题（深入思考）

**练习1.4：信息密度优化**
设计一个算法，自动将冗长的prompt压缩到指定token数，同时保持最大信息量。要求考虑：
- 保留关键信息
- 去除冗余
- 维持语法正确性

<details>
<summary>💡 提示</summary>
使用TF-IDF识别关键词，结合依存句法分析保留核心结构。
</details>

<details>
<summary>📝 参考答案</summary>

```python
def intelligent_compress(prompt, target_tokens):
    # 1. 分词和重要性评分
    words = tokenize(prompt)
    importance = compute_tfidf(words)
    
    # 2. 依存分析，识别核心成分
    dependencies = parse_dependencies(prompt)
    core_structure = extract_core(dependencies)
    
    # 3. 迭代压缩
    compressed = core_structure
    remaining_words = sorted(words, key=lambda w: importance[w], reverse=True)
    
    for word in remaining_words:
        if estimate_tokens(compressed + word) <= target_tokens:
            compressed = insert_word_grammatically(compressed, word)
    
    # 4. 后处理：确保语法完整
    return fix_grammar(compressed)
```

关键技术：
- TF-IDF识别信息量大的词
- 保留主谓宾核心结构
- 优先保留数字、专有名词等高信息密度元素
- 使用语言模型评分确保流畅性
</details>

**练习1.5：长文本注意力优化**
设计一个prompt结构，用于处理10000 token的长文档，要求模型能够：
1. 记住开头的关键指令
2. 处理中间的详细内容
3. 在结尾正确总结

<details>
<summary>💡 提示</summary>
使用层次化结构、定期提醒和注意力锚点。
</details>

<details>
<summary>📝 参考答案</summary>

```python
def structure_long_document(doc, key_instruction):
    template = f"""
    【主任务】{key_instruction}
    【输出格式】结构化JSON
    
    ===== 文档开始 =====
    
    # 第1部分（前2000 tokens）
    {doc[:2000]}
    
    >>> 提醒：{key_instruction[:50]} <<<
    
    # 第2部分（2000-4000 tokens）
    {doc[2000:4000]}
    
    【中间检查点】当前任务：{key_instruction}
    
    # 第3部分（4000-6000 tokens）
    {doc[4000:6000]}
    
    >>> 关键信息回顾 <<<
    - 任务：{key_instruction}
    - 已处理：60%
    
    # 第4部分（6000-8000 tokens）
    {doc[6000:8000]}
    
    # 第5部分（最后2000 tokens）
    {doc[8000:10000]}
    
    ===== 文档结束 =====
    
    【最终任务】基于以上全部内容，{key_instruction}
    【要求】综合所有部分的信息
    """
    return template
```

设计要点：
- 使用视觉突出的分隔符
- 每2000 tokens插入提醒
- progressively增强的提醒强度
- 首尾呼应的任务说明
</details>

**练习1.6：自适应Prompt系统**
实现一个基于困惑度反馈的prompt优化系统，能够：
- 实时监测模型困惑度
- 动态调整prompt复杂度
- 记录并学习最优配置

<details>
<summary>💡 提示</summary>
使用强化学习思路，将prompt调整视为action，困惑度改善视为reward。
</details>

<details>
<summary>📝 参考答案</summary>

```python
class RLPromptOptimizer:
    def __init__(self):
        self.q_table = {}  # 状态-动作值表
        self.history = []
        self.learning_rate = 0.1
        self.exploration_rate = 0.2
    
    def get_state(self, perplexity, prompt_length):
        """将连续值离散化为状态"""
        ppl_bucket = int(perplexity / 5) * 5
        len_bucket = int(prompt_length / 100) * 100
        return (ppl_bucket, len_bucket)
    
    def select_action(self, state):
        """ε-贪婪策略选择动作"""
        if random.random() < self.exploration_rate:
            return random.choice(['add_example', 'simplify', 
                                 'add_structure', 'remove_redundancy'])
        
        return max(self.q_table.get(state, {}), 
                  key=self.q_table.get(state, {}).get,
                  default='add_example')
    
    def optimize_prompt(self, prompt, target_ppl=10):
        current_ppl = measure_perplexity(prompt)
        state = self.get_state(current_ppl, len(prompt))
        
        for _ in range(10):  # 最多10次迭代
            action = self.select_action(state)
            new_prompt = self.apply_action(prompt, action)
            new_ppl = measure_perplexity(new_prompt)
            
            # 计算奖励
            reward = (current_ppl - new_ppl) / current_ppl
            if abs(new_ppl - target_ppl) < abs(current_ppl - target_ppl):
                reward += 0.5
            
            # 更新Q表
            self.update_q_value(state, action, reward)
            
            if abs(new_ppl - target_ppl) < 1:
                break
            
            prompt = new_prompt
            current_ppl = new_ppl
            state = self.get_state(current_ppl, len(prompt))
        
        return prompt
```

系统特点：
- 基于强化学习的自适应优化
- 离散化状态空间便于学习
- 平衡探索与利用
- 累积经验改善未来决策
</details>

**练习1.7：跨语言Token优化**
设计一个系统，自动检测输入文本的语言组成，并优化混合语言prompt的token使用。

<details>
<summary>💡 提示</summary>
使用语言检测、分段处理和token预算分配。
</details>

<details>
<summary>📝 参考答案</summary>

```python
class MultilingualTokenOptimizer:
    def __init__(self, token_budget=2000):
        self.token_budget = token_budget
        self.lang_efficiency = {
            'en': 4.0,  # chars per token
            'zh': 1.5,
            'ja': 1.8,
            'code': 3.5
        }
    
    def detect_segments(self, text):
        """检测文本中的语言段落"""
        segments = []
        current_lang = None
        current_text = []
        
        for char in text:
            detected = self.detect_char_lang(char)
            if detected != current_lang:
                if current_text:
                    segments.append({
                        'lang': current_lang,
                        'text': ''.join(current_text)
                    })
                current_lang = detected
                current_text = [char]
            else:
                current_text.append(char)
        
        if current_text:
            segments.append({
                'lang': current_lang,
                'text': ''.join(current_text)
            })
        
        return segments
    
    def optimize_segments(self, segments):
        """优化各语言段落"""
        optimized = []
        
        for seg in segments:
            lang = seg['lang']
            text = seg['text']
            
            if lang == 'zh':
                # 中文优化：使用常见词组合
                text = self.optimize_chinese(text)
            elif lang == 'en':
                # 英文优化：避免断词
                text = self.optimize_english(text)
            elif lang == 'code':
                # 代码优化：保持完整性
                text = self.optimize_code(text)
            
            optimized.append(text)
        
        return optimized
    
    def allocate_token_budget(self, segments):
        """智能分配token预算"""
        total_chars = sum(len(s['text']) for s in segments)
        allocations = []
        
        for seg in segments:
            lang = seg['lang']
            char_count = len(seg['text'])
            importance = self.calculate_importance(seg['text'])
            
            # 基础分配
            base_tokens = char_count / self.lang_efficiency[lang]
            
            # 根据重要性调整
            adjusted_tokens = base_tokens * importance
            
            allocations.append({
                'segment': seg,
                'tokens': int(adjusted_tokens),
                'priority': importance
            })
        
        # 确保不超预算
        total_allocated = sum(a['tokens'] for a in allocations)
        if total_allocated > self.token_budget:
            scale = self.token_budget / total_allocated
            for a in allocations:
                a['tokens'] = int(a['tokens'] * scale)
        
        return allocations
```

优化策略：
- 语言检测和分段
- 针对性优化各语言
- 智能token预算分配
- 保留高信息密度内容
</details>

**练习1.8：Prompt压缩算法竞赛**
设计三种不同的prompt压缩算法，并比较它们在保持语义完整性和减少token使用方面的表现。

<details>
<summary>💡 提示</summary>
考虑句法分析、语义相似度和信息论方法。
</details>

<details>
<summary>📝 参考答案</summary>

```python
class PromptCompressionBenchmark:
    
    def syntax_based_compression(self, text):
        """基于句法的压缩"""
        # 保留句法骨架
        tree = parse_syntax_tree(text)
        core = extract_svo(tree)  # 主谓宾
        modifiers = extract_modifiers(tree)
        
        # 按重要性排序修饰语
        ranked_mods = rank_by_information(modifiers)
        
        compressed = core
        for mod in ranked_mods:
            if len(compressed) + len(mod) < self.target_length:
                compressed = insert_modifier(compressed, mod)
        
        return compressed
    
    def semantic_compression(self, text):
        """基于语义的压缩"""
        # 提取语义单元
        sentences = split_sentences(text)
        embeddings = [get_embedding(s) for s in sentences]
        
        # 聚类相似句子
        clusters = cluster_sentences(embeddings)
        
        # 每个聚类保留代表句
        compressed = []
        for cluster in clusters:
            representative = find_centroid_sentence(cluster)
            compressed.append(representative)
        
        return ' '.join(compressed)
    
    def information_theoretic_compression(self, text):
        """基于信息论的压缩"""
        words = tokenize(text)
        
        # 计算每个词的信息量
        word_info = {}
        for word in words:
            # 考虑词频（IDF）
            idf = compute_idf(word, corpus)
            # 考虑上下文独特性
            context_uniqueness = compute_context_score(word, text)
            # 综合信息量
            word_info[word] = idf * context_uniqueness
        
        # 贪婪选择高信息量词
        selected = []
        remaining_budget = self.token_budget
        
        for word in sorted(words, key=lambda w: word_info[w], reverse=True):
            if remaining_budget > 0:
                selected.append(word)
                remaining_budget -= estimate_tokens(word)
        
        # 重组为连贯文本
        return reconstruct_text(selected)
    
    def evaluate_compressions(self, original):
        """评估三种方法"""
        results = {}
        
        for method in [self.syntax_based_compression,
                      self.semantic_compression,
                      self.information_theoretic_compression]:
            compressed = method(original)
            
            results[method.__name__] = {
                'compressed_text': compressed,
                'token_reduction': 1 - count_tokens(compressed)/count_tokens(original),
                'semantic_similarity': cosine_similarity(
                    get_embedding(original),
                    get_embedding(compressed)
                ),
                'perplexity': measure_perplexity(compressed),
                'human_readability': estimate_readability(compressed)
            }
        
        return results
```

三种方法对比：
1. **句法压缩**：保持语法正确性最好，但可能丢失细节
2. **语义压缩**：保留核心意思，但可能失去连贯性
3. **信息论压缩**：最大化信息保留，但可读性可能较差

最佳实践：结合三种方法的优点，使用集成策略。
</details>

## 常见陷阱与错误（Gotchas）

### 1. Token边界陷阱

**问题**：空格和标点的处理不一致导致意外行为
```python
# 陷阱示例
prompt1 = "翻译:Hello"    # 可能被识别为一个命令
prompt2 = "翻译: Hello"   # 空格改变了token边界
prompt3 = "翻译：Hello"   # 中文冒号又不同
```

**解决方案**：
- 使用一致的格式约定
- 测试不同的标点和空格组合
- 在关键指令处使用明确的分隔符

### 2. 位置偏差陷阱

**问题**：重要信息放在中间被忽略
```python
# 错误做法
prompt = """
这里有很多背景信息...
（1000字）
重要：输出必须是JSON格式  # ← 容易被忽略
（继续其他内容）
"""
```

**解决方案**：
- 关键信息放在开头和结尾
- 使用视觉突出的标记
- 在长文本中定期重复关键指令

### 3. 过度优化陷阱

**问题**：过度压缩导致歧义
```python
# 过度压缩
bad = "总结"  # 太模糊
good = "用3个要点总结上述技术文档"  # 明确
```

**解决方案**：
- 保持必要的冗余以消除歧义
- 测试压缩版本的输出稳定性
- 权衡token节省与输出质量

### 4. 语言混合陷阱

**问题**：中英混合导致token效率低下
```python
# 低效混合
"请help我debug这个bug"  # 混乱的语言切换

# 改进
"请帮我调试这个错误"  # 统一语言
```

**解决方案**：
- 尽量使用单一语言
- 必要时在语言边界使用清晰分隔
- 了解模型对不同语言的处理能力

### 5. 温度参数误用

**问题**：对所有任务使用相同的采样参数
```python
# 错误：创意写作用低温度
generate_story(temperature=0.1)  # 输出单调

# 错误：精确计算用高温度  
calculate_sum(temperature=1.5)  # 结果不稳定
```

**解决方案**：
- 根据任务性质调整温度
- 测试不同参数的效果
- 建立任务-参数映射表

## 最佳实践检查清单

### Prompt设计前的准备
- [ ] 明确任务目标和成功标准
- [ ] 评估可用的token预算
- [ ] 确定目标模型的特性和限制
- [ ] 收集相关的示例和测试用例

### 结构设计
- [ ] 使用清晰的任务描述开头
- [ ] 采用一致的格式和标记
- [ ] 合理组织信息的优先级
- [ ] 为长文本设计注意力锚点

### Token优化
- [ ] 检查并优化token使用效率
- [ ] 避免不必要的冗余
- [ ] 考虑语言特性对token的影响
- [ ] 预留安全边界避免截断

### 信息密度
- [ ] 确保高信息密度但不失清晰
- [ ] 去除对输出无影响的内容
- [ ] 保留消歧所需的必要信息
- [ ] 使用精确的词汇和表达

### 测试验证
- [ ] 测试不同的格式变体
- [ ] 验证输出的稳定性
- [ ] 测量困惑度和信息熵
- [ ] 收集并分析失败案例

### 性能优化
- [ ] 根据任务调整采样参数
- [ ] 实施自适应优化策略
- [ ] 建立性能基准和监控
- [ ] 持续迭代改进

### 文档记录
- [ ] 记录prompt的设计意图
- [ ] 说明关键设计决策
- [ ] 维护版本历史
- [ ] 建立最佳实践库