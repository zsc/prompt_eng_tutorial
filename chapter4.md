# 第4章 - 伪代码风格的Prompt设计

## 章节大纲

### 4.1 编程思维与Prompt设计的融合
- 将软件工程原则应用于prompt设计
- 从命令式到声明式的思维转换
- 代码可读性原则在prompt中的体现

### 4.2 条件逻辑的实现
- IF-THEN-ELSE结构
- 多分支条件判断
- 嵌套条件的处理
- 短路求值与优先级

### 4.3 循环结构与迭代prompt
- FOR循环的模拟
- WHILE循环的实现
- 迭代深度控制
- 批处理与流式处理

### 4.4 函数抽象与模块化prompt
- prompt函数的定义与调用
- 参数传递机制
- 返回值处理
- 命名空间与作用域

### 4.5 异常处理与容错机制
- try-catch模式
- 错误类型定义
- 降级策略
- 重试机制

### 4.6 递归prompt设计（高级话题）
- 递归终止条件
- 尾递归优化
- 记忆化技术
- 深度限制

### 4.7 MapReduce风格的分布式prompt（精彩示例）
- 任务分解
- 并行处理
- 结果聚合
- 容错与重试

### 本章小结
### 练习题（6-8道）
### 常见陷阱与错误
### 最佳实践检查清单

---

## 开篇

在传统软件工程中，我们通过结构化编程将复杂问题分解为可管理的模块。同样的原则可以革命性地改变我们设计prompt的方式。本章将探讨如何将编程语言的核心概念——条件逻辑、循环、函数抽象、异常处理等——系统化地应用到prompt工程中，使prompt设计从"艺术"升级为"工程"。

通过学习本章，您将掌握：
- 使用伪代码风格构建清晰、可维护的prompt系统
- 实现复杂的控制流和数据流管理
- 设计可复用、可组合的prompt组件
- 构建具有容错能力的健壮prompt架构

让我们开始这场将代码思维注入自然语言的创新之旅。

## 4.1 编程思维与Prompt设计的融合

### 核心理念：Prompt即代码

将prompt视为一种特殊的"代码"，它在语言模型这个"解释器"上执行。这种视角转换带来了系统化的设计方法论：

```
传统代码                    →  Prompt设计
─────────────────────────────────────────
函数定义                    →  任务描述模板
变量赋值                    →  上下文注入
控制流                      →  推理路径引导
数据结构                    →  信息组织格式
错误处理                    →  边界情况说明
```

### 从命令式到声明式

编程范式在prompt设计中的体现：

**命令式prompt**（详细指定步骤）：
```
1. 首先，阅读用户输入
2. 然后，识别关键实体
3. 接着，分析实体关系
4. 最后，生成结构化输出
```

**声明式prompt**（描述期望结果）：
```
目标：生成包含所有实体及其关系的知识图谱
约束：实体必须有类型标注，关系必须有方向性
输出格式：Neo4j Cypher查询语句
```

### 抽象层次的设计

就像软件架构的分层设计，prompt也可以构建多层抽象：

```
┌─────────────────────────────┐
│     应用层 Prompt           │  <- 具体任务指令
├─────────────────────────────┤
│     领域层 Prompt           │  <- 领域知识和规则
├─────────────────────────────┤
│     基础层 Prompt           │  <- 通用格式和约束
└─────────────────────────────┘
```

**示例：多层抽象的代码审查prompt**

```python
# 基础层：定义输出格式
BASE_TEMPLATE = """
输出格式：
{
  "severity": "high|medium|low",
  "category": "类别",
  "description": "问题描述",
  "suggestion": "改进建议"
}
"""

# 领域层：注入编程规范
DOMAIN_TEMPLATE = """
遵循以下编程规范：
- SOLID原则
- DRY原则
- 命名规范：驼峰命名法
- 复杂度限制：圈复杂度<10
"""

# 应用层：具体任务
APP_TEMPLATE = """
任务：审查以下Python代码
代码：{code}
重点关注：性能优化和安全隐患
"""
```

### 组合性原则

像函数组合一样组合prompt组件：

```
prompt_pipeline = compose(
    validate_input,      # 输入验证
    preprocess,          # 预处理
    main_logic,          # 核心逻辑
    format_output,       # 格式化输出
    validate_output      # 输出验证
)
```

这种组合性使得prompt可以像乐高积木一样灵活拼装，实现复杂功能的同时保持每个组件的简单性。

## 4.2 条件逻辑的实现

### IF-THEN-ELSE基本结构

在prompt中实现条件判断的核心模式：

```
如果 [条件A] 成立：
    执行 [操作X]
否则如果 [条件B] 成立：
    执行 [操作Y]
否则：
    执行 [默认操作Z]
```

**实战示例：智能客服路由**

```
分析用户输入："{user_input}"

判断逻辑：
IF 输入包含 ["退款", "退货", "取消订单"]：
    THEN 路由到：售后服务流程
    输出格式：{"department": "after_sales", "priority": "high"}
    
ELIF 输入包含 ["价格", "优惠", "折扣"]：
    THEN 路由到：销售咨询流程
    输出格式：{"department": "sales", "priority": "medium"}
    
ELIF 输入包含 ["bug", "故障", "不工作"]：
    THEN 路由到：技术支持流程
    输出格式：{"department": "tech_support", "priority": "urgent"}
    
ELSE：
    路由到：通用咨询
    输出格式：{"department": "general", "priority": "low"}
```

### 复杂条件组合

使用布尔运算符构建复杂条件：

```
条件评估规则：
- 条件A = (长度 > 1000字) AND (包含技术术语)
- 条件B = (语言 == "中文") OR (语言 == "英文")  
- 条件C = NOT (包含敏感词)

决策树：
IF (条件A AND 条件B) AND 条件C：
    使用专业技术分析模式
ELIF 条件A AND NOT 条件B：
    先进行语言识别，再处理
ELSE：
    使用简化处理流程
```

### 多分支决策表

将复杂条件逻辑组织为决策表：

```
┌─────────┬─────────┬─────────┬──────────────┐
│ 紧急度   │ 复杂度   │ 用户级别 │ 处理策略      │
├─────────┼─────────┼─────────┼──────────────┤
│ 高      │ 高      │ VIP     │ 专家立即处理   │
│ 高      │ 高      │ 普通    │ 升级处理      │
│ 高      │ 低      │ *       │ 快速响应模板   │
│ 低      │ 高      │ VIP     │ 预约专家      │
│ 低      │ 低      │ *       │ 自动回复      │
└─────────┴─────────┴─────────┴──────────────┘

基于上表，评估当前情况并选择对应策略。
```

### 短路求值优化

模拟编程语言中的短路求值，提高效率：

```
评估顺序（遇到确定结果即停止）：
1. CHECK: 是否为空输入？ → [是] → 返回错误
2. CHECK: 是否超长？ → [是] → 先截断
3. CHECK: 是否包含SQL关键词？ → [是] → 安全检查
4. CHECK: 是否为常见问题？ → [是] → 快速回答
5. PROCESS: 进入深度分析流程
```

### 条件嵌套的优雅处理

避免过深嵌套，使用扁平化策略：

```python
# 不推荐：深层嵌套
IF 条件1:
    IF 条件2:
        IF 条件3:
            处理X
        ELSE:
            处理Y
    ELSE:
        处理Z

# 推荐：扁平化条件链
WHEN 条件1 AND 条件2 AND 条件3: 处理X
WHEN 条件1 AND 条件2: 处理Y  
WHEN 条件1: 处理Z
OTHERWISE: 默认处理
```

### 动态条件生成

根据上下文动态构建条件：

```
# 元prompt：生成条件判断规则
基于以下业务需求，生成IF-THEN规则：
- 需求：{business_requirement}
- 约束：{constraints}
- 优先级：{priorities}

输出格式：
```yaml
rules:
  - condition: "具体条件表达式"
    action: "对应操作"
    priority: 1-10
```
```

## 4.3 循环结构与迭代prompt

### FOR循环的模拟

在prompt中实现确定次数的迭代：

```
对于列表中的每个元素 [item1, item2, ..., itemN]：
    步骤1: 验证{item}的格式
    步骤2: 提取{item}的关键信息
    步骤3: 应用转换规则
    步骤4: 累积到结果集中
```

**实战示例：批量数据处理**

```python
# 批量情感分析prompt
任务：分析以下客户反馈的情感倾向

FOR each feedback IN feedback_list:
    1. 识别情感词汇
    2. 计算情感分数：
       - 正面词汇: +1分
       - 负面词汇: -1分
       - 中性词汇: 0分
    3. 判断整体倾向：
       - 总分 > 0: "positive"
       - 总分 < 0: "negative"  
       - 总分 = 0: "neutral"
    4. 输出格式：
       {
         "id": feedback.id,
         "sentiment": 倾向,
         "score": 总分,
         "keywords": [关键词列表]
       }

反馈列表：
1. "产品质量很好，但配送太慢了"
2. "完美的购物体验，五星好评"
3. "一般般吧，没什么特别的"
```

### WHILE循环的实现

实现条件控制的迭代：

```
初始状态：{initial_state}

WHILE (未达到目标状态):
    1. 评估当前状态
    2. 选择下一步操作
    3. 执行操作
    4. 更新状态
    5. 检查终止条件
    
    安全机制：最大迭代次数 = 10
```

**示例：迭代优化prompt**

```
任务：优化给定文本直到满足要求

初始文本：{text}
目标要求：
- 字数：100-150字
- 包含关键词：["创新", "效率", "协作"]
- 语气：专业但友好

WHILE (不满足所有要求) AND (迭代次数 < 5):
    迭代 {n}:
    - 当前文本：{current_text}
    - 检查项：
      ✓/✗ 字数要求
      ✓/✗ 关键词要求
      ✓/✗ 语气要求
    - 改进操作：{具体修改}
    - 新文本：{new_text}
```

### 嵌套循环处理

处理多维数据结构：

```
FOR category IN categories:
    FOR item IN category.items:
        FOR attribute IN item.attributes:
            处理(category, item, attribute)
            
# 优化：展平嵌套结构
flattened_list = [
    (cat, item, attr) 
    for cat in categories
    for item in cat.items
    for attr in item.attributes
]

批量处理(flattened_list)
```

### 迭代深度控制

防止无限循环和资源耗尽：

```python
配置参数：
MAX_ITERATIONS = 100
TIMEOUT_SECONDS = 30
CONVERGENCE_THRESHOLD = 0.01

迭代控制策略：
1. 硬性限制：iteration_count < MAX_ITERATIONS
2. 时间限制：elapsed_time < TIMEOUT_SECONDS
3. 收敛检测：|current_value - previous_value| < CONVERGENCE_THRESHOLD
4. 提前终止：发现最优解立即返回

监控指标：
- 当前迭代次数：{current_iteration}
- 已用时间：{elapsed_time}
- 改进幅度：{improvement_rate}
```

### 流式处理模式

处理大规模数据流：

```
# 流式处理pipeline
STREAM_PROCESSOR:
    INPUT: 数据流（可能无限）
    BUFFER_SIZE: 100条记录
    
    WHILE has_more_data():
        batch = read_next_batch(BUFFER_SIZE)
        
        # 并行处理批次
        results = PARALLEL_FOR item IN batch:
            preprocess(item)
            transform(item)
            validate(item)
        
        # 聚合结果
        aggregated = reduce(results)
        
        # 输出或继续传递
        yield aggregated
        
        # 自适应调整
        if processing_time > threshold:
            BUFFER_SIZE *= 0.8
        else:
            BUFFER_SIZE *= 1.2
```

### 迭代记忆机制

保持迭代间的上下文：

```yaml
iteration_memory:
  global_context: "保持不变的背景信息"
  iteration_history:
    - iteration: 1
      input: "初始输入"
      output: "第一次输出"
      learned: "发现的模式1"
    - iteration: 2
      input: "基于上次的输入"
      output: "改进的输出"
      learned: "发现的模式2"
  
  累积知识: 
    - "规律1：X总是导致Y"
    - "规律2：Z的出现频率递减"
    
下一次迭代策略：
基于 iteration_history 和 累积知识，决定下一步操作
```