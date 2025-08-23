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

## 4.4 函数抽象与模块化prompt

### Prompt函数的定义与调用

将可复用的prompt逻辑封装为"函数"：

```python
# 定义prompt函数
FUNCTION classify_sentiment(text):
    INPUT: text (string)
    PROCESS:
        1. 识别情感词汇
        2. 分析语气强度
        3. 考虑否定词影响
        4. 综合判断
    OUTPUT: {
        "sentiment": "positive|negative|neutral",
        "confidence": 0.0-1.0,
        "keywords": []
    }
END FUNCTION

# 调用示例
result = classify_sentiment("这个产品真的很棒！")
```

### 参数化prompt模板

支持灵活的参数传递：

```python
FUNCTION analyze_code(
    code: str,
    language: str = "python",
    focus_areas: list = ["security", "performance"],
    severity_threshold: str = "medium"
):
    # 参数验证
    ASSERT language IN ["python", "java", "javascript", "go"]
    ASSERT severity_threshold IN ["low", "medium", "high"]
    
    # 动态构建分析规则
    rules = load_rules(language, focus_areas)
    
    # 执行分析
    issues = []
    FOR rule IN rules:
        IF rule.check(code) AND rule.severity >= severity_threshold:
            issues.append(rule.format_issue())
    
    RETURN {
        "language": language,
        "issues": issues,
        "summary": generate_summary(issues)
    }
END FUNCTION
```

### 高阶函数与函数组合

Prompt函数可以接受其他函数作为参数：

```python
# 高阶函数：应用转换链
FUNCTION pipeline(data, *transformers):
    result = data
    FOR transformer IN transformers:
        result = transformer(result)
        # 添加日志
        LOG(f"Applied {transformer.name}: {result.status}")
    RETURN result
END FUNCTION

# 使用示例
output = pipeline(
    raw_text,
    clean_text,        # 清理函数
    extract_entities,  # 实体提取函数
    build_graph,      # 构建知识图谱
    format_output     # 格式化输出
)
```

### 命名空间与作用域管理

组织prompt函数避免命名冲突：

```yaml
namespace: DataProcessing
  functions:
    - validate:
        scope: public
        description: "验证输入数据"
    - _normalize:
        scope: private
        description: "内部正规化函数"
    - transform:
        scope: public
        imports: [validate, _normalize]
        
namespace: Analysis
  functions:
    - validate:  # 不同的validate，不冲突
        scope: public
        description: "验证分析参数"
    - process:
        scope: public
        uses: DataProcessing.validate  # 显式引用
```

### 模块化架构设计

构建可组合的prompt模块系统：

```
┌──────────────────────────────────────┐
│           主控制器 Prompt            │
└────────────┬─────────────────────────┘
             │
    ┌────────┴────────┬───────────┐
    ▼                 ▼           ▼
┌────────┐      ┌─────────┐  ┌─────────┐
│输入模块│      │处理模块 │  │输出模块 │
└────────┘      └─────────┘  └─────────┘
    │                │            │
    ▼                ▼            ▼
 验证器          转换器链      格式化器
 解析器          分析器链      验证器
 预处理器        聚合器        后处理器
```

### 接口定义与契约

定义清晰的模块接口：

```typescript
// 接口定义
INTERFACE TextProcessor {
    required_methods:
        - process(text: string): ProcessedText
        - validate(text: string): boolean
    
    optional_methods:
        - preprocess(text: string): string
        - postprocess(result: ProcessedText): any
    
    properties:
        - name: string
        - version: string
        - capabilities: string[]
}

// 实现契约
IMPLEMENTS TextProcessor AS SentimentAnalyzer {
    name = "SentimentAnalyzer"
    version = "1.0.0"
    capabilities = ["sentiment", "emotion", "aspect"]
    
    FUNCTION process(text):
        // 具体实现
        ...
    
    FUNCTION validate(text):
        RETURN len(text) > 0 AND len(text) < 10000
}
```

## 4.5 异常处理与容错机制

### Try-Catch模式实现

在prompt中实现异常捕获：

```python
TRY:
    # 主要处理逻辑
    result = process_input(user_data)
    
    IF result.status == "error":
        RAISE DataProcessingError(result.message)
    
    validated = validate_output(result)
    
CATCH DataProcessingError AS e:
    # 特定错误处理
    LOG_ERROR(e.message)
    result = apply_fallback_strategy(user_data)
    
CATCH ValidationError AS e:
    # 验证错误处理
    result = {
        "status": "partial_success",
        "data": e.partial_result,
        "warnings": e.warnings
    }
    
CATCH Exception AS e:
    # 通用错误处理
    result = {
        "status": "error",
        "message": "未预期的错误",
        "fallback": get_default_response()
    }
    
FINALLY:
    # 清理操作
    cleanup_temporary_data()
    log_execution_time()
```

### 错误类型层次结构

定义错误分类体系：

```
ErrorHierarchy:
├── InputError
│   ├── MissingFieldError
│   ├── InvalidFormatError
│   └── OutOfRangeError
├── ProcessingError
│   ├── TimeoutError
│   ├── ResourceError
│   └── LogicError
├── OutputError
│   ├── SerializationError
│   └── ValidationError
└── SystemError
    ├── DependencyError
    └── ConfigurationError
```

### 降级策略设计

多层降级保证服务可用：

```python
DEGRADATION_STRATEGY:
    Level_1_Primary:
        - 使用完整模型
        - 所有功能启用
        - 最高精度
    
    Level_2_Reduced:
        IF primary_fails OR response_time > 2s:
            - 使用简化模型
            - 禁用非关键功能
            - 降低精度换取速度
    
    Level_3_Cache:
        IF reduced_fails OR response_time > 5s:
            - 返回缓存结果
            - 使用预计算答案
            - 提供近似匹配
    
    Level_4_Static:
        IF all_fails:
            - 返回静态默认值
            - 提示用户稍后重试
            - 记录失败用于分析
```

### 重试机制与指数退避

实现智能重试策略：

```python
FUNCTION retry_with_backoff(operation, max_attempts=3):
    attempt = 0
    delay = 1  # 初始延迟（秒）
    
    WHILE attempt < max_attempts:
        TRY:
            result = operation()
            IF result.success:
                RETURN result
        CATCH TransientError:
            attempt += 1
            IF attempt < max_attempts:
                WAIT(delay)
                delay *= 2  # 指数退避
                # 添加抖动避免惊群
                delay += random(0, delay * 0.1)
            ELSE:
                RAISE PermanentError("超过最大重试次数")
    
    RETURN failure_response()
```

### 断路器模式

防止级联失败：

```python
CIRCUIT_BREAKER:
    states: [CLOSED, OPEN, HALF_OPEN]
    failure_threshold: 5
    timeout: 30s
    success_threshold: 2
    
    current_state: CLOSED
    failure_count: 0
    success_count: 0
    
    FUNCTION call(operation):
        IF current_state == OPEN:
            IF time_since_open > timeout:
                current_state = HALF_OPEN
            ELSE:
                RETURN cached_response()
        
        TRY:
            result = operation()
            IF current_state == HALF_OPEN:
                success_count += 1
                IF success_count >= success_threshold:
                    current_state = CLOSED
                    failure_count = 0
            RETURN result
            
        CATCH:
            failure_count += 1
            IF failure_count >= failure_threshold:
                current_state = OPEN
                trip_time = now()
            THROW
```

## 4.6 递归prompt设计（高级话题）

### 递归基础结构

在prompt中实现递归逻辑：

```python
FUNCTION recursive_summarize(text, max_length=100):
    # 基础情况（递归终止条件）
    IF len(text) <= max_length:
        RETURN text
    
    # 递归情况
    chunks = split_into_chunks(text, chunk_size=max_length*2)
    summaries = []
    
    FOR chunk IN chunks:
        # 递归调用
        summary = recursive_summarize(chunk, max_length)
        summaries.append(summary)
    
    # 合并结果
    combined = join(summaries)
    
    # 可能需要再次递归
    RETURN recursive_summarize(combined, max_length)
```

### 尾递归优化

转换为迭代形式避免栈溢出：

```python
# 原始递归版本
FUNCTION factorial_recursive(n):
    IF n <= 1:
        RETURN 1
    RETURN n * factorial_recursive(n - 1)

# 尾递归优化版本
FUNCTION factorial_tail_recursive(n, accumulator=1):
    IF n <= 1:
        RETURN accumulator
    RETURN factorial_tail_recursive(n - 1, n * accumulator)

# 转换为迭代
FUNCTION factorial_iterative(n):
    accumulator = 1
    WHILE n > 1:
        accumulator *= n
        n -= 1
    RETURN accumulator
```

### 记忆化技术

缓存递归结果避免重复计算：

```python
MEMOIZATION_CACHE = {}

FUNCTION fibonacci_memoized(n):
    # 检查缓存
    IF n IN MEMOIZATION_CACHE:
        RETURN MEMOIZATION_CACHE[n]
    
    # 基础情况
    IF n <= 1:
        result = n
    ELSE:
        # 递归计算
        result = fibonacci_memoized(n-1) + fibonacci_memoized(n-2)
    
    # 存入缓存
    MEMOIZATION_CACHE[n] = result
    RETURN result
```

### 递归深度限制

防止无限递归：

```python
FUNCTION safe_recursive_parse(
    data, 
    depth=0, 
    max_depth=10
):
    # 深度检查
    IF depth >= max_depth:
        RETURN {
            "error": "递归深度超限",
            "partial_result": data,
            "depth": depth
        }
    
    # 处理当前层
    result = {}
    FOR key, value IN data:
        IF is_nested(value):
            # 递归处理嵌套结构
            result[key] = safe_recursive_parse(
                value, 
                depth + 1, 
                max_depth
            )
        ELSE:
            result[key] = process_leaf(value)
    
    RETURN result
```

### 递归模式识别

识别并处理递归结构：

```python
FUNCTION detect_recursive_pattern(structure):
    """
    检测数据中的递归模式
    如：树形结构、嵌套列表、自引用等
    """
    
    pattern_types = {
        "tree": check_tree_structure,
        "nested_list": check_nested_list,
        "graph": check_graph_structure,
        "self_reference": check_self_reference
    }
    
    detected_patterns = []
    
    FOR pattern_name, checker IN pattern_types:
        IF checker(structure):
            detected_patterns.append({
                "type": pattern_name,
                "handler": get_recursive_handler(pattern_name),
                "depth": estimate_depth(structure)
            })
    
    RETURN detected_patterns
```

## 4.7 MapReduce风格的分布式prompt（精彩示例）

### 任务分解（Map阶段）

将大任务分解为可并行处理的子任务：

```python
MAPREDUCE_PROMPT:
    # 配置
    INPUT: large_document (10000 words)
    CHUNK_SIZE: 500 words
    WORKERS: 8
    
    # MAP阶段：分布式处理
    FUNCTION map_phase(document):
        chunks = split_document(document, CHUNK_SIZE)
        tasks = []
        
        FOR i, chunk IN enumerate(chunks):
            task = {
                "id": f"task_{i}",
                "data": chunk,
                "operation": extract_key_insights,
                "worker": i % WORKERS
            }
            tasks.append(task)
        
        # 并行执行
        results = PARALLEL_EXECUTE(tasks)
        RETURN results
    
    # 每个worker的处理函数
    FUNCTION extract_key_insights(chunk):
        insights = {
            "entities": extract_entities(chunk),
            "sentiments": analyze_sentiment(chunk),
            "topics": identify_topics(chunk),
            "keywords": extract_keywords(chunk),
            "summary": summarize(chunk)
        }
        RETURN insights
```

### 中间结果整合（Shuffle阶段）

组织和准备数据用于归约：

```python
FUNCTION shuffle_phase(map_results):
    # 按类型重组数据
    shuffled = {
        "entities": [],
        "sentiments": [],
        "topics": [],
        "keywords": [],
        "summaries": []
    }
    
    FOR result IN map_results:
        FOR key IN shuffled.keys():
            IF key IN result:
                shuffled[key].append({
                    "source": result["id"],
                    "data": result[key]
                })
    
    # 排序和去重
    FOR key IN shuffled.keys():
        shuffled[key] = deduplicate(sort(shuffled[key]))
    
    RETURN shuffled
```

### 结果聚合（Reduce阶段）

合并中间结果生成最终输出：

```python
FUNCTION reduce_phase(shuffled_data):
    final_result = {}
    
    # 实体聚合：合并和统计频率
    final_result["entities"] = REDUCE(
        shuffled_data["entities"],
        lambda acc, x: merge_entities(acc, x),
        initial={}
    )
    
    # 情感聚合：计算加权平均
    final_result["overall_sentiment"] = REDUCE(
        shuffled_data["sentiments"],
        lambda acc, x: weighted_average(acc, x),
        initial=0.0
    )
    
    # 主题聚合：使用投票机制
    final_result["main_topics"] = REDUCE(
        shuffled_data["topics"],
        lambda acc, x: vote_topics(acc, x),
        initial=[]
    )
    
    # 关键词聚合：TF-IDF排序
    final_result["top_keywords"] = REDUCE(
        shuffled_data["keywords"],
        lambda acc, x: tfidf_merge(acc, x),
        initial=[]
    )[:20]  # 保留前20个
    
    # 摘要聚合：层次化总结
    final_result["summary"] = REDUCE(
        shuffled_data["summaries"],
        lambda acc, x: hierarchical_summarize(acc, x),
        initial=""
    )
    
    RETURN final_result
```

### 容错与重试机制

处理分布式处理中的失败：

```python
FAULT_TOLERANCE:
    # 任务级别容错
    FUNCTION execute_with_retry(task):
        max_retries = 3
        retry_count = 0
        
        WHILE retry_count < max_retries:
            TRY:
                result = execute_task(task)
                IF validate_result(result):
                    RETURN result
                ELSE:
                    RAISE InvalidResultError()
                    
            CATCH Exception as e:
                retry_count += 1
                LOG(f"Task {task.id} failed: {e}, retry {retry_count}")
                
                IF retry_count < max_retries:
                    # 分配给不同的worker
                    task.worker = (task.worker + 1) % WORKERS
                    WAIT(2 ** retry_count)  # 指数退避
                ELSE:
                    # 记录失败，使用默认值
                    RETURN get_default_result(task)
    
    # 整体容错策略
    IF failed_tasks > total_tasks * 0.1:
        # 超过10%失败，触发降级
        SWITCH_TO_DEGRADED_MODE()
    ELIF failed_tasks > 0:
        # 部分失败，补偿处理
        APPLY_COMPENSATION_STRATEGY(failed_tasks)
```

### 性能优化策略

```python
OPTIMIZATION_STRATEGIES:
    # 1. 动态负载均衡
    FUNCTION dynamic_load_balance(tasks, workers):
        worker_loads = monitor_worker_loads()
        
        FOR task IN tasks:
            # 分配给负载最低的worker
            min_load_worker = argmin(worker_loads)
            assign_task(task, min_load_worker)
            worker_loads[min_load_worker] += estimate_cost(task)
    
    # 2. 预测性缓存
    FUNCTION predictive_cache(task):
        similar_tasks = find_similar_in_cache(task)
        IF similar_tasks AND similarity > 0.9:
            RETURN adapt_cached_result(similar_tasks[0])
        ELSE:
            result = execute_task(task)
            cache_result(task, result)
            RETURN result
    
    # 3. 自适应并行度
    FUNCTION adaptive_parallelism():
        current_throughput = measure_throughput()
        current_latency = measure_latency()
        
        IF current_latency > target_latency:
            WORKERS = min(WORKERS * 1.5, MAX_WORKERS)
        ELIF current_throughput < target_throughput:
            WORKERS = min(WORKERS + 2, MAX_WORKERS)
        ELIF resource_usage() < 0.5:
            WORKERS = max(WORKERS * 0.8, MIN_WORKERS)
```

## 本章小结

本章系统地探讨了如何将编程思维应用于prompt设计，实现了从"艺术"到"工程"的转变。通过引入条件逻辑、循环结构、函数抽象、异常处理等编程概念，我们构建了更加结构化、可维护、可扩展的prompt系统。

### 核心要点回顾

1. **编程思维的融合**：将prompt视为在语言模型上执行的"代码"，应用软件工程原则提升设计质量。

2. **控制结构的实现**：
   - IF-THEN-ELSE条件逻辑处理复杂决策
   - FOR/WHILE循环实现批处理和迭代优化
   - 递归设计处理层次化数据结构

3. **模块化与抽象**：
   - 函数封装实现代码复用
   - 接口定义保证模块间协作
   - 命名空间避免冲突

4. **健壮性设计**：
   - Try-Catch异常处理机制
   - 多层降级策略保证可用性
   - 断路器模式防止级联失败

5. **高级模式**：
   - 递归prompt处理复杂嵌套结构
   - MapReduce实现大规模并行处理
   - 动态优化策略提升性能

### 关键设计模式

- **管道模式**：`input → validate → process → format → output`
- **策略模式**：根据条件动态选择处理策略
- **模板方法**：定义算法骨架，子步骤可定制
- **组合模式**：构建prompt组件树
- **观察者模式**：监控执行状态并响应

### 实践智慧

- 保持prompt的单一职责原则（SRP）
- 使用清晰的命名和结构提高可读性
- 实施防御性编程，预见边界情况
- 迭代优化，从简单到复杂逐步构建
- 建立测试框架验证prompt行为

下一章我们将探讨心理学视角的Prompt工程，学习如何利用认知科学原理设计更符合人类思维模式的prompt。

## 练习题

### 基础题（巩固概念）

**练习4.1：条件逻辑设计**
设计一个智能路由prompt，根据用户查询的内容类型（技术问题、产品咨询、投诉、一般问题）自动分配到不同的处理流程。要求使用决策表方式组织逻辑。

<details>
<summary>💡 提示</summary>
考虑使用关键词匹配、优先级排序和默认处理。
</details>

<details>
<summary>📝 参考答案</summary>

```python
ROUTING_PROMPT:
    # 决策表定义
    DECISION_TABLE = [
        {
            "keywords": ["bug", "error", "crash", "not working"],
            "sentiment": "any",
            "department": "tech_support",
            "priority": "high"
        },
        {
            "keywords": ["price", "cost", "discount", "buy"],
            "sentiment": "positive|neutral",
            "department": "sales",
            "priority": "medium"
        },
        {
            "keywords": ["refund", "complaint", "disappointed"],
            "sentiment": "negative",
            "department": "customer_service",
            "priority": "urgent"
        },
        {
            "keywords": ["how to", "tutorial", "guide"],
            "sentiment": "any",
            "department": "documentation",
            "priority": "low"
        }
    ]
    
    FUNCTION route_query(user_input):
        # 提取特征
        keywords = extract_keywords(user_input)
        sentiment = analyze_sentiment(user_input)
        
        # 匹配规则
        FOR rule IN DECISION_TABLE:
            IF any(kw IN keywords FOR kw IN rule.keywords):
                IF rule.sentiment == "any" OR sentiment IN rule.sentiment:
                    RETURN {
                        "route_to": rule.department,
                        "priority": rule.priority,
                        "reason": f"Matched keywords: {matched_keywords}"
                    }
        
        # 默认路由
        RETURN {
            "route_to": "general_inquiry",
            "priority": "low",
            "reason": "No specific match found"
        }
```
</details>

**练习4.2：循环优化实现**
编写一个prompt，通过迭代优化将一段文本精简到指定字数，同时保持关键信息不丢失。

<details>
<summary>💡 提示</summary>
使用WHILE循环，每次迭代评估当前长度并选择压缩策略。
</details>

<details>
<summary>📝 参考答案</summary>

```python
FUNCTION compress_text_iteratively(text, target_length):
    current_text = text
    iteration = 0
    max_iterations = 5
    
    WHILE len(current_text) > target_length AND iteration < max_iterations:
        iteration += 1
        reduction_ratio = len(current_text) / target_length
        
        IF reduction_ratio > 2:
            # 激进压缩：只保留关键句
            strategy = "extract_key_sentences"
        ELIF reduction_ratio > 1.5:
            # 中度压缩：删除修饰语和例子
            strategy = "remove_modifiers_examples"
        ELSE:
            # 轻度压缩：简化句式
            strategy = "simplify_sentences"
        
        current_text = apply_compression(current_text, strategy)
        
        # 验证关键信息保留
        key_info = extract_key_information(text)
        preserved = check_preservation(current_text, key_info)
        
        IF NOT preserved:
            # 回退并尝试其他策略
            current_text = previous_text
            strategy = "alternative_" + strategy
            current_text = apply_compression(current_text, strategy)
    
    RETURN {
        "compressed": current_text,
        "original_length": len(text),
        "final_length": len(current_text),
        "iterations": iteration,
        "compression_ratio": len(text) / len(current_text)
    }
```
</details>

**练习4.3：异常处理实现**
设计一个具有完整异常处理的数据验证prompt，能够优雅地处理各种错误情况。

<details>
<summary>💡 提示</summary>
定义不同的错误类型，实施分层处理策略。
</details>

<details>
<summary>📝 参考答案</summary>

```python
FUNCTION validate_user_data(data):
    validation_results = []
    
    TRY:
        # 第一层：格式验证
        IF NOT is_valid_json(data):
            RAISE FormatError("Invalid JSON format")
        
        parsed_data = parse_json(data)
        
        # 第二层：必填字段检查
        required_fields = ["name", "email", "age"]
        FOR field IN required_fields:
            IF field NOT IN parsed_data:
                RAISE MissingFieldError(f"Missing required field: {field}")
        
        # 第三层：数据类型验证
        IF NOT is_email(parsed_data["email"]):
            RAISE ValidationError("Invalid email format")
        
        IF NOT 0 < parsed_data["age"] < 150:
            RAISE RangeError("Age out of valid range")
        
        # 第四层：业务规则验证
        IF parsed_data["age"] < 18 AND parsed_data.get("consent") != True:
            RAISE BusinessRuleError("Minors require parental consent")
        
        RETURN {
            "status": "success",
            "data": parsed_data,
            "message": "All validations passed"
        }
    
    CATCH FormatError AS e:
        RETURN {
            "status": "error",
            "error_type": "format",
            "message": e.message,
            "suggestion": "Please ensure data is valid JSON"
        }
    
    CATCH MissingFieldError AS e:
        RETURN {
            "status": "partial",
            "error_type": "incomplete",
            "message": e.message,
            "missing_fields": e.fields,
            "suggestion": "Please provide all required fields"
        }
    
    CATCH ValidationError AS e:
        RETURN {
            "status": "error",
            "error_type": "validation",
            "message": e.message,
            "field": e.field,
            "suggestion": e.suggestion
        }
    
    CATCH Exception AS e:
        LOG_ERROR(e)
        RETURN {
            "status": "error",
            "error_type": "unknown",
            "message": "An unexpected error occurred",
            "suggestion": "Please contact support if problem persists"
        }
    
    FINALLY:
        LOG_AUDIT(f"Validation attempt for user data at {timestamp()}")
```
</details>

### 挑战题（深入思考）

**练习4.4：递归JSON处理器**
实现一个递归prompt，能够遍历任意深度的嵌套JSON结构，提取所有特定类型的值（如所有的email地址）。

<details>
<summary>💡 提示</summary>
需要处理不同的数据类型（对象、数组、原始值），并防止循环引用。
</details>

<details>
<summary>📝 参考答案</summary>

```python
FUNCTION extract_emails_recursive(
    data, 
    path="root",
    visited=None,
    max_depth=20,
    current_depth=0
):
    # 初始化访问记录
    IF visited IS None:
        visited = set()
    
    # 深度限制检查
    IF current_depth >= max_depth:
        LOG_WARNING(f"Max depth reached at {path}")
        RETURN []
    
    # 循环引用检查
    data_id = id(data)
    IF data_id IN visited:
        LOG_WARNING(f"Circular reference detected at {path}")
        RETURN []
    
    visited.add(data_id)
    emails = []
    
    # 根据数据类型递归处理
    IF isinstance(data, dict):
        FOR key, value IN data.items():
            current_path = f"{path}.{key}"
            
            # 检查key是否暗示email
            IF "email" IN key.lower() AND is_email(value):
                emails.append({
                    "path": current_path,
                    "value": value
                })
            
            # 递归处理值
            emails.extend(extract_emails_recursive(
                value, 
                current_path,
                visited.copy(),
                max_depth,
                current_depth + 1
            ))
    
    ELIF isinstance(data, list):
        FOR index, item IN enumerate(data):
            current_path = f"{path}[{index}]"
            emails.extend(extract_emails_recursive(
                item,
                current_path,
                visited.copy(),
                max_depth,
                current_depth + 1
            ))
    
    ELIF isinstance(data, str):
        # 检查字符串是否为email
        IF is_email(data):
            emails.append({
                "path": path,
                "value": data
            })
        # 检查字符串中是否包含email
        ELIF contains_email(data):
            extracted = extract_emails_from_text(data)
            FOR email IN extracted:
                emails.append({
                    "path": path,
                    "value": email,
                    "context": data[:50]
                })
    
    RETURN emails

# 辅助函数
FUNCTION is_email(value):
    IF NOT isinstance(value, str):
        RETURN False
    RETURN match_pattern(value, r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
```
</details>

**练习4.5：MapReduce文档分析**
设计一个完整的MapReduce风格prompt系统，用于分析大型文档集合，提取主题、关键词和摘要。

<details>
<summary>💡 提示</summary>
考虑数据分片、并行处理、中间结果合并和最终聚合。
</details>

<details>
<summary>📝 参考答案</summary>

```python
MAPREDUCE_DOCUMENT_ANALYZER:
    CONFIG:
        chunk_size: 1000  # tokens per chunk
        num_workers: 10
        aggregation_strategy: "weighted"
    
    # Mapper函数
    FUNCTION map_document(doc_chunk, chunk_id):
        result = {
            "chunk_id": chunk_id,
            "topics": extract_topics_lda(doc_chunk, num_topics=5),
            "keywords": extract_keywords_tfidf(doc_chunk, top_k=10),
            "entities": extract_named_entities(doc_chunk),
            "summary": summarize_extractive(doc_chunk, ratio=0.2),
            "sentiment": analyze_sentiment_distribution(doc_chunk),
            "statistics": {
                "word_count": count_words(doc_chunk),
                "sentence_count": count_sentences(doc_chunk),
                "avg_sentence_length": avg_sentence_length(doc_chunk)
            }
        }
        
        RETURN result
    
    # Shuffler函数
    FUNCTION shuffle_results(map_outputs):
        shuffled = {
            "topics": defaultdict(list),
            "keywords": defaultdict(float),
            "entities": defaultdict(int),
            "summaries": [],
            "sentiments": [],
            "statistics": []
        }
        
        FOR output IN map_outputs:
            # 按主题分组
            FOR topic, score IN output["topics"]:
                shuffled["topics"][topic].append(score)
            
            # 聚合关键词分数
            FOR keyword, tfidf IN output["keywords"]:
                shuffled["keywords"][keyword] += tfidf
            
            # 统计实体频率
            FOR entity IN output["entities"]:
                shuffled["entities"][entity] += 1
            
            # 收集摘要和情感
            shuffled["summaries"].append(output["summary"])
            shuffled["sentiments"].append(output["sentiment"])
            shuffled["statistics"].append(output["statistics"])
        
        RETURN shuffled
    
    # Reducer函数
    FUNCTION reduce_results(shuffled_data):
        final_result = {}
        
        # 主题聚合：加权投票
        topic_scores = {}
        FOR topic, scores IN shuffled_data["topics"].items():
            topic_scores[topic] = weighted_mean(scores)
        
        final_result["main_topics"] = sorted(
            topic_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        # 关键词排序：TF-IDF总分
        final_result["top_keywords"] = sorted(
            shuffled_data["keywords"].items(),
            key=lambda x: x[1],
            reverse=True
        )[:20]
        
        # 实体排名：频率排序
        final_result["key_entities"] = sorted(
            shuffled_data["entities"].items(),
            key=lambda x: x[1],
            reverse=True
        )[:15]
        
        # 摘要合成：层次化总结
        final_result["executive_summary"] = hierarchical_summarize(
            shuffled_data["summaries"],
            target_length=500
        )
        
        # 情感分析：分布统计
        final_result["sentiment_distribution"] = {
            "positive": mean([s["positive"] for s in shuffled_data["sentiments"]]),
            "negative": mean([s["negative"] for s in shuffled_data["sentiments"]]),
            "neutral": mean([s["neutral"] for s in shuffled_data["sentiments"]])
        }
        
        # 统计汇总
        stats = shuffled_data["statistics"]
        final_result["document_statistics"] = {
            "total_words": sum(s["word_count"] for s in stats),
            "total_sentences": sum(s["sentence_count"] for s in stats),
            "avg_sentence_length": mean([s["avg_sentence_length"] for s in stats]),
            "chunks_processed": len(stats)
        }
        
        RETURN final_result
    
    # 主控制器
    FUNCTION analyze_document_collection(documents):
        all_chunks = []
        
        # 分片阶段
        FOR doc IN documents:
            chunks = split_into_chunks(doc, CONFIG.chunk_size)
            all_chunks.extend(chunks)
        
        # Map阶段
        map_results = PARALLEL_MAP(
            function=map_document,
            data=all_chunks,
            num_workers=CONFIG.num_workers
        )
        
        # Shuffle阶段
        shuffled = shuffle_results(map_results)
        
        # Reduce阶段
        final_analysis = reduce_results(shuffled)
        
        # 后处理
        final_analysis["processing_metadata"] = {
            "total_documents": len(documents),
            "total_chunks": len(all_chunks),
            "timestamp": current_timestamp(),
            "config": CONFIG
        }
        
        RETURN final_analysis
```
</details>

**练习4.6：模块化prompt系统**
设计一个完整的模块化prompt架构，包含输入验证、处理管道、输出格式化等模块，并实现模块间的依赖注入。

<details>
<summary>💡 提示</summary>
使用接口定义、依赖注入容器和生命周期管理。
</details>

<details>
<summary>📝 参考答案</summary>

```python
# 模块化Prompt架构

# 1. 接口定义
INTERFACE IValidator:
    validate(data: Any) -> ValidationResult
    
INTERFACE IProcessor:
    process(data: Any) -> ProcessedData
    
INTERFACE IFormatter:
    format(data: Any) -> FormattedOutput

# 2. 依赖注入容器
CLASS DIContainer:
    def __init__(self):
        self.services = {}
        self.singletons = {}
    
    def register(self, interface, implementation, lifecycle="transient"):
        self.services[interface] = {
            "implementation": implementation,
            "lifecycle": lifecycle
        }
    
    def resolve(self, interface):
        IF interface NOT IN self.services:
            RAISE ServiceNotFoundError(f"{interface} not registered")
        
        service_info = self.services[interface]
        
        IF service_info["lifecycle"] == "singleton":
            IF interface NOT IN self.singletons:
                self.singletons[interface] = self.create_instance(service_info["implementation"])
            RETURN self.singletons[interface]
        ELSE:
            RETURN self.create_instance(service_info["implementation"])
    
    def create_instance(self, implementation):
        # 自动注入依赖
        dependencies = get_constructor_dependencies(implementation)
        resolved_deps = {}
        
        FOR dep_name, dep_interface IN dependencies:
            resolved_deps[dep_name] = self.resolve(dep_interface)
        
        RETURN implementation(**resolved_deps)

# 3. 具体模块实现
CLASS EmailValidator IMPLEMENTS IValidator:
    def validate(self, data):
        IF NOT data.get("email"):
            RETURN ValidationResult(False, "Email is required")
        
        IF NOT is_valid_email(data["email"]):
            RETURN ValidationResult(False, "Invalid email format")
        
        RETURN ValidationResult(True, "Valid")

CLASS DataProcessor IMPLEMENTS IProcessor:
    def __init__(self, validator: IValidator):
        self.validator = validator
    
    def process(self, data):
        # 先验证
        validation = self.validator.validate(data)
        IF NOT validation.is_valid:
            RAISE ProcessingError(validation.message)
        
        # 处理逻辑
        processed = {
            "normalized_email": data["email"].lower(),
            "extracted_domain": extract_domain(data["email"]),
            "risk_score": calculate_risk_score(data),
            "timestamp": current_timestamp()
        }
        
        RETURN ProcessedData(processed)

CLASS JsonFormatter IMPLEMENTS IFormatter:
    def format(self, data):
        RETURN json.dumps(data.to_dict(), indent=2)

# 4. 管道组装器
CLASS PipelineBuilder:
    def __init__(self, container: DIContainer):
        self.container = container
        self.steps = []
    
    def add_step(self, step_type, config=None):
        self.steps.append({
            "type": step_type,
            "config": config or {}
        })
        RETURN self  # 链式调用
    
    def build(self):
        RETURN Pipeline(self.steps, self.container)

CLASS Pipeline:
    def __init__(self, steps, container):
        self.steps = steps
        self.container = container
        self.middleware = []
    
    def use_middleware(self, middleware):
        self.middleware.append(middleware)
    
    def execute(self, input_data):
        current_data = input_data
        context = PipelineContext()
        
        FOR step IN self.steps:
            TRY:
                # 应用中间件（前）
                FOR mw IN self.middleware:
                    mw.before_step(step, current_data, context)
                
                # 解析并执行步骤
                service = self.container.resolve(step["type"])
                current_data = service.execute(current_data, step["config"])
                
                # 应用中间件（后）
                FOR mw IN reversed(self.middleware):
                    mw.after_step(step, current_data, context)
                
            CATCH StepError AS e:
                # 错误处理
                IF context.get("stop_on_error"):
                    RAISE
                ELSE:
                    current_data = handle_error(e, current_data)
        
        RETURN current_data

# 5. 使用示例
FUNCTION setup_modular_system():
    # 创建DI容器
    container = DIContainer()
    
    # 注册服务
    container.register(IValidator, EmailValidator, "singleton")
    container.register(IProcessor, DataProcessor, "transient")
    container.register(IFormatter, JsonFormatter, "singleton")
    
    # 构建管道
    pipeline = PipelineBuilder(container)\
        .add_step(IValidator, {"strict": True})\
        .add_step(IProcessor, {"parallel": True})\
        .add_step(IFormatter, {"pretty": True})\
        .build()
    
    # 添加中间件
    pipeline.use_middleware(LoggingMiddleware())
    pipeline.use_middleware(PerformanceMiddleware())
    pipeline.use_middleware(CacheMiddleware())
    
    # 执行
    result = pipeline.execute(user_input)
    
    RETURN result
```
</details>

**练习4.7：自适应重试系统**
实现一个智能重试机制，能够根据错误类型、历史成功率和系统负载动态调整重试策略。

<details>
<summary>💡 提示</summary>
考虑错误分类、指数退避、断路器和自适应阈值。
</details>

<details>
<summary>📝 参考答案</summary>

```python
CLASS AdaptiveRetrySystem:
    def __init__(self):
        self.error_history = defaultdict(list)
        self.success_rates = defaultdict(lambda: 1.0)
        self.circuit_breakers = {}
        self.system_load = 0.5
        
    FUNCTION execute_with_retry(self, operation, context):
        error_type = None
        attempts = 0
        max_attempts = self.calculate_max_attempts(operation, context)
        
        WHILE attempts < max_attempts:
            attempts += 1
            
            # 检查断路器
            IF self.is_circuit_open(operation):
                WAIT(self.get_circuit_cooldown(operation))
                IF self.is_circuit_open(operation):
                    RETURN FailureResult("Circuit breaker is open")
            
            TRY:
                # 执行操作
                result = operation.execute(context)
                
                # 记录成功
                self.record_success(operation)
                
                # 更新成功率
                self.update_success_rate(operation, True)
                
                RETURN SuccessResult(result)
                
            CATCH TransientError AS e:
                error_type = "transient"
                delay = self.calculate_delay(attempts, error_type)
                
            CATCH RateLimitError AS e:
                error_type = "rate_limit"
                delay = self.get_rate_limit_delay(e)
                
            CATCH NetworkError AS e:
                error_type = "network"
                delay = self.calculate_delay(attempts, error_type)
                
                # 可能触发断路器
                self.update_circuit_breaker(operation, "failure")
                
            CATCH PermanentError AS e:
                # 不重试永久错误
                self.record_failure(operation, e)
                RETURN FailureResult(e)
                
            # 记录错误
            self.record_error(operation, error_type)
            
            # 决定是否继续重试
            IF NOT self.should_retry(operation, attempts, error_type):
                BREAK
            
            # 智能延迟
            actual_delay = self.adjust_delay_by_load(delay)
            WAIT(actual_delay)
            
            # 更新重试策略
            self.adapt_strategy(operation, error_type)
        
        # 所有重试都失败
        self.update_success_rate(operation, False)
        self.update_circuit_breaker(operation, "failure")
        
        RETURN FailureResult(f"Failed after {attempts} attempts")
    
    FUNCTION calculate_max_attempts(self, operation, context):
        base_attempts = 3
        
        # 基于历史成功率调整
        success_rate = self.success_rates[operation.id]
        IF success_rate > 0.9:
            return base_attempts + 2
        ELIF success_rate > 0.7:
            return base_attempts + 1
        ELIF success_rate < 0.3:
            return max(1, base_attempts - 1)
        
        RETURN base_attempts
    
    FUNCTION calculate_delay(self, attempt, error_type):
        # 基础延迟
        base_delays = {
            "transient": 1.0,
            "network": 2.0,
            "rate_limit": 5.0
        }
        
        base = base_delays.get(error_type, 1.0)
        
        # 指数退避
        delay = base * (2 ** (attempt - 1))
        
        # 添加抖动
        jitter = random.uniform(0, delay * 0.1)
        delay += jitter
        
        # 上限
        RETURN min(delay, 30.0)
    
    FUNCTION adjust_delay_by_load(self, delay):
        # 根据系统负载调整延迟
        load_factor = self.system_load
        
        IF load_factor > 0.8:
            # 高负载，增加延迟
            RETURN delay * 1.5
        ELIF load_factor < 0.3:
            # 低负载，减少延迟
            RETURN delay * 0.7
        
        RETURN delay
    
    FUNCTION should_retry(self, operation, attempts, error_type):
        # 检查错误频率
        recent_errors = self.get_recent_errors(operation, time_window=60)
        
        IF len(recent_errors) > 10:
            # 错误太频繁
            RETURN False
        
        # 检查特定错误类型的重试限制
        error_limits = {
            "transient": 5,
            "network": 3,
            "rate_limit": 2
        }
        
        error_count = self.count_error_type(operation, error_type)
        IF error_count >= error_limits.get(error_type, 3):
            RETURN False
        
        RETURN True
    
    FUNCTION adapt_strategy(self, operation, error_type):
        # 基于错误模式调整策略
        error_pattern = self.analyze_error_pattern(operation)
        
        IF error_pattern == "increasing":
            # 错误增加，减少重试
            self.reduce_retry_aggressiveness(operation)
        ELIF error_pattern == "periodic":
            # 周期性错误，调整时机
            self.adjust_retry_timing(operation)
        ELIF error_pattern == "random":
            # 随机错误，保持当前策略
            pass
```
</details>

**练习4.8：函数组合器设计**
创建一个高阶prompt函数组合器，支持管道、分支、并行等组合模式。

<details>
<summary>💡 提示</summary>
参考函数式编程的compose、pipe、fork等概念。
</details>

<details>
<summary>📝 参考答案</summary>

```python
CLASS PromptComposer:
    """高阶Prompt函数组合器"""
    
    # 基础组合：管道
    @staticmethod
    FUNCTION pipe(*functions):
        """从左到右串行执行函数"""
        FUNCTION piped(input_data):
            result = input_data
            FOR func IN functions:
                result = func(result)
                IF result IS None:
                    RAISE PipelineError(f"Function {func.__name__} returned None")
            RETURN result
        
        piped.__name__ = f"pipe({', '.join(f.__name__ for f in functions)})"
        RETURN piped
    
    # 组合：并行执行
    @staticmethod
    FUNCTION parallel(*functions):
        """并行执行多个函数，返回结果列表"""
        FUNCTION paralleled(input_data):
            results = []
            threads = []
            
            FOR func IN functions:
                thread = Thread(target=lambda f, d: results.append(f(d)), args=(func, input_data))
                threads.append(thread)
                thread.start()
            
            FOR thread IN threads:
                thread.join()
            
            RETURN results
        
        RETURN paralleled
    
    # 条件分支
    @staticmethod
    FUNCTION branch(condition, if_true, if_false):
        """根据条件选择执行路径"""
        FUNCTION branched(input_data):
            IF condition(input_data):
                RETURN if_true(input_data)
            ELSE:
                RETURN if_false(input_data)
        
        RETURN branched
    
    # 映射组合
    @staticmethod
    FUNCTION map_over(func):
        """将函数应用到列表的每个元素"""
        FUNCTION mapped(input_list):
            RETURN [func(item) for item in input_list]
        
        RETURN mapped
    
    # 归约组合
    @staticmethod
    FUNCTION reduce_with(func, initial=None):
        """使用函数归约列表"""
        FUNCTION reduced(input_list):
            IF NOT input_list:
                RETURN initial
            
            IF initial IS None:
                accumulator = input_list[0]
                start_index = 1
            ELSE:
                accumulator = initial
                start_index = 0
            
            FOR item IN input_list[start_index:]:
                accumulator = func(accumulator, item)
            
            RETURN accumulator
        
        RETURN reduced
    
    # 重试包装器
    @staticmethod
    FUNCTION with_retry(func, max_attempts=3):
        """添加重试能力"""
        FUNCTION retried(input_data):
            FOR attempt IN range(max_attempts):
                TRY:
                    RETURN func(input_data)
                CATCH Exception AS e:
                    IF attempt == max_attempts - 1:
                        RAISE
                    WAIT(2 ** attempt)
        
        RETURN retried
    
    # 缓存包装器
    @staticmethod
    FUNCTION with_cache(func, cache_size=100):
        """添加缓存能力"""
        cache = LRUCache(cache_size)
        
        FUNCTION cached(input_data):
            cache_key = hash(str(input_data))
            
            IF cache_key IN cache:
                RETURN cache[cache_key]
            
            result = func(input_data)
            cache[cache_key] = result
            
            RETURN result
        
        RETURN cached
    
    # 复杂组合示例
    @staticmethod
    FUNCTION create_data_pipeline():
        """创建复杂的数据处理管道"""
        
        # 定义基础函数
        validate = lambda x: validate_input(x)
        clean = lambda x: clean_data(x)
        enrich = lambda x: enrich_with_metadata(x)
        transform = lambda x: apply_transformations(x)
        
        # 分析分支
        analysis_branch = PromptComposer.branch(
            condition=lambda x: x.get("requires_analysis"),
            if_true=PromptComposer.pipe(
                analyze_sentiment,
                extract_entities,
                compute_statistics
            ),
            if_false=lambda x: x  # 直通
        )
        
        # 并行处理
        parallel_enrichment = PromptComposer.parallel(
            fetch_external_data,
            compute_derived_fields,
            validate_business_rules
        )
        
        # 组装完整管道
        pipeline = PromptComposer.pipe(
            PromptComposer.with_retry(validate, max_attempts=2),
            clean,
            analysis_branch,
            lambda x: {"data": x, "enrichments": parallel_enrichment(x)},
            transform,
            PromptComposer.with_cache(format_output)
        )
        
        RETURN pipeline

# 使用示例
FUNCTION demonstrate_composition():
    # 创建数据处理管道
    pipeline = PromptComposer.create_data_pipeline()
    
    # 处理数据
    input_data = {
        "text": "Sample text for analysis",
        "requires_analysis": True,
        "metadata": {"source": "user_input"}
    }
    
    result = pipeline(input_data)
    
    # 创建MapReduce风格的处理
    mapreduce = PromptComposer.pipe(
        PromptComposer.map_over(process_chunk),
        PromptComposer.reduce_with(merge_results, initial={})
    )
    
    # 处理大数据集
    large_dataset = split_into_chunks(big_document)
    final_result = mapreduce(large_dataset)
    
    RETURN final_result
```
</details>

## 常见陷阱与错误（Gotchas）

### 1. 过度工程化

**问题**：将简单问题复杂化，使用过多的抽象层
```python
# 过度设计
FUNCTION get_user_name(user):
    validator = UserValidator()
    processor = NameProcessor()
    formatter = StringFormatter()
    
    validated = validator.validate(user)
    processed = processor.process(validated)
    formatted = formatter.format(processed)
    
    RETURN formatted

# 简单直接
FUNCTION get_user_name(user):
    RETURN user.get("name", "Unknown")
```

**解决方案**：
- 从简单开始，按需增加复杂度
- 遵循YAGNI原则（You Aren't Gonna Need It）
- 定期重构，去除不必要的抽象

### 2. 状态管理混乱

**问题**：在"无状态"的prompt中试图维护状态
```python
# 错误：假设状态持久
global_counter = 0
FUNCTION process():
    global_counter += 1  # 这个状态不会保持！
```

**解决方案**：
- 显式传递状态
- 使用上下文对象
- 在每次调用中重建必要状态

### 3. 错误处理不当

**问题**：忽略错误或过度捕获异常
```python
# 太宽泛
TRY:
    complex_operation()
CATCH:  # 捕获所有异常
    pass  # 静默忽略

# 太具体
TRY:
    process()
CATCH VerySpecificError:
    # 漏掉其他可能的错误
```

**解决方案**：
- 分层处理不同类型的错误
- 记录所有异常
- 提供有意义的错误消息

### 4. 循环终止条件缺失

**问题**：循环可能永远不会结束
```python
WHILE condition:
    process()
    # 忘记更新condition！
```

**解决方案**：
- 总是设置最大迭代次数
- 确保循环变量在每次迭代中更新
- 添加超时机制

### 5. 递归深度失控

**问题**：递归调用导致栈溢出
```python
FUNCTION recursive_process(data):
    # 没有基础情况！
    RETURN recursive_process(modify(data))
```

**解决方案**：
- 明确定义基础情况
- 限制最大递归深度
- 考虑转换为迭代实现

## 最佳实践检查清单

### 设计原则

- [ ] 遵循单一职责原则（SRP）
- [ ] 保持函数小而专注
- [ ] 使用描述性命名
- [ ] 避免过早优化
- [ ] 优先可读性而非聪明的技巧

### 结构组织

- [ ] 使用清晰的模块边界
- [ ] 定义明确的接口
- [ ] 实施分层架构
- [ ] 避免循环依赖
- [ ] 保持一致的代码风格

### 错误处理

- [ ] 实施完整的异常处理
- [ ] 提供有意义的错误消息
- [ ] 实现优雅降级
- [ ] 添加重试机制
- [ ] 记录所有异常

### 性能优化

- [ ] 识别性能瓶颈
- [ ] 实施缓存策略
- [ ] 使用批处理减少开销
- [ ] 并行化独立操作
- [ ] 监控资源使用

### 测试验证

- [ ] 测试边界情况
- [ ] 验证错误处理路径
- [ ] 检查性能特征
- [ ] 测试并发场景
- [ ] 验证降级策略

### 文档维护

- [ ] 记录设计决策
- [ ] 提供使用示例
- [ ] 说明限制和约束
- [ ] 维护变更日志
- [ ] 创建故障排除指南