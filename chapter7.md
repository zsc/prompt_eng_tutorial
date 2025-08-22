# 第7章 - 结构化输出与格式控制

## 章节大纲

### 7.1 结构化输出的基础理论
- 为什么需要结构化输出
- 语言模型的自回归特性与格式约束的矛盾
- 确定性格式 vs 概率性生成
- 信息理论视角：格式约束的熵减少

### 7.2 JSON/XML格式的可靠生成
- JSON生成的常见模式
- 嵌套结构的递归处理
- 数组与对象的混合管理
- XML的特殊考虑：命名空间与属性

### 7.3 Schema验证与类型系统
- Schema定义语言：JSON Schema, XSD
- 运行时验证 vs 生成时约束
- 类型推导与类型检查
- 递归schema的处理

### 7.4 格式错误的预防与修复
- 常见格式错误模式分析
- 预防性prompt设计
- 后处理与自动修复策略
- 错误恢复机制

### 7.5 高级话题：基于类型系统的prompt编译器
- 从类型定义到prompt的自动生成
- 编译时优化
- 类型安全的prompt组合
- 案例：实现100%格式正确的复杂嵌套JSON生成

### 7.6 实践案例与优化技巧
- Markdown表格的精确生成
- CSV/TSV的边界情况处理
- YAML的缩进控制
- 自定义DSL的设计与实现

### 本章小结
### 练习题（6-8道）
### 常见陷阱与错误
### 最佳实践检查清单

---

## 开篇

在现代AI应用中，让语言模型生成结构化、机器可读的输出已成为关键需求。无论是API集成、数据处理管道，还是复杂系统的组件间通信，我们都需要模型输出严格遵循预定义的格式。然而，语言模型的概率性生成特性与确定性格式要求之间存在天然矛盾。本章将深入探讨如何设计prompt以实现可靠的结构化输出，从基础的JSON生成到构建类型安全的prompt编译器，帮助您掌握格式控制的核心技术。

### 学习目标

完成本章学习后，您将能够：
- 设计生成100%格式正确的结构化输出的prompt
- 实现复杂嵌套数据结构的可靠生成
- 构建schema验证与自动修复机制
- 理解并应用类型系统理论优化prompt设计
- 处理各种格式（JSON、XML、YAML等）的特殊挑战

## 7.1 结构化输出的基础理论

### 7.1.1 为什么结构化输出充满挑战

语言模型的训练目标是预测下一个token的概率分布，这种自回归特性使其天然倾向于生成自然语言而非严格的结构化格式。考虑以下数学模型：

$$P(y_t | y_{<t}, x) = \text{softmax}(f_\theta(y_{<t}, x))$$

其中 $y_t$ 是第 $t$ 个输出token，$y_{<t}$ 是之前的所有token，$x$ 是输入prompt。这个概率分布并不保证输出符合任何格式约束。

### 7.1.2 格式约束的信息论视角

从信息论角度看，格式约束实际上是在减少输出空间的熵：

$$H_{\text{constrained}} = -\sum_{y \in \mathcal{Y}_{\text{valid}}} P(y) \log P(y)$$

其中 $\mathcal{Y}_{\text{valid}}$ 是所有格式正确的输出集合。理想情况下，我们希望：

$$P(y) = \begin{cases}
\frac{1}{|\mathcal{Y}_{\text{valid}}|} & \text{if } y \in \mathcal{Y}_{\text{valid}} \\
0 & \text{otherwise}
\end{cases}$$

### 7.1.3 三种格式控制策略

**策略1：前置约束（Prompt-based Constraints）**
通过精心设计的prompt指令和示例，引导模型生成正确格式：

```
生成一个JSON对象，包含name和age字段。
格式要求：
- 使用双引号
- 数字不加引号
- 严格遵循JSON规范

示例：{"name": "Alice", "age": 30}
```

**策略2：生成时约束（Generation-time Constraints）**
在解码过程中施加约束，如使用constrained decoding或grammar-guided generation：

```
Token选择算法：
1. 计算下一个token的概率分布
2. 根据当前格式状态，屏蔽无效token
3. 从有效token中采样
```

**策略3：后置修复（Post-processing Repair）**
生成后通过解析器检测并修复格式错误：

```python
def repair_json(text):
    # 1. 尝试直接解析
    # 2. 识别常见错误模式
    # 3. 应用修复规则
    # 4. 验证修复结果
```

### 7.1.4 格式复杂度层级

不同格式的生成难度可以用以下层级表示：

```
Level 0: 单一值（数字、布尔值）
    ↓
Level 1: 简单列表（逗号分隔值）
    ↓
Level 2: 扁平结构（单层JSON/XML）
    ↓
Level 3: 嵌套结构（多层嵌套）
    ↓
Level 4: 递归结构（自引用schema）
    ↓
Level 5: 条件依赖结构（字段间有依赖关系）
```

每个层级需要不同的prompt策略和验证机制。

## 7.2 JSON/XML格式的可靠生成

### 7.2.1 JSON生成的核心模式

**模式1：增量构建（Incremental Construction）**

通过逐步构建的方式降低复杂度：

```
请按以下步骤生成JSON：
1. 首先生成外层结构：{}
2. 添加第一个字段："user": {...}
3. 在user内添加基本信息
4. 逐步完善嵌套结构

每步输出当前的完整JSON。
```

**模式2：模板填充（Template Filling）**

提供骨架，让模型填充具体值：

```
填充以下JSON模板中的<PLACEHOLDER>：
{
  "order_id": <ORDER_ID>,
  "customer": {
    "name": <CUSTOMER_NAME>,
    "email": <CUSTOMER_EMAIL>
  },
  "items": [
    {
      "product": <PRODUCT_NAME>,
      "quantity": <QUANTITY>,
      "price": <PRICE>
    }
  ]
}
```

**模式3：类型注解引导（Type-Annotated Generation）**

使用类型注解明确每个字段的期望：

```
生成符合以下TypeScript接口的JSON：
interface Product {
  id: number;          // 产品ID，正整数
  name: string;        // 产品名称，不超过50字符
  price: number;       // 价格，保留2位小数
  inStock: boolean;    // 库存状态
  tags?: string[];     // 可选的标签数组
}
```

### 7.2.2 处理复杂嵌套结构

对于深度嵌套的JSON，采用"分而治之"策略：

```
构建复杂JSON的伪代码prompt：

function generateNestedJSON(schema, depth=0):
    if depth > MAX_DEPTH:
        return generateLeafValue(schema)
    
    result = {}
    for field in schema.fields:
        if field.isObject:
            # 递归生成子对象
            prompt = f"生成{field.name}对象，包含字段：{field.subfields}"
            result[field.name] = generateNestedJSON(field.schema, depth+1)
        elif field.isArray:
            # 生成数组元素
            prompt = f"生成{field.name}数组，每个元素包含：{field.elementSchema}"
            result[field.name] = generateArray(field.elementSchema)
        else:
            # 生成原子值
            result[field.name] = generatePrimitive(field.type)
    
    return result
```

### 7.2.3 数组生成的特殊考虑

数组是JSON生成中的难点，需要处理：
- 元素数量的控制
- 元素唯一性约束
- 元素间的关系维护

**高效的数组生成prompt模式：**

```
生成包含3个用户对象的数组，要求：
1. 每个用户有唯一的ID（从1开始递增）
2. 年龄在18-65之间随机分布
3. 至少包含一个管理员角色

输出格式：
[
  第一个对象,
  第二个对象,
  第三个对象
]

注意：
- 确保方括号配对
- 对象间用逗号分隔
- 最后一个对象后不加逗号
```

### 7.2.4 XML的特殊挑战与解决方案

XML相比JSON有额外的复杂性：

**挑战1：命名空间管理**
```xml
<!-- 正确处理命名空间的prompt示例 -->
生成XML时请遵循：
1. 根元素声明命名空间：xmlns:app="http://example.com/app"
2. 使用前缀区分不同命名空间的元素
3. 属性不继承命名空间

示例：
<app:config xmlns:app="http://example.com/app">
  <app:setting name="timeout">30</app:setting>
</app:config>
```

**挑战2：属性vs子元素的选择**
```
决策规则：
- 简单标量值 → 属性
- 复杂结构 → 子元素
- 可重复值 → 子元素
- 元数据 → 属性

示例转换：
JSON: {"user": {"id": 1, "name": "Alice", "roles": ["admin", "user"]}}
XML: <user id="1" name="Alice">
       <role>admin</role>
       <role>user</role>
     </user>
```

**挑战3：CDATA段的正确使用**
```xml
当内容包含特殊字符时，使用CDATA：
<description><![CDATA[
  价格 < 100 && 质量 > 优秀
  包含HTML: <b>重要</b>
]]></description>
```

## 7.3 Schema验证与类型系统

### 7.3.1 JSON Schema的深度应用

JSON Schema不仅用于验证，更是生成高质量prompt的蓝图：

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "type": "object",
  "properties": {
    "orderId": {
      "type": "string",
      "pattern": "^ORD-[0-9]{8}$",
      "description": "订单号格式：ORD-后跟8位数字"
    },
    "amount": {
      "type": "number",
      "minimum": 0.01,
      "maximum": 999999.99,
      "multipleOf": 0.01
    },
    "status": {
      "type": "string",
      "enum": ["pending", "processing", "completed", "cancelled"]
    }
  },
  "required": ["orderId", "amount", "status"],
  "additionalProperties": false
}
```

**将Schema转换为Prompt的算法：**

```python
def schema_to_prompt(schema, indent=0):
    prompt = []
    spacing = "  " * indent
    
    if schema.get("type") == "object":
        prompt.append(f"{spacing}生成一个对象，包含以下字段：")
        for prop, prop_schema in schema.get("properties", {}).items():
            required = prop in schema.get("required", [])
            prompt.append(f"{spacing}- {prop}: {describe_type(prop_schema)}"
                         f"{' (必需)' if required else ' (可选)'}")
            if "enum" in prop_schema:
                prompt.append(f"{spacing}  可选值：{prop_schema['enum']}")
            if "pattern" in prop_schema:
                prompt.append(f"{spacing}  格式：{prop_schema['pattern']}")
    
    return "\n".join(prompt)
```

### 7.3.2 类型推导与验证

实现类型安全的生成需要三层验证：

**第一层：静态类型检查**
```typescript
// TypeScript类型定义
type ValidationResult<T> = 
  | { success: true; data: T }
  | { success: false; errors: string[] };

function validateJSON<T>(
  input: string, 
  schema: Schema
): ValidationResult<T> {
  // 解析JSON
  // 验证schema
  // 类型转换
}
```

**第二层：运行时验证**
```python
class RuntimeValidator:
    def __init__(self, schema):
        self.schema = schema
        self.validators = self._compile_validators()
    
    def validate(self, data):
        errors = []
        for path, validator in self.validators:
            try:
                validator(self._get_value(data, path))
            except ValidationError as e:
                errors.append(f"{path}: {e}")
        return errors
```

**第三层：语义验证**
```
语义规则示例：
- 如果status是"cancelled"，则refundAmount必须大于0
- startDate必须早于endDate
- 数组中的ID必须唯一
- 百分比字段总和必须等于100
```

### 7.3.3 递归Schema的处理

递归结构（如树形数据）需要特殊处理：

```json
{
  "$id": "https://example.com/tree-node",
  "type": "object",
  "properties": {
    "value": {"type": "string"},
    "children": {
      "type": "array",
      "items": {"$ref": "#"}  // 递归引用自身
    }
  }
}
```

**生成递归结构的Prompt策略：**

```
生成树形结构，最大深度为3：

规则：
1. 根节点必须有value
2. 每个节点可以有0-3个children
3. 到达最大深度时，children为空数组
4. 使用缩进表示层级关系

示例输出：
{
  "value": "root",
  "children": [
    {
      "value": "child1",
      "children": [
        {"value": "leaf1", "children": []},
        {"value": "leaf2", "children": []}
      ]
    }
  ]
}

深度控制伪代码：
function generateNode(depth):
  if depth >= MAX_DEPTH:
    return {"value": generateValue(), "children": []}
  else:
    childCount = random(0, 3)
    return {
      "value": generateValue(),
      "children": [generateNode(depth + 1) for _ in range(childCount)]
    }
```

## 7.4 格式错误的预防与修复

### 7.4.1 常见格式错误模式分析

通过大量实践，我们总结出语言模型生成结构化输出时的典型错误模式：

**错误模式1：引号不匹配**
```json
// 常见错误
{"name": "Alice", "description": "She said "hello""}  // 内部引号未转义

// 修复策略
{"name": "Alice", "description": "She said \"hello\""}
```

**错误模式2：尾随逗号**
```json
// 常见错误
{
  "a": 1,
  "b": 2,  // 最后一个元素后的逗号
}

// 检测正则
/,\s*([}\]])/g
```

**错误模式3：数值类型混淆**
```json
// 常见错误
{"count": "5", "price": 10.00}  // count应该是数字，price精度问题

// 类型修复规则
if field.expected_type == "number" and isinstance(value, str):
    if value.isdigit():
        value = int(value)
    elif is_float(value):
        value = float(value)
```

**错误模式4：数组/对象混淆**
```json
// 常见错误
{"items": {"0": "apple", "1": "banana"}}  // 应该是数组

// 检测与转换
if looks_like_array_as_object(obj):
    return [obj[str(i)] for i in range(len(obj))]
```

### 7.4.2 预防性Prompt设计原则

**原则1：明确边界条件**
```
生成JSON时的重要规则：
✓ 字符串必须用双引号包围
✓ 数字不加引号（正确：123，错误："123"）
✓ 布尔值使用true/false（小写）
✓ null表示空值（不是"null"或None）
✓ 最后一个元素后不加逗号
✓ 特殊字符需转义：\" \\ \/ \b \f \n \r \t
```

**原则2：提供反例警示**
```
注意避免以下错误：
❌ {'key': 'value'}  // 使用单引号
❌ {key: "value"}    // 键未加引号
❌ [1, 2, 3,]        // 尾随逗号
❌ {"num": 01}       // 前导零
❌ {"text": "line1
   line2"}          // 未转义的换行
```

**原则3：分步验证机制**
```
请按以下步骤生成并验证JSON：
1. 生成初始结构
2. 检查所有括号是否配对
3. 验证每个字符串是否正确引用
4. 确认数值格式正确
5. 移除所有尾随逗号
6. 输出最终JSON

每步输出"✓ 步骤N完成"确认。
```

### 7.4.3 自动修复策略

实现鲁棒的修复系统需要多层次的策略：

**层次1：语法修复（Syntax Repair）**
```python
class JSONRepairer:
    def repair(self, text):
        # 步骤1：平衡括号
        text = self.balance_brackets(text)
        
        # 步骤2：修复引号
        text = self.fix_quotes(text)
        
        # 步骤3：移除尾随逗号
        text = re.sub(r',(\s*[}\]])', r'\1', text)
        
        # 步骤4：修复转义字符
        text = self.fix_escapes(text)
        
        return text
    
    def balance_brackets(self, text):
        stack = []
        for char in text:
            if char in '{[':
                stack.append(char)
            elif char in '}]':
                if not stack:
                    continue  # 忽略多余的闭合
                expected = '{' if char == '}' else '['
                if stack[-1] == expected:
                    stack.pop()
        
        # 添加缺失的闭合
        while stack:
            opener = stack.pop()
            text += '}' if opener == '{' else ']'
        
        return text
```

**层次2：语义修复（Semantic Repair）**
```python
def semantic_repair(data, schema):
    """基于schema的语义级修复"""
    if schema.type == "object":
        # 添加缺失的必需字段
        for required_field in schema.required:
            if required_field not in data:
                data[required_field] = generate_default(
                    schema.properties[required_field]
                )
        
        # 移除未定义的字段
        if not schema.additional_properties:
            data = {k: v for k, v in data.items() 
                   if k in schema.properties}
    
    elif schema.type == "array":
        # 确保数组长度符合要求
        if hasattr(schema, 'min_items'):
            while len(data) < schema.min_items:
                data.append(generate_default(schema.items))
    
    return data
```

**层次3：启发式修复（Heuristic Repair）**
```
启发式规则集：
1. 如果字段名包含"id"或"Id"，值应该是字符串或整数
2. 如果字段名包含"date"或"time"，尝试解析为ISO格式
3. 如果值看起来像URL，确保正确编码
4. 如果值是货币，统一为两位小数
5. 如果是百分比，确保在0-100范围内
```

## 7.5 高级话题：基于类型系统的Prompt编译器

### 7.5.1 编译器架构设计

我们可以将类型定义"编译"成优化的prompt，实现100%格式正确的输出：

```
┌─────────────┐     ┌──────────────┐     ┌────────────┐
│ Type        │────▶│  Compiler    │────▶│ Optimized  │
│ Definition  │     │              │     │ Prompt     │
└─────────────┘     └──────────────┘     └────────────┘
       │                    │                     │
       │                    ▼                     ▼
       │            ┌──────────────┐     ┌────────────┐
       │            │ Validation   │     │ Executable │
       └───────────▶│ Rules        │     │ Template   │
                    └──────────────┘     └────────────┘
```

### 7.5.2 类型系统的核心组件

**组件1：类型定义语言（TDL）**
```typescript
// 定义复杂的电商订单类型
type Order = {
  orderId: string & Format<"ORD-YYYYMMDD-[0-9]{6}">;
  customer: {
    id: UUID;
    name: string & MinLength<2> & MaxLength<50>;
    email: Email;
    tier: "bronze" | "silver" | "gold" | "platinum";
  };
  items: Array<{
    sku: string & Pattern<"[A-Z]{3}-[0-9]{4}">;
    quantity: integer & Min<1> & Max<100>;
    price: decimal<2> & Min<0.01>;
  }> & MinItems<1>;
  totals: {
    subtotal: decimal<2>;
    tax: decimal<2>;
    shipping: decimal<2>;
    total: decimal<2> & Equals<sum(subtotal, tax, shipping)>;
  };
  status: OrderStatus;
  createdAt: ISO8601DateTime;
};
```

**组件2：编译优化器**
```python
class PromptCompiler:
    def compile(self, type_def):
        # 阶段1：类型分析
        ast = self.parse_type_definition(type_def)
        
        # 阶段2：约束提取
        constraints = self.extract_constraints(ast)
        
        # 阶段3：优化重排
        optimized = self.optimize_constraint_order(constraints)
        
        # 阶段4：模板生成
        template = self.generate_template(optimized)
        
        # 阶段5：验证器生成
        validator = self.generate_validator(ast)
        
        return CompiledPrompt(template, validator)
    
    def optimize_constraint_order(self, constraints):
        """优化约束检查顺序以提高效率"""
        # 1. 简单约束优先（如类型检查）
        # 2. 独立约束其次（如范围检查）
        # 3. 依赖约束最后（如字段间关系）
        return sorted(constraints, key=lambda c: c.complexity)
```

### 7.5.3 实现100%格式正确的生成

**核心策略：约束传播与回溯**

```python
class ConstrainedGenerator:
    def generate(self, schema, context={}):
        """基于约束的生成算法"""
        if self.is_primitive(schema):
            return self.generate_primitive(schema, context)
        
        elif schema.type == "object":
            result = {}
            # 拓扑排序处理依赖
            fields = self.topological_sort(schema.properties)
            
            for field in fields:
                # 传播上下文约束
                field_context = self.propagate_context(context, field)
                
                # 生成字段值
                value = self.generate(field.schema, field_context)
                
                # 验证约束
                if not self.validate_constraints(value, field.constraints):
                    # 回溯重试
                    value = self.backtrack_and_retry(field, field_context)
                
                result[field.name] = value
                context[field.name] = value  # 更新上下文
            
            return result
```

**示例：生成复杂嵌套JSON**

输入类型定义：
```typescript
type ComplexData = {
  matrix: number[][];  // 3x3矩阵
  summary: {
    min: number;       // = min(flatten(matrix))
    max: number;       // = max(flatten(matrix))
    avg: number;       // = average(flatten(matrix))
  };
  metadata: {
    generated: ISO8601;
    version: SemVer;
    checksum: MD5<stringify(matrix)>;
  };
}
```

编译后的Prompt：
```
生成符合以下要求的JSON数据：

步骤1：生成3x3数字矩阵
- 创建包含3个数组的数组
- 每个子数组包含3个数字
- 数字范围：0-100

步骤2：计算汇总统计
- min = 矩阵中的最小值
- max = 矩阵中的最大值  
- avg = 所有值的平均数（保留2位小数）

步骤3：生成元数据
- generated：当前ISO8601时间戳
- version：格式"X.Y.Z"的语义版本号
- checksum：matrix的MD5哈希（示例用）

验证清单：
□ matrix是3x3的二维数组
□ summary.min <= summary.avg <= summary.max
□ 所有数值字段不带引号
□ 时间戳格式正确
□ 版本号符合语义化版本规范
```

## 本章小结

本章深入探讨了结构化输出与格式控制的核心技术。我们学习了：

1. **理论基础**：理解了语言模型的概率性生成与确定性格式要求之间的矛盾，以及如何从信息论角度优化格式约束。

2. **实践模式**：掌握了JSON/XML等格式的可靠生成模式，包括增量构建、模板填充、类型注解引导等策略。

3. **Schema验证**：学会了如何利用JSON Schema等工具实现多层次的验证机制，从静态类型到运行时验证再到语义验证。

4. **错误处理**：识别了常见的格式错误模式，掌握了预防性设计原则和自动修复策略。

5. **高级技术**：探索了基于类型系统的prompt编译器设计，实现了100%格式正确的复杂结构生成。

关键公式回顾：
- 格式约束的熵：$H_{\text{constrained}} = -\sum_{y \in \mathcal{Y}_{\text{valid}}} P(y) \log P(y)$
- 理想概率分布：$P(y) = \frac{1}{|\mathcal{Y}_{\text{valid}}|}$ if $y \in \mathcal{Y}_{\text{valid}}$，否则为0

## 练习题

### 基础题

**练习7.1：JSON基础生成**
设计一个prompt，生成包含5个学生信息的JSON数组，每个学生有name、age、grade字段。

💡 提示：使用明确的格式说明和示例引导。

<details>
<summary>📝 参考答案</summary>

```
请生成一个JSON数组，包含5个学生对象。

格式要求：
- 每个学生对象包含：name（字符串）、age（整数）、grade（字符串）
- age范围：18-25
- grade可选值："A"、"B"、"C"、"D"

示例格式：
[
  {"name": "张三", "age": 20, "grade": "A"},
  {"name": "李四", "age": 22, "grade": "B"}
]

注意：
- 使用双引号
- 数字不加引号
- 最后一个对象后不加逗号
```
</details>

**练习7.2：嵌套结构处理**
编写prompt生成一个表示文件系统的嵌套JSON，包含文件夹和文件。

💡 提示：使用递归结构定义，注意深度控制。

<details>
<summary>📝 参考答案</summary>

```
生成文件系统的JSON表示，最大深度为3层。

结构定义：
- type: "folder" 或 "file"
- name: 名称字符串
- children: 仅folder类型有此字段，包含子项数组
- size: 仅file类型有此字段，文件大小（字节）

生成规则：
1. 根目录type为"folder"
2. 每个folder可包含0-4个children
3. 深度达到3时，只能包含file类型
4. file的size在100-10000之间

示例结构：
{
  "type": "folder",
  "name": "root",
  "children": [
    {"type": "file", "name": "readme.txt", "size": 1024},
    {
      "type": "folder",
      "name": "src",
      "children": [...]
    }
  ]
}
```
</details>

**练习7.3：Schema验证实现**
给定JSON Schema，设计prompt确保输出完全符合schema要求。

💡 提示：将schema约束转换为清晰的生成规则。

<details>
<summary>📝 参考答案</summary>

```python
# Schema到Prompt的转换示例
def schema_to_prompt(schema):
    prompt = "生成符合以下要求的JSON：\n\n"
    
    # 处理必需字段
    if "required" in schema:
        prompt += f"必需字段：{', '.join(schema['required'])}\n"
    
    # 处理每个属性
    for prop, spec in schema.get("properties", {}).items():
        prompt += f"\n{prop}:\n"
        prompt += f"  - 类型：{spec['type']}\n"
        
        if "enum" in spec:
            prompt += f"  - 可选值：{spec['enum']}\n"
        if "minimum" in spec:
            prompt += f"  - 最小值：{spec['minimum']}\n"
        if "pattern" in spec:
            prompt += f"  - 格式：{spec['pattern']}\n"
    
    return prompt
```
</details>

### 挑战题

**练习7.4：复杂依赖关系**
设计一个prompt系统，生成具有字段间依赖关系的JSON（如：如果status是"shipped"，则必须有trackingNumber）。

💡 提示：使用条件逻辑和验证规则。

<details>
<summary>📝 参考答案</summary>

```
生成订单JSON，遵循以下依赖规则：

基础结构：
{
  "orderId": string,
  "status": "pending" | "processing" | "shipped" | "delivered",
  "amount": number,
  ...条件字段
}

依赖规则：
1. 如果status = "shipped" 或 "delivered"：
   - 必须包含 trackingNumber (string)
   - 必须包含 shippedDate (ISO8601)

2. 如果status = "delivered"：
   - 必须包含 deliveredDate (ISO8601)
   - deliveredDate > shippedDate

3. 如果amount > 1000：
   - 必须包含 approvalCode (string)
   - 必须包含 approvedBy (string)

生成步骤：
1. 首先确定status和amount
2. 根据规则1-3添加必需字段
3. 验证所有依赖关系
4. 输出最终JSON

验证检查清单：
□ shipped状态有trackingNumber
□ delivered状态有两个日期且顺序正确
□ 高额订单有审批信息
```
</details>

**练习7.5：错误修复系统**
实现一个自动修复JSON格式错误的prompt策略。

💡 提示：识别常见错误模式，设计修复流程。

<details>
<summary>📝 参考答案</summary>

```
JSON修复系统prompt：

输入：可能包含错误的JSON文本

修复流程：
1. 尝试解析，如果成功则直接返回
2. 如果失败，执行以下修复：

错误检测与修复：
a) 引号问题
   - 将单引号替换为双引号
   - 修复未转义的内部引号
   
b) 尾随逗号
   - 正则：/,(\s*[}\]])/g → $1
   
c) 括号不匹配
   - 统计开闭括号
   - 在末尾补充缺失的闭合
   
d) 类型错误
   - "true"/"false" → true/false
   - "null" → null
   - "123" → 123 (如果应为数字)

e) 特殊字符
   - 换行符 → \n
   - 制表符 → \t

3. 重新验证修复后的JSON
4. 如仍有错误，报告无法自动修复的问题

输出格式：
{
  "success": boolean,
  "fixed": 修复后的JSON,
  "changes": ["修复了X个引号错误", "移除了Y个尾随逗号"]
}
```
</details>

**练习7.6：Prompt编译器设计**
设计一个将TypeScript接口编译为优化prompt的系统。

💡 提示：考虑类型系统的各个方面如何映射到prompt指令。

<details>
<summary>📝 参考答案</summary>

```typescript
// 编译器实现框架
class PromptCompiler {
  compile(tsInterface: string): string {
    const ast = this.parseInterface(tsInterface);
    const prompt = [];
    
    // 1. 生成结构说明
    prompt.push("生成符合以下TypeScript接口的JSON：\n");
    prompt.push(tsInterface);
    prompt.push("\n具体要求：\n");
    
    // 2. 提取并优化约束
    for (const field of ast.fields) {
      const constraints = [];
      
      // 类型约束
      if (field.type === 'string') {
        constraints.push(`${field.name}: 字符串类型`);
      } else if (field.type === 'number') {
        constraints.push(`${field.name}: 数字类型，不加引号`);
      }
      
      // 可选性
      if (field.optional) {
        constraints.push(`${field.name}: 可选字段`);
      }
      
      // 联合类型
      if (field.unionTypes) {
        constraints.push(`${field.name}: 只能是 ${field.unionTypes.join(' 或 ')}`);
      }
      
      prompt.push(constraints.join('，'));
    }
    
    // 3. 生成验证清单
    prompt.push("\n验证清单：");
    for (const check of this.generateChecks(ast)) {
      prompt.push(`□ ${check}`);
    }
    
    return prompt.join('\n');
  }
}
```
</details>

**练习7.7：多格式统一处理**
设计一个能同时处理JSON、XML、YAML输出的通用prompt框架。

💡 提示：抽象出格式无关的结构描述。

<details>
<summary>📝 参考答案</summary>

```
通用结构化输出框架：

1. 抽象数据模型（格式无关）：
   DataModel {
     fields: Field[]
     relationships: Relationship[]
     constraints: Constraint[]
   }

2. 格式特定渲染器：

JSON渲染规则：
- 对象用 {}
- 数组用 []
- 字符串用双引号
- 键值用冒号分隔

XML渲染规则：
- 对象映射为元素
- 简单值可作为属性
- 数组元素重复标签
- 使用闭合标签

YAML渲染规则：
- 使用缩进表示层级
- 数组项用 - 前缀
- 不需要引号（除非包含特殊字符）
- 键值用冒号+空格分隔

3. 统一Prompt模板：
"将以下数据结构渲染为{format}格式：
 
结构：{model_description}

{format}特定要求：
{format_rules}

示例输出：
{format_example}"

4. 验证器接口：
interface Validator {
  validate(output: string, format: Format): ValidationResult
}
```
</details>

## 常见陷阱与错误

### 陷阱1：过度依赖单一策略
❌ **错误**：只使用简单的格式说明，期望模型总能生成正确格式。
✅ **正确**：结合多种策略：清晰的指令 + 示例 + 验证 + 修复机制。

### 陷阱2：忽视边界情况
❌ **错误**：只考虑正常情况，不处理空值、特殊字符、极限值。
✅ **正确**：明确指定边界情况的处理方式。

### 陷阱3：Schema过于复杂
❌ **错误**：一次性要求生成极其复杂的嵌套结构。
✅ **正确**：分解为多个步骤，逐步构建复杂结构。

### 陷阱4：格式混淆
❌ **错误**：在prompt中混用不同的格式示例（如JSON示例中包含Python语法）。
✅ **正确**：保持示例格式的一致性。

### 陷阱5：验证不充分
❌ **错误**：只检查JSON是否可解析，不验证数据的语义正确性。
✅ **正确**：实施多层验证：语法→结构→类型→语义。

## 最佳实践检查清单

### 设计阶段
- [ ] 明确定义输出格式要求
- [ ] 提供清晰、正确的格式示例
- [ ] 指定所有字段的类型和约束
- [ ] 考虑并处理边界情况
- [ ] 设计错误处理策略

### 实现阶段
- [ ] 使用增量构建降低复杂度
- [ ] 实施多层验证机制
- [ ] 准备格式修复逻辑
- [ ] 优化prompt以提高成功率
- [ ] 记录并分析失败案例

### 验证阶段
- [ ] 测试各种输入场景
- [ ] 验证格式正确性
- [ ] 检查数据完整性
- [ ] 确认性能指标
- [ ] 评估错误恢复能力

### 优化阶段
- [ ] 分析常见错误模式
- [ ] 优化prompt措辞
- [ ] 简化复杂结构
- [ ] 提升生成效率
- [ ] 建立质量监控机制