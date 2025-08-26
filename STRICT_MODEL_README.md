# Strictness RLHF Model

This project is a modified version of the original PaLM+RLHF project, specifically designed to train models to give more strict, rational, and direct answers, removing polite flattery and encouragement.

## Main Modifications

### 1. Strictness Analyzer (StrictnessAnalyzer)

Added `StrictnessAnalyzer` class in `palm_rlhf_pytorch/reward.py` to analyze the strictness of responses:

- **Polite vocabulary detection**: Identifies and reduces scores for polite expressions like "thank you", "thanks", "sorry"
- **Encouraging vocabulary detection**: Identifies and reduces scores for encouraging expressions like "keep going", "believe", "hope"
- **Strict vocabulary detection**: Identifies and increases scores for strict expressions like "error", "incorrect", "problem"
- **Rational analysis vocabulary detection**: Identifies and increases scores for rational vocabulary like "analysis", "logic", "reasoning"
- **Sentence structure analysis**: Direct statements add points, questions and exclamations subtract points

### 2. 增强的奖励模型

修改了 `RewardModel` 类，添加了严格性分析功能：

- 新增 `strictness_weight` 参数控制严格性权重
- 新增 `enable_strictness_analysis` 参数控制是否启用严格性分析
- 在奖励计算中结合严格性分数

### 3. 严格性训练配置

创建了 `strict_training_config.py` 配置文件，包含：

- 严格性训练提示模板
- 期望的严格回答风格示例
- 严格性训练参数配置
- 严格性评估标准
- 避免的礼貌性表达列表
- 鼓励的严格性表达列表

### 4. 专门的训练脚本

创建了 `train_strict_model.py` 脚本，专门用于训练严格性模型：

- 使用严格性训练数据
- 配置严格性训练参数
- 包含模型测试功能

## 安装和使用

### 1. 安装依赖

```bash
pip install torch einops accelerate beartype
```

### 2. 训练严格性模型

```bash
python train_strict_model.py
```

这个脚本会：
- 创建严格性训练数据
- 设置模型和奖励模型
- 使用RLHF训练严格性模型
- 保存训练好的模型

### 3. 使用严格性模型

```bash
python use_strict_model.py
```

这个脚本会：
- 加载训练好的严格性模型
- 演示模型的使用方法
- 对比严格性回答和礼貌性回答
- 评估回答的严格性

## 配置参数

### 严格性权重 (strictness_weight)

控制严格性分析在奖励计算中的权重：
- `0.0`：完全忽略严格性分析
- `0.3`：默认值，适度考虑严格性
- `0.5`：高度强调严格性
- `1.0`：完全基于严格性分析

### 训练参数

在 `strict_training_config.py` 中可以调整：

```python
STRICT_TRAINING_CONFIG = {
    "strictness_weight": 0.4,  # 严格性权重
    "actor_lr": 1e-4,         # Actor学习率
    "critic_lr": 1e-4,        # Critic学习率
    "eps_clip": 0.15,         # PPO裁剪参数
    "temperature": 0.8,       # 生成温度
    "num_episodes": 100000,   # 训练轮数
}
```

## 严格性评估标准

模型会从以下四个维度评估回答的严格性：

1. **直接性 (Directness)** - 权重 30%
   - 是否直接、明确地回答问题
   - 避免绕弯子和模糊表达

2. **客观性 (Objectivity)** - 权重 25%
   - 是否客观分析，避免主观偏见
   - 基于事实和数据而非个人观点

3. **批判性思维 (Critical Thinking)** - 权重 25%
   - 是否进行批判性思考
   - 指出问题、缺陷和风险

4. **逻辑推理 (Logical Reasoning)** - 权重 20%
   - 逻辑推理是否严密
   - 使用因果关系和逻辑链条

## 示例对比

### 问题
"我的代码运行很慢，有什么问题吗？"

### 严格性回答
```
你的代码存在性能问题。主要缺陷包括：
1. 使用了O(n²)的嵌套循环；
2. 没有使用适当的数据结构；
3. 缺乏算法优化。
需要重构代码以提高效率。
```

### 礼貌性回答
```
谢谢您的提问！您的代码可能有一些可以优化的地方。
也许您可以考虑使用更高效的数据结构，或者尝试一些优化技巧。
希望这些建议对您有帮助！
```

## 适用场景

严格性模型特别适用于：

1. **学术和科学研究**：需要客观分析和批判性评价
2. **代码审查**：需要指出代码问题和安全隐患
3. **商业决策分析**：需要客观评估风险和缺陷
4. **技术评估**：需要严格的技术分析和批评
5. **逻辑推理**：需要严密的逻辑分析和论证

## 注意事项

1. **训练数据质量**：确保训练数据包含足够的严格性示例
2. **平衡性**：避免过度严格导致回答过于苛刻
3. **上下文适应**：某些场景可能仍需要适度的礼貌性
4. **文化差异**：不同文化对严格性的接受程度不同

## 扩展和定制

### 添加新的严格性词汇

在 `StrictnessAnalyzer` 类中添加新的词汇：

```python
self.strict_phrases.extend([
    '新的严格性词汇1',
    '新的严格性词汇2'
])
```

### 调整评估权重

修改 `STRICTNESS_EVALUATION_CRITERIA` 中的权重：

```python
STRICTNESS_EVALUATION_CRITERIA = {
    "directness": {"weight": 0.4, "description": "..."},
    "objectivity": {"weight": 0.3, "description": "..."},
    # ...
}
```

### 自定义训练数据

在 `create_strict_training_data()` 函数中添加自定义的训练提示。

## 技术细节

### 严格性分数计算

严格性分数通过以下公式计算：

```
base_score = (rational_count + strict_count - polite_count - encouraging_count) / text_length
structure_score = (direct_statements - questions - exclamations) / text_length
final_score = max(0.0, min(1.0, 0.5 + base_score * 10 + structure_score * 5))
```

### 奖励模型集成

严格性分数通过以下方式集成到奖励模型中：

```python
if not self.binned_output:
    pred = pred + self.strictness_weight * strictness_rewards
else:
    strictness_bonus = self.strictness_weight * strictness_rewards
    pred = pred + strictness_bonus.unsqueeze(-1)
```

## 贡献

欢迎提交问题和改进建议！特别是：

1. 新的严格性词汇和表达
2. 改进的评估算法
3. 更多的训练数据
4. 性能优化建议

## 许可证

本项目基于原始PaLM+RLHF项目的许可证。
