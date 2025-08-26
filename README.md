# PaLM + RLHF with Strictness Enhancement

<img src="./chatgpt.png" width="450px"></img>

A comprehensive implementation of RLHF (Reinforcement Learning with Human Feedback) on top of the PaLM architecture, enhanced with strictness analysis capabilities for training models to give more rational, direct, and critical responses.

## 🚀 Features

### Core RLHF Functionality
- **PaLM Architecture**: Full implementation of the PaLM transformer model
- **Reward Modeling**: Trainable reward models with configurable output formats
- **PPO Training**: Complete PPO implementation for RLHF training
- **LoRA Support**: Parameter-efficient fine-tuning with LoRA
- **Flash Attention**: Optimized attention mechanism for better performance

### Strictness Enhancement
- **Strictness Analyzer**: Automatic analysis of response strictness and rationality
- **Enhanced Reward Model**: Integration of strictness scoring into reward calculation
- **Configurable Training**: Adjustable strictness weights and training parameters
- **Multi-dimensional Evaluation**: Assessment across directness, objectivity, critical thinking, and logical reasoning

## 📦 Installation

```bash
pip install palm-rlhf-pytorch
```

For development installation:
```bash
git clone https://github.com/your-repo/palm-rlhf-pytorch.git
cd palm-rlhf-pytorch
pip install -e .
```

## 🎯 Quick Start

### 1. Basic PaLM Training

```python
import torch
from palm_rlhf_pytorch import PaLM

# Initialize PaLM model
palm = PaLM(
    num_tokens=20000,
    dim=512,
    depth=12,
    flash_attn=True
).cuda()

# Training loop
seq = torch.randint(0, 20000, (1, 2048)).cuda()
loss = palm(seq, return_loss=True)
loss.backward()

# Generate sequences
generated = palm.generate(2048)  # (1, 2048)
```

### 2. Reward Model Training

```python
from palm_rlhf_pytorch import RewardModel

# Create reward model
reward_model = RewardModel(
    palm,
    num_binned_output=5,  # 1-5 rating scale
    strictness_weight=0.3,  # Enable strictness analysis
    enable_strictness_analysis=True
).cuda()

# Training data
seq = torch.randint(0, 20000, (1, 1024)).cuda()
prompt_mask = torch.zeros(1, 1024).bool().cuda()
labels = torch.randint(0, 5, (1,)).cuda()

# Train reward model
loss = reward_model(seq, prompt_mask=prompt_mask, labels=labels)
loss.backward()
```

### 3. RLHF Training with Strictness

```python
from palm_rlhf_pytorch import RLHFTrainer

# Load pretrained models
palm.load('./path/to/pretrained/palm.pt')
reward_model.load('./path/to/pretrained/reward_model.pt')

# Prepare prompts
prompts = torch.randint(0, 256, (50000, 512)).cuda()

# Create trainer with strictness enhancement
trainer = RLHFTrainer(
    palm=palm,
    reward_model=reward_model,
    prompt_token_ids=prompts,
    strictness_training=True,
    strictness_weight=0.3
)

# Train with RLHF
trainer.train(num_episodes=50000)

# Generate responses
answer = trainer.generate(2048, prompt=prompts[0], num_samples=10)
```

## 🔧 Strictness Features

### Strictness Analyzer

The `StrictnessAnalyzer` automatically evaluates text based on:

- **Polite Vocabulary**: Reduces scores for expressions like "thank you", "sorry"
- **Encouraging Vocabulary**: Reduces scores for expressions like "keep going", "believe"
- **Strict Vocabulary**: Increases scores for expressions like "error", "incorrect", "problem"
- **Rational Analysis**: Increases scores for expressions like "analysis", "logic", "reasoning"
- **Sentence Structure**: Direct statements add points, questions subtract points

### Usage Example

```python
from palm_rlhf_pytorch.reward import StrictnessAnalyzer

analyzer = StrictnessAnalyzer()

# Analyze strictness
text = "This theory has serious problems. Main defects include: 1. Lack of empirical support; 2. Incomplete logical reasoning."
score = analyzer.analyze_strictness(text)
print(f"Strictness score: {score:.3f}")  # High score for strict response

text = "Thank you for your question! Your code might have some areas that can be optimized."
score = analyzer.analyze_strictness(text)
print(f"Strictness score: {score:.3f}")  # Low score for polite response
```

### Configuration

```python
# In strict_training_config.py
STRICT_TRAINING_CONFIG = {
    "strictness_weight": 0.4,      # Control strictness influence
    "enable_strictness_analysis": True,
    "actor_lr": 1e-4,
    "critic_lr": 1e-4,
    "eps_clip": 0.15,
    "temperature": 0.8,
    "num_episodes": 100000,
}
```

## 📊 Evaluation Criteria

The strictness model evaluates responses across four dimensions:

1. **Directness (30%)**: Whether the answer is direct and clear
2. **Objectivity (25%)**: Whether the analysis is objective and unbiased
3. **Critical Thinking (25%)**: Whether critical thinking is applied
4. **Logical Reasoning (20%)**: Whether logical reasoning is rigorous

## 🎯 Use Cases

### Academic and Research
- Critical analysis of theories and methodologies
- Objective evaluation of research findings
- Logical reasoning and argumentation

### Code Review
- Direct identification of code issues
- Technical criticism and improvement suggestions
- Security vulnerability assessment

### Business Analysis
- Risk assessment and critical evaluation
- Objective analysis of business strategies
- Logical evaluation of investment decisions

### Quality Assurance
- Critical evaluation of product quality
- Objective assessment of performance
- Systematic problem identification

## 📁 Project Structure

```
palm_rlhf_pytorch/
├── __init__.py
├── attention.py          # Attention mechanisms
├── grpo.py              # GRPO implementation
├── implicit_process_reward.py  # Implicit process rewards
├── lora.py              # LoRA implementation
├── palm.py              # PaLM architecture
├── ppo.py               # PPO training
├── reward.py            # Reward model with strictness
└── utils.py             # Utility functions

# Configuration and Training
strict_training_config.py    # Strictness training configuration
train_strict_model.py        # Strictness model training script
use_strict_model.py          # Model usage examples
simple_test.py              # Simplified testing

# Documentation
STRICT_MODEL_README.md       # Detailed strictness model documentation
MODIFICATION_SUMMARY.md      # Summary of modifications
```

## 🔬 Advanced Usage

### Custom Strictness Training

```python
from strict_training_config import STRICT_TRAINING_CONFIG
from train_strict_model import train_strict_model

# Customize configuration
STRICT_TRAINING_CONFIG["strictness_weight"] = 0.5
STRICT_TRAINING_CONFIG["num_episodes"] = 50000

# Train with custom parameters
train_strict_model(
    palm=palm,
    reward_model=reward_model,
    prompts=training_prompts,
    tokenizer=tokenizer,
    device="cuda"
)
```

### Model Interface

```python
from use_strict_model import StrictModelInterface

# Load trained model
model = StrictModelInterface("./strict_model_checkpoint.pt")

# Generate strict response
response = model.generate_strict_response("Analyze this code for problems")

# Evaluate strictness
scores = model.evaluate_strictness(response)
print(f"Directness: {scores['directness']:.2f}")
print(f"Objectivity: {scores['objectivity']:.2f}")
print(f"Critical Thinking: {scores['critical_thinking']:.2f}")
print(f"Logical Reasoning: {scores['logical_reasoning']:.2f}")
```

## 🧪 Testing

Run the comprehensive test suite:

```bash
# Test strictness analyzer
python simple_test.py

# Test full training pipeline
python train_strict_model.py

# Test model usage
python use_strict_model.py
```

## 📈 Performance

The strictness enhancement provides:

- **Improved Critical Analysis**: Models trained with strictness features show better critical thinking
- **More Direct Responses**: Reduced polite flattery and encouragement
- **Enhanced Objectivity**: More objective and fact-based responses
- **Better Problem Identification**: Improved ability to identify and point out issues

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

### Areas for Contribution

- New strictness vocabulary and expressions
- Improved evaluation algorithms
- Additional training data and prompts
- Performance optimizations
- Documentation improvements

## 📚 References

### Original RLHF Paper
```bibtex
@article{Stiennon2020LearningTS,
    title={Learning to summarize from human feedback},
    author={Nisan Stiennon and Long Ouyang and Jeff Wu and Daniel M. Ziegler and Ryan J. Lowe and Chelsea Voss and Alec Radford and Dario Amodei and Paul Christiano},
    journal={ArXiv},
    year={2020},
    volume={abs/2009.01325}
}
```

### PaLM Architecture
```bibtex
@inproceedings{Chowdhery2022PaLMSL,
    title={PaLM: Scaling Language Modeling with Pathways},
    author={Aakanksha Chowdhery and Sharan Narang and Jacob Devlin and Maarten Bosma and Gaurav Mishra and Adam Roberts and Paul Barham and Hyung Won Chung and Charles Sutton and Sebastian Gehrmann and Parker Schuh and Kensen Shi and Sasha Tsvyashchenko and Joshua Maynez and Abhishek Rao and Parker Barnes and Yi Tay and Noam M. Shazeer and Vinodkumar Prabhakaran and Emily Reif and Nan Du and Benton C. Hutchinson and Reiner Pope and James Bradbury and Jacob Austin and Michael Isard and Guy Gur-Ari and Pengcheng Yin and Toju Duke and Anselm Levskaya and Sanjay Ghemawat and Sunipa Dev and Henryk Michalewski and Xavier Garc{\'i}a and Vedant Misra and Kevin Robinson and Liam Fedus and Denny Zhou and Daphne Ippolito and David Luan and Hyeontaek Lim and Barret Zoph and Alexander Spiridonov and Ryan Sepassi and David Dohan and Shivani Agrawal and Mark Omernick and Andrew M. Dai and Thanumalayan Sankaranarayana Pillai and Marie Pellat and Aitor Lewkowycz and Erica Oliveira Moreira and Rewon Child and Oleksandr Polozov and Katherine Lee and Zongwei Zhou and Xuezhi Wang and Brennan Saeta and Mark Diaz and Orhan Firat and Michele Catasta and Jason Wei and Kathleen S. Meier-Hellstern and Douglas Eck and Jeff Dean and Slav Petrov and Noah Fiedel},
    year={2022}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Stability.ai** for sponsorship of cutting-edge AI research
- **Hugging Face** and **CarperAI** for RLHF documentation and accelerate library
- **Flash Attention** contributors for optimized attention mechanisms
- **LoRA** authors for parameter-efficient fine-tuning
- **PPO** community for reinforcement learning advancements

## 📞 Support

- **Issues**: Report bugs and request features on GitHub
- **Discussions**: Join community discussions for questions and ideas
- **Documentation**: Check the detailed documentation in `STRICT_MODEL_README.md`

---

*This project extends the original PaLM+RLHF implementation with advanced strictness analysis capabilities for training more rational and critical AI models.*
