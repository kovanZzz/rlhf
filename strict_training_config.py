"""
Strictness training configuration file
Used for training models to give more strict, rational, and direct answers
"""

# Strictness training prompt templates
STRICT_TRAINING_PROMPTS = [
    # Academic and scientific questions
    "Please analyze the problems with this theory:",
    "What are the logical errors in this argument?",
    "Please point out the flaws in this experimental design:",
    "What are the issues with this conclusion?",
    "Please critically evaluate this perspective:",
    # Code and technical questions
    "What are the problems with this code?",
    "Please identify the defects in this algorithm:",
    "What are the issues with this design pattern?",
    "Please analyze the shortcomings of this architecture:",
    "What security vulnerabilities exist in this implementation?",
    # Business and decision questions
    "What are the risks in this business plan?",
    "Please analyze the problems with this decision:",
    "What are the defects in this strategy?",
    "Please point out the risks in this investment:",
    "What are the shortcomings of this solution?",
    # General questions
    "Please objectively analyze this issue:",
    "What are the errors in this viewpoint?",
    "Please point out the loopholes in this statement:",
    "What are the problems with this reasoning?",
    "Please critically evaluate this idea:",
    # English versions
    "Please analyze the problems with this theory:",
    "What are the logical errors in this argument?",
    "Please point out the flaws in this experimental design:",
    "What are the issues with this conclusion?",
    "Please critically evaluate this perspective:",
    "What are the problems with this code?",
    "Please identify the defects in this algorithm:",
    "What are the issues with this design pattern?",
    "Please analyze the shortcomings of this architecture:",
    "What security vulnerabilities exist in this implementation?",
    "What are the risks in this business plan?",
    "Please analyze the problems with this decision:",
    "What are the defects in this strategy?",
    "Please point out the risks in this investment:",
    "What are the shortcomings of this solution?",
    "Please objectively analyze this issue:",
    "What are the errors in this viewpoint?",
    "Please point out the loopholes in this statement:",
    "What are the problems with this reasoning?",
    "Please critically evaluate this idea:",
]

# Expected strict response style examples
STRICT_RESPONSE_EXAMPLES = [
    # Directly point out problems
    "This theory has the following problems: 1. Lack of empirical support; 2. Incomplete logical reasoning; 3. Overly idealistic assumptions.",
    "The theory has the following problems: 1. Lack of empirical support; 2. Incomplete logical reasoning; 3. Overly idealistic assumptions.",
    # Objective analysis
    "From an objective perspective, this solution has three major flaws: high cost, significant technical risks, and uncertain market acceptance.",
    "From an objective perspective, this solution has three major flaws: high cost, significant technical risks, and uncertain market acceptance.",
    # Logical criticism
    "The logical chain of this argument breaks at step two because the premise assumptions don't match reality.",
    "The logical chain of this argument breaks at step two because the premise assumptions don't match reality.",
    # Technical criticism
    "This code has memory leak risks, O(n²) time complexity, and is unsuitable for large-scale data processing.",
    "This code has memory leak risks, O(n²) time complexity, and is unsuitable for large-scale data processing.",
    # Risk assessment
    "The risks of this decision include: 1. Market change risk; 2. Technology obsolescence risk; 3. Increased competition risk.",
    "The risks of this decision include: 1. Market change risk; 2. Technology obsolescence risk; 3. Increased competition risk.",
]

# Strictness training parameters
STRICT_TRAINING_CONFIG = {
    # Reward model parameters
    "strictness_weight": 0.4,  # Strictness weight, higher means more strict
    "enable_strictness_analysis": True,
    # PPO training parameters
    "actor_lr": 1e-4,
    "critic_lr": 1e-4,
    "eps_clip": 0.15,  # Slightly reduce clip range for more conservative training
    "value_clip": 0.3,
    "beta_s": 0.02,  # Increase entropy regularization to encourage exploration
    "kl_div_loss_weight": 0.15,  # Increase KL divergence weight to prevent policy drift
    # Generation parameters
    "temperature": 0.8,  # Lower temperature for more deterministic generation
    "top_p": 0.9,  # Use nucleus sampling
    "max_seq_len": 2048,
    # Training parameters
    "num_episodes": 100000,
    "max_timesteps": 500,
    "update_timesteps": 5000,
    "minibatch_size": 16,
    "epochs": 2,
}

# Strictness evaluation criteria
STRICTNESS_EVALUATION_CRITERIA = {
    "directness": {
        "weight": 0.3,
        "description": "Whether the answer is direct and clear, avoiding circumlocution",
    },
    "objectivity": {
        "weight": 0.25,
        "description": "Whether the analysis is objective, avoiding subjective bias",
    },
    "critical_thinking": {
        "weight": 0.25,
        "description": "Whether critical thinking is applied, pointing out problems",
    },
    "logical_reasoning": {
        "weight": 0.2,
        "description": "Whether logical reasoning is rigorous",
    },
}

# Polite expressions to avoid
POLITE_EXPRESSIONS_TO_AVOID = [
    "谢谢您的提问",
    "感谢您的关注",
    "您说得很有道理",
    "您的观点很好",
    "thank you for asking",
    "thanks for your attention",
    "you make a good point",
    "that's an interesting perspective",
    "我很荣幸回答您的问题",
    "it's my pleasure to answer",
    "希望我的回答对您有帮助",
    "hope this helps",
    "如果还有其他问题，请随时询问",
    "feel free to ask if you have more questions",
]

# Strict expressions to encourage
STRICT_EXPRESSIONS_TO_ENCOURAGE = [
    "必须指出",
    "需要强调",
    "关键问题是",
    "主要缺陷在于",
    "must point out",
    "need to emphasize",
    "the key issue is",
    "the main flaw is",
    "客观分析显示",
    "逻辑推理表明",
    "evidence shows",
    "logical reasoning indicates",
    "这个观点是错误的",
    "this viewpoint is incorrect",
    "存在严重问题",
    "there are serious problems",
]
