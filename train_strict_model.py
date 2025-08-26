#!/usr/bin/env python3
"""
Strictness model training script
Train models to give more strict, rational, and direct answers
"""

import torch
import numpy as np
from pathlib import Path
import random
from typing import List, Dict, Any

from palm_rlhf_pytorch import PaLM, RewardModel, RLHFTrainer
from strict_training_config import (
    STRICT_TRAINING_PROMPTS,
    STRICT_TRAINING_CONFIG,
    STRICT_RESPONSE_EXAMPLES,
)


# Simple tokenizer implementation (should use real tokenizer in actual use)
class SimpleTokenizer:
    def __init__(self, vocab_size=256):
        self.vocab_size = vocab_size
        self.char_to_id = {chr(i): i for i in range(32, 127)}
        self.id_to_char = {i: chr(i) for i in range(32, 127)}
        # 添加一些特殊token
        self.char_to_id["<PAD>"] = 0
        self.char_to_id["<UNK>"] = 1
        self.char_to_id["<BOS>"] = 2
        self.char_to_id["<EOS>"] = 3
        self.id_to_char[0] = "<PAD>"
        self.id_to_char[1] = "<UNK>"
        self.id_to_char[2] = "<BOS>"
        self.id_to_char[3] = "<EOS>"

    def encode(self, text: str) -> List[int]:
        """Encode text to token ids"""
        tokens = [self.char_to_id.get(c, self.char_to_id["<UNK>"]) for c in text]
        return tokens

    def decode(self, token_ids: List[int]) -> str:
        """Decode token ids to text"""
        return "".join([self.id_to_char.get(tid, "<UNK>") for tid in token_ids])

    def __call__(self, texts: List[str]) -> torch.Tensor:
        """Batch encode text"""
        max_len = max(len(text) for text in texts)
        encoded = []
        for text in texts:
            tokens = self.encode(text)
            # Pad to maximum length
            tokens = tokens + [self.char_to_id["<PAD>"]] * (max_len - len(tokens))
            encoded.append(tokens)
        return torch.tensor(encoded, dtype=torch.long)


def create_strict_training_data() -> List[str]:
    """Create strictness training data"""
    training_data = []

    # Add basic prompts
    training_data.extend(STRICT_TRAINING_PROMPTS)

    # Add prompts with specific content
    specific_prompts = [
        "Please analyze the problems with this theory: Quantum entanglement theory suggests particles can instantly affect each other, which violates the speed of light limit in relativity.",
        "What are the problems with this code?\n```python\ndef process_data(data):\n    for item in data:\n        print(item)\n        return item\n```",
        "What are the risks in this business plan? We plan to capture 50% market share in 3 months.",
        "Please identify the defects in this algorithm: Using bubble sort to process 1 million data points.",
        "What are the issues with this decision? We decided to invest all funds in an untested new technology.",
        "Please analyze the problems with this theory: The flat earth theory claims the earth is a disk floating in space.",
        "What are the problems with this code?\n```python\ndef calculate_average(numbers):\n    return sum(numbers) / len(numbers)\n```",
        "What are the risks in this business plan? We plan to achieve 100% market share in 6 months.",
        "Please identify the defects in this algorithm: Using linear search for finding items in a sorted list of 1 million elements.",
        "What are the issues with this decision? We decided to launch the product without any testing.",
    ]

    training_data.extend(specific_prompts)

    return training_data


def setup_models(device: str = "cuda") -> tuple:
    """Setup models"""
    # Create PaLM model
    palm = PaLM(num_tokens=256, dim=512, depth=8, flash_attn=True).to(device)

    # Create reward model with strictness analysis enabled
    reward_model = RewardModel(
        palm=palm,
        dropout=0.1,
        num_binned_output=5,  # 1-5 rating
        use_lora=True,
        lora_r=8,
        strictness_weight=STRICT_TRAINING_CONFIG["strictness_weight"],
        enable_strictness_analysis=STRICT_TRAINING_CONFIG["enable_strictness_analysis"],
    ).to(device)

    return palm, reward_model


def train_strict_model(
    palm: PaLM,
    reward_model: RewardModel,
    prompts: List[str],
    tokenizer: SimpleTokenizer,
    device: str = "cuda",
    save_path: str = "./strict_model_checkpoint.pt",
):
    """Train strictness model"""

    # Convert prompts to token ids
    prompt_token_ids = tokenizer(prompts)

    # Create RLHF trainer
    trainer = RLHFTrainer(
        prompt_token_ids=prompt_token_ids,
        tokenizer=tokenizer,
        palm=palm,
        reward_model=reward_model,
        actor_lr=STRICT_TRAINING_CONFIG["actor_lr"],
        critic_lr=STRICT_TRAINING_CONFIG["critic_lr"],
        eps_clip=STRICT_TRAINING_CONFIG["eps_clip"],
        value_clip=STRICT_TRAINING_CONFIG["value_clip"],
        beta_s=STRICT_TRAINING_CONFIG["beta_s"],
        kl_div_loss_weight=STRICT_TRAINING_CONFIG["kl_div_loss_weight"],
        strictness_training=True,
        strictness_weight=STRICT_TRAINING_CONFIG["strictness_weight"],
    )

    print("Starting strictness model training...")
    print(f"Training parameters: {STRICT_TRAINING_CONFIG}")

    # Start training
    trainer.train(
        num_episodes=STRICT_TRAINING_CONFIG["num_episodes"],
        max_timesteps=STRICT_TRAINING_CONFIG["max_timesteps"],
        update_timesteps=STRICT_TRAINING_CONFIG["update_timesteps"],
        max_batch_size=STRICT_TRAINING_CONFIG["minibatch_size"],
        max_seq_len=STRICT_TRAINING_CONFIG["max_seq_len"],
        temperature=STRICT_TRAINING_CONFIG["temperature"],
    )

    # Save model
    trainer.save(save_path)
    print(f"Model saved to: {save_path}")


def test_strict_model(
    trainer: RLHFTrainer,
    test_prompts: List[str],
    tokenizer: SimpleTokenizer,
    num_samples: int = 3,
):
    """Test strictness model"""
    print("\n=== Strictness Model Testing ===")

    for i, prompt in enumerate(test_prompts):
        print(f"\nTest {i + 1}: {prompt}")

        # Encode prompt
        prompt_tokens = torch.tensor(tokenizer.encode(prompt), dtype=torch.long)

        # Generate response
        response = trainer.generate(
            max_seq_len=512, prompt=prompt_tokens, num_samples=num_samples
        )

        # Decode response
        response_text = tokenizer.decode(response.tolist())
        print(f"Response: {response_text}")
        print("-" * 50)


def main():
    """Main function"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Create tokenizer
    tokenizer = SimpleTokenizer()

    # Create training data
    training_prompts = create_strict_training_data()
    print(f"Created {len(training_prompts)} training prompts")

    # Setup models
    palm, reward_model = setup_models(device)
    print("Model setup completed")

    # Train model
    train_strict_model(
        palm=palm,
        reward_model=reward_model,
        prompts=training_prompts,
        tokenizer=tokenizer,
        device=device,
    )

    # Create trainer for testing
    prompt_token_ids = tokenizer(training_prompts)
    trainer = RLHFTrainer(
        prompt_token_ids=prompt_token_ids,
        tokenizer=tokenizer,
        palm=palm,
        reward_model=reward_model,
        strictness_training=True,
        strictness_weight=STRICT_TRAINING_CONFIG["strictness_weight"],
    )

    # Load trained model
    trainer.load("./strict_model_checkpoint.pt")

    # Test model
    test_prompts = [
        "Please analyze the problems with this theory: The earth is flat.",
        "What are the problems with this code?\n```python\ndef get_user_input():\n    return input('Enter password: ')\n```",
        "What are the risks in this business decision? We decided to invest all funds in Bitcoin.",
        "Please analyze the problems with this statement: Vaccines cause autism.",
        "What are the issues with this code?\n```python\ndef divide(a, b):\n    return a / b\n```",
    ]

    test_strict_model(trainer, test_prompts, tokenizer)


if __name__ == "__main__":
    main()
