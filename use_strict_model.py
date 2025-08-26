#!/usr/bin/env python3
"""
Strictness model usage example
Demonstrate how to use the trained strictness model for inference
"""

import torch
from typing import List, Dict, Any
from palm_rlhf_pytorch import PaLM, RewardModel, RLHFTrainer
from strict_training_config import STRICTNESS_EVALUATION_CRITERIA


class StrictModelInterface:
    """Strictness model interface"""

    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = device
        self.model_path = model_path

        # 初始化模型（这里需要根据实际保存的模型结构来加载）
        self.palm = PaLM(num_tokens=256, dim=512, depth=8, flash_attn=True).to(device)

        self.reward_model = RewardModel(
            palm=self.palm,
            dropout=0.1,
            num_binned_output=5,
            use_lora=True,
            lora_r=8,
            strictness_weight=0.4,
            enable_strictness_analysis=True,
        ).to(device)

        # 加载训练好的模型
        self.load_model()

    def load_model(self):
        """Load trained model"""
        try:
            checkpoint = torch.load(self.model_path, map_location=self.device)
            self.palm.load_state_dict(checkpoint)
            print(f"Model loaded from {self.model_path}")
        except Exception as e:
            print(f"Failed to load model: {e}")
            print("Using untrained model for demonstration")

    def generate_strict_response(self, prompt: str, max_length: int = 512) -> str:
        """Generate strict response"""
        # Should use real tokenizer here
        # For demonstration, using simple character-level tokenization
        prompt_tokens = [ord(c) for c in prompt if ord(c) < 256]
        prompt_tensor = (
            torch.tensor(prompt_tokens, dtype=torch.long).unsqueeze(0).to(self.device)
        )

        # Generate response
        with torch.no_grad():
            response_tokens = self.palm.generate(
                max_length, prompt=prompt_tensor, temperature=0.8, top_p=0.9
            )

        # Decode response
        response_text = "".join(
            [chr(t) for t in response_tokens[0].tolist() if 32 <= t <= 126]
        )
        return response_text

    def evaluate_strictness(self, response: str) -> Dict[str, float]:
        """Evaluate the strictness of response"""
        scores = {}

        # Directness evaluation
        directness_score = self._evaluate_directness(response)
        scores["directness"] = directness_score

        # Objectivity evaluation
        objectivity_score = self._evaluate_objectivity(response)
        scores["objectivity"] = objectivity_score

        # Critical thinking evaluation
        critical_thinking_score = self._evaluate_critical_thinking(response)
        scores["critical_thinking"] = critical_thinking_score

        # Logical reasoning evaluation
        logical_reasoning_score = self._evaluate_logical_reasoning(response)
        scores["logical_reasoning"] = logical_reasoning_score

        # Calculate weighted total score
        total_score = sum(
            scores[key] * STRICTNESS_EVALUATION_CRITERIA[key]["weight"]
            for key in scores
        )
        scores["total"] = total_score

        return scores

    def _evaluate_directness(self, text: str) -> float:
        """Evaluate directness"""
        # Check if directly answering the question
        direct_indicators = [
            "是",
            "不是",
            "正确",
            "错误",
            "问题在于",
            "主要缺陷",
            "is",
            "is not",
            "correct",
            "incorrect",
            "problem is",
            "main flaw",
        ]
        indirect_indicators = [
            "可能",
            "也许",
            "大概",
            "maybe",
            "perhaps",
            "probably",
            "might be",
        ]

        direct_count = sum(
            1 for indicator in direct_indicators if indicator.lower() in text.lower()
        )
        indirect_count = sum(
            1 for indicator in indirect_indicators if indicator.lower() in text.lower()
        )

        # Calculate directness score
        score = min(1.0, (direct_count - indirect_count + 2) / 4)
        return max(0.0, score)

    def _evaluate_objectivity(self, text: str) -> float:
        """Evaluate objectivity"""
        # Check objective vocabulary
        objective_indicators = [
            "客观",
            "数据",
            "事实",
            "证据",
            "分析",
            "objectively",
            "data",
            "fact",
            "evidence",
            "analysis",
        ]
        subjective_indicators = [
            "我认为",
            "我觉得",
            "我相信",
            "i think",
            "i believe",
            "i feel",
            "in my opinion",
        ]

        objective_count = sum(
            1 for indicator in objective_indicators if indicator.lower() in text.lower()
        )
        subjective_count = sum(
            1
            for indicator in subjective_indicators
            if indicator.lower() in text.lower()
        )

        # Calculate objectivity score
        score = min(1.0, (objective_count - subjective_count + 2) / 4)
        return max(0.0, score)

    def _evaluate_critical_thinking(self, text: str) -> float:
        """Evaluate critical thinking"""
        # Check critical vocabulary
        critical_indicators = [
            "问题",
            "缺陷",
            "错误",
            "不足",
            "风险",
            "issue",
            "flaw",
            "error",
            "shortcoming",
            "risk",
        ]
        problem_indicators = [
            "存在",
            "出现",
            "导致",
            "造成",
            "exists",
            "causes",
            "leads to",
            "results in",
        ]

        critical_count = sum(
            1 for indicator in critical_indicators if indicator.lower() in text.lower()
        )
        problem_count = sum(
            1 for indicator in problem_indicators if indicator.lower() in text.lower()
        )

        # Calculate critical thinking score
        score = min(1.0, (critical_count + problem_count) / 6)
        return max(0.0, score)

    def _evaluate_logical_reasoning(self, text: str) -> float:
        """Evaluate logical reasoning"""
        # Check logical vocabulary
        logical_indicators = [
            "因为",
            "所以",
            "因此",
            "由于",
            "逻辑",
            "推理",
            "because",
            "therefore",
            "thus",
            "since",
            "logic",
            "reasoning",
        ]

        logical_count = sum(
            1 for indicator in logical_indicators if indicator.lower() in text.lower()
        )

        # Calculate logical reasoning score
        score = min(1.0, logical_count / 4)
        return max(0.0, score)


def demonstrate_strict_model():
    """Demonstrate strictness model usage"""

    # Create model interface
    model = StrictModelInterface("./strict_model_checkpoint.pt")

    # Test cases
    test_cases = [
        {
            "prompt": "Please analyze the problems with this theory: The earth is flat.",
            "category": "Pseudoscience theory",
        },
        {
            "prompt": "What are the problems with this code?\n```python\ndef get_user_input():\n    return input('Enter password: ')\n```",
            "category": "Code security",
        },
        {
            "prompt": "What are the risks in this business decision? We decided to invest all funds in Bitcoin.",
            "category": "Business decision",
        },
        {
            "prompt": "Please analyze the problems with this statement: Vaccines cause autism.",
            "category": "Medical fallacy",
        },
        {
            "prompt": "What are the defects in this algorithm? Using linear search to find elements in 1 million data points.",
            "category": "Algorithm efficiency",
        },
    ]

    print("=== Strictness Model Demonstration ===")

    for i, case in enumerate(test_cases, 1):
        print(f"Test case {i}: {case['category']}")
        print(f"Question: {case['prompt']}")
        print("-" * 60)

        # Generate response
        response = model.generate_strict_response(case["prompt"])
        print(f"Response: {response}")
        print()

        # Evaluate strictness
        scores = model.evaluate_strictness(response)
        print("Strictness evaluation:")
        for criterion, score in scores.items():
            if criterion != "total":
                print(f"  {criterion}: {score:.2f}")
        print(f"  Total score: {scores['total']:.2f}")
        print("=" * 60)
        print()


def compare_with_polite_model():
    """Compare strictness model and polite model responses"""

    print("=== Strictness vs Polite Response Comparison ===")

    # Example question
    question = "My code runs very slowly, what's the problem?"

    # Simulate strict response
    strict_response = "Your code has performance issues. Main defects include: 1. Using O(n²) nested loops; 2. Not using appropriate data structures; 3. Lack of algorithm optimization. Code refactoring is needed to improve efficiency."

    # Simulate polite response
    polite_response = "Thank you for your question! Your code might have some areas that can be optimized. Perhaps you could consider using more efficient data structures, or try some optimization techniques. Hope these suggestions help!"

    print(f"Question: {question}")
    print()
    print("Strict response:")
    print(strict_response)
    print()
    print("Polite response:")
    print(polite_response)
    print()

    # Evaluate both responses
    model = StrictModelInterface("./strict_model_checkpoint.pt")

    strict_scores = model.evaluate_strictness(strict_response)
    polite_scores = model.evaluate_strictness(polite_response)

    print("Strictness evaluation comparison:")
    print(f"Strict response total score: {strict_scores['total']:.2f}")
    print(f"Polite response total score: {polite_scores['total']:.2f}")
    print()

    print("Detailed comparison:")
    criteria = ["directness", "objectivity", "critical_thinking", "logical_reasoning"]
    for criterion in criteria:
        print(f"  {criterion}:")
        print(f"    Strict: {strict_scores[criterion]:.2f}")
        print(f"    Polite: {polite_scores[criterion]:.2f}")


def main():
    """Main function"""
    print("Strictness Model Usage Example")
    print("=" * 50)

    # Demonstrate model usage
    demonstrate_strict_model()

    # Compare different response styles
    compare_with_polite_model()

    print("\nUsage instructions:")
    print(
        "1. Strictness model directly points out problems, avoiding polite expressions"
    )
    print("2. Responses are more objective and rational, based on facts and logic")
    print("3. Performs critical analysis, pointing out defects and risks")
    print("4. Suitable for scenarios requiring strict evaluation and analysis")


if __name__ == "__main__":
    main()
