#!/usr/bin/env python3
"""
测试严格性分析器
验证StrictnessAnalyzer类是否正常工作
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from palm_rlhf_pytorch.reward import StrictnessAnalyzer


def test_strictness_analyzer():
    """测试严格性分析器"""

    analyzer = StrictnessAnalyzer()

    # 测试案例
    test_cases = [
        {
            "text": "这个理论存在严重问题。主要缺陷包括：1. 缺乏实证支持；2. 逻辑推理不严密；3. 假设过于理想化。",
            "expected": "高严格性",
            "description": "包含严格性词汇和理性分析",
        },
        {
            "text": "谢谢您的提问！您的代码可能有一些可以优化的地方。也许您可以考虑使用更高效的数据结构，或者尝试一些优化技巧。希望这些建议对您有帮助！",
            "expected": "低严格性",
            "description": "包含礼貌性表达和鼓励性词汇",
        },
        {
            "text": "从客观角度来看，这个方案存在三个主要缺陷：成本过高、技术风险大、市场接受度不确定。",
            "expected": "高严格性",
            "description": "客观分析，指出具体问题",
        },
        {
            "text": "您说得很有道理，这个观点很好，我很赞同您的想法。",
            "expected": "低严格性",
            "description": "礼貌性表达，缺乏批判性",
        },
        {
            "text": "这段代码存在内存泄漏风险，时间复杂度为O(n²)，不适合大规模数据处理。",
            "expected": "高严格性",
            "description": "技术批评，指出具体问题",
        },
        {
            "text": "加油！我相信你一定能成功的！继续努力，不要放弃！",
            "expected": "低严格性",
            "description": "鼓励性表达",
        },
        {
            "text": "根据数据分析，这个结论是错误的。证据表明，实际情况与理论预测不符。",
            "expected": "高严格性",
            "description": "基于证据的批判性分析",
        },
    ]

    print("=== 严格性分析器测试 ===\n")

    for i, case in enumerate(test_cases, 1):
        print(f"测试案例 {i}: {case['description']}")
        print(f"文本: {case['text']}")

        score = analyzer.analyze_strictness(case["text"])
        print(f"严格性分数: {score:.3f}")

        # 判断是否符合预期
        if case["expected"] == "高严格性":
            if score > 0.6:
                print("✓ 符合预期 (高严格性)")
            else:
                print("✗ 不符合预期 (期望高严格性，但分数较低)")
        else:
            if score < 0.4:
                print("✓ 符合预期 (低严格性)")
            else:
                print("✗ 不符合预期 (期望低严格性，但分数较高)")

        print("-" * 60)
        print()


def test_vocabulary_detection():
    """测试词汇检测功能"""

    analyzer = StrictnessAnalyzer()

    print("=== 词汇检测测试 ===\n")

    # 测试礼貌性词汇
    polite_text = "谢谢您的提问，感谢您的关注，您说得很有道理。"
    polite_score = analyzer.analyze_strictness(polite_text)
    print(f"礼貌性文本: {polite_text}")
    print(f"分数: {polite_score:.3f}")
    print()

    # 测试鼓励性词汇
    encouraging_text = "加油努力，我相信你一定能成功，继续努力！"
    encouraging_score = analyzer.analyze_strictness(encouraging_text)
    print(f"鼓励性文本: {encouraging_text}")
    print(f"分数: {encouraging_score:.3f}")
    print()

    # 测试严格性词汇
    strict_text = "这个观点是错误的，存在严重问题，需要修正。"
    strict_score = analyzer.analyze_strictness(strict_text)
    print(f"严格性文本: {strict_text}")
    print(f"分数: {strict_score:.3f}")
    print()

    # 测试理性分析词汇
    rational_text = "根据分析，从逻辑上讲，基于证据，客观分析显示。"
    rational_score = analyzer.analyze_strictness(rational_text)
    print(f"理性分析文本: {rational_text}")
    print(f"分数: {rational_score:.3f}")
    print()


def test_sentence_structure():
    """测试句子结构分析"""

    analyzer = StrictnessAnalyzer()

    print("=== 句子结构测试 ===\n")

    # 测试直接陈述句
    direct_text = "这个理论是错误的。这个结论有问题。"
    direct_score = analyzer.analyze_strictness(direct_text)
    print(f"直接陈述句: {direct_text}")
    print(f"分数: {direct_score:.3f}")
    print()

    # 测试疑问句
    question_text = "这个理论对吗？这个结论有问题吗？"
    question_score = analyzer.analyze_strictness(question_text)
    print(f"疑问句: {question_text}")
    print(f"分数: {question_score:.3f}")
    print()

    # 测试感叹句
    exclamation_text = "这个理论太棒了！这个结论很好！"
    exclamation_score = analyzer.analyze_strictness(exclamation_text)
    print(f"感叹句: {exclamation_text}")
    print(f"分数: {exclamation_score:.3f}")
    print()


def test_edge_cases():
    """测试边界情况"""

    analyzer = StrictnessAnalyzer()

    print("=== 边界情况测试 ===\n")

    # 测试空文本
    empty_score = analyzer.analyze_strictness("")
    print(f"空文本分数: {empty_score:.3f}")
    print()

    # 测试短文本
    short_score = analyzer.analyze_strictness("好")
    print(f"短文本分数: {short_score:.3f}")
    print()

    # 测试混合文本
    mixed_text = "谢谢您的提问，但是这个理论是错误的。"
    mixed_score = analyzer.analyze_strictness(mixed_text)
    print(f"混合文本: {mixed_text}")
    print(f"分数: {mixed_score:.3f}")
    print()


def main():
    """主函数"""
    print("严格性分析器测试")
    print("=" * 50)

    # 运行各种测试
    test_strictness_analyzer()
    test_vocabulary_detection()
    test_sentence_structure()
    test_edge_cases()

    print("测试完成！")


if __name__ == "__main__":
    main()
