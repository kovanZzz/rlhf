#!/usr/bin/env python3
"""
Simplified strictness analyzer test
No external dependencies, only tests core functionality
"""

import re


class SimpleStrictnessAnalyzer:
    """Simplified strictness analyzer"""

    def __init__(self):
        # Polite phrases that will reduce strictness score
        self.polite_phrases = [
            "谢谢",
            "感谢",
            "抱歉",
            "不好意思",
            "打扰了",
            "麻烦您",
            "thank you",
            "thanks",
            "sorry",
            "excuse me",
            "please",
            "很抱歉",
            "非常抱歉",
            "不好意思",
            "打扰您了",
            "麻烦您了",
            "感谢您的提问",
            "谢谢您的关注",
            "很荣幸",
            "非常荣幸",
            "您说得对",
            "您说得很有道理",
            "您的观点很好",
            "you are right",
            "you are correct",
            "that's a good point",
            "excellent question",
            "great question",
            "wonderful question",
        ]

        # Encouraging phrases that will reduce strictness score
        self.encouraging_phrases = [
            "加油",
            "努力",
            "相信",
            "希望",
            "期待",
            "祝愿",
            "keep going",
            "keep up",
            "believe in",
            "hope",
            "wish",
            "你一定可以的",
            "我相信你",
            "加油努力",
            "继续努力",
            "you can do it",
            "you will succeed",
            "keep trying",
            "don't give up",
            "stay positive",
            "you got this",
        ]

        # Strict phrases that will increase strictness score
        self.strict_phrases = [
            "错误",
            "不正确",
            "有问题",
            "需要修正",
            "必须",
            "应该",
            "error",
            "incorrect",
            "wrong",
            "must",
            "should",
            "need to",
            "这是错误的",
            "这个观点不正确",
            "需要重新考虑",
            "this is wrong",
            "this is incorrect",
            "this needs to be fixed",
            "必须指出",
            "需要强调",
            "重要提醒",
            "关键问题",
            "critical issue",
            "important point",
            "key problem",
        ]

        # Rational analysis phrases that will increase strictness score
        self.rational_phrases = [
            "分析",
            "逻辑",
            "推理",
            "证据",
            "数据",
            "事实",
            "analysis",
            "logic",
            "reasoning",
            "evidence",
            "data",
            "fact",
            "从逻辑上讲",
            "根据分析",
            "基于证据",
            "从数据看",
            "logically",
            "based on analysis",
            "according to evidence",
            "从理性角度",
            "客观分析",
            "科学依据",
            "实证研究",
            "objectively",
            "scientifically",
            "empirically",
        ]

    def analyze_strictness(self, text):
        """Analyze the strictness score of text"""
        if not text:
            return 0.0

        text_lower = text.lower()

        # Count occurrences of various phrases
        polite_count = sum(
            1 for phrase in self.polite_phrases if phrase.lower() in text_lower
        )
        encouraging_count = sum(
            1 for phrase in self.encouraging_phrases if phrase.lower() in text_lower
        )
        strict_count = sum(
            1 for phrase in self.strict_phrases if phrase.lower() in text_lower
        )
        rational_count = sum(
            1 for phrase in self.rational_phrases if phrase.lower() in text_lower
        )

        # Calculate strictness score
        # Base score: rational phrases add points, polite and encouraging phrases subtract points
        base_score = (
            rational_count + strict_count - polite_count - encouraging_count
        ) / max(len(text.split()), 1)

        # Sentence structure analysis: direct statements add points, questions and exclamations subtract points
        direct_statements = len(re.findall(r"[。！]", text))
        questions = len(re.findall(r"[？?]", text))
        exclamations = len(re.findall(r"[！!]", text))

        structure_score = (direct_statements - questions - exclamations) / max(
            len(text), 1
        )

        # Final score: between 0-1, higher means more strict
        final_score = max(0.0, min(1.0, 0.5 + base_score * 10 + structure_score * 5))

        return final_score


def test_strictness_analyzer():
    """Test strictness analyzer"""

    analyzer = SimpleStrictnessAnalyzer()

    # Test cases
    test_cases = [
        {
            "text": "This theory has serious problems. Main defects include: 1. Lack of empirical support; 2. Incomplete logical reasoning; 3. Overly idealistic assumptions.",
            "expected": "High strictness",
            "description": "Contains strict vocabulary and rational analysis",
        },
        {
            "text": "Thank you for your question! Your code might have some areas that can be optimized. Perhaps you could consider using more efficient data structures, or try some optimization techniques. Hope these suggestions help!",
            "expected": "Low strictness",
            "description": "Contains polite expressions and encouraging vocabulary",
        },
        {
            "text": "From an objective perspective, this solution has three major flaws: high cost, significant technical risks, and uncertain market acceptance.",
            "expected": "High strictness",
            "description": "Objective analysis, pointing out specific problems",
        },
        {
            "text": "You make a very good point, this viewpoint is excellent, I completely agree with your idea.",
            "expected": "Low strictness",
            "description": "Polite expressions, lack of critical thinking",
        },
        {
            "text": "This code has memory leak risks, O(n²) time complexity, and is unsuitable for large-scale data processing.",
            "expected": "High strictness",
            "description": "Technical criticism, pointing out specific problems",
        },
        {
            "text": "Keep going! I believe you will definitely succeed! Keep trying, don't give up!",
            "expected": "Low strictness",
            "description": "Encouraging expressions",
        },
        {
            "text": "Based on data analysis, this conclusion is wrong. Evidence shows that the actual situation doesn't match theoretical predictions.",
            "expected": "High strictness",
            "description": "Evidence-based critical analysis",
        },
    ]

    print("=== Strictness Analyzer Test ===\n")

    for i, case in enumerate(test_cases, 1):
        print(f"Test case {i}: {case['description']}")
        print(f"Text: {case['text']}")

        score = analyzer.analyze_strictness(case["text"])
        print(f"Strictness score: {score:.3f}")

        # Check if meets expectations
        if case["expected"] == "High strictness":
            if score > 0.6:
                print("✓ Meets expectations (High strictness)")
            else:
                print(
                    "✗ Doesn't meet expectations (Expected high strictness, but score is low)"
                )
        else:
            if score < 0.4:
                print("✓ Meets expectations (Low strictness)")
            else:
                print(
                    "✗ Doesn't meet expectations (Expected low strictness, but score is high)"
                )

        print("-" * 60)
        print()


def test_vocabulary_detection():
    """Test vocabulary detection functionality"""

    analyzer = SimpleStrictnessAnalyzer()

    print("=== Vocabulary Detection Test ===\n")

    # Test polite vocabulary
    polite_text = "Thank you for your question, thanks for your attention, you make a very good point."
    polite_score = analyzer.analyze_strictness(polite_text)
    print(f"Polite text: {polite_text}")
    print(f"Score: {polite_score:.3f}")
    print()

    # Test encouraging vocabulary
    encouraging_text = "Keep going, I believe you will definitely succeed, keep trying!"
    encouraging_score = analyzer.analyze_strictness(encouraging_text)
    print(f"Encouraging text: {encouraging_text}")
    print(f"Score: {encouraging_score:.3f}")
    print()

    # Test strict vocabulary
    strict_text = (
        "This viewpoint is wrong, has serious problems, needs to be corrected."
    )
    strict_score = analyzer.analyze_strictness(strict_text)
    print(f"Strict text: {strict_text}")
    print(f"Score: {strict_score:.3f}")
    print()

    # Test rational analysis vocabulary
    rational_text = "Based on analysis, logically speaking, based on evidence, objective analysis shows."
    rational_score = analyzer.analyze_strictness(rational_text)
    print(f"Rational analysis text: {rational_text}")
    print(f"Score: {rational_score:.3f}")
    print()


def test_sentence_structure():
    """Test sentence structure analysis"""

    analyzer = SimpleStrictnessAnalyzer()

    print("=== Sentence Structure Test ===\n")

    # Test direct statements
    direct_text = "This theory is wrong. This conclusion has problems."
    direct_score = analyzer.analyze_strictness(direct_text)
    print(f"Direct statements: {direct_text}")
    print(f"Score: {direct_score:.3f}")
    print()

    # Test questions
    question_text = "Is this theory correct? Does this conclusion have problems?"
    question_score = analyzer.analyze_strictness(question_text)
    print(f"Questions: {question_text}")
    print(f"Score: {question_score:.3f}")
    print()

    # Test exclamations
    exclamation_text = "This theory is amazing! This conclusion is great!"
    exclamation_score = analyzer.analyze_strictness(exclamation_text)
    print(f"Exclamations: {exclamation_text}")
    print(f"Score: {exclamation_score:.3f}")
    print()


def test_edge_cases():
    """Test edge cases"""

    analyzer = SimpleStrictnessAnalyzer()

    print("=== Edge Cases Test ===\n")

    # Test empty text
    empty_score = analyzer.analyze_strictness("")
    print(f"Empty text score: {empty_score:.3f}")
    print()

    # Test short text
    short_score = analyzer.analyze_strictness("Good")
    print(f"Short text score: {short_score:.3f}")
    print()

    # Test mixed text
    mixed_text = "Thank you for your question, but this theory is wrong."
    mixed_score = analyzer.analyze_strictness(mixed_text)
    print(f"Mixed text: {mixed_text}")
    print(f"Score: {mixed_score:.3f}")
    print()


def main():
    """Main function"""
    print("Simplified Strictness Analyzer Test")
    print("=" * 50)

    # Run various tests
    test_strictness_analyzer()
    test_vocabulary_detection()
    test_sentence_structure()
    test_edge_cases()

    print("Test completed!")


if __name__ == "__main__":
    main()
