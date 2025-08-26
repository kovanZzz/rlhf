import copy
from pathlib import Path
import re

from tqdm import tqdm
from beartype import beartype

import torch
from torch import nn
from torch.nn import Module
import torch.nn.functional as F

from einops import rearrange, repeat, reduce, pack, unpack
from einops.layers.torch import Rearrange, Reduce

from palm_rlhf_pytorch.utils import masked_mean, gumbel_sample
from palm_rlhf_pytorch.palm import PaLM

# helper functions


def exists(val):
    return val if val is not None else None


def default(val, default_val):
    return val if exists(val) else default_val


# Strictness Analyzer for Reward Model
class StrictnessAnalyzer:
    """Analyze the strictness and rationality of responses"""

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


# Reward Model - PaLM with a scalar head


class RewardModel(Module):
    @beartype
    def __init__(
        self,
        palm: PaLM,
        dropout=0.1,
        num_binned_output=0.0,
        use_lora=True,
        lora_r=8,
        reward_lora_scope="reward",
        sample_from_bins=None,
        sample_temperature=1.0,
        strictness_weight=0.3,  # Strictness weight
        enable_strictness_analysis=True,  # Whether to enable strictness analysis
    ):
        super().__init__()

        self.palm = copy.deepcopy(palm)
        self.palm.set_dropout(dropout)

        self.reward_lora_scope = reward_lora_scope if use_lora else None

        if exists(self.reward_lora_scope):
            self.palm.add_finetune_params(reward_lora_scope, lora_r=lora_r)

        dim = palm.dim

        self.binned_output = num_binned_output > 1

        self.prompt_embed = nn.Parameter(torch.zeros(1, 1, dim))
        self.response_embed = nn.Parameter(torch.zeros(1, 1, dim))

        if self.binned_output:
            self.to_pred = nn.Linear(dim, num_binned_output)
        else:
            self.to_pred = nn.Sequential(
                nn.Linear(dim, 1, bias=False), Rearrange("... 1 -> ...")
            )

        self.sample_from_bins = default(sample_from_bins, self.binned_output)
        self.sample_temperature = sample_temperature

        # Strictness analysis related
        self.strictness_weight = strictness_weight
        self.enable_strictness_analysis = enable_strictness_analysis
        self.strictness_analyzer = (
            StrictnessAnalyzer() if enable_strictness_analysis else None
        )

    def load(self, path):
        path = Path(path)
        assert path.exists()
        self.load_state_dict(torch.load(str(path)))

    def finetune_parameters(self):
        return [
            *self.to_pred.parameters(),
            *(
                self.palm.finetune_parameters(self.reward_lora_scope)
                if exists(self.reward_lora_scope)
                else self.palm.parameters()
            ),
        ]

    def forward(
        self,
        x,
        mask=None,
        prompt_mask=None,
        prompt_lengths=None,
        labels=None,
        disable_lora=False,
        tokenizer=None,  # Add tokenizer parameter for text decoding
    ):
        assert not (exists(prompt_mask) and exists(prompt_lengths))

        # derive prompt mask from prompt lengths

        if exists(prompt_lengths):
            batch, seq_len = x.shape
            arange = torch.arange(seq_len, device=x.device)
            prompt_mask = repeat(arange, "n -> b n", b=batch) < rearrange(
                prompt_lengths, "b -> b 1"
            )

        # reward model should have an understanding of which section is prompt, and which section is response

        extra_embed = None

        if exists(prompt_mask):
            extra_embed = torch.where(
                rearrange(prompt_mask, "b n -> b n 1"),
                self.prompt_embed,
                self.response_embed,
            )

        # get embeddings from palm

        embeds = self.palm(
            x,
            extra_embed=extra_embed,
            return_only_embedding=True,
            disable_lora=disable_lora,
            finetune_scope=self.reward_lora_scope,
        )

        pooled = masked_mean(embeds, mask, dim=1)
        pred = self.to_pred(pooled)

        # If strictness analysis is enabled and tokenizer is provided, calculate strictness rewards
        if self.enable_strictness_analysis and exists(tokenizer):
            strictness_rewards = self._calculate_strictness_rewards(
                x, prompt_mask, tokenizer
            )
            # Combine strictness rewards with original predictions
            if not self.binned_output:
                pred = pred + self.strictness_weight * strictness_rewards
            else:
                # For classification output, add strictness as additional reward signal
                strictness_bonus = self.strictness_weight * strictness_rewards
                pred = pred + strictness_bonus.unsqueeze(-1)

        if self.sample_from_bins and self.binned_output:
            assert not exists(labels)
            pred = gumbel_sample(pred, temperature=self.sample_temperature, dim=-1)

        if not exists(labels):
            return pred

        if not self.binned_output:
            return F.mse_loss(pred, labels)

        return F.cross_entropy(pred, labels)

    def _calculate_strictness_rewards(self, x, prompt_mask, tokenizer):
        """Calculate strictness rewards"""
        batch_size = x.shape[0]
        strictness_rewards = torch.zeros(batch_size, device=x.device)

        for i in range(batch_size):
            # Decode the entire sequence
            try:
                full_text = tokenizer.decode(x[i].tolist())

                # Separate prompt and response
                if exists(prompt_mask):
                    prompt_tokens = x[i][prompt_mask[i]]
                    response_tokens = x[i][~prompt_mask[i]]

                    prompt_text = tokenizer.decode(prompt_tokens.tolist())
                    response_text = tokenizer.decode(response_tokens.tolist())
                else:
                    # If no prompt_mask, assume the latter half is response
                    mid_point = len(x[i]) // 2
                    prompt_text = tokenizer.decode(x[i][:mid_point].tolist())
                    response_text = tokenizer.decode(x[i][mid_point:].tolist())

                # Analyze the strictness of response
                strictness_score = self.strictness_analyzer.analyze_strictness(
                    response_text
                )
                strictness_rewards[i] = strictness_score

            except Exception as e:
                # If decoding fails, use default score
                strictness_rewards[i] = 0.5

        return strictness_rewards
