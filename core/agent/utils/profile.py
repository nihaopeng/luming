import json
import os
from typing import Dict


class PersonalityEmotionProfile:

    def __init__(self, filepath: str):
        self.filepath = filepath

        self.default_profile = {
            "personality": {
                "rationality": 0.8,
                "warmth": 0.6,
                "assertiveness": 0.5,
                "optimism": 0.7,
                "detail_level": 0.8,
            },
            "emotion": {
                "anxiety": 0.3,
                "anger": 0.1,
                "sadness": 0.1,
                "excitement": 0.4,
                "fatigue": 0.2,
            }
        }

        self.profile = {}

    # -----------------------
    # 初始化或加载
    # -----------------------
    def load(self):

        if not os.path.exists(self.filepath):
            self.profile = self.default_profile.copy()
            self.save()
        else:
            with open(self.filepath, "r", encoding="utf-8") as f:
                self.profile = json.load(f)

    # -----------------------
    # 保存
    # -----------------------
    def save(self):
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.profile, f, indent=4)

    # -----------------------
    # 获取当前参数
    # -----------------------
    def get(self) -> Dict:
        return self.profile

    # -----------------------
    # 更新参数
    # -----------------------
    def update(self, new_data: Dict):

        # 更新人格（小幅）
        if "personality" in new_data:
            for k, v in new_data["personality"].items():
                if k in self.profile["personality"]:
                    self.profile["personality"][k] = self._clamp(v)

        # 更新情绪（允许更大波动）
        if "emotion" in new_data:
            for k, v in new_data["emotion"].items():
                if k in self.profile["emotion"]:
                    self.profile["emotion"][k] = self._clamp(v)

        self.save()

    # -----------------------
    # 情绪自然衰减
    # -----------------------
    def decay(self, rate: float = 0.05):

        for k in self.profile["emotion"]:
            current = self.profile["emotion"][k]

            # 向基准 0.2 回归
            baseline = 0.2
            diff = current - baseline

            self.profile["emotion"][k] -= diff * rate

            self.profile["emotion"][k] = self._clamp(
                self.profile["emotion"][k]
            )

        self.save()

    # -----------------------
    # 边界保护
    # -----------------------
    def _clamp(self, value: float) -> float:
        return max(0.0, min(1.0, round(value, 3)))