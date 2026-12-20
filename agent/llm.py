"""LLM とのやり取り。

- ClaudeLLM: Claude API (本番用)
- FakeLLM  : ルールで動く代役 (API キーなしのデモとテスト用)
どちらも同じ2つのメソッドを持つので、グラフ側はどちらでも同じように動く。
"""
import json
import os
from typing import List

from .retriever import Passage

DEFAULT_MODEL = "claude-opus-5-5"
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}

INTENTS = ["社内規程の質問", "雑談・あいさつ", "担当者への依頼", "対象外"]

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": INTENTS},
        "search_query": {"type": "string", "description": "社内文書を検索するための短い言い換え。質問以外は空文字"},
    },
    "required": ["intent", "search_query"],
    "additionalProperties": False,
}

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean", "description": "資料だけで答えられるか"},
        "answer": {"type": "string"},
        "source_ids": {"type": "array", "items": {"type": "string"}, "description": "根拠にした資料の id"},
    },
    "required": ["answerable", "answer", "source_ids"],
    "additionalProperties": False,
}

CLASSIFY_SYSTEM = """あなたは社内ヘルプデスクの受付です。社員からのメッセージを分類します。
- 社内規程の質問: 経費・休暇・PC・リモートワークなど社内のルールや手続きの質問
- 雑談・あいさつ: あいさつやお礼など
- 担当者への依頼: 個別の承認・設定変更・トラブル対応など、人が作業する必要があるもの (例: PC をなくした、承認してほしい)
- 対象外: 社内業務と関係のない質問"""

ANSWER_SYSTEM = """あなたは社内ヘルプデスクです。下の「資料」だけを根拠に、社員の質問に日本語で答えます。
- 資料に書かれていないことは推測で答えず、answerable を false にする。
- 手続きは手順と期限がわかるように、簡潔に書く。
- 根拠にした資料の id を source_ids に入れる。"""


class ClaudeLLM:
    def __init__(self, client=None, model: str = None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()  # ANTHROPIC_API_KEY か `ant auth login` の認証を自動で使う
        self.client = client
        self.model = model or os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)

    def _json(self, system: str, content: str, schema: dict, effort: str) -> dict:
        params = dict(
            model=self.model, max_tokens=16000, system=system,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        )
        if self.model in _FALLBACK_MODELS:
            res = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
        else:
            res = self.client.messages.create(**params)
        if res.stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError(f"回答を得られませんでした (stop_reason={res.stop_reason})")
        return json.loads("".join(b.text for b in res.content if b.type == "text"))

    def classify(self, message: str) -> dict:
        return self._json(CLASSIFY_SYSTEM, message, CLASSIFY_SCHEMA, effort="low")

    def answer(self, question: str, passages: List[Passage]) -> dict:
        docs = "\n\n".join(f"<資料 id=\"{p.id}\">\n{p.title} / {p.section}\n{p.text}\n</資料>" for p in passages)
        return self._json(ANSWER_SYSTEM, f"# 資料\n{docs}\n\n# 質問\n{question}", ANSWER_SCHEMA, effort="medium")


class FakeLLM:
    """キーワードで動く代役。精度は低いが、グラフの動きを API なしで確かめられる。"""

    def classify(self, message: str) -> dict:
        if any(w in message for w in ["なくした", "紛失", "承認して", "壊れた", "盗まれ"]):
            return {"intent": "担当者への依頼", "search_query": message}
        if any(w in message for w in ["こんにちは", "ありがとう", "おはよう"]) and len(message) < 20:
            return {"intent": "雑談・あいさつ", "search_query": ""}
        if any(w in message for w in ["天気", "株価", "おすすめの映画"]):
            return {"intent": "対象外", "search_query": ""}
        return {"intent": "社内規程の質問", "search_query": message}

    def answer(self, question: str, passages: List[Passage]) -> dict:
        if not passages:
            return {"answerable": False, "answer": "", "source_ids": []}
        top = passages[0]
        return {"answerable": True, "answer": f"{top.section}について: {top.text}", "source_ids": [top.id]}
