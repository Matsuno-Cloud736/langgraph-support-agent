"""LangGraph によるヘルプデスクの流れ。

  classify ─┬─ 社内規程の質問 → retrieve ─┬─ 資料あり → generate ─┬─ 答えられた → 回答 (出典つき)
            │                            └─ 資料なし ───────────┴─ 答えられない → escalate (担当者へ引き継ぎ)
            ├─ 担当者への依頼 → escalate
            ├─ 雑談・あいさつ → smalltalk
            └─ 対象外 → out_of_scope
"""
import json
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from .retriever import BM25Retriever, Passage

MIN_SCORE = 1.0  # これより関連度の低い資料しか無いときは、答えずに担当者へ回す


class State(TypedDict, total=False):
    question: str
    intent: str
    search_query: str
    passages: List[dict]
    answer: str
    sources: List[str]
    outcome: str            # answered / smalltalk / out_of_scope / escalated
    escalation_reason: str
    ticket_path: Optional[str]


def build_graph(llm, retriever: BM25Retriever, tickets_dir: Path = Path("tickets")):

    def classify(state: State):
        try:
            res = llm.classify(state["question"])
        except Exception as e:
            return {"intent": "担当者への依頼", "escalation_reason": f"分類に失敗: {e}"}
        return {"intent": res["intent"], "search_query": res.get("search_query") or state["question"]}

    def retrieve(state: State):
        found = [p for p in retriever.search(state["search_query"], top_k=3) if p.score >= MIN_SCORE]
        return {"passages": [asdict(p) for p in found]}

    def generate(state: State):
        passages = [Passage(**p) for p in state["passages"]]
        try:
            res = llm.answer(state["question"], passages)
        except Exception as e:
            return {"outcome": "escalated", "escalation_reason": f"回答の作成に失敗: {e}"}
        valid_ids = {p.id for p in passages}
        sources = [s for s in res["source_ids"] if s in valid_ids]
        # 資料で答えられない、または存在しない出典を挙げた回答は使わない (誤回答の防止)
        if not res["answerable"] or not sources:
            return {"outcome": "escalated", "escalation_reason": "資料だけでは回答できない質問"}
        return {"answer": res["answer"], "sources": sources, "outcome": "answered"}

    def smalltalk(state: State):
        return {"outcome": "smalltalk",
                "answer": "お疲れさまです。経費・休暇・PC・リモートワークなど、社内のルールについて聞いてください。"}

    def out_of_scope(state: State):
        return {"outcome": "out_of_scope",
                "answer": "申し訳ありません。このヘルプデスクでは社内の規程や手続きについてお答えしています。"}

    def escalate(state: State):
        tickets_dir.mkdir(parents=True, exist_ok=True)
        ticket = {
            "id": datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6],
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "question": state["question"],
            "intent": state.get("intent"),
            "reason": state.get("escalation_reason") or "担当者の対応が必要な依頼",
            "related_documents": [p["id"] for p in state.get("passages", [])],
        }
        path = tickets_dir / f"{ticket['id']}.json"
        path.write_text(json.dumps(ticket, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"outcome": "escalated", "ticket_path": str(path),
                "answer": f"担当者に引き継ぎました (受付番号 {ticket['id']})。回答まで少しお待ちください。"}

    def after_classify(state: State):
        return {"社内規程の質問": "retrieve", "雑談・あいさつ": "smalltalk",
                "対象外": "out_of_scope"}.get(state["intent"], "escalate")

    def after_retrieve(state: State):
        return "generate" if state["passages"] else "escalate"

    def after_generate(state: State):
        return END if state["outcome"] == "answered" else "escalate"

    g = StateGraph(State)
    for name, fn in [("classify", classify), ("retrieve", retrieve), ("generate", generate),
                     ("smalltalk", smalltalk), ("out_of_scope", out_of_scope), ("escalate", escalate)]:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", after_classify,
                            {"retrieve": "retrieve", "smalltalk": "smalltalk",
                             "out_of_scope": "out_of_scope", "escalate": "escalate"})
    g.add_conditional_edges("retrieve", after_retrieve, {"generate": "generate", "escalate": "escalate"})
    g.add_conditional_edges("generate", after_generate, {END: END, "escalate": "escalate"})
    for name in ("smalltalk", "out_of_scope", "escalate"):
        g.add_edge(name, END)
    return g.compile()
