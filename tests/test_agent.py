"""テスト (API を呼ばずに実行できる)。  python -m unittest discover tests"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agent.graph import build_graph
from agent.llm import ClaudeLLM, FakeLLM
from agent.retriever import BM25Retriever, load_passages, tokenize

ROOT = Path(__file__).resolve().parent.parent
PASSAGES = load_passages(ROOT / "knowledge")
RETRIEVER = BM25Retriever(PASSAGES)


class ScriptedLLM:
    """決まった答えを返す LLM の代役。"""

    def __init__(self, intent="社内規程の質問", answer=None, fail=False):
        self.intent, self._answer, self.fail = intent, answer, fail

    def classify(self, message):
        if self.fail:
            raise RuntimeError("API down")
        return {"intent": self.intent, "search_query": message}

    def answer(self, question, passages):
        return self._answer(passages) if callable(self._answer) else self._answer


class RetrieverTest(unittest.TestCase):
    def test_sections_are_loaded(self):
        ids = {p.id for p in PASSAGES}
        self.assertIn("expenses#申請の期限", ids)
        self.assertIn("leave#年次有給休暇", ids)

    def test_tokenize_japanese(self):
        self.assertIn("経費", tokenize("経費精算"))
        self.assertIn("pc", tokenize("PCの故障"))

    def test_search_finds_relevant_section(self):
        cases = {
            "経費の申請期限はいつまで？": "expenses#申請の期限",
            "有給は何日もらえますか": "leave#年次有給休暇",
            "パスワードを忘れてしまった": "it#パスワードの再設定",
            "在宅勤務の手当はありますか": "remote#在宅勤務手当",
            "カフェで仕事をしてもいいですか": "remote#作業場所",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(RETRIEVER.search(question, top_k=1)[0].id, expected)


class GraphTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tickets = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_graph(self, llm, question):
        return build_graph(llm, RETRIEVER, self.tickets).invoke({"question": question})

    def test_answer_with_sources(self):
        llm = ScriptedLLM(answer=lambda ps: {"answerable": True, "answer": "翌月5営業日までです。",
                                             "source_ids": [ps[0].id]})
        r = self.run_graph(llm, "経費の申請期限は？")
        self.assertEqual(r["outcome"], "answered")
        self.assertEqual(r["sources"], ["expenses#申請の期限"])

    def test_unanswerable_goes_to_human(self):
        llm = ScriptedLLM(answer={"answerable": False, "answer": "", "source_ids": []})
        r = self.run_graph(llm, "経費の申請期限は？")
        self.assertEqual(r["outcome"], "escalated")
        ticket = json.loads(Path(r["ticket_path"]).read_text(encoding="utf-8"))
        self.assertEqual(ticket["question"], "経費の申請期限は？")

    def test_made_up_source_is_rejected(self):
        llm = ScriptedLLM(answer={"answerable": True, "answer": "適当な答え", "source_ids": ["存在しない#資料"]})
        self.assertEqual(self.run_graph(llm, "経費の申請期限は？")["outcome"], "escalated")

    def test_no_relevant_document(self):
        r = self.run_graph(ScriptedLLM(answer=None), "量子コンピュータの購入手順")
        self.assertEqual(r["outcome"], "escalated")

    def test_routing(self):
        self.assertEqual(self.run_graph(ScriptedLLM("雑談・あいさつ"), "こんにちは")["outcome"], "smalltalk")
        self.assertEqual(self.run_graph(ScriptedLLM("対象外"), "明日の天気")["outcome"], "out_of_scope")
        self.assertEqual(self.run_graph(ScriptedLLM("担当者への依頼"), "PCをなくした")["outcome"], "escalated")

    def test_llm_failure_goes_to_human(self):
        self.assertEqual(self.run_graph(ScriptedLLM(fail=True), "経費の期限")["outcome"], "escalated")

    def test_demo_llm_end_to_end(self):
        r = self.run_graph(FakeLLM(), "有給休暇は何日もらえますか")
        self.assertEqual(r["outcome"], "answered")
        self.assertIn("10日", r["answer"])


class ClaudeLLMTest(unittest.TestCase):
    def test_request_uses_structured_output(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(
                type="text", text=json.dumps({"intent": "社内規程の質問", "search_query": "経費 期限"}))])

        messages = SimpleNamespace(create=create)
        llm = ClaudeLLM(client=SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages)))
        self.assertEqual(llm.classify("経費の期限は？")["intent"], "社内規程の質問")
        self.assertEqual(calls[0]["output_config"]["format"]["type"], "json_schema")


if __name__ == "__main__":
    unittest.main()
