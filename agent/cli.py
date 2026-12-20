"""コマンドラインの入口。

  python -m agent --demo "経費の申請期限はいつですか"   # API キーなしで動作確認
  python -m agent                                      # 対話モード (Claude)
"""
import argparse
import sys
from pathlib import Path

from .graph import build_graph
from .llm import ClaudeLLM, FakeLLM
from .retriever import BM25Retriever, load_passages

ROOT = Path(__file__).resolve().parent.parent


def ask(app, question: str) -> dict:
    result = app.invoke({"question": question})
    print(f"\n{result['answer']}")
    if result.get("sources"):
        print("出典: " + ", ".join(result["sources"]))
    if result.get("ticket_path"):
        print(f"(引き継ぎ票: {result['ticket_path']})")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="社内規程に答えるヘルプデスク AI エージェント")
    parser.add_argument("question", nargs="?", help="質問 (省略すると対話モード)")
    parser.add_argument("--knowledge", default=str(ROOT / "knowledge"), help="社内文書 (Markdown) のフォルダ")
    parser.add_argument("--tickets", default=str(ROOT / "tickets"), help="引き継ぎ票の保存先")
    parser.add_argument("--demo", action="store_true", help="AI を使わずに動作確認する")
    args = parser.parse_args(argv)

    passages = load_passages(Path(args.knowledge))
    if not passages:
        print("社内文書が見つかりません。", file=sys.stderr)
        return 1
    if args.demo:
        llm = FakeLLM()
    else:
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        llm = ClaudeLLM()
    app = build_graph(llm, BM25Retriever(passages), Path(args.tickets))

    if args.question:
        ask(app, args.question)
        return 0
    print(f"社内ヘルプデスクです ({len(passages)} 件の資料を読み込みました)。終了するには空のまま Enter。")
    while True:
        try:
            q = input("\n質問> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        ask(app, q)
    return 0


if __name__ == "__main__":
    sys.exit(main())
