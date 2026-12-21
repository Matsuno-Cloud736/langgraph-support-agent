# 社内規程に答えるヘルプデスク AI エージェント (LangGraph + Claude)

経費・休暇・PC・リモートワークなどの社内規程について、社員の質問に**資料を根拠に出典つきで答える** AI エージェントです。
資料で答えられない質問や人の作業が必要な依頼は、**推測で答えずに担当者へ引き継ぎます**。

## 動作例 (Claude 使用時のイメージ)

```
質問> 経費の申請期限はいつですか
支出した月の翌月5営業日までに、経費精算システムから申請してください。
期限を過ぎた場合は、上長に加えて経理部長の承認が必要です。
出典: expenses#申請の期限

質問> PC をなくしてしまいました
担当者に引き継ぎました (受付番号 20261221-101500-3fa2c1)。回答まで少しお待ちください。
```

## 処理の流れ (LangGraph)

```
classify ─┬─ 社内規程の質問 → retrieve ─┬─ 資料あり → generate ─┬─ 答えられた   → 回答 (出典つき)
          │                            └─ 資料なし ───────────┴─ 答えられない → escalate
          ├─ 担当者への依頼 → escalate (引き継ぎ票を作成)
          ├─ 雑談・あいさつ → smalltalk
          └─ 対象外         → out_of_scope
```

| ノード | 役割 |
|---|---|
| classify | Claude が質問の種類を判定し、検索用の言い換えを作る |
| retrieve | 社内文書 (Markdown) を見出し単位で検索 (BM25) |
| generate | 検索した資料だけを根拠に回答を作る |
| escalate | 引き継ぎ票 (JSON) を作り、担当者へ回す |

## 誤回答を防ぐ工夫

- **資料にないことは答えない**: 回答できるかどうかも AI に判定させ、できない場合は担当者へ回します。
- **出典の検証**: AI が挙げた出典が、実際に検索した資料に含まれているかをプログラムで確認します。存在しない出典を挙げた回答は使いません。
- **関連度の下限**: 関連する資料が見つからない質問は、AI に渡す前に担当者へ回します。
- **障害時も止まらない**: API エラーが起きても、引き継ぎ票を作って担当者へ回します。
- **出力形式の保証**: Claude の Structured Outputs で、分類名や回答の形式を固定しています。

## 使い方

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# API キーなしで動作確認 (キーワードで動く代役の AI を使用)
python -m agent --demo "有給休暇は何日もらえますか"

# Claude を使う (認証は `ant auth login` か .env の ANTHROPIC_API_KEY)
python -m agent "経費の申請期限はいつですか"
python -m agent            # 対話モード
```

社内文書は `knowledge/` に Markdown で置きます。`## 見出し` ごとに1件の資料として検索されます。

## 構成

```
agent/
  retriever.py  文書の読み込みと BM25 検索 (日本語は2文字単位で索引。外部サービス不要)
  llm.py        Claude との通信 (+ API なしで動く代役)
  graph.py      LangGraph の流れ
  cli.py        コマンドライン
knowledge/      架空の会社の社内規程
tests/          テスト (python -m unittest discover tests、API 不要)
```

## 導入先に合わせた拡張例

- Slack / Teams のボットとして動かす
- 社内文書を Google ドライブや Notion から自動で取り込む
- 文書が多い場合はベクトル検索 (埋め込み) と組み合わせる
- 引き継ぎ票をチケット管理ツール (Jira・Backlog など) に登録する

## 動作環境

Python 3.9 以上 / langgraph / anthropic SDK

## ライセンス

MIT License です。詳しくは [LICENSE](LICENSE) を参照してください。
