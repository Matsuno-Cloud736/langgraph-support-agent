"""社内文書の検索 (BM25)。外部サービスを使わず、Markdown を見出し単位で検索する。

日本語は単語の区切りが無いため、文字の2文字ずつの組 (bigram) で索引を作る。
形態素解析の辞書を入れなくても、規程集程度の文書量なら十分な精度が出る。
"""
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class Passage:
    id: str        # 例: expenses#申請の期限
    title: str     # 文書のタイトル
    section: str   # 見出し
    text: str
    score: float = 0.0


def tokenize(text: str) -> List[str]:
    text = re.sub(r"\s+", "", text.lower())
    tokens = re.findall(r"[a-z0-9]+", text)  # 英数字は単語のまま
    jp = re.sub(r"[a-z0-9]+|[、。・「」（）()\[\]:：,.!?！？\-—/]", "|", text)
    for chunk in jp.split("|"):
        if len(chunk) == 1:
            tokens.append(chunk)
        tokens.extend(chunk[i:i + 2] for i in range(len(chunk) - 1))
    return tokens


def load_passages(folder: Path) -> List[Passage]:
    passages = []
    for file in sorted(Path(folder).glob("*.md")):
        title, section, lines = file.stem, "", []

        def flush():
            body = "\n".join(lines).strip()
            if section and body:
                passages.append(Passage(id=f"{file.stem}#{section}", title=title, section=section, text=body))

        for line in file.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                flush()
                section, lines = line[3:].strip(), []
            else:
                lines.append(line)
        flush()
    return passages


class BM25Retriever:
    def __init__(self, passages: List[Passage], k1: float = 1.5, b: float = 0.75):
        self.passages = passages
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(f"{p.title} {p.section} {p.section} {p.text}")) for p in passages]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(1, len(self.lengths))
        df: Dict[str, int] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(passages)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, top_k: int = 3) -> List[Passage]:
        q = Counter(tokenize(query))
        scored = []
        for p, doc, length in zip(self.passages, self.docs, self.lengths):
            score = 0.0
            for term in q:
                tf = doc.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    score += self.idf[term] * tf * (self.k1 + 1) / norm
            if score > 0:
                scored.append(Passage(p.id, p.title, p.section, p.text, round(score, 3)))
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]
