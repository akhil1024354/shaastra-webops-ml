"""
Hybrid Tree RAG Chatbot — Avengers: Infinity War
Tree + BM25 + TF-IDF retrieval → Claude API for answers
"""

import json
import os
import sys
import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

DATASET_PATH = "infinity_war.json"
ALPHA        = 0.6       # bm25 weight; tfidf gets (1 - alpha)
TOP_K        = 3
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL   = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)


class TreeNode:
    def __init__(self, node_id, parent_id, children_ids, level, title, text_content):
        self.node_id      = node_id
        self.parent_id    = parent_id
        self.children_ids = children_ids
        self.level        = level
        self.title        = title
        self.text_content = text_content
        self.full_text    = f"{title}. {text_content}"

    def __repr__(self):
        return f"TreeNode(id={self.node_id}, level={self.level}, title={self.title[:50]})"


class InfinityWarTree:
    def __init__(self, dataset_path):
        self.nodes: dict[str, TreeNode] = {}
        self.root: TreeNode = None
        self._load(dataset_path)

    def _load(self, path):
        with open(path) as f:
            data = json.load(f)
        for item in data:
            node = TreeNode(
                node_id      = item["node_id"],
                parent_id    = item["parent_id"],
                children_ids = item["children_ids"],
                level        = item["level"],
                title        = item["title"],
                text_content = item["text_content"]
            )
            self.nodes[node.node_id] = node
            if node.parent_id is None:
                self.root = node
        print(f"[Tree] Loaded {len(self.nodes)} nodes. Root: {self.root.node_id}")

    def get_parent(self, node_id) -> "TreeNode | None":
        node = self.nodes.get(node_id)
        if node and node.parent_id:
            return self.nodes.get(node.parent_id)
        return None

    def get_children(self, node_id) -> "list[TreeNode]":
        node = self.nodes.get(node_id)
        return [self.nodes[c] for c in node.children_ids if c in self.nodes] if node else []

    def get_siblings(self, node_id) -> "list[TreeNode]":
        parent = self.get_parent(node_id)
        if parent:
            return [self.nodes[c] for c in parent.children_ids if c != node_id and c in self.nodes]
        return []

    def traverse_bfs(self):
        if not self.root:
            return []
        queue, result = [self.root], []
        while queue:
            node = queue.pop(0)
            result.append(node)
            queue.extend(self.get_children(node.node_id))
        return result


class HybridRetriever:
    def __init__(self, tree: InfinityWarTree, alpha=ALPHA):
        self.tree  = tree
        self.alpha = alpha
        self.all_nodes = tree.traverse_bfs()
        self.all_texts = [n.full_text for n in self.all_nodes]

        print("[Retriever] Building BM25 index...")
        self.bm25 = BM25Okapi([t.lower().split() for t in self.all_texts])

        print("[Retriever] Fitting TF-IDF vectorizer...")
        self.tfidf        = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.tfidf_matrix = self.tfidf.fit_transform(self.all_texts)

        print(f"[Retriever] Ready. {len(self.all_nodes)} nodes indexed. BM25={alpha} / TF-IDF={1-alpha}")

    def _normalize(self, scores: np.ndarray) -> np.ndarray:
        lo, hi = scores.min(), scores.max()
        return np.zeros_like(scores) if hi - lo < 1e-10 else (scores - lo) / (hi - lo)

    def retrieve(self, query: str, top_k=TOP_K) -> list[dict]:
        bm25_scores  = self._normalize(np.array(self.bm25.get_scores(query.lower().split())))
        tfidf_scores = self._normalize(cosine_similarity(self.tfidf.transform([query]), self.tfidf_matrix)[0])
        hybrid       = self.alpha * bm25_scores + (1 - self.alpha) * tfidf_scores
        top_idx      = np.argsort(hybrid)[::-1][:top_k]

        return [
            {
                "node":         self.all_nodes[i],
                "bm25_score":   float(bm25_scores[i]),
                "tfidf_score":  float(tfidf_scores[i]),
                "hybrid_score": float(hybrid[i]),
            }
            for i in top_idx
        ]

    def enrich_with_context(self, retrieved: list[dict]) -> str:
        seen, parts = set(), []

        for item in retrieved:
            node   = item["node"]
            parent = self.tree.get_parent(node.node_id)

            if parent and parent.node_id not in seen:
                parts.append(f"[Context - {parent.title[:60]}]\n{parent.text_content}")
                seen.add(parent.node_id)

            if node.node_id not in seen:
                parts.append(f"[Retrieved - {node.title[:60]}]\n{node.text_content}")
                seen.add(node.node_id)

            for sib in self.tree.get_siblings(node.node_id):
                if sib.node_id not in seen:
                    parts.append(f"[Related - {sib.title[:60]}]\n{sib.text_content}")
                    seen.add(sib.node_id)

        return "\n\n".join(parts)


def generate_answer(query: str, context: str) -> str:
    api_key = "AIzaSyDwzI_biIrpB2FUGTrwGDfBopp3GBjhDuE"
    if not api_key:
        return "[Error] GEMINI_API_KEY not set."

    payload = {
        "system_instruction": {
            "parts": [{"text": (
                "You are a knowledgeable assistant about Avengers: Infinity War. "
                "Answer using ONLY the context provided. Be concise. "
                "If the context doesn't have enough info, say so."
            )}]
        },
        "contents": [
            {"role": "user", "parts": [{"text": f"Context:\n{context}\n\nQuestion: {query}"}]}
        ],
        "generationConfig": {"maxOutputTokens": 1000, "temperature": 0.2}
    }

    response = requests.post(
        GEMINI_URL,
        params={"key": api_key},
        headers={"Content-Type": "application/json"},
        json=payload
    )

    if response.status_code == 200:
        return response.json()["candidates"][0]["content"]["parts"][0]["text"]
    return f"[API Error {response.status_code}]: {response.text}"


class InfinityWarChatbot:
    def __init__(self, dataset_path=DATASET_PATH):
        print("=" * 60)
        print("  Avengers: Infinity War — Hybrid Tree RAG Chatbot")
        print(f"  LLM: {GEMINI_MODEL}")
        print("=" * 60)
        self.tree      = InfinityWarTree(dataset_path)
        self.retriever = HybridRetriever(self.tree)
        print("\n[Chatbot] Ready!\n")

    def ask(self, query: str, verbose=False) -> str:
        retrieved = self.retriever.retrieve(query, top_k=TOP_K)

        if verbose:
            print("\n[Retrieved Nodes]")
            for r in retrieved:
                print(f"  • {r['node'].node_id} | hybrid={r['hybrid_score']:.3f}  bm25={r['bm25_score']:.3f}  tfidf={r['tfidf_score']:.3f}")
                print(f"    {r['node'].title[:80]}")

        context = self.retriever.enrich_with_context(retrieved)

        if verbose:
            print(f"\n[Context Length] {len(context)} chars")

        return generate_answer(query, context)

    def chat(self):
        while True:
            try:
                query = input("\nYou: ").strip()
                if not query:
                    continue
                if query.lower() in ("exit", "quit", "bye"):
                    print("Goodbye!")
                    break
                print("\nBot:", self.ask(query, verbose=True))
                print("-" * 60)
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break


if __name__ == "__main__":
    bot = InfinityWarChatbot(dataset_path="/home/akhil/mlops/q2/infinity_war.json")

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print(f"\nQ: {query}")
        print(f"\nA: {bot.ask(query, verbose=True)}")
    else:
        bot.chat()