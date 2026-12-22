"""RAG 知识库：文档切分 + 智谱 embedding-3 向量化 + Qdrant 本地持久化。

- 每个用户一个 collection（rag_u_<hash>），天然多租户隔离。
- ingest：文本按字符窗口切分 → 批量 embedding → upsert。
- search：query embedding → query_points → 返回带 score 的片段。
- API Key 从环境变量读取，不落盘；数据存 backend/.rag_data。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import uuid
from pathlib import Path

import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams, Filter, FieldCondition, MatchValue, ScrollRequest

_DATA_DIR = Path(__file__).parent / ".rag_data"
if not _DATA_DIR.exists():
    _DATA_DIR.mkdir()

_ZHIPU_EMBED_URL = "https://open.bigmodel.cn/api/paas/v4/embeddings"
_DIM = 2048
# 本地向量最低相关度门槛（COSINE）：低于此值视为噪声，不召回、不触发 RAG。
# 实测无关噪声 ~0.21-0.24，相关命中通常 >0.5（测试清单 4.2 期望 >0.7），取 0.35 留足余量。
MIN_RAG_SCORE = float(os.environ.get("RAG_MIN_SCORE", "0.35"))
_client: QdrantClient | None = None
_lock = threading.Lock()


def _key() -> str:
    return os.environ.get("ZAPIKEY") or os.environ.get("ZHIPU_API_KEY") or ""


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        with _lock:
            if _client is None:
                _client = QdrantClient(path=str(_DATA_DIR))
    return _client


def _collection(user_id: str) -> str:
    h = hashlib.md5(user_id.encode()).hexdigest()[:12]
    return f"rag_u_{h}"


def _ensure_collection(user_id: str):
    c = get_client()
    name = _collection(user_id)
    if not c.collection_exists(name):
        c.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=_DIM, distance=Distance.COSINE),
        )


def embed(texts: list[str]) -> list[list[float]]:
    """调用智谱 embedding-3，返回向量列表。"""
    if not _key():
        raise RuntimeError("ZAPIKEY 未配置，无法生成向量")
    with httpx.Client(timeout=60) as client:
        resp = client.post(
            _ZHIPU_EMBED_URL,
            headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"},
            json={"model": "embedding-3", "input": texts},
        )
    if resp.status_code != 200:
        raise RuntimeError(f"embedding HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json().get("data", [])
    # 智谱返回可能按 index 顺序，显式排序
    vectors = [(d.get("index", 0), d["embedding"]) for d in data]
    vectors.sort(key=lambda x: x[0])
    return [v for _, v in vectors]


_ABBREV_PROTECT = [
    ("e.g.", "ｅｇ"), ("i.e.", "ｉｅ"), ("et al.", "ｅｔａｌ"),
    ("Fig.", "Ｆｉｇ"), ("cf.", "ｃｆ"), ("vs.", "ｖｓ"), ("No.", "Ｎｏ"),
]
_ABBREV_RESTORE = [(v, k) for k, v in _ABBREV_PROTECT]


def _split_sentences(text: str) -> list[str]:
    """句级切分：中英句尾标点 + 后随空白视为句子边界。

    - 英文缩写（e.g. / i.e. / Fig. 等）先替换成占位符保护，切完还原；
    - 数字小数点（3.5）后无空白，不会被切；
    - 大写字母/数字/中文开头（含 "1 Data Collection" 式编号标题）触发断句。
    """
    for ab, ph in _ABBREV_PROTECT:
        text = text.replace(ab, ph)
    parts = re.split(r"(?<=[。！？!?])\s*|(?<=[.!?])[ \t]+(?=[0-9A-Z\u4e00-\u9fff(\"“])", text)
    sents = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        for ph, ab in _ABBREV_RESTORE:
            p = p.replace(ph, ab)
        sents.append(p + " ")
    return sents


def chunk_text(text: str, size: int = 500, overlap: int = 80) -> list[str]:
    """句级切分（业内标准：LangChain/LlamaIndex 风格）。

    1. 空白归一化 + PDF 断词修复（行尾连字符断词 "sam- ple" → "sample"）；
    2. 先切句子，再把句子组装成 ≤ size 的块——每块起止都在句子边界；
    3. 块间保留 overlap 重叠：以"完整句子"为单位回退，起点不再是切断的半句；
    4. 超长单句（> size，常见于公式/表格行）按字符窗口硬切兜底。
    """
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    # PDF 换行断词修复："sam- ple" → "sample"（字母-空格连字在英文排版中只会来自换行断词；
    # 正常连字符如 "4-bit" 后面没有空格，不受影响）
    text = re.sub(r"([A-Za-z])- (?=[a-z])", r"\1", text)

    sentences = _split_sentences(text)

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for sent in sentences:
        # 超长单句兜底：按字符窗口硬切
        while len(sent) > size * 1.6:
            chunks.append(sent[:size])
            sent = sent[size - overlap:]
        if cur_len + len(sent) > size and cur:
            chunks.append("".join(cur).strip())
            # 从块尾回退收集完整句子作为下一块开头（重叠以句子为单位）
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(cur):
                tail.insert(0, prev)
                tail_len += len(prev)
                if tail_len >= overlap:
                    break
            cur, cur_len = tail, tail_len
        cur.append(sent)
        cur_len += len(sent)
    if cur:
        chunks.append("".join(cur).strip())
    return [c for c in chunks if c]


def ingest(user_id: str, text: str, title: str = "", source: str = "manual") -> dict:
    """入库：切分 → 向量化 → upsert。返回入库片段数。"""
    chunks = chunk_text(text)
    if not chunks:
        return {"ok": False, "error": "空文档", "chunks": 0}
    _ensure_collection(user_id)
    vectors = embed(chunks)
    c = get_client()
    name = _collection(user_id)
    points = [
        PointStruct(
            id=uuid.uuid4().hex,
            vector=vec,
            payload={"user_id": user_id, "title": title, "text": ch, "chunk": i,
                     "source": source},
        )
        for i, (ch, vec) in enumerate(zip(chunks, vectors))
    ]
    c.upsert(collection_name=name, points=points)
    return {"ok": True, "chunks": len(chunks), "title": title, "collection": name}


def search(user_id: str, query: str, top_k: int = 4, min_score: float = MIN_RAG_SCORE) -> list[dict]:
    """语义检索，返回 [{text, title, score}]。

    - 应用侧按 user_id 二次过滤兜底；
    - 相关度低于 min_score 的片段直接丢弃，避免无阈值强制召回把无关噪声塞进上下文。
    """
    _ensure_collection(user_id)
    name = _collection(user_id)
    vec = embed([query])[0]
    c = get_client()
    resp = c.query_points(
        collection_name=name,
        query=vec,
        limit=max(top_k * 4, 20),  # 多取候选，供阈值过滤后仍能凑够 top_k
        with_payload=True,
    )
    out = []
    for p in resp.points:
        payload = p.payload or {}
        # 应用侧硬隔离：collection 已按用户分，这里再校验 payload
        if payload.get("user_id") != user_id:
            continue
        if p.score < min_score:
            continue
        out.append({
            "text": payload.get("text", ""),
            "title": payload.get("title", ""),
            "score": round(p.score, 4),
        })
        if len(out) >= top_k:
            break
    return out


def stats(user_id: str) -> dict:
    """返回用户知识库统计。"""
    name = _collection(user_id)
    c = get_client()
    if not c.collection_exists(name):
        return {"user_id": user_id, "count": 0, "collection": name}
    info = c.get_collection(name)
    return {"user_id": user_id, "count": info.points_count, "collection": name}


def list_titles(user_id: str) -> dict:
    """知识库文档清单（标题 → 片段数）。

    业内标准做法（Anthropic/OpenAI RAG 指南）：把知识库内容清单注入 system prompt，
    模型"看得见"库里有什么，才会对相关问题主动发起检索——
    否则工具描述再好，模型对常识类问题也倾向于直接回答而不调用检索。
    """
    name = _collection(user_id)
    c = get_client()
    if not c.collection_exists(name):
        return {"count": 0, "titles": {}}
    points, _ = c.scroll(collection_name=name, limit=1000, with_payload=True)
    titles: dict[str, int] = {}
    for p in points:
        pl = p.payload or {}
        if pl.get("user_id") != user_id:
            continue
        t = pl.get("title") or "未命名文档"
        titles[t] = titles.get(t, 0) + 1
    return {"count": sum(titles.values()), "titles": titles}


# ---- 演示文档：知识库为空时播种，让 RAG 触发链路开箱可测 ----
_DEMO_DOCS: list[tuple[str, str]] = [
    (
        "比亚迪汽车产品线速览",
        "比亚迪乘用车产品体系分为四大板块。一、王朝网：秦（秦PLUS、秦L，紧凑级轿车）、"
        "汉（中大型轿车，含DM-i插混与EV纯电）、唐（中型SUV）、宋（宋Pro、宋L、宋PLUS，紧凑级SUV）、"
        "元（元UP、元PLUS，小型纯电SUV）。二、海洋网：海豚（小型纯电车）、海豹（中型纯电轿车，"
        "含海豹06、海豹07）、海狮（海狮05、海狮07纯电SUV）、驱逐舰05（紧凑级插混轿车）。"
        "三、高端品牌：腾势（D9 MPV、N7、N8、Z9）、方程豹（豹5、豹8硬派越野）、仰望（U8豪华越野、U9超跑）。"
        "四、动力技术线：DM-i主打经济性插混、DM-p主打性能、EV纯电（e平台3.0），"
        "2024年起部分车型搭载第五代DM技术，百公里亏电油耗低至2.9L。",
    ),
]


def seed_demo_docs(user_id: str) -> int:
    """知识库为空时播种演示文档（不覆盖已有文档）。返回入库文档数。"""
    try:
        if stats(user_id).get("count", 0) > 0:
            return 0
        n = 0
        for title, text in _DEMO_DOCS:
            try:
                ingest(user_id, text, title, source="demo")
                n += 1
            except Exception:
                continue
        return n
    except Exception:
        return 0


# =====================================================================
# 知识库管理（参考 Dify/RAGFlow 业内最佳实践：文档卡片 + 片段级 CRUD +
# 手动录入即时向量化 + 检索试验场 + 本地/远端多知识源）
# =====================================================================

def _scroll_all(user_id: str) -> list:
    c = get_client()
    name = _collection(user_id)
    if not c.collection_exists(name):
        return []
    points, _ = c.scroll(collection_name=name, limit=1000, with_payload=True)
    return [p for p in points if (p.payload or {}).get("user_id") == user_id]


def list_documents(user_id: str) -> list[dict]:
    """文档卡片列表：标题、片段数、字符数、来源（手动/文件/演示）。"""
    by_title: dict[str, dict] = {}
    for p in _scroll_all(user_id):
        pl = p.payload or {}
        t = pl.get("title") or "未命名文档"
        d = by_title.setdefault(t, {"title": t, "chunks": 0, "chars": 0,
                                    "source": pl.get("source", "manual")})
        d["chunks"] += 1
        d["chars"] += len(pl.get("text", ""))
    return sorted(by_title.values(), key=lambda x: -x["chunks"])


def list_chunks(user_id: str, title: str) -> list[dict]:
    """某文档的片段列表（按 chunk 序号）。"""
    out = []
    for p in _scroll_all(user_id):
        pl = p.payload or {}
        if (pl.get("title") or "未命名文档") != title:
            continue
        out.append({
            "id": str(p.id),
            "text": pl.get("text", ""),
            "chunk": pl.get("chunk", 0),
            "source": pl.get("source", "manual"),
        })
    out.sort(key=lambda x: x["chunk"])
    return out


def add_chunk(user_id: str, title: str, text: str, source: str = "manual") -> dict:
    """手动新增知识片段：即刻向量化入库（所见即所得）。"""
    text = (text or "").strip()
    if not text:
        return {"ok": False, "error": "片段内容为空"}
    _ensure_collection(user_id)
    vec = embed([text])[0]
    c = get_client()
    existing = list_chunks(user_id, title)
    pid = uuid.uuid4().hex
    c.upsert(collection_name=_collection(user_id), points=[PointStruct(
        id=pid, vector=vec,
        payload={"user_id": user_id, "title": title, "text": text,
                 "chunk": len(existing), "source": source},
    )])
    return {"ok": True, "id": pid, "chunks": len(existing) + 1}


def update_chunk(user_id: str, point_id: str, text: str) -> dict:
    """编辑片段：重新向量化后原位替换（Qdrant 向量不可原地改 → 删旧写新同 id）。"""
    text = (text or "").strip()
    if not text:
        return {"ok": False, "error": "片段内容为空"}
    c = get_client()
    pts = c.retrieve(collection_name=_collection(user_id), ids=[point_id], with_payload=True)
    if not pts:
        return {"ok": False, "error": "片段不存在"}
    pl = pts[0].payload or {}
    if pl.get("user_id") != user_id:
        return {"ok": False, "error": "无权操作该片段"}
    vec = embed([text])[0]
    c.delete(collection_name=_collection(user_id), points_selector=[point_id])
    c.upsert(collection_name=_collection(user_id), points=[PointStruct(
        id=point_id, vector=vec,
        payload={**pl, "text": text, "source": pl.get("source", "manual")},
    )])
    return {"ok": True, "id": point_id}


def delete_chunk(user_id: str, point_id: str) -> dict:
    c = get_client()
    pts = c.retrieve(collection_name=_collection(user_id), ids=[point_id], with_payload=True)
    if not pts or (pts[0].payload or {}).get("user_id") != user_id:
        return {"ok": False, "error": "片段不存在或无权操作"}
    c.delete(collection_name=_collection(user_id), points_selector=[point_id])
    return {"ok": True}


def delete_document(user_id: str, title: str) -> dict:
    """删除整个文档（其全部片段）。"""
    pts = [p.id for p in _scroll_all(user_id)
           if (p.payload or {}).get("title") == title]
    if not pts:
        return {"ok": False, "error": "文档不存在"}
    get_client().delete(collection_name=_collection(user_id), points_selector=pts)
    return {"ok": True, "deleted": len(pts)}


# ---- 文件解析（md / txt / pdf 文本层；需要 OCR 的 pdf 不支持，直接报错提示）----

def extract_text(filename: str, data: bytes) -> str:
    """从上传文件提取纯文本。md/txt 按 UTF-8 解码；pdf 用 pypdf 抽取文本层。"""
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        from io import BytesIO
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(data))
        pages = []
        for pg in reader.pages:
            t = pg.extract_text() or ""
            if t.strip():
                pages.append(t)
        text = "\n".join(pages)
        if not text.strip():
            raise ValueError("PDF 中没有可提取的文本层（可能是扫描件，需要 OCR，暂不支持）")
        return text
    if name.endswith((".md", ".markdown", ".txt", ".text")):
        return data.decode("utf-8", errors="replace")
    raise ValueError(f"不支持的文件类型：{name or '未知'}（支持 .md / .txt / .pdf）")


def ingest_file(user_id: str, filename: str, data: bytes, title: str = "") -> dict:
    """上传文件入库：解析 → 切分 → 向量化 → upsert。"""
    text = extract_text(filename, data)
    return ingest(user_id, text, title=title or filename, source="file")


# ---- 远端知识库：智谱开放平台知识库（llm-application open API）----

_ZHIPU_KB_BASE = "https://open.bigmodel.cn/api/llm-application/open"


def _remote_headers() -> dict:
    return {"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"}


def remote_list() -> list[dict]:
    """列出智谱开放平台上的个人知识库（GET /knowledge）。"""
    if not _key():
        raise RuntimeError("ZAPIKEY 未配置，无法访问智谱知识库")
    with httpx.Client(timeout=30) as client:
        resp = client.get(f"{_ZHIPU_KB_BASE}/knowledge",
                          params={"page": 1, "size": 50}, headers=_remote_headers())
    if resp.status_code != 200:
        raise RuntimeError(f"智谱知识库列表 HTTP {resp.status_code}: {resp.text[:200]}")
    body = resp.json()
    if body.get("code") not in (200, 2000000000, None):
        raise RuntimeError(f"智谱知识库列表失败: {str(body.get('message'))[:200]}")
    items = (body.get("data") or {}).get("list") or []
    return [{
        "id": it.get("id", ""),
        "name": it.get("name", ""),
        "description": it.get("description", ""),
        "document_size": it.get("document_size", 0),
        "word_num": it.get("word_num", 0),
    } for it in items]


def remote_retrieve(query: str, knowledge_ids: list[str], top_k: int = 4) -> list[dict]:
    """检索智谱远端知识库（POST /knowledge/retrieve，混合检索）。"""
    if not _key():
        raise RuntimeError("ZAPIKEY 未配置，无法访问智谱知识库")
    if not knowledge_ids:
        return []
    payload = {"query": query, "knowledge_ids": knowledge_ids,
               "top_k": top_k, "recall_method": "mixed"}
    with httpx.Client(timeout=60) as client:
        resp = client.post(f"{_ZHIPU_KB_BASE}/knowledge/retrieve",
                           json=payload, headers=_remote_headers())
    if resp.status_code != 200:
        raise RuntimeError(f"智谱知识库检索 HTTP {resp.status_code}: {resp.text[:200]}")
    body = resp.json()
    if body.get("code") not in (200, 2000000000, None):
        raise RuntimeError(f"智谱知识库检索失败: {str(body.get('message'))[:200]}")
    out = []
    for it in body.get("data") or []:
        meta = it.get("metadata") or {}
        out.append({
            "text": it.get("text", ""),
            "title": meta.get("doc_name") or "智谱知识库",
            "score": round(float(it.get("score", 0)), 4),
            "source": "remote",
        })
    return out


# ---- 远端知识库绑定（每用户；持久化 .traces/remote_kb.json）----

_REMOTE_FILE = Path(__file__).parent / ".traces" / "remote_kb.json"


def load_bindings() -> dict[str, list[dict]]:
    if _REMOTE_FILE.exists():
        try:
            return json.loads(_REMOTE_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_bindings(bindings: dict[str, list[dict]]) -> None:
    trace_dir = _REMOTE_FILE.parent
    if not trace_dir.exists():
        trace_dir.mkdir()
    _REMOTE_FILE.write_text(
        json.dumps(bindings, ensure_ascii=False, indent=2), encoding="utf-8")


def bound_kb_ids(user_id: str) -> list[dict]:
    """该用户已绑定的远端知识库 [{id, name}]。"""
    return load_bindings().get(user_id, [])


def set_bound_kbs(user_id: str, items: list[dict]) -> list[dict]:
    """绑定远端知识库（items: [{id, name}]）。"""
    bindings = load_bindings()
    clean = [{"id": str(i.get("id", "")).strip(), "name": str(i.get("name", "")).strip()}
             for i in items if str(i.get("id", "")).strip()]
    bindings[user_id] = clean
    save_bindings(bindings)
    return clean


def search_hybrid(user_id: str, query: str, top_k: int = 4) -> list[dict]:
    """混合检索：本地私有库 + 已绑定的智谱远端库。

    业内做法（Dify 多知识源召回）：本地与远端的分数体系不同（不可直接混排），
    按来源配额合并——本地保底一半槽位，其余按分数从远端+剩余本地补齐；
    远端失败降级为仅本地，不阻塞主流程；结果带 source 标注供引用溯源。
    """
    local = search(user_id, query, top_k=top_k)
    for h in local:
        h["source"] = "local"
    remote: list[dict] = []
    ids = [b["id"] for b in bound_kb_ids(user_id)]
    if ids:
        try:
            remote = remote_retrieve(query, ids, top_k=top_k)
        except Exception:
            remote = []  # 远端降级：本地结果不受影响
    # 配额合并：本地保底一半，避免远端分数体系不同把本地全部挤出
    half = max(1, top_k // 2) if remote else top_k
    picked = local[:half]
    rest = sorted(remote + local[half:], key=lambda h: -h.get("score", 0))
    return (picked + rest)[:top_k]


def should_retrieve(user_id: str, query: str) -> dict:
    """RAG 门控：判断本轮是否值得挂载 rag_search 工具并注入知识库清单。

    分层判断，尽量避免对无关闲聊/常识问题误触发检索：
    1) 本地无片段且未绑定远端库 → 直接不启用（零成本）；
    2) 用本地语义检索做轻量预判，最高相关度 >= MIN_RAG_SCORE → 启用；
    3) 本地未命中但绑定了远端库 → 启用（远端无法本地预判，交给模型按需决定，
       但工具描述与清单注入已收紧为「主题明确相关才检索」）；
    4) 其余 → 不启用，本轮不挂载 rag_search、不注入知识库清单，主模型一轮直接作答。

    返回 {"enabled": bool, "reason": str, "topScore": float}，便于调试与可视化。
    """
    try:
        titles = list_titles(user_id)
        bound = bound_kb_ids(user_id)
    except Exception:
        return {"enabled": False, "reason": "知识库清单读取失败", "topScore": 0.0}
    local_n = titles.get("count", 0)
    remote_n = len(bound)
    if not local_n and not remote_n:
        return {"enabled": False, "reason": "知识库为空", "topScore": 0.0}
    top = 0.0
    if local_n:
        try:
            hits = search(user_id, query, top_k=1)
            top = hits[0]["score"] if hits else 0.0
        except Exception:
            top = 0.0
        if top >= MIN_RAG_SCORE:
            return {"enabled": True, "reason": "本地命中", "topScore": top}
    if remote_n:
        return {"enabled": True, "reason": "已绑定远端知识库", "topScore": top}
    return {"enabled": False, "reason": "与知识库主题不相关", "topScore": top}


def rag_search_tool_def() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": (
                "从用户的私有知识库中检索与当前问题明确相关的文档片段。"
                "仅当问题涉及知识库清单中列出的具体文档主题（如文档标题、专有名词、"
                "项目/人物/数据等）时才调用本工具；闲聊、常识问答或与知识库主题无关的"
                "问题请直接用自身知识回答，不要调用本工具。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或问题"},
                },
                "required": ["query"],
            },
        },
    }
