#!/usr/bin/env python3
"""
Train & pack MiniAI-17MB (Full 17 MB Edition) brain.bin on GitHub Actions.
Zero fake padding — uses the full ~16.5-16.8 MB budget for REAL capacity:
  1. Large INT8 Neural Intent Classifier (24576 x 256 -> 14 intents, ~6.0 MB)
  2. Large INT8 Randomized-SVD Semantic Projection (24576 x 192, ~4.5 MB)
  3. Thousands of real Indonesian Wikipedia articles (id.wikipedia.org) + curated Q&A (~5-6 MB)
  4. Zero-copy UTF-8 string pool (mmap directly from APK, no decompression RAM)
"""
import argparse
import json
import math
import os
import random
import re
import struct
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

MAGIC = 0x41494E4D  # "MNIA"
VERSION = 1

INTENT_NAMES = [
    "greeting",
    "farewell",
    "identity",
    "thanks",
    "help",
    "math",
    "time_date",
    "web_search",
    "wiki_search",
    "open_browser",
    "remember",
    "recall",
    "smalltalk",
    "knowledge",
]

WIKI_CATEGORIES_ID = [
    "Kategori:Ilmu_komputer",
    "Kategori:Kecerdasan_buatan",
    "Kategori:Teknologi_informasi",
    "Kategori:Bahasa_pemrograman",
    "Kategori:Sistem_operasi",
    "Kategori:Perangkat_keras_komputer",
    "Kategori:Internet",
    "Kategori:Fisika",
    "Kategori:Kimia",
    "Kategori:Biologi",
    "Kategori:Matematika",
    "Kategori:Astronomi",
    "Kategori:Tata_Surya",
    "Kategori:Sejarah_Indonesia",
    "Kategori:Provinsi_di_Indonesia",
    "Kategori:Kota_di_Indonesia",
    "Kategori:Pulau_di_Indonesia",
    "Kategori:Gunung_di_Indonesia",
    "Kategori:Pahlawan_nasional_Indonesia",
    "Kategori:Budaya_Indonesia",
    "Kategori:Masakan_Indonesia",
    "Kategori:Negara_di_Asia",
    "Kategori:Negara_di_Eropa",
    "Kategori:Sejarah_dunia",
    "Kategori:Kesehatan",
    "Kategori:Penyakit",
    "Kategori:Organ_manusia",
    "Kategori:Ilmuwan",
    "Kategori:Ekonomi",
    "Kategori:Olahraga",
    "Kategori:Mamalia",
    "Kategori:Burung",
    "Kategori:Tumbuhan",
    "Kategori:Energi",
    "Kategori:Lingkungan",
    "Kategori:Psikologi",
    "Kategori:Geografi",
]

WIKI_TOPICS_ID = [
    # Sains & Teknologi inti
    "Kecerdasan buatan", "Pembelajaran mesin", "Jaringan saraf tiruan", "Algoritma",
    "Komputer", "Internet", "Sistem operasi", "Linux", "Android (sistem operasi)",
    "Bahasa pemrograman", "C (bahasa pemrograman)", "Python (bahasa pemrograman)",
    "Java (bahasa pemrograman)", "JavaScript", "HTML", "CSS", "Basis data",
    "Kriptografi", "Komputasi awan", "Keamanan komputer", "Perangkat lunak",
    "Perangkat keras", "Unit pemroses sentral", "Unit pemroses grafis", "Memori akses acak",
    "Cakram padat", "Transistor", "Mikroprosesor", "Komputer kuantum", "Robotika",
    "OpenGL", "Git", "GitHub", "JSON", "HTTP", "HTTPS", "DNS", "TCP/IP",
    "Kompresi data", "Enkripsi", "Jaringan komputer", "Server", "Peramban web",
    "Mesin pencari", "Wikipedia", "Termux", "ARM (arsitektur)",
    "Wi-Fi", "Bluetooth", "GPS", "5G", "USB", "Baterai ion litium",
    "Blockchain", "Bitcoin", "Kecerdasan buatan generatif",
    # Indonesia
    "Indonesia", "Jakarta", "Bandung", "Surabaya", "Yogyakarta", "Medan",
    "Semarang", "Makassar", "Denpasar", "Bali", "Jawa", "Sumatra", "Kalimantan",
    "Sulawesi", "Papua", "Nusantara (kota)", "Pancasila", "UUD 1945",
    "Proklamasi Kemerdekaan Indonesia", "Soekarno", "Mohammad Hatta",
    "Bacharuddin Jusuf Habibie", "R.A. Kartini", "Diponegoro", "Sudirman",
    "Ki Hajar Dewantara", "Gajah Mada", "Majapahit", "Sriwijaya", "Borobudur",
    "Candi Prambanan", "Danau Toba", "Gunung Semeru", "Gunung Merapi",
    "Gunung Bromo", "Gunung Rinjani", "Gunung Krakatau", "Puncak Jaya",
    "Raja Ampat", "Komodo", "Orangutan", "Batik", "Wayang", "Angklung",
    "Gamelan", "Rendang", "Nasi goreng", "Sate", "Soto", "Bahasa Indonesia",
    "Rupiah", "Bank Indonesia", "Sumpah Pemuda",
    # Tokoh & Sains
    "Albert Einstein", "Isaac Newton", "Nikola Tesla", "Thomas Alva Edison",
    "Galileo Galilei", "Marie Curie", "Charles Darwin", "Stephen Hawking",
    "Alan Turing", "Ada Lovelace", "Linus Torvalds", "Tim Berners-Lee",
    "Alexander Graham Bell", "Wright bersaudara", "Michael Faraday",
    "Al-Khwarizmi", "Ibnu Sina", "Leonardo da Vinci", "Aristoteles",
    "Gravitasi", "Fotosintesis", "DNA", "RNA", "Tata Surya", "Matahari",
    "Bumi", "Bulan", "Mars", "Jupiter", "Saturnus", "Lubang hitam", "Bima Sakti",
]


def fnv1a_32(s: str) -> int:
    h = 2166136261
    for b in s.encode("utf-8", errors="ignore"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def tokenize(text: str) -> list[str]:
    norm = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [t for t in norm.split() if len(t) >= 1]


def extract_intent_features(text: str, feat_buckets: int) -> dict[int, float]:
    """Must match native/brain_engine.c extract_intent_features() EXACTLY."""
    feats: dict[int, float] = {}
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    if not clean:
        return feats

    words = clean.split()
    for w in words:
        b = fnv1a_32("w:" + w) % feat_buckets
        feats[b] = feats.get(b, 0.0) + 1.6
        padded = f"<{w}>"
        n = len(padded)
        if n >= 3:
            for i in range(n - 2):
                b3 = fnv1a_32("c3:" + padded[i:i + 3]) % feat_buckets
                feats[b3] = feats.get(b3, 0.0) + 0.45
        if n >= 4:
            for i in range(n - 3):
                b4 = fnv1a_32("c4:" + padded[i:i + 4]) % feat_buckets
                feats[b4] = feats.get(b4, 0.0) + 0.35

    for i in range(len(words) - 1):
        bg = f"b:{words[i]}_{words[i + 1]}"
        b = fnv1a_32(bg) % feat_buckets
        feats[b] = feats.get(b, 0.0) + 1.2

    if any(ch in text for ch in "+*/^%") and any(ch.isdigit() for ch in text):
        b = fnv1a_32("s:has_math") % feat_buckets
        feats[b] = feats.get(b, 0.0) + 2.5
    if "http://" in text.lower() or "https://" in text.lower() or ".com" in text.lower() or ".org" in text.lower():
        b = fnv1a_32("s:has_url") % feat_buckets
        feats[b] = feats.get(b, 0.0) + 2.5
    if "?" in text:
        b = fnv1a_32("s:has_qmark") % feat_buckets
        feats[b] = feats.get(b, 0.0) + 0.6

    norm = math.sqrt(sum(v * v for v in feats.values()))
    if norm > 1e-8:
        inv = 1.0 / norm
        for k in list(feats.keys()):
            feats[k] *= inv
    return feats


STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
    "adalah", "sebagai", "dalam", "tidak", "atau", "juga", "dapat", "bisa",
    "ada", "oleh", "akan", "saat", "karena", "lebih", "sangat", "secara",
    "sebuah", "suatu", "mereka", "kita", "kami", "kamu", "saya", "aku",
    "apa", "siapa", "kapan", "dimana", "mengapa", "kenapa", "bagaimana",
    "berapa", "ya", "dong", "sih", "nih", "deh", "kok", "kan", "pun", "lah",
    "nya", "tersebut", "hingga", "sampai", "seperti", "antara", "the", "is",
    "of", "and", "to", "in", "a", "an", "pada", "merupakan", "yaitu",
}


def token_bucket(tok: str, idf_buckets: int) -> int:
    return fnv1a_32("t:" + tok) % idf_buckets


def clean_wiki_summary(text: str, max_chars: int = 850) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if last_dot > 180:
        return cut[:last_dot + 1].strip()
    return cut.rsplit(" ", 1)[0].strip() + "."


def api_get_json(url: str, headers: dict, timeout: int = 15):
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def make_wiki_record(title: str, extract: str, fullurl: str) -> dict | None:
    title = title.strip()
    extract = clean_wiki_summary(extract, max_chars=850)
    if not title or len(extract) < 55:
        return None
    if title.startswith(("Daftar ", "Kategori:", "Templat:", "Wikipedia:", "Berkas:")):
        return None
    clean_title = re.sub(r"\s*\([^)]*\)\s*", "", title).strip()
    if len(clean_title) < 2:
        return None
    toks = [t for t in tokenize(clean_title + " " + extract) if t not in STOPWORDS_ID and len(t) >= 2]
    kw_seen = set()
    kws = []
    for t in toks:
        if t not in kw_seen:
            kw_seen.add(t)
            kws.append(t)
        if len(kws) >= 34:
            break
    return {
        "q": f"apa itu {clean_title.lower()} siapa itu {clean_title.lower()} jelaskan {clean_title.lower()}",
        "a": f"{clean_title}: {extract}",
        "k": " ".join(kws),
        "url": fullurl.strip(),
        "intent_id": 2,
    }


def fetch_wiki_corpus(
    seed_topics: list[str],
    categories: list[str],
    max_text_bytes: int,
    max_items: int,
    max_seconds: int = 150,
) -> list[dict]:
    t0 = time.monotonic()
    headers = {"User-Agent": "MiniAI17MB-Trainer/2.1 (https://github.com/lauraayuchyntia-blip/mini-ai-17mb)"}
    seen_titles = set()
    titles_queue: list[str] = []

    def add_title(t: str):
        tl = t.lower().strip()
        if not tl or tl in seen_titles:
            return
        if t.startswith(("Daftar ", "Kategori:", "Templat:", "Wikipedia:", "Berkas:", "Portal:")):
            return
        seen_titles.add(tl)
        titles_queue.append(t.strip())

    for t in seed_topics:
        add_title(t)

    # 1. Harvest titles from diverse Indonesian Wikipedia categories in parallel
    print(f"[wiki] Discovering titles from {len(categories)} Indonesian categories...", flush=True)
    def fetch_cat(cat: str) -> list[str]:
        params = urllib.parse.urlencode({
            "action": "query",
            "format": "json",
            "list": "categorymembers",
            "cmtitle": cat,
            "cmnamespace": "0",
            "cmtype": "page",
            "cmlimit": "150",
        })
        try:
            data = api_get_json(f"https://id.wikipedia.org/w/api.php?{params}", headers, timeout=8)
            return [m.get("title", "") for m in data.get("query", {}).get("categorymembers", [])]
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=4) as ex:
        for titles in ex.map(fetch_cat, categories):
            for t in titles:
                add_title(t)
            if time.monotonic() - t0 > 35:
                break

    print(f"[wiki] Collected {len(titles_queue)} candidate titles in {time.monotonic()-t0:.1f}s", flush=True)

    # 2. Fetch extracts in polite parallel batches with a hard wall-clock budget
    records: list[dict] = []
    seen_rec = set()
    est_bytes = 0
    batch_size = 20
    batches = [titles_queue[i:i + batch_size] for i in range(0, len(titles_queue), batch_size)]

    def fetch_batch(batch: list[str]) -> list[dict]:
        params = urllib.parse.urlencode({
            "action": "query",
            "format": "json",
            "prop": "extracts|info",
            "inprop": "url",
            "exintro": "1",
            "explaintext": "1",
            "exchars": "900",
            "exlimit": "20",
            "redirects": "1",
            "titles": "|".join(batch),
        })
        try:
            data = api_get_json(f"https://id.wikipedia.org/w/api.php?{params}", headers, timeout=10)
            out = []
            for _, p in data.get("query", {}).get("pages", {}).items():
                if "missing" in p:
                    continue
                rec = make_wiki_record(p.get("title", ""), p.get("extract", ""), p.get("fullurl", ""))
                if rec is not None:
                    out.append(rec)
            return out
        except Exception:
            return []

    done_batches = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        # Submit in chunks so we stop immediately when byte or time budget is hit
        wave_size = 16
        for w_start in range(0, len(batches), wave_size):
            if len(records) >= max_items or est_bytes >= max_text_bytes or (time.monotonic() - t0) >= max_seconds:
                break
            wave = batches[w_start:w_start + wave_size]
            futs = [ex.submit(fetch_batch, b) for b in wave]
            for fut in as_completed(futs):
                done_batches += 1
                for rec in fut.result():
                    key = rec["a"][:48].lower()
                    if key in seen_rec:
                        continue
                    rec_bytes = (
                        len(rec["q"].encode("utf-8", "ignore"))
                        + len(rec["a"].encode("utf-8", "ignore"))
                        + len(rec["k"].encode("utf-8", "ignore"))
                        + len(rec["url"].encode("utf-8", "ignore"))
                        + 4
                    )
                    if est_bytes + rec_bytes > max_text_bytes or len(records) >= max_items:
                        break
                    seen_rec.add(key)
                    records.append(rec)
                    est_bytes += rec_bytes
            print(f"[wiki] wave done ({done_batches}/{len(batches)}): {len(records)} articles, {est_bytes/(1024*1024):.2f} MB, {time.monotonic()-t0:.1f}s", flush=True)

    return records


def augment_intent_samples(intents_dict: dict[str, list[str]], rng: random.Random) -> tuple[list[str], list[int]]:
    prefixes = ["", "tolong ", "bisa ", "eh ", "min ", "bro ", "ai ", "coba ", "gan ", "halo "]
    suffixes = ["", " ya", " dong", "?", " nih", " sekarang", " plis", " dong ya"]
    samples: list[str] = []
    labels: list[int] = []

    for idx, name in enumerate(INTENT_NAMES):
        base = list(intents_dict.get(name, []))
        for text in base:
            samples.append(text)
            labels.append(idx)
            for _ in range(4):
                p = rng.choice(prefixes)
                s = rng.choice(suffixes)
                samples.append((p + text + s).strip())
                labels.append(idx)

    math_idx = INTENT_NAMES.index("math")
    for _ in range(60):
        a = rng.randint(1, 999)
        b = rng.randint(1, 200)
        op = rng.choice(["+", "-", "*", "/", "^"])
        if op == "^":
            b = rng.randint(2, 5)
        samples.append(rng.choice([
            f"{a} {op} {b}", f"hitung {a} {op} {b}",
            f"berapa {a} {op} {b}?", f"hasil {a} {op} {b}"
        ]))
        labels.append(math_idx)

    wiki_idx = INTENT_NAMES.index("wiki_search")
    web_idx = INTENT_NAMES.index("web_search")
    know_idx = INTENT_NAMES.index("knowledge")
    topics_short = [
        "indonesia", "gravitasi", "ai", "cpu", "termux", "sejarah", "bitcoin",
        "jakarta", "python", "linux", "android", "hujan", "komodo", "rendang",
        "borobudur", "mars", "jupiter", "einstein", "newton", "fotosintesis",
    ]
    for tp in topics_short:
        samples.append(f"apa itu {tp}"); labels.append(know_idx)
        samples.append(f"jelaskan {tp}"); labels.append(know_idx)
        samples.append(f"siapa itu {tp}"); labels.append(know_idx)
        samples.append(f"wikipedia {tp}"); labels.append(wiki_idx)
        samples.append(f"cari di wiki tentang {tp}"); labels.append(wiki_idx)
        samples.append(f"cari {tp} terbaru di internet"); labels.append(web_idx)
        samples.append(f"search {tp}"); labels.append(web_idx)

    br_idx = INTENT_NAMES.index("open_browser")
    for site in ["google", "youtube", "github", "wikipedia", "kompas", "detik", "https://example.com"]:
        samples.append(f"buka {site}"); labels.append(br_idx)
        samples.append(f"buka {site} di browser"); labels.append(br_idx)

    rem_idx = INTENT_NAMES.index("remember")
    rec_idx = INTENT_NAMES.index("recall")
    for fact in ["saya suka bakso", "jadwal kuliah senin", "nomor loker 12", "nama kucingku miko", "tinggal di surabaya"]:
        samples.append(f"ingat {fact}"); labels.append(rem_idx)
        samples.append(f"catat {fact}"); labels.append(rem_idx)
    for rq in ["apa catatan saya", "cek memori", "ingat apa saja", "lihat ingatan", "lupakan catatan"]:
        samples.append(rq); labels.append(rec_idx)

    return samples, labels


def train_intent_mlp(
    samples: list[str],
    labels: list[int],
    feat_buckets: int,
    hidden_dim: int,
    num_classes: int,
    epochs: int = 28,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    feat_list = [extract_intent_features(s, feat_buckets) for s in samples]
    y_arr = np.array(labels, dtype=np.int32)

    n = len(samples)
    perm = rng.permutation(n)
    val_n = max(1, int(n * 0.10))
    val_idx = perm[:val_n]
    tr_idx = perm[val_n:]

    W1 = rng.normal(0.0, 0.06, size=(feat_buckets, hidden_dim)).astype(np.float32)
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    W2 = rng.normal(0.0, math.sqrt(2.0 / (hidden_dim + num_classes)), size=(hidden_dim, num_classes)).astype(np.float32)
    b2 = np.zeros(num_classes, dtype=np.float32)

    lr = 0.08
    wd = 1e-4

    def eval_acc(indices):
        correct = 0
        for i in indices:
            h = b1.copy()
            for k, v in feat_list[i].items():
                h += W1[k] * v
            h = np.maximum(0.0, h)
            logits = h @ W2 + b2
            if int(np.argmax(logits)) == int(y_arr[i]):
                correct += 1
        return correct / max(1, len(indices))

    for ep in range(epochs):
        order = rng.permutation(tr_idx)
        loss_sum = 0.0
        for i in order:
            feats = feat_list[i]
            yi = int(y_arr[i])
            h_pre = b1.copy()
            for k, v in feats.items():
                h_pre += W1[k] * v
            h = np.maximum(0.0, h_pre)
            logits = h @ W2 + b2
            logits -= np.max(logits)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l)
            loss_sum += -math.log(max(float(probs[yi]), 1e-8))

            dlogits = probs
            dlogits[yi] -= 1.0

            dW2 = np.outer(h, dlogits)
            dh = W2 @ dlogits
            dh[h_pre <= 0.0] = 0.0

            W2 -= lr * (dW2 + wd * W2)
            b2 -= lr * dlogits
            b1 -= lr * dh
            for k, v in feats.items():
                W1[k] -= lr * (dh * v + wd * W1[k])

        lr *= 0.93
        if (ep + 1) in (1, 10, 20, epochs):
            print(f"[intent] epoch {ep+1:2d}/{epochs} loss={loss_sum/len(tr_idx):.4f} train_acc={eval_acc(tr_idx):.3f} val_acc={eval_acc(val_idx):.3f}")

    w1_scale = (float(np.max(np.abs(W1))) or 1.0) / 127.0
    W1_q = np.clip(np.round(W1 / w1_scale), -127, 127).astype(np.int8)
    w2_scale = (float(np.max(np.abs(W2))) or 1.0) / 127.0
    W2_q = np.clip(np.round(W2 / w2_scale), -127, 127).astype(np.int8)

    correct = 0
    for i in val_idx:
        h = b1.copy()
        for k, v in feat_list[i].items():
            h += (W1_q[k].astype(np.float32) * w1_scale) * v
        h = np.maximum(0.0, h)
        logits = h @ (W2_q.astype(np.float32) * w2_scale) + b2
        if int(np.argmax(logits)) == int(y_arr[i]):
            correct += 1
    print(f"[intent] INT8 quantized val_acc={correct / max(1, len(val_idx)):.3f}")
    return W1_q, b1, W2_q, b2, w1_scale, w2_scale


def build_semantic_embeddings_fast(qa_records: list[dict], idf_buckets: int, embed_dim: int, seed: int = 123):
    """
    Fast Randomized Truncated SVD over sparse TF-IDF (no huge dense matrix needed!).
    Handles 5,000+ docs x 24,576 buckets in ~2 seconds on GitHub Actions CPU.
    """
    n_docs = len(qa_records)
    df = np.zeros(idf_buckets, dtype=np.float32)
    doc_tf_list: list[dict[int, float]] = []

    for rec in qa_records:
        text = f"{rec['q']} {rec['k']}"
        toks = [t for t in tokenize(text) if t not in STOPWORDS_ID and len(t) >= 2]
        cnt = Counter(toks)
        tf_map: dict[int, float] = {}
        seen_b = set()
        for t, c in cnt.items():
            b = token_bucket(t, idf_buckets)
            tf_map[b] = tf_map.get(b, 0.0) + (1.0 + math.log(c))
            if b not in seen_b:
                seen_b.add(b)
                df[b] += 1.0
        doc_tf_list.append(tf_map)

    idf = (np.log((n_docs + 1.5) / (df + 0.5)) + 1.0).astype(np.float32)

    # Precompute sparse normalized (doc, bucket, weight) tuples
    rows_b = []
    rows_w = []
    for tf_map in doc_tf_list:
        bs = np.fromiter(tf_map.keys(), dtype=np.int32)
        ws = np.array([tf_map[int(b)] * idf[int(b)] for b in bs], dtype=np.float32)
        norm = float(np.linalg.norm(ws))
        if norm > 1e-8:
            ws /= norm
        rows_b.append(bs)
        rows_w.append(ws)

    # Randomized SVD: Omega (idf_buckets x k_over) -> Y = X @ Omega -> QR -> B = Q^T @ X
    rng = np.random.default_rng(seed)
    k_over = min(embed_dim + 16, max(8, n_docs - 1))
    Omega = rng.normal(0.0, 1.0 / math.sqrt(k_over), size=(idf_buckets, k_over)).astype(np.float32)

    Y = np.zeros((n_docs, k_over), dtype=np.float32)
    for i in range(n_docs):
        bs = rows_b[i]
        if bs.size:
            Y[i] = rows_w[i] @ Omega[bs]

    # Power iteration (1 step) for sharper singular vectors
    Z = np.zeros((idf_buckets, k_over), dtype=np.float32)
    for i in range(n_docs):
        bs = rows_b[i]
        if bs.size:
            np.add.at(Z, bs, np.outer(rows_w[i], Y[i]))
    Y.fill(0.0)
    for i in range(n_docs):
        bs = rows_b[i]
        if bs.size:
            Y[i] = rows_w[i] @ Z[bs]

    Q, _ = np.linalg.qr(Y, mode="reduced")  # (n_docs, k_over)
    B = np.zeros((idf_buckets, k_over), dtype=np.float32)  # X^T @ Q
    for i in range(n_docs):
        bs = rows_b[i]
        if bs.size:
            np.add.at(B, bs, np.outer(rows_w[i], Q[i]))

    # Orthogonalize B directly (fast!) via QR on (idf_buckets, k_over)
    Q_feat, R_feat = np.linalg.qr(B, mode="reduced")  # (idf_buckets, k_over)
    _, _, Vt_small = np.linalg.svd(R_feat, full_matrices=False)
    proj_full = Q_feat @ Vt_small.T  # (idf_buckets, k_over)

    proj = np.zeros((idf_buckets, embed_dim), dtype=np.float32)
    take = min(embed_dim, proj_full.shape[1])
    proj[:, :take] = proj_full[:, :take]
    if take < embed_dim:
        proj[:, take:] = rng.normal(0.0, 1.0 / math.sqrt(embed_dim), size=(idf_buckets, embed_dim - take)).astype(np.float32)

    proj_scale = (float(np.max(np.abs(proj))) or 1.0) / 127.0
    proj_q = np.clip(np.round(proj / proj_scale), -127, 127).astype(np.int8)

    qa_emb_q = np.zeros((n_docs, embed_dim), dtype=np.int8)
    qa_norms = np.zeros(n_docs, dtype=np.float32)
    for i, tf_map in enumerate(doc_tf_list):
        vec = np.zeros(embed_dim, dtype=np.float32)
        for b, w in tf_map.items():
            vec += (w * idf[b]) * (proj_q[b].astype(np.float32) * proj_scale)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            unit = vec / norm
            scale = (float(np.max(np.abs(unit))) or 1.0) / 127.0
            qa_emb_q[i] = np.clip(np.round(unit / scale), -127, 127).astype(np.int8)
            qa_norms[i] = scale
        else:
            qa_norms[i] = 1.0

    return idf, proj_q, proj_scale, qa_emb_q, qa_norms


def align4(buf: bytearray):
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", default="data/seed_knowledge.json")
    parser.add_argument("--out", default="build/brain.bin")
    parser.add_argument("--fetch-wiki", action="store_true", default=False)
    parser.add_argument("--max-wiki", type=int, default=6000)
    parser.add_argument("--target-brain-mb", type=float, default=16.75)
    parser.add_argument("--feat-buckets", type=int, default=24576)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--idf-buckets", type=int, default=24576)
    parser.add_argument("--embed-dim", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=28)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.seed, "r", encoding="utf-8") as f:
        seed_data = json.load(f)

    intents_dict = seed_data["intents"]
    qa_records = []
    seed_str_bytes = 0
    for item in seed_data["qa"]:
        rec = {
            "q": item["q"].strip(),
            "a": item["a"].strip(),
            "k": item.get("k", "").strip(),
            "url": item.get("url", "").strip(),
            "intent_id": 0,
        }
        qa_records.append(rec)
        seed_str_bytes += len(rec["q"].encode()) + len(rec["a"].encode()) + len(rec["k"].encode()) + 4

    # Compute exact remaining byte budget for Wikipedia articles + qa_emb + qa_meta
    fixed_bytes = (
        96
        + (args.feat_buckets * args.hidden_dim)
        + (args.hidden_dim * 4)
        + (args.hidden_dim * len(INTENT_NAMES))
        + (len(INTENT_NAMES) * 4)
        + (args.idf_buckets * 4)
        + (args.idf_buckets * args.embed_dim)
        + (len(INTENT_NAMES) * 4)
        + seed_str_bytes
        + 4096  # alignment safety margin
    )
    target_bytes = int(args.target_brain_mb * 1024 * 1024)
    # Each Wiki record costs ~(text_bytes + embed_dim + 24 meta bytes)
    avail_for_qa = max(0, target_bytes - fixed_bytes)
    # Reserve ~192+24=216 bytes overhead per article
    est_wiki_text_cap = max(0, int(avail_for_qa * 0.78))

    print(f"[budget] target={target_bytes/(1024*1024):.2f} MB, fixed_neural={fixed_bytes/(1024*1024):.2f} MB, wiki_text_budget={est_wiki_text_cap/(1024*1024):.2f} MB")

    num_wiki = 0
    if args.fetch_wiki and est_wiki_text_cap > 50000:
        wiki_recs = fetch_wiki_corpus(
            WIKI_TOPICS_ID,
            WIKI_CATEGORIES_ID,
            max_text_bytes=est_wiki_text_cap,
            max_items=args.max_wiki,
        )
        # Double-check exact budget including qa_emb + meta overhead
        per_overhead = args.embed_dim + 24
        kept = []
        used = 0
        for rec in wiki_recs:
            sz = (
                len(rec["q"].encode("utf-8", "ignore"))
                + len(rec["a"].encode("utf-8", "ignore"))
                + len(rec["k"].encode("utf-8", "ignore"))
                + len(rec["url"].encode("utf-8", "ignore"))
                + 4
                + per_overhead
            )
            if used + sz > avail_for_qa - (len(qa_records) * per_overhead):
                break
            kept.append(rec)
            used += sz
        num_wiki = len(kept)
        qa_records.extend(kept)
        print(f"[wiki] Kept {num_wiki} real Indonesian Wikipedia articles.")

    print(f"[data] Total offline knowledge records: {len(qa_records)} (wiki={num_wiki})")

    rng = random.Random(42)
    samples, labels = augment_intent_samples(intents_dict, rng)
    print(f"[intent] Training MLP ({args.feat_buckets}x{args.hidden_dim}) on {len(samples)} samples...")
    W1_q, b1, W2_q, b2, w1_scale, w2_scale = train_intent_mlp(
        samples, labels,
        feat_buckets=args.feat_buckets,
        hidden_dim=args.hidden_dim,
        num_classes=len(INTENT_NAMES),
        epochs=args.epochs,
    )

    print(f"[embed] Building Randomized-SVD INT8 embeddings ({args.idf_buckets}x{args.embed_dim}) for {len(qa_records)} docs...")
    idf, proj_q, proj_scale, qa_emb_q, qa_norms = build_semantic_embeddings_fast(
        qa_records,
        idf_buckets=args.idf_buckets,
        embed_dim=args.embed_dim,
    )

    str_pool = bytearray(b"\x00")
    def add_str(s: str) -> int:
        if not s:
            return 0
        off = len(str_pool)
        str_pool.extend(s.encode("utf-8", errors="ignore"))
        str_pool.append(0)
        return off

    intent_offs = [add_str(name) for name in INTENT_NAMES]
    qa_meta_bytes = bytearray()
    for i, rec in enumerate(qa_records):
        q_off = add_str(rec["q"])
        a_off = add_str(rec["a"])
        k_off = add_str(rec["k"])
        u_off = add_str(rec["url"])
        qa_meta_bytes.extend(struct.pack("<IIIIIf", q_off, a_off, k_off, u_off, rec["intent_id"], float(qa_norms[i])))

    header_size = 96
    buf = bytearray(header_size)

    align4(buf); off_w1 = len(buf); buf.extend(W1_q.tobytes())
    align4(buf); off_b1 = len(buf); buf.extend(b1.astype(np.float32).tobytes())
    align4(buf); off_w2 = len(buf); buf.extend(W2_q.tobytes())
    align4(buf); off_b2 = len(buf); buf.extend(b2.astype(np.float32).tobytes())
    align4(buf); off_idf = len(buf); buf.extend(idf.astype(np.float32).tobytes())
    align4(buf); off_proj = len(buf); buf.extend(proj_q.tobytes())
    align4(buf); off_qa_emb = len(buf); buf.extend(qa_emb_q.tobytes())
    align4(buf); off_qa_meta = len(buf); buf.extend(qa_meta_bytes)
    align4(buf); off_intent_offs = len(buf)
    for o in intent_offs:
        buf.extend(struct.pack("<I", o))
    align4(buf); off_strings = len(buf); buf.extend(str_pool)

    total_size = len(buf)
    flags = 1 if num_wiki > 0 else 0

    header = struct.pack(
        "<20I3fI",
        MAGIC, VERSION, total_size, flags,
        len(INTENT_NAMES), args.feat_buckets, args.hidden_dim, args.embed_dim,
        len(qa_records), args.idf_buckets,
        off_w1, off_b1, off_w2, off_b2, off_idf, off_proj,
        off_qa_emb, off_qa_meta, off_intent_offs, off_strings,
        float(w1_scale), float(w2_scale), float(proj_scale), num_wiki,
    )
    buf[:header_size] = header

    with open(args.out, "wb") as f:
        f.write(buf)

    mb = total_size / (1024.0 * 1024.0)
    print(f"[pack] Wrote {args.out}: {total_size:,} bytes ({mb:.2f} MB)")
    print(f"[pack] Breakdown: W1={W1_q.nbytes/(1024*1024):.2f}MB, proj={proj_q.nbytes/(1024*1024):.2f}MB, qa_emb={qa_emb_q.nbytes/1024:.0f}KB, strings={len(str_pool)/(1024*1024):.2f}MB")


if __name__ == "__main__":
    main()
