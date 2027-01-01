#!/usr/bin/env python3
"""
Train & pack MiniAI-17MB brain.bin on GitHub Actions.
Outputs a compact, mmap-friendly binary combining:
  1. INT8 Neural Intent Classifier (2-layer MLP with hashed word/char n-grams)
  2. IDF table (FP32) + Learned/SVD Dense Semantic Projection (INT8)
  3. Quantized INT8 Q&A / Wikipedia Knowledge Base Embeddings
  4. Zero-copy UTF-8 string pool (no decompression RAM overhead)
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

WIKI_TOPICS_ID = [
    # Sains & Fisika
    "Kecerdasan buatan", "Pembelajaran mesin", "Jaringan saraf tiruan", "Algoritma",
    "Komputer", "Internet", "Sistem operasi", "Linux", "Android (sistem operasi)",
    "Bahasa pemrograman", "C (bahasa pemrograman)", "Python (bahasa pemrograman)",
    "Java (bahasa pemrograman)", "JavaScript", "HTML", "CSS", "Basis data",
    "Kriptografi", "Komputasi awan", "Keamanan komputer", "Perangkat lunak",
    "Perangkat keras", "Unit pemroses sentral", "Unit pemroses grafis", "Memori akses acak",
    "Cakram padat", "Transistor", "Mikroprosesor", "Komputer kuantum", "Robotika",
    "Fisika", "Kimia", "Biologi", "Matematika", "Astronomi", "Geologi", "Ekologi",
    "Gravitasi", "Relativitas khusus", "Relativitas umum", "Mekanika kuantum",
    "Listrik", "Magnetisme", "Termodinamika", "Energi", "Cahaya", "Gelombang",
    "Suara", "Atom", "Elektron", "Proton", "Neutron", "Molekul", "Tabel periodik",
    "Oksigen", "Hidrogen", "Karbon", "Nitrogen", "Besi", "Emas", "Silikon",
    "Air", "Fotosintesis", "DNA", "RNA", "Sel (biologi)", "Evolusi", "Bakteri",
    "Virus", "Vaksin", "Sistem kekebalan", "Otak manusia", "Jantung", "Paru-paru",
    "Hati (organ)", "Ginjal", "Darah", "Vitamin", "Protein", "Karbohidrat",
    # Astronomi
    "Tata Surya", "Matahari", "Merkurius", "Venus", "Bumi", "Bulan", "Mars",
    "Jupiter", "Saturnus", "Uranus", "Neptunus", "Pluto", "Bima Sakti",
    "Galaksi", "Lubang hitam", "Bintang", "Supernova", "Komet", "Asteroid",
    "Meteor", "Gerhana matahari", "Gerhana bulan", "Stasiun Luar Angkasa Internasional",
    "NASA", "Roket", "Satelit buatan", "Teleskop Luar Angkasa Hubble",
    "Teleskop Luar Angkasa James Webb",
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
    "Rupiah", "Bank Indonesia", "Tentara Nasional Indonesia", "Sumpah Pemuda",
    # Dunia & Sejarah
    "Sejarah dunia", "Revolusi Industri", "Perang Dunia I", "Perang Dunia II",
    "Perserikatan Bangsa-Bangsa", "Perhimpunan Bangsa-Bangsa Asia Tenggara",
    "Asia", "Eropa", "Afrika", "Amerika Utara", "Amerika Selatan", "Australia",
    "Antarktika", "Jepang", "Korea Selatan", "Tiongkok", "India", "Singapura",
    "Malaysia", "Thailand", "Vietnam", "Amerika Serikat", "Inggris", "Jerman",
    "Prancis", "Italia", "Belanda", "Rusia", "Brasil", "Mesir", "Arab Saudi",
    "Turki", "Palestina", "Piramida Agung Giza", "Tembok Besar Tiongkok",
    "Menara Eiffel", "Koloseum", "Taj Mahal", "Samudra Pasifik", "Samudra Hindia",
    "Samudra Atlantik", "Gunung Everest", "Sungai Nil", "Sungai Amazon",
    "Gurun Sahara", "Hutan hujan tropis",
    # Tokoh & Penemu
    "Albert Einstein", "Isaac Newton", "Nikola Tesla", "Thomas Alva Edison",
    "Galileo Galilei", "Marie Curie", "Charles Darwin", "Stephen Hawking",
    "Alan Turing", "Ada Lovelace", "Linus Torvalds", "Tim Berners-Lee",
    "Alexander Graham Bell", "Wright bersaudara", "Michael Faraday",
    "Al-Khwarizmi", "Ibnu Sina", "Leonardo da Vinci", "Aristoteles",
    # Ekonomi, Kehidupan, Teknologi Harian
    "Ekonomi", "Inflasi", "Saham", "Blockchain", "Bitcoin", "Kecerdasan buatan generatif",
    "Wi-Fi", "Bluetooth", "GPS", "5G", "USB", "Baterai ion litium",
    "Panel surya", "Pemanasan global", "Perubahan iklim", "Daur ulang",
    "Energi terbarukan", "Gempa bumi", "Tsunami", "Gunung berapi", "Angin",
    "Pelangi", "Petir", "Awan", "Musim hujan", "Musim kemarau",
    "Psikologi", "Filosofi", "Logika", "Sosiologi", "Demokrasi", "Hukum",
    "Pendidikan", "Literasi", "Kesehatan mental", "Olahraga", "Sepak bola",
    "Bulu tangkis", "Bola basket", "Catur", "Lari", "Renang",
    "Musik", "Film", "Fotografi", "Seni rupa", "Sastra", "Buku",
    "Kopi", "Teh", "Cokelat", "Padi", "Kelapa", "Rempah-rempah",
    "Kucing", "Anjing", "Gajah", "Harimau", "Singa", "Lumba-lumba", "Paus biru",
    "Burung hantu", "Elang", "Penyu", "Kupu-kupu", "Lebah", "Semut",
    "OpenGL", "Git", "GitHub", "JSON", "HTTP", "HTTPS", "DNS", "TCP/IP",
    "Kompresi data", "Enkripsi", "Jaringan komputer", "Server", "Peramban web",
    "Mesin pencari", "Wikipedia", "Termux", "ARM (arsitektur)",
    "Pembangkit listrik tenaga air", "Pembangkit listrik tenaga surya",
    "Pembangkit listrik tenaga nuklir", "Kecerdasan buatan sempit",
    "Aljabar", "Geometri", "Kalkulus", "Statistika", "Probabilitas",
    "Bilangan prima", "Pi", "Teorema Pythagoras", "Deret Fibonacci",
]


def fnv1a_32(s: str) -> int:
    h = 2166136261
    for b in s.encode("utf-8", errors="ignore"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\+\-\*/\^%\(\)\.,\?:]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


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
    # Word unigrams (weight 1.6)
    for w in words:
        b = fnv1a_32("w:" + w) % feat_buckets
        feats[b] = feats.get(b, 0.0) + 1.6
        # Char 3-grams and 4-grams inside each word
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

    # Word bigrams (weight 1.2)
    for i in range(len(words) - 1):
        bg = f"b:{words[i]}_{words[i + 1]}"
        b = fnv1a_32(bg) % feat_buckets
        feats[b] = feats.get(b, 0.0) + 1.2

    # Special math/URL structural hints
    if any(ch in text for ch in "+*/^%") and any(ch.isdigit() for ch in text):
        b = fnv1a_32("s:has_math") % feat_buckets
        feats[b] = feats.get(b, 0.0) + 2.5
    if "http://" in text.lower() or "https://" in text.lower() or ".com" in text.lower() or ".org" in text.lower():
        b = fnv1a_32("s:has_url") % feat_buckets
        feats[b] = feats.get(b, 0.0) + 2.5
    if "?" in text:
        b = fnv1a_32("s:has_qmark") % feat_buckets
        feats[b] = feats.get(b, 0.0) + 0.6

    # L2 normalize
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
    "of", "and", "to", "in", "a", "an",
}


def token_bucket(tok: str, idf_buckets: int) -> int:
    return fnv1a_32("t:" + tok) % idf_buckets


def clean_wiki_summary(text: str, max_chars: int = 520) -> str:
    text = re.sub(r"\([^)]{0,80}\)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if last_dot > 120:
        return cut[:last_dot + 1].strip()
    return cut.rsplit(" ", 1)[0].strip() + "."


def fetch_indonesian_wikipedia(topics: list[str], batch_size: int = 20, max_items: int = 300) -> list[dict]:
    records = []
    seen = set()
    unique_topics = []
    for t in topics:
        tl = t.lower().strip()
        if tl and tl not in seen:
            seen.add(tl)
            unique_topics.append(t)

    headers = {"User-Agent": "MiniAI17MB-Trainer/1.0 (https://github.com/lauraayuchyntia-blip/mini-ai-17mb)"}
    for i in range(0, len(unique_topics), batch_size):
        if len(records) >= max_items:
            break
        batch = unique_topics[i:i + batch_size]
        params = urllib.parse.urlencode({
            "action": "query",
            "format": "json",
            "prop": "extracts|info",
            "inprop": "url",
            "exintro": "1",
            "explaintext": "1",
            "exsentences": "3",
            "redirects": "1",
            "titles": "|".join(batch),
        })
        url = f"https://id.wikipedia.org/w/api.php?{params}"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            pages = data.get("query", {}).get("pages", {})
            for _, p in pages.items():
                if "missing" in p:
                    continue
                title = p.get("title", "").strip()
                extract = clean_wiki_summary(p.get("extract", ""))
                fullurl = p.get("fullurl", "").strip()
                if not title or len(extract) < 40:
                    continue
                clean_title = re.sub(r"\s*\([^)]*\)\s*", "", title).strip()
                toks = [t for t in tokenize(clean_title + " " + extract) if t not in STOPWORDS_ID and len(t) >= 2]
                # Deduplicate while preserving order
                kw_seen = set()
                kws = []
                for t in toks:
                    if t not in kw_seen:
                        kw_seen.add(t)
                        kws.append(t)
                    if len(kws) >= 28:
                        break
                records.append({
                    "q": f"apa itu {clean_title.lower()} jelaskan {clean_title.lower()}",
                    "a": f"{clean_title}: {extract}",
                    "k": " ".join(kws),
                    "url": fullurl,
                    "intent_id": 2,  # wiki-sourced knowledge
                })
        except Exception as e:
            print(f"[wiki] batch {i // batch_size} skipped: {e}", file=sys.stderr)
        time.sleep(0.15)
    return records


def augment_intent_samples(intents_dict: dict[str, list[str]], rng: random.Random) -> tuple[list[str], list[int]]:
    prefixes = ["", "tolong ", "bisa ", "eh ", "min ", "bro ", "ai ", "coba "]
    suffixes = ["", " ya", " dong", "?", " nih", " sekarang", " plis"]
    samples: list[str] = []
    labels: list[int] = []

    for idx, name in enumerate(INTENT_NAMES):
        base = list(intents_dict.get(name, []))
        # Keep originals weighted strongly
        for text in base:
            samples.append(text)
            labels.append(idx)
            # Mild augmentations
            for _ in range(3):
                p = rng.choice(prefixes)
                s = rng.choice(suffixes)
                aug = (p + text + s).strip()
                samples.append(aug)
                labels.append(idx)

    # Extra synthetic math samples
    math_idx = INTENT_NAMES.index("math")
    for _ in range(45):
        a = rng.randint(1, 500)
        b = rng.randint(1, 100)
        op = rng.choice(["+", "-", "*", "/"])
        tmpl = rng.choice([
            f"{a} {op} {b}",
            f"hitung {a} {op} {b}",
            f"berapa {a} {op} {b}?",
            f"hasil {a} {op} {b}",
        ])
        samples.append(tmpl)
        labels.append(math_idx)

    # Extra synthetic wiki/knowledge phrasing
    wiki_idx = INTENT_NAMES.index("wiki_search")
    web_idx = INTENT_NAMES.index("web_search")
    know_idx = INTENT_NAMES.index("knowledge")
    topics_short = ["indonesia", "gravitasi", "ai", "cpu", "termux", "sejarah", "bitcoin", "jakarta", "python", "linux", "android", "hujan"]
    for tp in topics_short:
        samples.append(f"apa itu {tp}")
        labels.append(know_idx)
        samples.append(f"jelaskan {tp}")
        labels.append(know_idx)
        samples.append(f"wikipedia {tp}")
        labels.append(wiki_idx)
        samples.append(f"cari di wiki tentang {tp}")
        labels.append(wiki_idx)
        samples.append(f"cari {tp} terbaru di internet")
        labels.append(web_idx)
        samples.append(f"search {tp}")
        labels.append(web_idx)

    # Extra browser samples
    br_idx = INTENT_NAMES.index("open_browser")
    for site in ["google", "youtube", "github", "wikipedia", "kompas", "detik", "https://example.com"]:
        samples.append(f"buka {site}")
        labels.append(br_idx)
        samples.append(f"buka {site} di browser")
        labels.append(br_idx)

    # Extra remember/recall samples
    rem_idx = INTENT_NAMES.index("remember")
    rec_idx = INTENT_NAMES.index("recall")
    for fact in ["saya suka bakso", "jadwal kuliah senin", "nomor loker 12", "nama kucingku miko", "password wifi rumah"]:
        samples.append(f"ingat {fact}")
        labels.append(rem_idx)
        samples.append(f"catat {fact}")
        labels.append(rem_idx)
    for rq in ["apa catatan saya", "cek memori", "ingat apa saja", "lihat ingatan", "lupakan catatan"]:
        samples.append(rq)
        labels.append(rec_idx)

    return samples, labels


def train_intent_mlp(
    samples: list[str],
    labels: list[int],
    feat_buckets: int,
    hidden_dim: int,
    num_classes: int,
    epochs: int = 35,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    feat_list = [extract_intent_features(s, feat_buckets) for s in samples]
    y_arr = np.array(labels, dtype=np.int32)

    # Train/val split (90/10)
    n = len(samples)
    perm = rng.permutation(n)
    val_n = max(1, int(n * 0.10))
    val_idx = perm[:val_n]
    tr_idx = perm[val_n:]

    # Xavier-style small init
    W1 = rng.normal(0.0, 0.08, size=(feat_buckets, hidden_dim)).astype(np.float32)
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

        lr *= 0.94
        if (ep + 1) in (1, 10, 20, epochs):
            tr_acc = eval_acc(tr_idx)
            va_acc = eval_acc(val_idx)
            print(f"[intent] epoch {ep+1:2d}/{epochs} loss={loss_sum/len(tr_idx):.4f} train_acc={tr_acc:.3f} val_acc={va_acc:.3f}")

    # Quantize INT8
    w1_max = float(np.max(np.abs(W1))) or 1.0
    w1_scale = w1_max / 127.0
    W1_q = np.clip(np.round(W1 / w1_scale), -127, 127).astype(np.int8)

    w2_max = float(np.max(np.abs(W2))) or 1.0
    w2_scale = w2_max / 127.0
    W2_q = np.clip(np.round(W2 / w2_scale), -127, 127).astype(np.int8)

    # Verify quantized accuracy
    def eval_quant(indices):
        correct = 0
        for i in indices:
            h = b1.copy()
            for k, v in feat_list[i].items():
                h += (W1_q[k].astype(np.float32) * w1_scale) * v
            h = np.maximum(0.0, h)
            logits = h @ (W2_q.astype(np.float32) * w2_scale) + b2
            if int(np.argmax(logits)) == int(y_arr[i]):
                correct += 1
        return correct / max(1, len(indices))

    q_acc = eval_quant(val_idx)
    print(f"[intent] INT8 quantized val_acc={q_acc:.3f}")
    return W1_q, b1, W2_q, b2, w1_scale, w2_scale


def build_semantic_embeddings(qa_records: list[dict], idf_buckets: int, embed_dim: int, seed: int = 123):
    """
    Build IDF table + compact projection matrix (INT8) + per-QA normalized INT8 embeddings.
    Uses weighted sparse random projection refined by SVD on the corpus so dot-product
    captures both lexical and co-occurrence semantics while staying fast on ARM64 C!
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

    idf = np.log((n_docs + 1.5) / (df + 0.5)) + 1.0
    idf = idf.astype(np.float32)

    # Dense TF-IDF matrix for SVD (small enough on GitHub Actions runner)
    X = np.zeros((n_docs, idf_buckets), dtype=np.float32)
    for i, tf_map in enumerate(doc_tf_list):
        for b, w in tf_map.items():
            X[i, b] = w * idf[b]
        norm = float(np.linalg.norm(X[i]))
        if norm > 1e-8:
            X[i] /= norm

    # Randomized projection baseline + SVD semantic directions
    k_svd = min(embed_dim, max(2, n_docs - 1))
    try:
        # Economy SVD on n_docs x idf_buckets (super fast when n_docs < 1000)
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        proj = np.zeros((idf_buckets, embed_dim), dtype=np.float32)
        proj[:, :k_svd] = Vt[:k_svd].T
        if k_svd < embed_dim:
            rng = np.random.default_rng(seed)
            extra = rng.normal(0.0, 1.0 / math.sqrt(embed_dim), size=(idf_buckets, embed_dim - k_svd)).astype(np.float32)
            proj[:, k_svd:] = extra
    except Exception as e:
        print(f"[embed] SVD fallback to random proj: {e}", file=sys.stderr)
        rng = np.random.default_rng(seed)
        proj = rng.normal(0.0, 1.0 / math.sqrt(embed_dim), size=(idf_buckets, embed_dim)).astype(np.float32)

    # Quantize projection matrix INT8
    p_max = float(np.max(np.abs(proj))) or 1.0
    proj_scale = p_max / 127.0
    proj_q = np.clip(np.round(proj / proj_scale), -127, 127).astype(np.int8)

    # Compute exact quantized doc embeddings as C will compute query embeddings!
    qa_emb_q = np.zeros((n_docs, embed_dim), dtype=np.int8)
    qa_norms = np.zeros(n_docs, dtype=np.float32)
    for i, tf_map in enumerate(doc_tf_list):
        vec = np.zeros(embed_dim, dtype=np.float32)
        for b, w in tf_map.items():
            vec += (w * idf[b]) * (proj_q[b].astype(np.float32) * proj_scale)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            unit = vec / norm
            vmax = float(np.max(np.abs(unit))) or 1.0
            scale = vmax / 127.0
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
    parser.add_argument("--max-wiki", type=int, default=260)
    parser.add_argument("--feat-buckets", type=int, default=8192)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--idf-buckets", type=int, default=8192)
    parser.add_argument("--embed-dim", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.seed, "r", encoding="utf-8") as f:
        seed_data = json.load(f)

    intents_dict = seed_data["intents"]
    qa_records = []
    for item in seed_data["qa"]:
        qa_records.append({
            "q": item["q"].strip(),
            "a": item["a"].strip(),
            "k": item.get("k", "").strip(),
            "url": item.get("url", "").strip(),
            "intent_id": 0,
        })

    num_wiki = 0
    if args.fetch_wiki:
        print(f"[wiki] Fetching up to {args.max_wiki} Indonesian Wikipedia summaries...")
        wiki_recs = fetch_indonesian_wikipedia(WIKI_TOPICS_ID, batch_size=20, max_items=args.max_wiki)
        num_wiki = len(wiki_recs)
        print(f"[wiki] Fetched {num_wiki} articles.")
        qa_records.extend(wiki_recs)

    print(f"[data] Total offline knowledge records: {len(qa_records)} (wiki={num_wiki})")

    rng = random.Random(42)
    samples, labels = augment_intent_samples(intents_dict, rng)
    print(f"[intent] Training MLP on {len(samples)} samples, {len(INTENT_NAMES)} intents...")
    W1_q, b1, W2_q, b2, w1_scale, w2_scale = train_intent_mlp(
        samples, labels,
        feat_buckets=args.feat_buckets,
        hidden_dim=args.hidden_dim,
        num_classes=len(INTENT_NAMES),
        epochs=args.epochs,
    )

    print(f"[embed] Building IDF + SVD INT8 semantic embeddings ({args.idf_buckets}x{args.embed_dim})...")
    idf, proj_q, proj_scale, qa_emb_q, qa_norms = build_semantic_embeddings(
        qa_records,
        idf_buckets=args.idf_buckets,
        embed_dim=args.embed_dim,
    )

    # String pool (offset 0 = empty string "")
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

    # Assemble binary with 4-byte aligned sections
    header_size = 96
    buf = bytearray(header_size)

    align4(buf)
    off_w1 = len(buf)
    buf.extend(W1_q.tobytes())

    align4(buf)
    off_b1 = len(buf)
    buf.extend(b1.astype(np.float32).tobytes())

    align4(buf)
    off_w2 = len(buf)
    buf.extend(W2_q.tobytes())

    align4(buf)
    off_b2 = len(buf)
    buf.extend(b2.astype(np.float32).tobytes())

    align4(buf)
    off_idf = len(buf)
    buf.extend(idf.astype(np.float32).tobytes())

    align4(buf)
    off_proj = len(buf)
    buf.extend(proj_q.tobytes())

    align4(buf)
    off_qa_emb = len(buf)
    buf.extend(qa_emb_q.tobytes())

    align4(buf)
    off_qa_meta = len(buf)
    buf.extend(qa_meta_bytes)

    align4(buf)
    off_intent_offs = len(buf)
    for o in intent_offs:
        buf.extend(struct.pack("<I", o))

    align4(buf)
    off_strings = len(buf)
    buf.extend(str_pool)

    total_size = len(buf)
    flags = 1 if num_wiki > 0 else 0

    header = struct.pack(
        "<20I3fI",
        MAGIC,
        VERSION,
        total_size,
        flags,
        len(INTENT_NAMES),
        args.feat_buckets,
        args.hidden_dim,
        args.embed_dim,
        len(qa_records),
        args.idf_buckets,
        off_w1,
        off_b1,
        off_w2,
        off_b2,
        off_idf,
        off_proj,
        off_qa_emb,
        off_qa_meta,
        off_intent_offs,
        off_strings,
        float(w1_scale),
        float(w2_scale),
        float(proj_scale),
        num_wiki,
    )
    assert len(header) == header_size, f"Header size mismatch: {len(header)}"
    buf[:header_size] = header

    with open(args.out, "wb") as f:
        f.write(buf)

    mb = total_size / (1024.0 * 1024.0)
    print(f"[pack] Wrote {args.out}: {total_size:,} bytes ({mb:.2f} MB)")
    print(f"[pack] Breakdown: W1={W1_q.nbytes/1024:.0f}KB, proj={proj_q.nbytes/1024:.0f}KB, qa_emb={qa_emb_q.nbytes/1024:.0f}KB, strings={len(str_pool)/1024:.0f}KB")


if __name__ == "__main__":
    main()
