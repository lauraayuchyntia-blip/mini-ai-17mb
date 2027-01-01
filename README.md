# MiniAI-17MB

AI hybrid ringan untuk Android (`arm64-v8a`) dengan target ketat:
- **Penyimpanan (APK + Otak):** ≤ **17 MB**
- **RAM:** ≤ **54 MB**
- **Build & Training:** 100% di **GitHub Actions** (nol beban compile/train di HP).

## Bagaimana AI < 54 MB RAM Bisa Search Internet & "Mikir"?

Tidak memakai WebView atau memuat seluruh halaman web ke RAM. MiniAI memakai **Streaming RAG** di C murni:
1. **Fetch Chunked 4 KB:** API Wikipedia Indonesia (teks polos ~2–6 KB) atau DuckDuckGo Lite (maksimal 48 KB HTML mentah).
2. **HTML Stripper In-Place (C):** Tag `<script>`, `<style>`, `<nav>`, komentar, dan markup langsung dibuang ke buffer tetap 32 KB.
3. **Top-4 Rolling Context:** Setiap kalimat langsung diskor (IDF overlap + posisi + kualitas panjang). Hanya **4 kalimat terbaik** yang disimpan ke otak.
4. **Browser Eksternal:** Perintah `"buka ..."` atau tombol **"↗ Buka Sumber di Browser"** membuka browser HP agar RAM APK tetap ringan.

## Arsitektur

- `scripts/train_brain.py` — Training di GitHub Actions: Neural Intent MLP (INT8), IDF + SVD Dense Embedding (INT8), kurasi Wikipedia ID -> `brain.bin`.
- `native/brain_engine.c` — Engine C murni zero-copy `mmap`, classifier intent, hybrid semantic+BM25 Q&A, kalkulator matematika, memori ring lokal, streaming HTML stripper & RAG summarizer.
- `android/` — APK Android murni (tanpa AndroidX, tanpa Kotlin stdlib, tanpa WebView) dengan kontrol layar sentuh responsif, badge RAM & Disk live, dan toggle `Web: ON/OFF`.
- `.github/workflows/build.yml` — Train model, compile & test RAM x86_64 CLI, cross-compile NDK ARM64, package APK tanpa Gradle, verifikasi ≤ 17 MB, dan publish ke **GitHub Releases**.
