#define _POSIX_C_SOURCE 200809L
#include "brain_engine.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---------------- Utility & Hashing (matches train_brain.py) ---------------- */

static uint32_t fnv1a_32_bytes(const char *s, size_t len) {
    uint32_t h = 2166136261U;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619U;
    }
    return h;
}

static uint32_t fnv1a_prefix(const char *prefix, const char *s, size_t len) {
    uint32_t h = 2166136261U;
    for (const char *p = prefix; *p; p++) {
        h ^= (uint8_t)*p;
        h *= 16777619U;
    }
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619U;
    }
    return h;
}

static uint32_t xorshift32(BrainEngine *eng) {
    uint32_t x = eng->rng_state ? eng->rng_state : 0x9E3779B9U;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    eng->rng_state = x;
    return x;
}

static void str_copy_safe(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static void str_append_safe(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0 || !src) return;
    size_t cur = strlen(dst);
    if (cur + 1 >= cap) return;
    size_t avail = cap - cur - 1;
    size_t n = strlen(src);
    if (n > avail) n = avail;
    memcpy(dst + cur, src, n);
    dst[cur + n] = '\0';
}

static void to_lower_ascii_clean(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    int prev_space = 1;
    for (size_t i = 0; src[i] && j + 1 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + 32);
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            dst[j++] = (char)c;
            prev_space = 0;
        } else if (!prev_space) {
            dst[j++] = ' ';
            prev_space = 1;
        }
    }
    while (j > 0 && dst[j - 1] == ' ') j--;
    dst[j] = '\0';
}

static int str_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 0;
    size_t nlen = strlen(needle);
    for (size_t i = 0; hay[i]; i++) {
        size_t j = 0;
        while (j < nlen && hay[i + j]) {
            char a = (char)tolower((unsigned char)hay[i + j]);
            char b = (char)tolower((unsigned char)needle[j]);
            if (a != b) break;
            j++;
        }
        if (j == nlen) return 1;
    }
    return 0;
}

static const char *get_pool_str(const BrainEngine *eng, uint32_t off) {
    if (!eng->strings || off >= eng->strings_len) return "";
    return eng->strings + off;
}

/* ---------------- Stopwords (Indonesian + tiny English) ---------------- */

static int is_stopword(const char *w, size_t len) {
    static const char *const stops[] = {
        "yang","dan","di","ke","dari","ini","itu","untuk","dengan","pada",
        "adalah","sebagai","dalam","tidak","atau","juga","dapat","bisa",
        "ada","oleh","akan","saat","karena","lebih","sangat","secara",
        "sebuah","suatu","mereka","kita","kami","kamu","saya","aku",
        "apa","siapa","kapan","dimana","mengapa","kenapa","bagaimana",
        "berapa","ya","dong","sih","nih","deh","kok","kan","pun","lah",
        "nya","tersebut","hingga","sampai","seperti","antara","the","is",
        "of","and","to","in","a","an","tolong","coba","cari","carikan",
        "tentang","info","informasi","jelaskan","sebutkan","apakah","itu",
        "min","bro","ai","bot", NULL
    };
    if (len < 2) return 1;
    for (int i = 0; stops[i]; i++) {
        if (strlen(stops[i]) == len && strncmp(w, stops[i], len) == 0) return 1;
    }
    return 0;
}

/* ---------------- Loader (Zero-copy mmap) ---------------- */

static int bind_header(BrainEngine *eng) {
    if (!eng->data || eng->data_len < sizeof(BrainHeader)) return -1;
    const BrainHeader *h = (const BrainHeader *)eng->data;
    if (h->magic != MNIA_MAGIC || h->version != MNIA_VERSION) return -2;
    if (h->total_size > eng->data_len || h->off_strings >= h->total_size) return -3;
    if (h->num_intents == 0 || h->num_intents > 64) return -4;
    if (h->hidden_dim == 0 || h->hidden_dim > 512) return -5;
    if (h->embed_dim == 0 || h->embed_dim > 512) return -6;
    if (h->feat_buckets == 0 || h->num_idf_buckets == 0) return -7;

    /* Bounds checks on each section */
    size_t sz_w1 = (size_t)h->feat_buckets * h->hidden_dim;
    size_t sz_b1 = (size_t)h->hidden_dim * sizeof(float);
    size_t sz_w2 = (size_t)h->hidden_dim * h->num_intents;
    size_t sz_b2 = (size_t)h->num_intents * sizeof(float);
    size_t sz_idf = (size_t)h->num_idf_buckets * sizeof(float);
    size_t sz_proj = (size_t)h->num_idf_buckets * h->embed_dim;
    size_t sz_qae = (size_t)h->num_qa * h->embed_dim;
    size_t sz_qam = (size_t)h->num_qa * sizeof(QAMeta);
    size_t sz_io  = (size_t)h->num_intents * sizeof(uint32_t);

    if ((size_t)h->off_w1 + sz_w1 > h->total_size ||
        (size_t)h->off_b1 + sz_b1 > h->total_size ||
        (size_t)h->off_w2 + sz_w2 > h->total_size ||
        (size_t)h->off_b2 + sz_b2 > h->total_size ||
        (size_t)h->off_idf + sz_idf > h->total_size ||
        (size_t)h->off_proj + sz_proj > h->total_size ||
        (size_t)h->off_qa_emb + sz_qae > h->total_size ||
        (size_t)h->off_qa_meta + sz_qam > h->total_size ||
        (size_t)h->off_intent_offs + sz_io > h->total_size) {
        return -8;
    }

    eng->hdr = h;
    eng->w1 = (const int8_t *)(eng->data + h->off_w1);
    eng->b1 = (const float *)(eng->data + h->off_b1);
    eng->w2 = (const int8_t *)(eng->data + h->off_w2);
    eng->b2 = (const float *)(eng->data + h->off_b2);
    eng->idf = (const float *)(eng->data + h->off_idf);
    eng->proj = (const int8_t *)(eng->data + h->off_proj);
    eng->qa_emb = (const int8_t *)(eng->data + h->off_qa_emb);
    eng->qa_meta = (const QAMeta *)(eng->data + h->off_qa_meta);
    eng->intent_offs = (const uint32_t *)(eng->data + h->off_intent_offs);
    eng->strings = (const char *)(eng->data + h->off_strings);
    eng->strings_len = h->total_size - h->off_strings;
    return 0;
}

int brain_open_fd(BrainEngine *eng, int fd, int64_t offset, int64_t length, const char *mem_path) {
    memset(eng, 0, sizeof(*eng));
    eng->fd = -1;
    eng->rng_state = 0x13579BDFU;
    if (mem_path && *mem_path) str_copy_safe(eng->mem_path, sizeof(eng->mem_path), mem_path);

    if (fd < 0 || offset < 0 || length <= (int64_t)sizeof(BrainHeader)) return -1;

    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;
    off_t map_off = (off_t)((offset / page_size) * page_size);
    size_t delta = (size_t)(offset - map_off);
    size_t map_len = delta + (size_t)length;

    void *base = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, map_off);
    if (base == MAP_FAILED) return -2;

    eng->fd = fd;
    eng->owns_fd = 0;
    eng->map_base = base;
    eng->map_len = map_len;
    eng->map_page_offset = delta;
    eng->data = (const uint8_t *)base + delta;
    eng->data_len = (size_t)length;

    int rc = bind_header(eng);
    if (rc != 0) {
        munmap(base, map_len);
        memset(eng, 0, sizeof(*eng));
        eng->fd = -1;
        return rc;
    }
    return 0;
}

int brain_open_file(BrainEngine *eng, const char *path, const char *mem_path) {
    if (!path) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= (off_t)sizeof(BrainHeader)) {
        close(fd);
        return -2;
    }
    int rc = brain_open_fd(eng, fd, 0, (int64_t)st.st_size, mem_path);
    if (rc != 0) {
        close(fd);
        return rc;
    }
    eng->owns_fd = 1;
    return 0;
}

void brain_close(BrainEngine *eng) {
    if (!eng) return;
    if (eng->map_base && eng->map_base != MAP_FAILED) {
        munmap(eng->map_base, eng->map_len);
    }
    if (eng->owns_fd && eng->fd >= 0) {
        close(eng->fd);
    }
    memset(eng, 0, sizeof(*eng));
    eng->fd = -1;
}

/* ---------------- Sparse Feature Extractor (Intent MLP) ---------------- */

#define MAX_SPARSE_FEATS 256

typedef struct {
    uint32_t idx;
    float    val;
} SparseFeat;

static void add_sparse_feat(SparseFeat *arr, int *count, uint32_t idx, float val) {
    for (int i = 0; i < *count; i++) {
        if (arr[i].idx == idx) {
            arr[i].val += val;
            return;
        }
    }
    if (*count < MAX_SPARSE_FEATS) {
        arr[*count].idx = idx;
        arr[*count].val = val;
        (*count)++;
    }
}

static int extract_intent_features(const char *raw, uint32_t buckets, SparseFeat *out) {
    char clean[512];
    to_lower_ascii_clean(raw, clean, sizeof(clean));
    if (!clean[0]) return 0;

    int count = 0;
    const char *word_starts[64];
    size_t word_lens[64];
    int n_words = 0;

    const char *p = clean;
    while (*p && n_words < 64) {
        while (*p == ' ') p++;
        if (!*p) break;
        const char *st = p;
        while (*p && *p != ' ') p++;
        word_starts[n_words] = st;
        word_lens[n_words] = (size_t)(p - st);
        n_words++;
    }

    char padded[128];
    for (int w = 0; w < n_words; w++) {
        const char *ws = word_starts[w];
        size_t wl = word_lens[w];
        uint32_t b = fnv1a_prefix("w:", ws, wl) % buckets;
        add_sparse_feat(out, &count, b, 1.6f);

        if (wl + 2 < sizeof(padded)) {
            padded[0] = '<';
            memcpy(padded + 1, ws, wl);
            padded[wl + 1] = '>';
            size_t pl = wl + 2;
            if (pl >= 3) {
                for (size_t i = 0; i + 3 <= pl; i++) {
                    uint32_t b3 = fnv1a_prefix("c3:", padded + i, 3) % buckets;
                    add_sparse_feat(out, &count, b3, 0.45f);
                }
            }
            if (pl >= 4) {
                for (size_t i = 0; i + 4 <= pl; i++) {
                    uint32_t b4 = fnv1a_prefix("c4:", padded + i, 4) % buckets;
                    add_sparse_feat(out, &count, b4, 0.35f);
                }
            }
        }
    }

    /* Word bigrams */
    char bg[160];
    for (int w = 0; w + 1 < n_words; w++) {
        size_t l1 = word_lens[w];
        size_t l2 = word_lens[w + 1];
        if (l1 + l2 + 2 < sizeof(bg)) {
            memcpy(bg, word_starts[w], l1);
            bg[l1] = '_';
            memcpy(bg + l1 + 1, word_starts[w + 1], l2);
            uint32_t b = fnv1a_prefix("b:", bg, l1 + l2 + 1) % buckets;
            add_sparse_feat(out, &count, b, 1.2f);
        }
    }

    /* Structural hints */
    int has_digit = 0, has_op = 0, has_qmark = 0;
    for (const char *s = raw; *s; s++) {
        if (*s >= '0' && *s <= '9') has_digit = 1;
        if (*s == '+' || *s == '*' || *s == '/' || *s == '^' || *s == '%') has_op = 1;
        if (*s == '?') has_qmark = 1;
    }
    if (has_digit && has_op) {
        add_sparse_feat(out, &count, fnv1a_32_bytes("s:has_math", 10) % buckets, 2.5f);
    }
    if (str_contains_ci(raw, "http://") || str_contains_ci(raw, "https://") ||
        str_contains_ci(raw, ".com") || str_contains_ci(raw, ".org")) {
        add_sparse_feat(out, &count, fnv1a_32_bytes("s:has_url", 9) % buckets, 2.5f);
    }
    if (has_qmark) {
        add_sparse_feat(out, &count, fnv1a_32_bytes("s:has_qmark", 11) % buckets, 0.6f);
    }

    /* L2 normalize */
    float norm_sq = 0.0f;
    for (int i = 0; i < count; i++) norm_sq += out[i].val * out[i].val;
    if (norm_sq > 1e-12f) {
        float inv = 1.0f / sqrtf(norm_sq);
        for (int i = 0; i < count; i++) out[i].val *= inv;
    }
    return count;
}

static int predict_intent(const BrainEngine *eng, const char *input, float *conf_out) {
    const BrainHeader *h = eng->hdr;
    SparseFeat feats[MAX_SPARSE_FEATS];
    int nf = extract_intent_features(input, h->feat_buckets, feats);

    float hidden[512];
    uint32_t hd = h->hidden_dim;
    for (uint32_t j = 0; j < hd; j++) hidden[j] = eng->b1[j];

    float w1s = h->w1_scale;
    for (int i = 0; i < nf; i++) {
        const int8_t *row = eng->w1 + (size_t)feats[i].idx * hd;
        float fv = feats[i].val * w1s;
        for (uint32_t j = 0; j < hd; j++) {
            hidden[j] += (float)row[j] * fv;
        }
    }
    for (uint32_t j = 0; j < hd; j++) {
        if (hidden[j] < 0.0f) hidden[j] = 0.0f;
    }

    float logits[64];
    uint32_t nc = h->num_intents;
    float w2s = h->w2_scale;
    for (uint32_t c = 0; c < nc; c++) logits[c] = eng->b2[c];

    for (uint32_t j = 0; j < hd; j++) {
        float hj = hidden[j] * w2s;
        if (hj == 0.0f) continue;
        const int8_t *row = eng->w2 + (size_t)j * nc;
        for (uint32_t c = 0; c < nc; c++) {
            logits[c] += hj * (float)row[c];
        }
    }

    float maxl = logits[0];
    int best = 0;
    for (uint32_t c = 1; c < nc; c++) {
        if (logits[c] > maxl) { maxl = logits[c]; best = (int)c; }
    }
    float sum_e = 0.0f;
    for (uint32_t c = 0; c < nc; c++) sum_e += expf(logits[c] - maxl);
    if (conf_out) *conf_out = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    return best;
}

/* ---------------- Safe Math Expression Evaluator ---------------- */

typedef struct {
    const char *s;
    int err;
} MathParser;

static void mp_skip(MathParser *p) {
    while (*p->s == ' ' || *p->s == '\t') p->s++;
}

static double mp_expr(MathParser *p);

static double mp_primary(MathParser *p) {
    mp_skip(p);
    if (*p->s == '+') { p->s++; return mp_primary(p); }
    if (*p->s == '-') { p->s++; return -mp_primary(p); }
    if (*p->s == '(') {
        p->s++;
        double v = mp_expr(p);
        mp_skip(p);
        if (*p->s == ')') p->s++;
        else p->err = 1;
        return v;
    }
    if (strncmp(p->s, "sqrt", 4) == 0) {
        p->s += 4;
        mp_skip(p);
        double v = mp_primary(p);
        if (v < 0.0) { p->err = 1; return 0.0; }
        return sqrt(v);
    }
    if (strncmp(p->s, "akar", 4) == 0) {
        p->s += 4;
        mp_skip(p);
        double v = mp_primary(p);
        if (v < 0.0) { p->err = 1; return 0.0; }
        return sqrt(v);
    }
    char *end = NULL;
    double v = strtod(p->s, &end);
    if (end == p->s) { p->err = 1; return 0.0; }
    p->s = end;
    mp_skip(p);
    if (*p->s == '%') {
        p->s++;
        v *= 0.01;
    }
    return v;
}

static double mp_power(MathParser *p) {
    double base = mp_primary(p);
    mp_skip(p);
    if (*p->s == '^') {
        p->s++;
        double expv = mp_power(p);
        return pow(base, expv);
    }
    return base;
}

static double mp_term(MathParser *p) {
    double v = mp_power(p);
    for (;;) {
        mp_skip(p);
        char op = *p->s;
        if (op == '*' || op == 'x' || op == 'X' || op == '/' || op == ':') {
            p->s++;
            double rhs = mp_power(p);
            if (op == '/' || op == ':') {
                if (fabs(rhs) < 1e-12) { p->err = 1; return 0.0; }
                v /= rhs;
            } else {
                v *= rhs;
            }
        } else break;
    }
    return v;
}

static double mp_expr(MathParser *p) {
    double v = mp_term(p);
    for (;;) {
        mp_skip(p);
        char op = *p->s;
        if (op == '+' || op == '-') {
            p->s++;
            double rhs = mp_term(p);
            v = (op == '+') ? (v + rhs) : (v - rhs);
        } else break;
    }
    return v;
}

static int try_eval_math(const char *input, double *out_val, char *expr_out, size_t expr_cap) {
    /* Extract longest contiguous math expression with digits and operator/sqrt */
    char clean[256];
    size_t j = 0;
    int has_digit = 0, has_op = 0;
    /* Handle "persen X% dari Y" */
    if (str_contains_ci(input, "% dari ") || str_contains_ci(input, "persen dari ")) {
        const char *num1 = input;
        while (*num1 && !isdigit((unsigned char)*num1)) num1++;
        if (*num1) {
            char *e1 = NULL;
            double pct = strtod(num1, &e1);
            const char *dari = strstr(e1, "dari");
            if (dari) {
                const char *num2 = dari + 4;
                while (*num2 && !isdigit((unsigned char)*num2)) num2++;
                if (*num2) {
                    char *e2 = NULL;
                    double base = strtod(num2, &e2);
                    *out_val = (pct / 100.0) * base;
                    snprintf(expr_out, expr_cap, "%.4g%% dari %.4g", pct, base);
                    return 1;
                }
            }
        }
    }

    int started = 0;
    for (size_t i = 0; input[i] && j + 1 < sizeof(clean); i++) {
        char c = input[i];
        if (!started) {
            if (isdigit((unsigned char)c) || c == '(' || c == '-' ||
                strncmp(input + i, "sqrt", 4) == 0 || strncmp(input + i, "akar", 4) == 0) {
                started = 1;
            } else {
                continue;
            }
        }
        if (isdigit((unsigned char)c) || c == '.' || c == ' ' || c == '\t' ||
            c == '+' || c == '-' || c == '*' || c == '/' || c == '^' ||
            c == '(' || c == ')' || c == '%' || c == ':' ||
            ((c == 'x' || c == 'X') && j > 0)) {
            if (isdigit((unsigned char)c)) has_digit = 1;
            if (c == '+' || c == '-' || c == '*' || c == '/' || c == '^' || c == '%' || c == ':' || c == 'x' || c == 'X') has_op = 1;
            clean[j++] = c;
        } else if (strncmp(input + i, "sqrt", 4) == 0 || strncmp(input + i, "akar", 4) == 0) {
            memcpy(clean + j, input + i, 4);
            j += 4;
            i += 3;
            has_op = 1;
        } else if (c == '?') {
            break;
        } else if (started && has_digit && has_op) {
            break;
        } else {
            j = 0; started = 0; has_digit = 0; has_op = 0;
        }
    }
    while (j > 0 && (clean[j - 1] == ' ' || clean[j - 1] == '\t')) j--;
    clean[j] = '\0';
    if (!has_digit || !has_op || j < 3) return 0;

    /* Avoid treating dates like 17-08-1945 as simple math unless explicitly asked? Let's allow normal arithmetic. */
    MathParser mp = { clean, 0 };
    double res = mp_expr(&mp);
    mp_skip(&mp);
    if (mp.err || *mp.s != '\0' || !isfinite(res)) return 0;
    *out_val = res;
    str_copy_safe(expr_out, expr_cap, clean);
    return 1;
}

/* ---------------- Persistent Flat Memory Ring Buffer ---------------- */

/* ---------------- Conversation Context & Long-Term Memory ---------------- */

static void ctx_push_turn(BrainEngine *eng, const char *user_msg, const char *topic) {
    if (!eng || !user_msg || !*user_msg) return;
    int idx = eng->ctx_head;
    str_copy_safe(eng->ctx[idx].user, sizeof(eng->ctx[idx].user), user_msg);
    if (topic && *topic) {
        str_copy_safe(eng->ctx[idx].topic, sizeof(eng->ctx[idx].topic), topic);
        str_copy_safe(eng->active_topic, sizeof(eng->active_topic), topic);
    } else {
        eng->ctx[idx].topic[0] = '\0';
    }
    eng->ctx_head = (eng->ctx_head + 1) % CTX_TURNS;
    if (eng->ctx_count < CTX_TURNS) eng->ctx_count++;
}

static void ctx_rewrite_followup(const BrainEngine *eng, const char *input, char *out, size_t out_cap) {
    str_copy_safe(out, out_cap, input);
    if (!eng || !eng->active_topic[0]) return;
    /* If user uses follow-up pronouns/phrases without naming the topic, append active_topic */
    if (str_contains_ci(input, "nya ") || str_contains_ci(input, "nya?") ||
        str_contains_ci(input, " itu") || str_contains_ci(input, " tersebut") ||
        str_contains_ci(input, "lanjutkan") || str_contains_ci(input, "lebih lanjut") ||
        str_contains_ci(input, "jelaskan lagi")) {
        if (!str_contains_ci(input, eng->active_topic)) {
            snprintf(out, out_cap, "%s %s", input, eng->active_topic);
        }
    }
}

static int search_long_memory(BrainEngine *eng, const char *query, char *best_line, size_t cap) {
    if (!eng->mem_path[0] || !query || !*query) return 0;
    FILE *f = fopen(eng->mem_path, "r");
    if (!f) return 0;

    char qclean[256];
    to_lower_ascii_clean(query, qclean, sizeof(qclean));
    char line[MAX_MEM_LINE + 4];
    int best_hits = 0;
    best_line[0] = '\0';

    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len < 2) continue;

        char lclean[MAX_MEM_LINE + 4];
        to_lower_ascii_clean(line, lclean, sizeof(lclean));

        int hits = 0;
        const char *p = qclean;
        while (*p) {
            while (*p == ' ') p++;
            if (!*p) break;
            const char *st = p;
            while (*p && *p != ' ') p++;
            size_t wl = (size_t)(p - st);
            if (wl < 3 || is_stopword(st, wl)) continue;
            char tok[48];
            if (wl >= sizeof(tok)) wl = sizeof(tok) - 1;
            memcpy(tok, st, wl);
            tok[wl] = '\0';
            if (word_present_in(lclean, tok)) hits++;
        }
        if (hits > best_hits) {
            best_hits = hits;
            str_copy_safe(best_line, cap, line);
        }
    }
    fclose(f);
    return best_hits;
}

int brain_memory_count(BrainEngine *eng) {
    if (!eng->mem_path[0]) return 0;
    FILE *f = fopen(eng->mem_path, "r");
    if (!f) return 0;
    int c = 0;
    char line[MAX_MEM_LINE + 4];
    while (fgets(line, sizeof(line), f)) {
        if (strlen(line) > 1) c++;
    }
    fclose(f);
    return c;
}

static int brain_save_memory(BrainEngine *eng, const char *fact) {
    if (!eng->mem_path[0] || !fact || !*fact) return 0;
    char clean[MAX_MEM_LINE];
    size_t j = 0;
    for (size_t i = 0; fact[i] && j + 1 < sizeof(clean); i++) {
        char c = fact[i];
        if (c == '\n' || c == '\r') c = ' ';
        clean[j++] = c;
    }
    while (j > 0 && clean[j - 1] == ' ') j--;
    clean[j] = '\0';
    if (j < 2) return 0;

    /* Load existing entries (cap to MAX_MEM_ENTRIES - 1) */
    char lines[MAX_MEM_ENTRIES][MAX_MEM_LINE];
    int n = 0;
    FILE *f = fopen(eng->mem_path, "r");
    if (f) {
        while (n < MAX_MEM_ENTRIES && fgets(lines[n], MAX_MEM_LINE, f)) {
            size_t len = strlen(lines[n]);
            while (len > 0 && (lines[n][len - 1] == '\n' || lines[n][len - 1] == '\r')) lines[n][--len] = '\0';
            if (len > 0) n++;
        }
        fclose(f);
    }
    int start = (n >= MAX_MEM_ENTRIES) ? (n - MAX_MEM_ENTRIES + 1) : 0;
    f = fopen(eng->mem_path, "w");
    if (!f) return 0;
    for (int i = start; i < n; i++) {
        fprintf(f, "%s\n", lines[i]);
    }
    fprintf(f, "%s\n", clean);
    fclose(f);
    return 1;
}

static int brain_read_memories(BrainEngine *eng, char *out, size_t out_cap) {
    out[0] = '\0';
    if (!eng->mem_path[0]) return 0;
    FILE *f = fopen(eng->mem_path, "r");
    if (!f) return 0;
    char line[MAX_MEM_LINE + 4];
    int idx = 0;
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        idx++;
        char item[MAX_MEM_LINE + 16];
        snprintf(item, sizeof(item), "%d. %s\n", idx, line);
        str_append_safe(out, out_cap, item);
    }
    fclose(f);
    return idx;
}

int brain_clear_memory(BrainEngine *eng) {
    if (!eng->mem_path[0]) return 0;
    return remove(eng->mem_path) == 0 ? 1 : 0;
}

/* ---------------- Hybrid Semantic + BM25 Offline Retrieval ---------------- */

typedef struct {
    uint32_t bucket;
    float    tf;
} QTok;

static int extract_query_tokens(const char *text, uint32_t idf_buckets, QTok *toks, int max_toks,
                                char tok_strs[][32], int *raw_count) {
    char clean[512];
    to_lower_ascii_clean(text, clean, sizeof(clean));
    int n_uniq = 0;
    int n_raw = 0;
    const char *p = clean;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        const char *st = p;
        while (*p && *p != ' ') p++;
        size_t len = (size_t)(p - st);
        if (is_stopword(st, len)) continue;

        if (n_raw < max_toks && len < 31) {
            memcpy(tok_strs[n_raw], st, len);
            tok_strs[n_raw][len] = '\0';
            n_raw++;
        }

        uint32_t b = fnv1a_prefix("t:", st, len) % idf_buckets;
        int found = 0;
        for (int i = 0; i < n_uniq; i++) {
            if (toks[i].bucket == b) { toks[i].tf += 1.0f; found = 1; break; }
        }
        if (!found && n_uniq < max_toks) {
            toks[n_uniq].bucket = b;
            toks[n_uniq].tf = 1.0f;
            n_uniq++;
        }
    }
    if (raw_count) *raw_count = n_raw;
    return n_uniq;
}

static int word_present_in(const char *hay, const char *word) {
    if (!hay || !word || !*word) return 0;
    size_t wlen = strlen(word);
    const char *p = hay;
    while ((p = strstr(p, word)) != NULL) {
        int left_ok = (p == hay) || !isalnum((unsigned char)p[-1]);
        int right_ok = !isalnum((unsigned char)p[wlen]);
        if (left_ok && right_ok) return 1;
        p += 1;
    }
    return 0;
}

static int search_offline_qa(const BrainEngine *eng, const char *query, float *best_score_out) {
    const BrainHeader *h = eng->hdr;
    if (h->num_qa == 0) return -1;

    QTok qtoks[32];
    char qstrs[32][32];
    int n_raw = 0;
    int n_q = extract_query_tokens(query, h->num_idf_buckets, qtoks, 32, qstrs, &n_raw);
    if (n_q == 0 || n_raw == 0) {
        if (best_score_out) *best_score_out = 0.0f;
        return -1;
    }

    /* Compute dense semantic query embedding via INT8 proj table */
    float qvec[512];
    uint32_t ed = h->embed_dim;
    for (uint32_t j = 0; j < ed; j++) qvec[j] = 0.0f;
    float ps = h->proj_scale;

    for (int i = 0; i < n_q; i++) {
        float tfw = 1.0f + logf(qtoks[i].tf);
        float idfw = eng->idf[qtoks[i].bucket];
        float w = tfw * idfw * ps;
        const int8_t *row = eng->proj + (size_t)qtoks[i].bucket * ed;
        for (uint32_t j = 0; j < ed; j++) qvec[j] += (float)row[j] * w;
    }
    float qnorm_sq = 0.0f;
    for (uint32_t j = 0; j < ed; j++) qnorm_sq += qvec[j] * qvec[j];
    if (qnorm_sq > 1e-12f) {
        float inv = 1.0f / sqrtf(qnorm_sq);
        for (uint32_t j = 0; j < ed; j++) qvec[j] *= inv;
    }

    /* Pass 1: Fast vectorized-friendly INT8 cosine scan + keep Top-200 candidates (zero heap!) */
    enum { MAX_CAND = 200 };
    int   cand_idx[MAX_CAND];
    float cand_cos[MAX_CAND];
    int   n_cand = 0;

    for (uint32_t i = 0; i < h->num_qa; i++) {
        const int8_t *dvec = eng->qa_emb + (size_t)i * ed;
        float dot = 0.0f;
        for (uint32_t j = 0; j < ed; j++) dot += qvec[j] * (float)dvec[j];
        float cos_sim = dot * eng->qa_meta[i].emb_norm;
        if (cos_sim < 0.0f) cos_sim = 0.0f;

        if (n_cand < MAX_CAND) {
            cand_idx[n_cand] = (int)i;
            cand_cos[n_cand] = cos_sim;
            n_cand++;
        } else {
            /* Replace smallest candidate if better */
            int min_pos = 0;
            float min_val = cand_cos[0];
            for (int c = 1; c < MAX_CAND; c++) {
                if (cand_cos[c] < min_val) { min_val = cand_cos[c]; min_pos = c; }
            }
            if (cos_sim > min_val) {
                cand_idx[min_pos] = (int)i;
                cand_cos[min_pos] = cos_sim;
            }
        }
    }

    /* Pass 2: Always include exact title/question first-token hits + lexical IDF rescoring */
    float total_w = 0.0f;
    float qweights[32];
    for (int t = 0; t < n_raw; t++) {
        uint32_t b = fnv1a_prefix("t:", qstrs[t], strlen(qstrs[t])) % h->num_idf_buckets;
        qweights[t] = eng->idf[b];
        total_w += qweights[t];
    }

    int best_idx = -1;
    float best_score = 0.0f;

    /* Fast exact check across all docs for short title match (cheap strncmp/strstr on q_off) */
    for (uint32_t i = 0; i < h->num_qa; i++) {
        const char *qstr = get_pool_str(eng, eng->qa_meta[i].q_off);
        const char *kstr = get_pool_str(eng, eng->qa_meta[i].k_off);
        int quick_hit = 0;
        for (int t = 0; t < n_raw; t++) {
            if (strstr(qstr, qstrs[t]) != NULL) { quick_hit = 1; break; }
        }
        int in_cand = 0;
        float cos_sim = 0.0f;
        for (int c = 0; c < n_cand; c++) {
            if (cand_idx[c] == (int)i) { in_cand = 1; cos_sim = cand_cos[c]; break; }
        }
        if (!quick_hit && !in_cand) continue;

        if (!in_cand) {
            const int8_t *dvec = eng->qa_emb + (size_t)i * ed;
            float dot = 0.0f;
            for (uint32_t j = 0; j < ed; j++) dot += qvec[j] * (float)dvec[j];
            cos_sim = dot * eng->qa_meta[i].emb_norm;
            if (cos_sim < 0.0f) cos_sim = 0.0f;
        }

        float hits = 0.0f;
        for (int t = 0; t < n_raw; t++) {
            if (word_present_in(qstr, qstrs[t])) hits += qweights[t] * 1.15f;
            else if (word_present_in(kstr, qstrs[t])) hits += qweights[t] * 0.85f;
        }
        float lex_score = (total_w > 0.0f) ? (hits / total_w) : 0.0f;
        if (lex_score > 1.0f) lex_score = 1.0f;

        float score = 0.42f * cos_sim + 0.58f * lex_score;
        if (score > best_score) {
            best_score = score;
            best_idx = (int)i;
        }
    }

    if (best_score_out) *best_score_out = best_score;
    return best_idx;
}

/* ---------------- Query & URL Extraction ---------------- */

static void strip_command_prefix(const char *raw, char *out, size_t cap) {
    static const char *const prefixes[] = {
        "tolong carikan di internet tentang ", "carikan di internet tentang ",
        "cari di internet tentang ", "cari di internet ", "cari di web tentang ",
        "cari di web ", "cari di wikipedia tentang ", "cari di wikipedia ",
        "cari di wiki tentang ", "cari di wiki ", "info wiki tentang ",
        "artikel wikipedia ", "wikipedia tentang ", "wikipedia ",
        "googling tentang ", "googling ", "search ", "cari tentang ",
        "carikan ", "cari ", "cek online ", "buka wikipedia di browser ",
        "buka browser ", "buka situs ", "buka website ", "buka link ",
        "buka ", "ingat bahwa ", "ingat ", "catat bahwa ", "catat ",
        "simpan memori ", "simpan catatan ", "tolong ingat ",
        "apa itu ", "siapa itu ", "jelaskan tentang ", "jelaskan ",
        "definisi ", "tolong ", NULL
    };
    const char *p = raw;
    while (*p == ' ' || *p == '\t') p++;
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; prefixes[i]; i++) {
            size_t pl = strlen(prefixes[i]);
            if (strlen(p) >= pl) {
                int match = 1;
                for (size_t k = 0; k < pl; k++) {
                    if (tolower((unsigned char)p[k]) != prefixes[i][k]) { match = 0; break; }
                }
                if (match) {
                    p += pl;
                    while (*p == ' ') p++;
                    changed = 1;
                    break;
                }
            }
        }
    }
    str_copy_safe(out, cap, p);
    /* Trim trailing punctuation */
    size_t n = strlen(out);
    while (n > 0 && (out[n - 1] == '?' || out[n - 1] == ' ' || out[n - 1] == '.')) out[--n] = '\0';
}

static void resolve_browser_url(const char *raw, char *url_out, size_t cap) {
    const char *http = strstr(raw, "http://");
    const char *https = strstr(raw, "https://");
    const char *u = https ? https : http;
    if (u) {
        size_t j = 0;
        while (u[j] && !isspace((unsigned char)u[j]) && j + 1 < cap) {
            url_out[j] = u[j];
            j++;
        }
        url_out[j] = '\0';
        return;
    }

    char target[160];
    strip_command_prefix(raw, target, sizeof(target));
    if (str_contains_ci(target, "youtube")) { str_copy_safe(url_out, cap, "https://m.youtube.com"); return; }
    if (str_contains_ci(target, "github"))  { str_copy_safe(url_out, cap, "https://github.com"); return; }
    if (str_contains_ci(target, "google"))  { str_copy_safe(url_out, cap, "https://www.google.com"); return; }
    if (str_contains_ci(target, "wikipedia") || str_contains_ci(target, "wiki")) {
        str_copy_safe(url_out, cap, "https://id.m.wikipedia.org");
        return;
    }
    if (str_contains_ci(target, "kompas"))  { str_copy_safe(url_out, cap, "https://www.kompas.com"); return; }
    if (str_contains_ci(target, "detik"))   { str_copy_safe(url_out, cap, "https://www.detik.com"); return; }
    if (str_contains_ci(target, "reddit"))  { str_copy_safe(url_out, cap, "https://www.reddit.com"); return; }
    if (strchr(target, '.') && !strchr(target, ' ')) {
        snprintf(url_out, cap, "https://%s", target);
        return;
    }
    /* Encode query into DuckDuckGo Lite URL */
    str_copy_safe(url_out, cap, "https://lite.duckduckgo.com/lite/?q=");
    for (size_t i = 0; target[i]; i++) {
        char c = target[i];
        char enc[4];
        if (isalnum((unsigned char)c) || c == '-' || c == '_' || c == '.') {
            enc[0] = c; enc[1] = '\0';
        } else if (c == ' ') {
            enc[0] = '+'; enc[1] = '\0';
        } else {
            snprintf(enc, sizeof(enc), "%%%02X", (unsigned char)c);
        }
        str_append_safe(url_out, cap, enc);
    }
}

static int needs_fresh_realtime_info(const char *raw) {
    static const char *const triggers[] = {
        "terbaru", "sekarang", "hari ini", "berita", "update", "cuaca",
        "harga", "kurs", "skor", "hasil pertandingan", "presiden sekarang",
        "2025", "2026", "2027", "trending", "rilis", "jadwal hari", NULL
    };
    for (int i = 0; triggers[i]; i++) {
        if (str_contains_ci(raw, triggers[i])) return 1;
    }
    return 0;
}

/* ---------------- Streaming HTML Stripper & Fixed-RAM RAG ---------------- */

static int tag_starts(const char *p, const char *name) {
    size_t n = strlen(name);
    for (size_t i = 0; i < n; i++) {
        if (tolower((unsigned char)p[i]) != name[i]) return 0;
    }
    char end = p[n];
    return end == '>' || end == ' ' || end == '\n' || end == '\t' || end == '/' || end == '\0';
}

size_t rag_strip_html(const char *html, size_t html_len, char *out_text, size_t out_cap) {
    if (!html || !out_text || out_cap < 2) return 0;
    size_t j = 0;
    int in_tag = 0;
    int skip_block = 0; /* 1 = script/style/svg/noscript */
    int prev_space = 1;

    for (size_t i = 0; i < html_len && j + 2 < out_cap; i++) {
        char c = html[i];
        if (!in_tag) {
            if (c == '<') {
                if (i + 7 < html_len && strncmp(html + i, "<!--", 4) == 0) {
                    const char *endc = strstr(html + i + 4, "-->");
                    if (endc) { i = (size_t)(endc - html) + 2; continue; }
                    else break;
                }
                if (tag_starts(html + i + 1, "script") ||
                    tag_starts(html + i + 1, "style") ||
                    tag_starts(html + i + 1, "svg") ||
                    tag_starts(html + i + 1, "noscript") ||
                    tag_starts(html + i + 1, "nav")) {
                    skip_block = 1;
                } else if (tag_starts(html + i + 1, "/script") ||
                           tag_starts(html + i + 1, "/style") ||
                           tag_starts(html + i + 1, "/svg") ||
                           tag_starts(html + i + 1, "/noscript") ||
                           tag_starts(html + i + 1, "/nav")) {
                    skip_block = 0;
                } else if (tag_starts(html + i + 1, "br") ||
                           tag_starts(html + i + 1, "/p") ||
                           tag_starts(html + i + 1, "/div") ||
                           tag_starts(html + i + 1, "/li") ||
                           tag_starts(html + i + 1, "/h1") ||
                           tag_starts(html + i + 1, "/h2") ||
                           tag_starts(html + i + 1, "/h3")) {
                    if (!skip_block && j > 0 && out_text[j - 1] != '.' && out_text[j - 1] != '\n') {
                        out_text[j++] = '.';
                        out_text[j++] = ' ';
                        prev_space = 1;
                    }
                }
                in_tag = 1;
                continue;
            }
            if (skip_block) continue;

            /* Basic HTML entity decoding */
            if (c == '&') {
                if (strncmp(html + i, "&amp;", 5) == 0) { c = '&'; i += 4; }
                else if (strncmp(html + i, "&quot;", 6) == 0) { c = '"'; i += 5; }
                else if (strncmp(html + i, "&#39;", 5) == 0) { c = '\''; i += 4; }
                else if (strncmp(html + i, "&apos;", 6) == 0) { c = '\''; i += 5; }
                else if (strncmp(html + i, "&nbsp;", 6) == 0) { c = ' '; i += 5; }
                else if (strncmp(html + i, "&lt;", 4) == 0) { c = '<'; i += 3; }
                else if (strncmp(html + i, "&gt;", 4) == 0) { c = '>'; i += 3; }
                else if (html[i + 1] == '#') {
                    const char *semi = memchr(html + i + 1, ';', 8);
                    if (semi) { i = (size_t)(semi - html); c = ' '; }
                }
            }

            if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
                if (!prev_space) { out_text[j++] = ' '; prev_space = 1; }
            } else if ((unsigned char)c >= 32) {
                out_text[j++] = c;
                prev_space = 0;
            }
        } else {
            if (c == '>') in_tag = 0;
        }
    }
    while (j > 0 && out_text[j - 1] == ' ') j--;
    out_text[j] = '\0';
    return j;
}

typedef struct {
    char  text[RAG_MAX_SENT_LEN];
    float score;
    int   pos;
} RagSent;

int brain_summarize_web(
    BrainEngine *eng,
    const char *query,
    const char *plain_text,
    const char *source_url,
    const char *source_title,
    BrainResponse *out
) {
    memset(out, 0, sizeof(*out));
    str_copy_safe(out->intent_name, sizeof(out->intent_name), "web_rag");
    str_copy_safe(out->query, sizeof(out->query), query);
    if (source_url) str_copy_safe(out->url, sizeof(out->url), source_url);
    str_copy_safe(out->source_tag, sizeof(out->source_tag), "Streaming RAG");

    if (!plain_text || strlen(plain_text) < 20) {
        str_copy_safe(out->reply, sizeof(out->reply),
            "Maaf, tidak ada teks bersih yang cukup dari hasil pencarian web.");
        return 0;
    }

    /* Extract query keywords */
    QTok qtoks[24];
    char qstrs[24][32];
    int n_raw = 0;
    uint32_t idf_b = (eng && eng->hdr) ? eng->hdr->num_idf_buckets : 8192;
    extract_query_tokens(query, idf_b, qtoks, 24, qstrs, &n_raw);

    /* Split plain_text into fixed rolling sentence buffer (zero heap!) */
    static RagSent sents[RAG_MAX_SENTENCES];
    int n_sents = 0;
    const char *p = plain_text;
    while (*p && n_sents < RAG_MAX_SENTENCES) {
        while (*p == ' ' || *p == '\n' || *p == '\t' || *p == '.') p++;
        if (!*p) break;

        size_t len = 0;
        const char *st = p;
        while (*p && len < RAG_MAX_SENT_LEN - 1) {
            char c = *p++;
            len++;
            if ((c == '.' || c == '!' || c == '?' || c == '\n') && len >= 38) {
                /* Avoid splitting on common abbreviations like "Dr." or "U.S." */
                if (c == '.' && len >= 3 && isupper((unsigned char)st[len - 2]) && st[len - 3] == ' ') continue;
                break;
            }
        }
        while (len > 0 && isspace((unsigned char)st[len - 1])) len--;
        if (len < 32) continue;

        /* Trim leading/trailing junk */
        memcpy(sents[n_sents].text, st, len);
        sents[n_sents].text[len] = '\0';
        sents[n_sents].pos = n_sents;

        /* Score sentence with IDF-weighted overlap + position bias + length quality */
        char lower_s[RAG_MAX_SENT_LEN];
        to_lower_ascii_clean(sents[n_sents].text, lower_s, sizeof(lower_s));

        float match_w = 0.0f;
        int hit_cnt = 0;
        for (int t = 0; t < n_raw; t++) {
            float iw = 1.0f;
            if (eng && eng->idf) {
                uint32_t b = fnv1a_prefix("t:", qstrs[t], strlen(qstrs[t])) % idf_b;
                iw = eng->idf[b];
            }
            if (word_present_in(lower_s, qstrs[t])) {
                match_w += iw;
                hit_cnt++;
            }
        }
        float density = (len > 0) ? (match_w / sqrtf((float)len)) : 0.0f;
        float pos_bonus = 1.0f / (1.0f + 0.12f * (float)n_sents);
        float len_bonus = (len >= 55 && len <= 220) ? 0.35f : 0.0f;
        float exact_bonus = (n_raw > 0) ? (0.8f * (float)hit_cnt / (float)n_raw) : 0.0f;
        sents[n_sents].score = density * 2.2f + exact_bonus + pos_bonus * 0.45f + len_bonus;
        n_sents++;
    }

    if (n_sents == 0) {
        str_copy_safe(out->reply, sizeof(out->reply), plain_text);
        return 1;
    }

    /* Select Top-K distinct sentences without allocating heap */
    int picked[RAG_TOP_K];
    int n_picked = 0;
    for (int k = 0; k < RAG_TOP_K && k < n_sents; k++) {
        int best = -1;
        float bs = -1.0f;
        for (int i = 0; i < n_sents; i++) {
            int used = 0;
            for (int m = 0; m < n_picked; m++) {
                if (picked[m] == i) { used = 1; break; }
            }
            if (used) continue;
            /* Skip near-duplicate sentences */
            int dup = 0;
            for (int m = 0; m < n_picked; m++) {
                if (strncmp(sents[i].text, sents[picked[m]].text, 36) == 0) { dup = 1; break; }
            }
            if (dup) continue;
            if (sents[i].score > bs) { bs = sents[i].score; best = i; }
        }
        if (best >= 0) picked[n_picked++] = best;
    }

    /* Sort picked by original reading order for coherence */
    for (int i = 0; i < n_picked; i++) {
        for (int j = i + 1; j < n_picked; j++) {
            if (sents[picked[j]].pos < sents[picked[i]].pos) {
                int tmp = picked[i]; picked[i] = picked[j]; picked[j] = tmp;
            }
        }
    }

    out->reply[0] = '\0';
    if (source_title && *source_title) {
        str_append_safe(out->reply, sizeof(out->reply), "[Web: ");
        str_append_safe(out->reply, sizeof(out->reply), source_title);
        str_append_safe(out->reply, sizeof(out->reply), "]\n");
    }
    for (int i = 0; i < n_picked; i++) {
        if (i > 0) str_append_safe(out->reply, sizeof(out->reply), " ");
        str_append_safe(out->reply, sizeof(out->reply), sents[picked[i]].text);
    }
    out->qa_score = (n_picked > 0) ? sents[picked[0]].score : 0.0f;
    return n_picked;
}

/* ---------------- Main Chat / Router ---------------- */

void brain_process(
    BrainEngine *eng,
    const char *input,
    const char *datetime_str,
    int web_enabled,
    BrainResponse *out
) {
    memset(out, 0, sizeof(*out));
    if (!eng || !eng->hdr || !input) {
        str_copy_safe(out->reply, sizeof(out->reply), "Otak AI belum dimuat.");
        return;
    }
    while (*input == ' ' || *input == '\t' || *input == '\n') input++;
    if (!*input) {
        str_copy_safe(out->reply, sizeof(out->reply), "Ketik pertanyaan atau pesan apa saja ya.");
        return;
    }

    eng->last_turn++;
    float conf = 0.0f;
    int intent = predict_intent(eng, input, &conf);
    const char *iname = get_pool_str(eng, eng->intent_offs[intent]);

    /* Deterministic safety override for explicit math expressions */
    double math_val = 0.0;
    char expr_buf[128] = {0};
    int has_math = try_eval_math(input, &math_val, expr_buf, sizeof(expr_buf));
    if (has_math && strcmp(iname, "web_search") != 0 && strcmp(iname, "open_browser") != 0) {
        iname = "math";
        for (uint32_t c = 0; c < eng->hdr->num_intents; c++) {
            if (strcmp(get_pool_str(eng, eng->intent_offs[c]), "math") == 0) {
                intent = (int)c; break;
            }
        }
        conf = 0.99f;
    }

    out->intent_id = intent;
    out->intent_conf = conf;
    str_copy_safe(out->intent_name, sizeof(out->intent_name), iname);
    str_copy_safe(out->source_tag, sizeof(out->source_tag), "Otak Offline");

    /* 1. Greeting */
    if (strcmp(iname, "greeting") == 0) {
        static const char *const g[] = {
            "Halo! Aku MiniAI-17MB (engine C native). Mau ngobrol, hitung sesuatu, atau cari info di web?",
            "Hai! Otakku cuma beberapa MB, tapi aku siap bantu jawab offline maupun cari cepat lewat Streaming RAG.",
            "Halo! Ada yang bisa kubantu hari ini? Ketik 'bantuan' untuk lihat fiturku."
        };
        str_copy_safe(out->reply, sizeof(out->reply), g[xorshift32(eng) % 3]);
        return;
    }

    /* 2. Farewell */
    if (strcmp(iname, "farewell") == 0) {
        str_copy_safe(out->reply, sizeof(out->reply),
            "Sampai jumpa! Catatan memorimu tetap tersimpan aman. Jangan lupa istirahat ya.");
        return;
    }

    /* 3. Identity */
    if (strcmp(iname, "identity") == 0) {
        snprintf(out->reply, sizeof(out->reply),
            "Aku MiniAI-17MB: AI hybrid ringan dengan engine C murni + Android native tanpa WebView.\n"
            "• Otak offline (brain.bin): %.2f MB (%u data pengetahuan, %u dari Wikipedia ID)\n"
            "• Intent classifier: Neural MLP INT8 (%u fitur -> %u neuron -> %u intent)\n"
            "• Saat search internet: aku pakai Streaming RAG (baca chunk 4 KB, buang HTML, simpan Top-%d kalimat di buffer kecil < 64 KB) agar RAM tetap di bawah 54 MB!",
            (double)eng->hdr->total_size / (1024.0 * 1024.0),
            eng->hdr->num_qa,
            eng->hdr->num_wiki,
            eng->hdr->feat_buckets,
            eng->hdr->hidden_dim,
            eng->hdr->num_intents,
            RAG_TOP_K);
        return;
    }

    /* 4. Thanks */
    if (strcmp(iname, "thanks") == 0) {
        static const char *const t[] = {
            "Sama-sama! Senang bisa membantu.",
            "Siap, sama-sama! Kalau butuh cari info lagi tinggal ketik saja.",
            "Mantap, terima kasih kembali!"
        };
        str_copy_safe(out->reply, sizeof(out->reply), t[xorshift32(eng) % 3]);
        return;
    }

    /* 5. Help */
    if (strcmp(iname, "help") == 0) {
        str_copy_safe(out->reply, sizeof(out->reply),
            "Fitur MiniAI-17MB:\n"
            "• Tanya jawab offline (sains, tech, Indonesia, dll)\n"
            "• Cari internet hemat RAM: 'cari harga emas hari ini'\n"
            "• Wikipedia cepat: 'wiki fotosintesis'\n"
            "• Buka browser penuh: 'buka youtube' / 'buka https://...'\n"
            "• Hitung matematika: '125 * 8', 'sqrt(144)', '20% dari 150'\n"
            "• Memori permanen: 'ingat namaku Budi' / 'lihat memori' / 'hapus memori'\n"
            "• Waktu lokal: 'jam berapa sekarang?'");
        return;
    }

    /* 6. Math */
    if (strcmp(iname, "math") == 0) {
        if (has_math) {
            if (fabs(math_val - round(math_val)) < 1e-9 && fabs(math_val) < 1e15) {
                snprintf(out->reply, sizeof(out->reply), "Hasil %s = %.0f", expr_buf, round(math_val));
            } else {
                snprintf(out->reply, sizeof(out->reply), "Hasil %s = %.6g", expr_buf, math_val);
            }
            str_copy_safe(out->source_tag, sizeof(out->source_tag), "Kalkulator C");
        } else {
            str_copy_safe(out->reply, sizeof(out->reply),
                "Tulis ekspresinya langsung ya, contoh: 25 * 8, sqrt(144), 2^10, atau 20% dari 150.");
        }
        return;
    }

    /* 7. Time & Date */
    if (strcmp(iname, "time_date") == 0) {
        if (datetime_str && *datetime_str) {
            snprintf(out->reply, sizeof(out->reply), "Waktu perangkat saat ini: %s", datetime_str);
        } else {
            str_copy_safe(out->reply, sizeof(out->reply), "Info waktu perangkat tidak tersedia.");
        }
        str_copy_safe(out->source_tag, sizeof(out->source_tag), "Jam Sistem");
        return;
    }

    /* 8. Open Browser */
    if (strcmp(iname, "open_browser") == 0) {
        resolve_browser_url(input, out->url, sizeof(out->url));
        out->action = ACTION_OPEN_BROWSER;
        snprintf(out->reply, sizeof(out->reply), "Membuka di browser eksternal (biar RAM APK tetap hemat):\n%s", out->url);
        str_copy_safe(out->source_tag, sizeof(out->source_tag), "Browser Intent");
        return;
    }

    /* 9. Remember */
    if (strcmp(iname, "remember") == 0) {
        char fact[MAX_MEM_LINE];
        strip_command_prefix(input, fact, sizeof(fact));
        if (strlen(fact) < 2) str_copy_safe(fact, sizeof(fact), input);
        if (brain_save_memory(eng, fact)) {
            snprintf(out->reply, sizeof(out->reply), "Oke, tersimpan di memori lokal:\n\"%s\" (%d/%d slot)",
                fact, brain_memory_count(eng), MAX_MEM_ENTRIES);
            str_copy_safe(out->source_tag, sizeof(out->source_tag), "Memori Lokal");
        } else {
            str_copy_safe(out->reply, sizeof(out->reply), "Gagal menyimpan memori.");
        }
        return;
    }

    /* 10. Recall / Clear Memory */
    if (strcmp(iname, "recall") == 0) {
        if (str_contains_ci(input, "hapus") || str_contains_ci(input, "lupa") || str_contains_ci(input, "reset") || str_contains_ci(input, "bersih")) {
            brain_clear_memory(eng);
            str_copy_safe(out->reply, sizeof(out->reply), "Semua catatan memori sudah dihapus bersih.");
            str_copy_safe(out->source_tag, sizeof(out->source_tag), "Memori Lokal");
            return;
        }
        char mems[1500];
        int cnt = brain_read_memories(eng, mems, sizeof(mems));
        if (cnt == 0) {
            str_copy_safe(out->reply, sizeof(out->reply),
                "Memori masih kosong. Coba ketik: \"ingat namaku Budi\" atau \"catat jadwal besok\".");
        } else {
            snprintf(out->reply, sizeof(out->reply), "Ini yang aku ingat (%d catatan):\n%s", cnt, mems);
        }
        str_copy_safe(out->source_tag, sizeof(out->source_tag), "Memori Lokal");
        return;
    }

    /* 11. Smalltalk */
    if (strcmp(iname, "smalltalk") == 0) {
        if (str_contains_ci(input, "lucu") || str_contains_ci(input, "joke") || str_contains_ci(input, "lelucon")) {
            static const char *const jokes[] = {
                "Kenapa programmer suka gelap? Karena bug paling takut ketemu cahaya... eh maksudnya light mode bikin silau.",
                "HP kentang RAM 4 GB pun bisa punya AI. Asal jangan disuruh buka 20 tab Chrome barengan.",
                "Kenapa komputer tidak pernah sakit flu? Karena ia punya Windows... tapi sering error kalau kebanyakan update."
            };
            str_copy_safe(out->reply, sizeof(out->reply), jokes[xorshift32(eng) % 3]);
        } else if (str_contains_ci(input, "motivasi") || str_contains_ci(input, "capek") || str_contains_ci(input, "sedih") || str_contains_ci(input, "semangat")) {
            static const char *const mot[] = {
                "Istirahat sebentar bukan berarti berhenti. Langkah kecil yang konsisten selalu mengalahkan rencana besar yang cuma di kepala.",
                "Keterbatasan alat bukan penghalang karya—lihat saja, bahkan dari HP dan otak beberapa MB kita bisa bikin AI jalan native!",
                "Tarik napas dulu. Selesaikan satu hal kecil hari ini, itu sudah kemenangan nyata."
            };
            str_copy_safe(out->reply, sizeof(out->reply), mot[xorshift32(eng) % 3]);
        } else {
            static const char *const st[] = {
                "Kabar baik dan RAM masih lega! Kamu lagi butuh bantuan apa atau mau cari info apa?",
                "Aku lagi standby ringan di CPU ARM64-mu. Mau ngobrol santai atau coba tes search internet?",
                "Kalau bosan, coba tanya fakta unik atau ketik 'wiki lubang hitam'!"
            };
            str_copy_safe(out->reply, sizeof(out->reply), st[xorshift32(eng) % 3]);
        }
        return;
    }

    /* 12. Explicit Web / Wiki Search OR Knowledge Lookup */
    char clean_q[MAX_QUERY_BUF];
    strip_command_prefix(input, clean_q, sizeof(clean_q));
    if (strlen(clean_q) < 2) str_copy_safe(clean_q, sizeof(clean_q), input);
    str_copy_safe(out->query, sizeof(out->query), clean_q);

    int explicit_web = (strcmp(iname, "web_search") == 0);
    int explicit_wiki = (strcmp(iname, "wiki_search") == 0);
    int realtime = needs_fresh_realtime_info(input);

    /* Always check offline brain first for fast zero-network answers */
    char effective_q[512];
    ctx_rewrite_followup(eng, input, effective_q, sizeof(effective_q));

    /* Check long-term memory automatically if user asks a personal/remembered question */
    char mem_hit[MAX_MEM_LINE];
    if (!explicit_web && !explicit_wiki && search_long_memory(eng, effective_q, mem_hit, sizeof(mem_hit)) >= 2) {
        snprintf(out->reply, sizeof(out->reply), "Dari memori panjangku:\n\"%s\"", mem_hit);
        str_copy_safe(out->source_tag, sizeof(out->source_tag), "Memori Panjang");
        ctx_push_turn(eng, input, clean_q);
        return;
    }

    float qa_score = 0.0f;
    int qa_idx = search_offline_qa(eng, effective_q, &qa_score);
    out->qa_score = qa_score;

    /* Return offline answer if not asking for fresh realtime web search and confidence is good */
    if (!explicit_web && !realtime && qa_idx >= 0) {
        float threshold = explicit_wiki ? 0.56f : 0.44f;
        if (qa_score >= threshold) {
            const QAMeta *m = &eng->qa_meta[qa_idx];
            str_copy_safe(out->reply, sizeof(out->reply), get_pool_str(eng, m->a_off));
            const char *u = get_pool_str(eng, m->url_off);
            if (u && *u) str_copy_safe(out->url, sizeof(out->url), u);
            str_copy_safe(out->source_tag, sizeof(out->source_tag),
                (m->intent_id == 2) ? "Wiki Offline" : "Otak Offline");
            ctx_push_turn(eng, input, clean_q);
            return;
        }
    }

    /* Need internet search via Streaming RAG! */
    if (web_enabled) {
        out->action = explicit_wiki ? ACTION_NEED_WIKI : ACTION_NEED_WEB;
        str_copy_safe(out->source_tag, sizeof(out->source_tag), "Mencari Web...");
        snprintf(out->reply, sizeof(out->reply),
            "Mencari \"%s\" secara streaming (hemat RAM)...", clean_q);
        return;
    }

    /* Web disabled: give best offline fallback if somewhat relevant */
    if (qa_idx >= 0 && qa_score >= 0.25f) {
        const QAMeta *m = &eng->qa_meta[qa_idx];
        str_copy_safe(out->reply, sizeof(out->reply), get_pool_str(eng, m->a_off));
        str_copy_safe(out->source_tag, sizeof(out->source_tag), "Otak Offline (dugaan)");
        return;
    }

    str_copy_safe(out->reply, sizeof(out->reply),
        "Topik ini belum ada di otak offline-ku dan mode Web sedang OFF. Aktifkan tombol [Web: ON] di atas untuk mencari lewat Streaming RAG!");
}

void brain_stats(BrainEngine *eng, char *out, size_t out_cap) {
    if (!eng || !eng->hdr) {
        str_copy_safe(out, out_cap, "Brain not loaded");
        return;
    }
    snprintf(out, out_cap,
        "{\"brain_bytes\":%u,\"intents\":%u,\"qa\":%u,\"wiki\":%u,\"feat\":%u,\"hidden\":%u,\"embed\":%u,\"mem\":%d}",
        eng->hdr->total_size,
        eng->hdr->num_intents,
        eng->hdr->num_qa,
        eng->hdr->num_wiki,
        eng->hdr->feat_buckets,
        eng->hdr->hidden_dim,
        eng->hdr->embed_dim,
        brain_memory_count(eng));
}

/* ---------------- Autonomous AI Agent (Think -> Act -> Observe) ---------------- */

const char *agent_tool_name(int tool) {
    switch (tool) {
        case TOOL_OFFLINE_QA:   return "offline_qa";
        case TOOL_WIKI_SEARCH:  return "wiki_search";
        case TOOL_WEB_SEARCH:   return "web_search";
        case TOOL_CALC:         return "calc";
        case TOOL_MEM_READ:     return "mem_read";
        case TOOL_MEM_WRITE:    return "mem_write";
        case TOOL_TIME:         return "time";
        case TOOL_OPEN_BROWSER: return "open_browser";
        default:                return "finish";
    }
}

static void trim_inplace(char *s) {
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '?' || s[len - 1] == '.')) {
        s[--len] = '\0';
    }
    char *p = s;
    while (*p == ' ' || *p == '\t') p++;
    if (p != s) memmove(s, p, strlen(p) + 1);
}

static const char *find_ci(const char *hay, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0) return NULL;
    for (const char *p = hay; *p; p++) {
        size_t j = 0;
        while (j < nlen && p[j]) {
            if (tolower((unsigned char)p[j]) != tolower((unsigned char)needle[j])) break;
            j++;
        }
        if (j == nlen) return p;
    }
    return NULL;
}

void agent_start(BrainEngine *eng, AgentState *st, const char *goal, const char *datetime_str, int web_enabled) {
    memset(st, 0, sizeof(*st));
    st->web_enabled = web_enabled ? 1 : 0;
    st->max_steps = AGENT_MAX_STEPS;
    if (!goal) goal = "";
    str_copy_safe(st->goal, sizeof(st->goal), goal);
    if (datetime_str) str_copy_safe(st->datetime_str, sizeof(st->datetime_str), datetime_str);

    st->realtime = needs_fresh_realtime_info(goal);
    st->explicit_web = (find_ci(goal, "cari di internet") || find_ci(goal, "cari di web") ||
                        find_ci(goal, "googling") || find_ci(goal, "search ")) ? 1 : 0;
    st->explicit_wiki = (find_ci(goal, "wikipedia") || find_ci(goal, "wiki ")) ? 1 : 0;

    /* Check for conversational / pure direct intents when no compound task */
    int has_compound = (find_ci(goal, " lalu ") || find_ci(goal, " kemudian ") ||
                        find_ci(goal, "bandingkan ") || find_ci(goal, " vs ") ||
                        find_ci(goal, " dan ingat") || find_ci(goal, " dan buka") ||
                        find_ci(goal, " dan simpan")) ? 1 : 0;

    double dummy_math = 0.0;
    char expr_buf[128] = {0};
    int has_math = try_eval_math(goal, &dummy_math, expr_buf, sizeof(expr_buf));

    if (!has_compound && eng && eng->hdr) {
        float conf = 0.0f;
        int intent = predict_intent(eng, goal, &conf);
        const char *iname = get_pool_str(eng, eng->intent_offs[intent]);
        if (!has_math && (strcmp(iname, "greeting") == 0 || strcmp(iname, "farewell") == 0 ||
            strcmp(iname, "thanks") == 0 || strcmp(iname, "help") == 0 ||
            strcmp(iname, "identity") == 0 || strcmp(iname, "smalltalk") == 0)) {
            BrainResponse br;
            brain_process(eng, goal, datetime_str, web_enabled, &br);
            str_copy_safe(st->direct_reply, sizeof(st->direct_reply), br.reply);
            st->done = 1;
            return;
        }
    }

    /* Decompose compound goals */
    if (find_ci(goal, "bandingkan ") || find_ci(goal, " vs ")) {
        const char *body = goal;
        const char *cmp = find_ci(goal, "bandingkan ");
        if (cmp) body = cmp + 11;
        const char *sep = find_ci(body, " dan ");
        if (!sep) sep = find_ci(body, " vs ");
        if (!sep) sep = find_ci(body, " dengan ");
        if (sep) {
            size_t l1 = (size_t)(sep - body);
            if (l1 >= sizeof(st->sub1)) l1 = sizeof(st->sub1) - 1;
            memcpy(st->sub1, body, l1);
            st->sub1[l1] = '\0';
            trim_inplace(st->sub1);
            const char *rhs = sep;
            if (find_ci(sep, " dengan ") == sep) rhs += 8;
            else if (find_ci(sep, " dan ") == sep) rhs += 5;
            else rhs += 4;
            str_copy_safe(st->sub2, sizeof(st->sub2), rhs);
            trim_inplace(st->sub2);
            if (st->sub1[0] && st->sub2[0]) {
                st->is_compare = 1;
                st->has_second_task = 1;
            }
        }
    } else if (has_math && (find_ci(goal, "ingat") || find_ci(goal, "catat") || find_ci(goal, "simpan"))) {
        st->is_calc_then_mem = 1;
        st->has_second_task = 1;
        str_copy_safe(st->sub1, sizeof(st->sub1), expr_buf);
    } else if (find_ci(goal, " lalu ") || find_ci(goal, " kemudian ")) {
        const char *sep = find_ci(goal, " lalu ");
        size_t slen = 6;
        if (!sep) { sep = find_ci(goal, " kemudian "); slen = 10; }
        if (sep) {
            size_t l1 = (size_t)(sep - goal);
            if (l1 >= sizeof(st->sub1)) l1 = sizeof(st->sub1) - 1;
            memcpy(st->sub1, goal, l1);
            st->sub1[l1] = '\0';
            trim_inplace(st->sub1);
            str_copy_safe(st->sub2, sizeof(st->sub2), sep + slen);
            trim_inplace(st->sub2);
            if (st->sub1[0] && st->sub2[0]) st->has_second_task = 1;
        }
    }

    if (!st->sub1[0]) {
        char rewritten[MAX_QUERY_BUF * 2];
        ctx_rewrite_followup(eng, goal, rewritten, sizeof(rewritten));
        strip_command_prefix(rewritten, st->sub1, sizeof(st->sub1));
        if (strlen(st->sub1) < 2) str_copy_safe(st->sub1, sizeof(st->sub1), rewritten);
    }
    ctx_push_turn(eng, goal, st->sub1);
}

int agent_next_step(BrainEngine *eng, AgentState *st, int *tool_out, char *arg_out, size_t arg_cap,
                    char *thought_out, size_t thought_cap) {
    (void)eng;
    if (!st || st->done || st->step_count >= st->max_steps) {
        *tool_out = TOOL_FINISH;
        str_copy_safe(arg_out, arg_cap, "");
        str_copy_safe(thought_out, thought_cap, "Langkah selesai, merangkum semua hasil observasi.");
        st->done = 1;
        return TOOL_FINISH;
    }

    /* Special compound plan: hitung -> ingat */
    if (st->is_calc_then_mem) {
        if (!st->did_calc) {
            *tool_out = TOOL_CALC;
            str_copy_safe(arg_out, arg_cap, st->sub1);
            str_copy_safe(thought_out, thought_cap, "Langkah 1/2: Hitung ekspresi matematika dulu sebelum disimpan ke memori.");
            return TOOL_CALC;
        }
        if (!st->did_mem_write) {
            *tool_out = TOOL_MEM_WRITE;
            snprintf(arg_out, arg_cap, "hasil %s = %s", st->sub1, st->last_calc_val);
            str_copy_safe(thought_out, thought_cap, "Langkah 2/2: Menyimpan hasil hitungan ke memori lokal.");
            return TOOL_MEM_WRITE;
        }
        *tool_out = TOOL_FINISH;
        str_copy_safe(arg_out, arg_cap, "");
        str_copy_safe(thought_out, thought_cap, "Kedua langkah selesai: hitung berhasil dan sudah tersimpan.");
        st->done = 1;
        return TOOL_FINISH;
    }

    /* Compare plan: lookup sub1 & sub2 (offline first, retry wiki/web if weak!) */
    if (st->is_compare) {
        if (!st->tried_offline_1) {
            *tool_out = TOOL_OFFLINE_QA;
            str_copy_safe(arg_out, arg_cap, st->sub1);
            snprintf(thought_out, thought_cap, "Cari fakta pertama \"%s\" di otak offline.", st->sub1);
            return TOOL_OFFLINE_QA;
        }
        if (st->last_score_1 < 0.45f && st->web_enabled && !st->tried_wiki_1) {
            *tool_out = TOOL_WIKI_SEARCH;
            str_copy_safe(arg_out, arg_cap, st->sub1);
            snprintf(thought_out, thought_cap, "Skor offline \"%s\" rendah (%.2f); coba ulang lewat Wiki ID.", st->sub1, st->last_score_1);
            return TOOL_WIKI_SEARCH;
        }
        if (!st->tried_offline_2) {
            *tool_out = TOOL_OFFLINE_QA;
            str_copy_safe(arg_out, arg_cap, st->sub2);
            snprintf(thought_out, thought_cap, "Cari fakta kedua \"%s\" di otak offline.", st->sub2);
            return TOOL_OFFLINE_QA;
        }
        if (st->last_score_2 < 0.45f && st->web_enabled && !st->tried_wiki_2) {
            *tool_out = TOOL_WIKI_SEARCH;
            str_copy_safe(arg_out, arg_cap, st->sub2);
            snprintf(thought_out, thought_cap, "Skor offline \"%s\" rendah (%.2f); coba ulang lewat Wiki ID.", st->sub2, st->last_score_2);
            return TOOL_WIKI_SEARCH;
        }
        *tool_out = TOOL_FINISH;
        str_copy_safe(arg_out, arg_cap, "");
        str_copy_safe(thought_out, thought_cap, "Kedua topik sudah terkumpul, menyusun perbandingan.");
        st->done = 1;
        return TOOL_FINISH;
    }

    /* Check single-task deterministic tools */
    if (!st->did_browser && (find_ci(st->goal, "buka ") && !find_ci(st->goal, " lalu "))) {
        char url[MAX_URL_BUF];
        resolve_browser_url(st->goal, url, sizeof(url));
        *tool_out = TOOL_OPEN_BROWSER;
        str_copy_safe(arg_out, arg_cap, url);
        str_copy_safe(thought_out, thought_cap, "Membuka tautan penuh di browser eksternal agar RAM tetap ringan.");
        return TOOL_OPEN_BROWSER;
    }

    if (st->step_count == 0) {
        double mv = 0.0;
        char ex[128] = {0};
        if (try_eval_math(st->goal, &mv, ex, sizeof(ex)) && !st->has_second_task) {
            *tool_out = TOOL_CALC;
            str_copy_safe(arg_out, arg_cap, ex);
            str_copy_safe(thought_out, thought_cap, "Terdeteksi ekspresi matematika; gunakan kalkulator C.");
            return TOOL_CALC;
        }
        if ((find_ci(st->goal, "jam berapa") || find_ci(st->goal, "tanggal berapa") || find_ci(st->goal, "hari apa")) && !st->has_second_task) {
            *tool_out = TOOL_TIME;
            str_copy_safe(arg_out, arg_cap, "");
            str_copy_safe(thought_out, thought_cap, "Membaca waktu lokal perangkat.");
            return TOOL_TIME;
        }
        if ((find_ci(st->goal, "ingat ") || find_ci(st->goal, "catat ") || find_ci(st->goal, "simpan memori")) && !st->has_second_task) {
            char fact[MAX_MEM_LINE];
            strip_command_prefix(st->goal, fact, sizeof(fact));
            *tool_out = TOOL_MEM_WRITE;
            str_copy_safe(arg_out, arg_cap, fact[0] ? fact : st->goal);
            str_copy_safe(thought_out, thought_cap, "Menyimpan catatan ke memori lokal persisten.");
            return TOOL_MEM_WRITE;
        }
        if ((find_ci(st->goal, "apa yang kamu ingat") || find_ci(st->goal, "lihat memori") || find_ci(st->goal, "cek memori") || find_ci(st->goal, "daftar ingatan")) && !st->has_second_task) {
            *tool_out = TOOL_MEM_READ;
            str_copy_safe(arg_out, arg_cap, "");
            str_copy_safe(thought_out, thought_cap, "Membaca daftar catatan dari memori lokal.");
            return TOOL_MEM_READ;
        }
    }

    if (st->did_calc || st->did_time || st->did_mem_write || st->did_mem_read || st->did_browser) {
        if (st->has_second_task && st->sub2[0] && !st->tried_offline_2 && find_ci(st->sub2, "ingat")) {
            char fact[MAX_MEM_LINE];
            strip_command_prefix(st->sub2, fact, sizeof(fact));
            *tool_out = TOOL_MEM_WRITE;
            str_copy_safe(arg_out, arg_cap, fact[0] ? fact : st->sub2);
            str_copy_safe(thought_out, thought_cap, "Menjalankan langkah kedua: simpan hasil ke memori.");
            st->has_second_task = 0;
            return TOOL_MEM_WRITE;
        }
        if (st->has_second_task && st->sub2[0] && !st->did_browser && find_ci(st->sub2, "buka")) {
            char url[MAX_URL_BUF];
            resolve_browser_url(st->sub2, url, sizeof(url));
            *tool_out = TOOL_OPEN_BROWSER;
            str_copy_safe(arg_out, arg_cap, url);
            str_copy_safe(thought_out, thought_cap, "Menjalankan langkah kedua: buka hasil di browser.");
            st->has_second_task = 0;
            return TOOL_OPEN_BROWSER;
        }
        *tool_out = TOOL_FINISH;
        str_copy_safe(arg_out, arg_cap, "");
        str_copy_safe(thought_out, thought_cap, "Tugas sudah selesai dijalankan.");
        st->done = 1;
        return TOOL_FINISH;
    }

    /* Knowledge / Web / Wiki retrieval with automatic retry loop! */
    if (!st->realtime && !st->explicit_web && !st->tried_offline_1) {
        *tool_out = TOOL_OFFLINE_QA;
        str_copy_safe(arg_out, arg_cap, st->sub1);
        snprintf(thought_out, thought_cap, "Cek otak offline (~16.8 MB) dulu untuk \"%s\".", st->sub1);
        return TOOL_OFFLINE_QA;
    }

    if (st->tried_offline_1 && st->last_score_1 >= (st->explicit_wiki ? 0.82f : 0.78f) && !st->realtime && !st->explicit_web) {
        if (st->has_second_task && find_ci(st->sub2, "buka") && !st->did_browser) {
            char url[MAX_URL_BUF];
            if (st->final_url[0]) str_copy_safe(url, sizeof(url), st->final_url);
            else resolve_browser_url(st->sub2, url, sizeof(url));
            *tool_out = TOOL_OPEN_BROWSER;
            str_copy_safe(arg_out, arg_cap, url);
            str_copy_safe(thought_out, thought_cap, "Fakta ditemukan; lanjut buka sumber di browser.");
            return TOOL_OPEN_BROWSER;
        }
        *tool_out = TOOL_FINISH;
        str_copy_safe(arg_out, arg_cap, "");
        snprintf(thought_out, thought_cap, "Skor otak offline tinggi (%.2f); siap menjawab.", st->last_score_1);
        st->done = 1;
        return TOOL_FINISH;
    }

    if (st->web_enabled) {
        if (st->explicit_wiki && !st->tried_wiki_1) {
            *tool_out = TOOL_WIKI_SEARCH;
            str_copy_safe(arg_out, arg_cap, st->sub1);
            str_copy_safe(thought_out, thought_cap, "User minta Wikipedia; panggil API Wikipedia ID streaming.");
            return TOOL_WIKI_SEARCH;
        }
        if ((st->realtime || st->explicit_web) && !st->tried_web_1) {
            *tool_out = TOOL_WEB_SEARCH;
            str_copy_safe(arg_out, arg_cap, st->sub1);
            str_copy_safe(thought_out, thought_cap, "Butuh info terbaru/web; panggil Streaming RAG DuckDuckGo Lite.");
            return TOOL_WEB_SEARCH;
        }
        if (!st->tried_wiki_1) {
            *tool_out = TOOL_WIKI_SEARCH;
            str_copy_safe(arg_out, arg_cap, st->sub1);
            snprintf(thought_out, thought_cap, "Otak offline kurang yakin (%.2f); berpikir ulang -> coba Wikipedia ID.", st->last_score_1);
            return TOOL_WIKI_SEARCH;
        }
        if (!st->tried_web_1 && st->last_score_1 < 0.72f) {
            *tool_out = TOOL_WEB_SEARCH;
            str_copy_safe(arg_out, arg_cap, st->sub1);
            str_copy_safe(thought_out, thought_cap, "Memverifikasi lebih dalam lewat Web Search streaming agar jawaban akurat.");
            return TOOL_WEB_SEARCH;
        }
    }

    *tool_out = TOOL_FINISH;
    str_copy_safe(arg_out, arg_cap, "");
    str_copy_safe(thought_out, thought_cap, "Hasil terbaik sudah dikumpulkan; menyusun jawaban akhir.");
    st->done = 1;
    return TOOL_FINISH;
}

void agent_exec_local(BrainEngine *eng, AgentState *st, int tool, const char *arg,
                      char *obs_out, size_t obs_cap, char *url_out, size_t url_cap, float *score_out) {
    obs_out[0] = '\0';
    if (url_out && url_cap > 0) url_out[0] = '\0';
    if (score_out) *score_out = 0.0f;

    if (tool == TOOL_OFFLINE_QA) {
        char mem_hit[MAX_MEM_LINE];
        if (search_long_memory(eng, arg, mem_hit, sizeof(mem_hit)) >= 2) {
            snprintf(obs_out, obs_cap, "Dari memori panjang: \"%s\"", mem_hit);
            if (score_out) *score_out = 0.95f;
            return;
        }
        float sc = 0.0f;
        int idx = search_offline_qa(eng, arg, &sc);
        if (score_out) *score_out = sc;
        if (idx >= 0 && sc >= 0.25f) {
            const QAMeta *m = &eng->qa_meta[idx];
            str_copy_safe(obs_out, obs_cap, get_pool_str(eng, m->a_off));
            if (url_out && url_cap > 0) str_copy_safe(url_out, url_cap, get_pool_str(eng, m->url_off));
        } else {
            snprintf(obs_out, obs_cap, "Tidak ditemukan kecocokan kuat (skor %.2f).", sc);
        }
    } else if (tool == TOOL_CALC) {
        double v = 0.0;
        char ex[128] = {0};
        if (try_eval_math(arg, &v, ex, sizeof(ex))) {
            if (fabs(v - round(v)) < 1e-9 && fabs(v) < 1e15) {
                snprintf(st->last_calc_val, sizeof(st->last_calc_val), "%.0f", round(v));
            } else {
                snprintf(st->last_calc_val, sizeof(st->last_calc_val), "%.6g", v);
            }
            snprintf(obs_out, obs_cap, "Hasil %s = %s", ex, st->last_calc_val);
            if (score_out) *score_out = 1.0f;
        } else {
            str_copy_safe(obs_out, obs_cap, "ERROR: Ekspresi matematika tidak valid.");
        }
    } else if (tool == TOOL_MEM_WRITE) {
        if (brain_save_memory(eng, arg)) {
            snprintf(obs_out, obs_cap, "Tersimpan ke memori lokal: \"%s\" (%d/%d).", arg, brain_memory_count(eng), MAX_MEM_ENTRIES);
            if (score_out) *score_out = 1.0f;
        } else {
            str_copy_safe(obs_out, obs_cap, "ERROR: Gagal menulis memori lokal.");
        }
    } else if (tool == TOOL_MEM_READ) {
        char mems[AGENT_OBS_LEN];
        int cnt = brain_read_memories(eng, mems, sizeof(mems));
        if (cnt == 0) str_copy_safe(obs_out, obs_cap, "Memori lokal masih kosong.");
        else snprintf(obs_out, obs_cap, "%d catatan:\n%s", cnt, mems);
        if (score_out) *score_out = 1.0f;
    } else if (tool == TOOL_TIME) {
        snprintf(obs_out, obs_cap, "Waktu lokal: %s", st->datetime_str[0] ? st->datetime_str : "tidak tersedia");
        if (score_out) *score_out = 1.0f;
    } else if (tool == TOOL_OPEN_BROWSER) {
        if (url_out && url_cap > 0) str_copy_safe(url_out, url_cap, arg);
        snprintf(obs_out, obs_cap, "Arahkan ke browser eksternal: %s", arg);
        if (score_out) *score_out = 1.0f;
    }
}

void agent_observe(AgentState *st, int tool, const char *arg, const char *thought,
                   const char *observation, const char *url, float score) {
    if (!st) return;
    if (st->step_count < AGENT_MAX_STEPS) {
        AgentStepLog *lg = &st->logs[st->step_count];
        lg->tool = tool;
        str_copy_safe(lg->arg, sizeof(lg->arg), arg);
        str_copy_safe(lg->thought, sizeof(lg->thought), thought);
        str_copy_safe(lg->observation, sizeof(lg->observation), observation);
        st->step_count++;
    }
    if (url && *url) str_copy_safe(st->final_url, sizeof(st->final_url), url);

    int is_sub2 = (st->is_compare && st->sub2[0] && strcmp(arg, st->sub2) == 0);
    if (tool == TOOL_OFFLINE_QA) {
        if (is_sub2) {
            st->tried_offline_2 = 1;
            st->last_score_2 = score;
            if (score >= 0.25f) str_copy_safe(st->best_obs_2, sizeof(st->best_obs_2), observation);
        } else {
            st->tried_offline_1 = 1;
            st->last_score_1 = score;
            if (score >= 0.25f) str_copy_safe(st->best_obs_1, sizeof(st->best_obs_1), observation);
        }
    } else if (tool == TOOL_WIKI_SEARCH) {
        if (is_sub2) {
            st->tried_wiki_2 = 1;
            if (score > 0.0f) { st->last_score_2 = 0.85f; str_copy_safe(st->best_obs_2, sizeof(st->best_obs_2), observation); }
        } else {
            st->tried_wiki_1 = 1;
            if (score > 0.0f) { st->last_score_1 = 0.85f; str_copy_safe(st->best_obs_1, sizeof(st->best_obs_1), observation); }
            else st->last_score_1 = 0.0f;
        }
    } else if (tool == TOOL_WEB_SEARCH) {
        st->tried_web_1 = 1;
        if (score > 0.0f) { st->last_score_1 = 0.90f; str_copy_safe(st->best_obs_1, sizeof(st->best_obs_1), observation); }
        else st->last_score_1 = 0.0f;
    } else if (tool == TOOL_CALC) {
        st->did_calc = 1;
        str_copy_safe(st->best_obs_1, sizeof(st->best_obs_1), observation);
    } else if (tool == TOOL_MEM_WRITE) {
        st->did_mem_write = 1;
        if (!st->is_calc_then_mem) str_copy_safe(st->best_obs_1, sizeof(st->best_obs_1), observation);
        else str_copy_safe(st->best_obs_2, sizeof(st->best_obs_2), observation);
    } else if (tool == TOOL_MEM_READ) {
        st->did_mem_read = 1;
        str_copy_safe(st->best_obs_1, sizeof(st->best_obs_1), observation);
    } else if (tool == TOOL_TIME) {
        st->did_time = 1;
        str_copy_safe(st->best_obs_1, sizeof(st->best_obs_1), observation);
    } else if (tool == TOOL_OPEN_BROWSER) {
        st->did_browser = 1;
        if (!st->best_obs_1[0]) str_copy_safe(st->best_obs_1, sizeof(st->best_obs_1), observation);
    }
}

void agent_format_report(const AgentState *st, char *reply_out, size_t reply_cap,
                         char *url_out, size_t url_cap) {
    reply_out[0] = '\0';
    if (url_out && url_cap > 0) str_copy_safe(url_out, url_cap, st->final_url);

    if (st->direct_reply[0]) {
        str_copy_safe(reply_out, reply_cap, st->direct_reply);
        return;
    }

    char head[64];
    snprintf(head, sizeof(head), "Agent Trace (%d langkah):\n", st->step_count);
    str_append_safe(reply_out, reply_cap, head);

    for (int i = 0; i < st->step_count; i++) {
        char line[384];
        char short_obs[120];
        str_copy_safe(short_obs, sizeof(short_obs), st->logs[i].observation);
        for (char *p = short_obs; *p; p++) if (*p == '\n' || *p == '\r') *p = ' ';
        snprintf(line, sizeof(line), "%d. [THINK] %s\n   [ACT] %s(\"%s\")\n   [OBS] %s\n",
                 i + 1, st->logs[i].thought, agent_tool_name(st->logs[i].tool),
                 st->logs[i].arg, short_obs);
        str_append_safe(reply_out, reply_cap, line);
    }

    str_append_safe(reply_out, reply_cap, "\nJawaban:\n");
    if (st->is_compare) {
        if (st->best_obs_1[0]) {
            str_append_safe(reply_out, reply_cap, "• ");
            str_append_safe(reply_out, reply_cap, st->best_obs_1);
            str_append_safe(reply_out, reply_cap, "\n");
        }
        if (st->best_obs_2[0]) {
            str_append_safe(reply_out, reply_cap, "• ");
            str_append_safe(reply_out, reply_cap, st->best_obs_2);
        }
    } else if (st->is_calc_then_mem) {
        str_append_safe(reply_out, reply_cap, st->best_obs_1);
        str_append_safe(reply_out, reply_cap, "\n");
        str_append_safe(reply_out, reply_cap, st->best_obs_2);
    } else if (st->best_obs_1[0]) {
        str_append_safe(reply_out, reply_cap, st->best_obs_1);
    } else {
        str_append_safe(reply_out, reply_cap,
            "Belum menemukan jawaban yang kuat. Coba aktifkan Web: ON atau ketik \"buka <topik>\" untuk membuka browser.");
    }
}
