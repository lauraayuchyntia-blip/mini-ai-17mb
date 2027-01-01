#ifndef BRAIN_ENGINE_H
#define BRAIN_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MNIA_MAGIC   0x41494E4DU
#define MNIA_VERSION 1U

/* Hard RAM safety budgets for Streaming Web RAG */
#define RAG_MAX_SENTENCES  96
#define RAG_MAX_SENT_LEN   280
#define RAG_TOP_K          4
#define MAX_MEM_ENTRIES    48
#define MAX_MEM_LINE       220
#define MAX_REPLY_BUF      2048
#define MAX_URL_BUF        384
#define MAX_QUERY_BUF      256

/* Action tags returned to Android / CLI frontend */
#define ACTION_NONE         0
#define ACTION_NEED_WEB     1   /* Frontend should stream web search & call brain_summarize_web() */
#define ACTION_NEED_WIKI    2   /* Frontend should prefer Wikipedia ID API + fallback DDG */
#define ACTION_OPEN_BROWSER 3   /* Frontend should open url in external browser */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t total_size;
    uint32_t flags;
    uint32_t num_intents;
    uint32_t feat_buckets;
    uint32_t hidden_dim;
    uint32_t embed_dim;
    uint32_t num_qa;
    uint32_t num_idf_buckets;
    uint32_t off_w1;
    uint32_t off_b1;
    uint32_t off_w2;
    uint32_t off_b2;
    uint32_t off_idf;
    uint32_t off_proj;
    uint32_t off_qa_emb;
    uint32_t off_qa_meta;
    uint32_t off_intent_offs;
    uint32_t off_strings;
    float    w1_scale;
    float    w2_scale;
    float    proj_scale;
    uint32_t num_wiki;
} BrainHeader;

typedef struct {
    uint32_t q_off;
    uint32_t a_off;
    uint32_t k_off;
    uint32_t url_off;
    uint32_t intent_id;
    float    emb_norm;
} QAMeta;

typedef struct {
    int   fd;
    int   owns_fd;
    void *map_base;
    size_t map_len;
    size_t map_page_offset;
    const uint8_t *data;
    size_t data_len;
    const BrainHeader *hdr;

    const int8_t  *w1;
    const float   *b1;
    const int8_t  *w2;
    const float   *b2;
    const float   *idf;
    const int8_t  *proj;
    const int8_t  *qa_emb;
    const QAMeta  *qa_meta;
    const uint32_t *intent_offs;
    const char    *strings;
    size_t         strings_len;

    char mem_path[512];
    int  last_turn;
    uint32_t rng_state;
} BrainEngine;

typedef struct {
    int   intent_id;
    float intent_conf;
    int   action;
    char  intent_name[32];
    char  query[MAX_QUERY_BUF];
    char  url[MAX_URL_BUF];
    char  reply[MAX_REPLY_BUF];
    float qa_score;
    char  source_tag[48];
} BrainResponse;

int  brain_open_file(BrainEngine *eng, const char *path, const char *mem_path);
int  brain_open_fd(BrainEngine *eng, int fd, int64_t offset, int64_t length, const char *mem_path);
void brain_close(BrainEngine *eng);

void brain_process(
    BrainEngine *eng,
    const char *input,
    const char *datetime_str,
    int web_enabled,
    BrainResponse *out
);

/* Streaming HTML stripper: converts raw HTML chunk -> compact plain text (fixed buffer). */
size_t rag_strip_html(const char *html, size_t html_len, char *out_text, size_t out_cap);

/* Fixed-buffer RAG summarizer: extracts Top-K most relevant sentences from plain text snippets. */
int brain_summarize_web(
    BrainEngine *eng,
    const char *query,
    const char *plain_text,
    const char *source_url,
    const char *source_title,
    BrainResponse *out
);

int  brain_clear_memory(BrainEngine *eng);
int  brain_memory_count(BrainEngine *eng);
void brain_stats(BrainEngine *eng, char *out, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* BRAIN_ENGINE_H */
