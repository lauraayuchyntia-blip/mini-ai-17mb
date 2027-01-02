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
#define MAX_MEM_ENTRIES    256
#define MAX_MEM_LINE       220
#define CTX_TURNS          10
#define CTX_TEXT_LEN       192
#define MAX_REPLY_BUF      2048
#define MAX_URL_BUF        384
#define MAX_QUERY_BUF      256

/* Action tags returned to Android / CLI frontend */
#define ACTION_NONE         0
#define ACTION_NEED_WEB     1   /* Frontend should stream web search & call brain_summarize_web() */
#define ACTION_NEED_WIKI    2   /* Frontend should prefer Wikipedia ID API + fallback DDG */
#define ACTION_OPEN_BROWSER 3   /* Frontend should open url in external browser */

/* Autonomous AI Agent (Think -> Act -> Observe) fixed-RAM loop */
#define AGENT_MAX_STEPS      5
#define AGENT_OBS_LEN        420
#define AGENT_THOUGHT_LEN    160

#define TOOL_FINISH          0
#define TOOL_OFFLINE_QA      1
#define TOOL_WIKI_SEARCH     2
#define TOOL_WEB_SEARCH      3
#define TOOL_CALC            4
#define TOOL_MEM_READ        5
#define TOOL_MEM_WRITE       6
#define TOOL_TIME            7
#define TOOL_OPEN_BROWSER    8

typedef struct {
    int  tool;
    char arg[MAX_QUERY_BUF];
    char thought[AGENT_THOUGHT_LEN];
    char observation[AGENT_OBS_LEN];
} AgentStepLog;

typedef struct {
    char goal[MAX_QUERY_BUF * 2];
    char sub1[MAX_QUERY_BUF];
    char sub2[MAX_QUERY_BUF];
    char datetime_str[96];
    int  web_enabled;
    int  is_compare;
    int  is_calc_then_mem;
    int  has_second_task;
    int  step_count;
    int  max_steps;
    int  done;
    int  tried_offline_1;
    int  tried_wiki_1;
    int  tried_web_1;
    int  tried_offline_2;
    int  tried_wiki_2;
    int  tried_web_2;
    int  did_calc;
    int  did_mem_write;
    int  did_mem_read;
    int  did_time;
    int  did_browser;
    int  realtime;
    int  explicit_web;
    int  explicit_wiki;
    float last_score_1;
    float last_score_2;
    char last_calc_val[64];
    char final_url[MAX_URL_BUF];
    char best_obs_1[AGENT_OBS_LEN];
    char best_obs_2[AGENT_OBS_LEN];
    char direct_reply[MAX_REPLY_BUF / 2];
    AgentStepLog logs[AGENT_MAX_STEPS];
} AgentState;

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
    char user[CTX_TEXT_LEN];
    char topic[96];
} CtxTurn;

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
    CtxTurn ctx[CTX_TURNS];
    int  ctx_count;
    int  ctx_head;
    char active_topic[96];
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

/* Autonomous Agent API (zero heap allocation, fixed ~5 KB scratchpad) */
void agent_start(BrainEngine *eng, AgentState *st, const char *goal, const char *datetime_str, int web_enabled);
int  agent_next_step(BrainEngine *eng, AgentState *st, int *tool_out, char *arg_out, size_t arg_cap,
                     char *thought_out, size_t thought_cap);
void agent_exec_local(BrainEngine *eng, AgentState *st, int tool, const char *arg,
                      char *obs_out, size_t obs_cap, char *url_out, size_t url_cap, float *score_out);
void agent_observe(AgentState *st, int tool, const char *arg, const char *thought,
                   const char *observation, const char *url, float score);
void agent_format_report(const AgentState *st, char *reply_out, size_t reply_cap,
                         char *url_out, size_t url_cap);
const char *agent_tool_name(int tool);

#ifdef __cplusplus
}
#endif

#endif /* BRAIN_ENGINE_H */
