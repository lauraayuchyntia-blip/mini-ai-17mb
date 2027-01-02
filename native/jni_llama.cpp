#include <jni.h>
#include <string>
#include <vector>
#include <mutex>
#include <cstring>
#include <cstdio>
#include <android/log.h>

#include "llama.h"

#define TAG "MiniAI150"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

static std::mutex g_mtx;
static llama_model *g_model = nullptr;
static llama_context *g_ctx = nullptr;
static const llama_vocab *g_vocab = nullptr;

static std::string g_mem_path;
static std::vector<std::pair<std::string, std::string>> g_history;

static std::string read_relevant_memories(const std::string &query) {
    if (g_mem_path.empty()) return "";
    FILE *f = fopen(g_mem_path.c_str(), "r");
    if (!f) return "";
    std::string out;
    char line[300];
    int count = 0;
    while (fgets(line, sizeof(line), f) && count < 8) {
        size_t n = strlen(line);
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (n < 2) continue;
        // Include recent or keyword-matching memories
        out += "- ";
        out += line;
        out += "\n";
        count++;
    }
    fclose(f);
    (void)query;
    return out;
}

extern "C" JNIEXPORT jint JNICALL
Java_id_miniai_app_LlamaBridge_initModel(JNIEnv *env, jclass, jstring modelPath, jstring memPath, jint threads) {
    std::lock_guard<std::mutex> lock(g_mtx);
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }

    const char *mp = env->GetStringUTFChars(modelPath, nullptr);
    const char *memp = memPath ? env->GetStringUTFChars(memPath, nullptr) : "";
    g_mem_path = memp;

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.use_mmap = true;
    g_model = llama_model_load_from_file(mp, mparams);

    env->ReleaseStringUTFChars(modelPath, mp);
    if (memPath) env->ReleaseStringUTFChars(memPath, memp);

    if (!g_model) {
        LOGE("Failed to load model");
        return -1;
    }

    g_vocab = llama_model_get_vocab(g_model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 256;
    cparams.n_threads = threads > 0 ? threads : 4;
    cparams.n_threads_batch = cparams.n_threads;

    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) {
        LOGE("Failed to create llama_context");
        llama_model_free(g_model);
        g_model = nullptr;
        return -2;
    }

    LOGI("Model & context initialized");
    return 0;
}

extern "C" JNIEXPORT jstring JNICALL
Java_id_miniai_app_LlamaBridge_generate(
    JNIEnv *env, jclass,
    jstring jPrompt,
    jstring jWebContext,
    jint maxTokens,
    jfloat temp
) {
    std::lock_guard<std::mutex> lock(g_mtx);
    if (!g_ctx || !g_model || !g_vocab) {
        return env->NewStringUTF("Error: Model belum dimuat.");
    }

    const char *p_raw = env->GetStringUTFChars(jPrompt, nullptr);
    const char *w_raw = jWebContext ? env->GetStringUTFChars(jWebContext, nullptr) : "";
    std::string user_prompt(p_raw);
    std::string web_ctx(w_raw);
    env->ReleaseStringUTFChars(jPrompt, p_raw);
    if (jWebContext) env->ReleaseStringUTFChars(jWebContext, w_raw);

    std::string mem_ctx = read_relevant_memories(user_prompt);

    // Build ChatML prompt for SmolLM2-Instruct
    std::string full = "<|im_start|>system\nKamu adalah MiniAI, asisten coding dasar dan riset online berbahasa Indonesia. Jawab singkat, jelas, dan akurat.";
    if (!mem_ctx.empty()) {
        full += "\n\nMemori pengguna:\n" + mem_ctx;
    }
    if (!web_ctx.empty()) {
        if (web_ctx.size() > 2800) web_ctx.resize(2800);
        full += "\n\nData internet terbaru:\n" + web_ctx;
    }
    full += "<|im_end|>\n";

    // Add up to 4 recent turns for conversation context
    size_t start = g_history.size() > 4 ? g_history.size() - 4 : 0;
    for (size_t i = start; i < g_history.size(); i++) {
        full += "<|im_start|>user\n" + g_history[i].first + "<|im_end|>\n";
        full += "<|im_start|>assistant\n" + g_history[i].second + "<|im_end|>\n";
    }
    full += "<|im_start|>user\n" + user_prompt + "<|im_end|>\n<|im_start|>assistant\n";

    // Clear KV cache for clean evaluation
    llama_memory_clear(llama_get_memory(g_ctx), true);

    std::vector<llama_token> tokens(full.size() + 16);
    int n_tok = llama_tokenize(g_vocab, full.c_str(), (int32_t)full.size(), tokens.data(), (int32_t)tokens.size(), true, true);
    if (n_tok < 0) {
        tokens.resize(-n_tok);
        n_tok = llama_tokenize(g_vocab, full.c_str(), (int32_t)full.size(), tokens.data(), (int32_t)tokens.size(), true, true);
    }
    tokens.resize(n_tok);

    if (n_tok > 1700) {
        tokens.erase(tokens.begin(), tokens.begin() + (n_tok - 1700));
        n_tok = (int)tokens.size();
    }

    llama_batch batch = llama_batch_get_one(tokens.data(), n_tok);
    if (llama_decode(g_ctx, batch) != 0) {
        return env->NewStringUTF("Error: gagal memproses prompt.");
    }

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler *smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(1234));

    std::string reply;
    int gen_limit = maxTokens > 0 ? maxTokens : 256;
    for (int i = 0; i < gen_limit; i++) {
        llama_token tok = llama_sampler_sample(smpl, g_ctx, -1);
        if (llama_vocab_is_eog(g_vocab, tok)) break;

        char buf[256];
        int n = llama_token_to_piece(g_vocab, tok, buf, sizeof(buf), 0, true);
        if (n > 0) reply.append(buf, n);

        llama_batch next_b = llama_batch_get_one(&tok, 1);
        if (llama_decode(g_ctx, next_b) != 0) break;
    }

    llama_sampler_free(smpl);

    if (g_history.size() >= 10) g_history.erase(g_history.begin());
    g_history.push_back({user_prompt, reply.substr(0, 320)});

    return env->NewStringUTF(reply.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_id_miniai_app_LlamaBridge_saveMemory(JNIEnv *env, jclass, jstring jFact) {
    if (g_mem_path.empty() || !jFact) return;
    const char *f_raw = env->GetStringUTFChars(jFact, nullptr);
    FILE *f = fopen(g_mem_path.c_str(), "a");
    if (f) {
        fprintf(f, "%s\n", f_raw);
        fclose(f);
    }
    env->ReleaseStringUTFChars(jFact, f_raw);
}

extern "C" JNIEXPORT void JNICALL
Java_id_miniai_app_LlamaBridge_clearMemory(JNIEnv *, jclass) {
    g_history.clear();
    if (!g_mem_path.empty()) remove(g_mem_path.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_id_miniai_app_LlamaBridge_closeModel(JNIEnv *, jclass) {
    std::lock_guard<std::mutex> lock(g_mtx);
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
    llama_backend_free();
}
