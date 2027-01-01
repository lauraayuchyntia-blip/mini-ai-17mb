#include "brain_engine.h"

#include <jni.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static BrainEngine g_engine;
static AgentState  g_agent;
static int g_loaded = 0;

static jobjectArray pack_response(JNIEnv *env, const BrainResponse *r) {
    /* Returns String[6]: [reply, action, query, url, source_tag, intent_name] */
    jclass str_cls = (*env)->FindClass(env, "java/lang/String");
    jobjectArray arr = (*env)->NewObjectArray(env, 6, str_cls, (*env)->NewStringUTF(env, ""));
    char action_buf[16];
    snprintf(action_buf, sizeof(action_buf), "%d", r->action);

    (*env)->SetObjectArrayElement(env, arr, 0, (*env)->NewStringUTF(env, r->reply));
    (*env)->SetObjectArrayElement(env, arr, 1, (*env)->NewStringUTF(env, action_buf));
    (*env)->SetObjectArrayElement(env, arr, 2, (*env)->NewStringUTF(env, r->query));
    (*env)->SetObjectArrayElement(env, arr, 3, (*env)->NewStringUTF(env, r->url));
    (*env)->SetObjectArrayElement(env, arr, 4, (*env)->NewStringUTF(env, r->source_tag));
    (*env)->SetObjectArrayElement(env, arr, 5, (*env)->NewStringUTF(env, r->intent_name));
    return arr;
}

JNIEXPORT jint JNICALL
Java_id_miniai_app_NativeBrain_initFromFd(JNIEnv *env, jclass cls, jint fd, jlong offset, jlong length, jstring memPath) {
    (void)cls;
    if (g_loaded) {
        brain_close(&g_engine);
        g_loaded = 0;
    }
    const char *mp = memPath ? (*env)->GetStringUTFChars(env, memPath, NULL) : NULL;
    int rc = brain_open_fd(&g_engine, (int)fd, (int64_t)offset, (int64_t)length, mp);
    if (mp) (*env)->ReleaseStringUTFChars(env, memPath, mp);
    if (rc == 0) {
        g_engine.owns_fd = 1;
        g_loaded = 1;
    }
    return rc;
}

JNIEXPORT jint JNICALL
Java_id_miniai_app_NativeBrain_initFromFile(JNIEnv *env, jclass cls, jstring path, jstring memPath) {
    (void)cls;
    if (g_loaded) {
        brain_close(&g_engine);
        g_loaded = 0;
    }
    const char *p = path ? (*env)->GetStringUTFChars(env, path, NULL) : NULL;
    const char *mp = memPath ? (*env)->GetStringUTFChars(env, memPath, NULL) : NULL;
    int rc = p ? brain_open_file(&g_engine, p, mp) : -1;
    if (p) (*env)->ReleaseStringUTFChars(env, path, p);
    if (mp) (*env)->ReleaseStringUTFChars(env, memPath, mp);
    if (rc == 0) {
        g_engine.owns_fd = 1;
        g_loaded = 1;
    }
    return rc;
}

JNIEXPORT jobjectArray JNICALL
Java_id_miniai_app_NativeBrain_chat(JNIEnv *env, jclass cls, jstring input, jstring dateTime, jboolean webEnabled) {
    (void)cls;
    BrainResponse resp;
    const char *in = input ? (*env)->GetStringUTFChars(env, input, NULL) : "";
    const char *dt = dateTime ? (*env)->GetStringUTFChars(env, dateTime, NULL) : "";
    brain_process(&g_engine, in, dt, webEnabled ? 1 : 0, &resp);
    if (input) (*env)->ReleaseStringUTFChars(env, input, in);
    if (dateTime) (*env)->ReleaseStringUTFChars(env, dateTime, dt);
    return pack_response(env, &resp);
}

JNIEXPORT jstring JNICALL
Java_id_miniai_app_NativeBrain_stripHtml(JNIEnv *env, jclass cls, jstring html) {
    (void)cls;
    if (!html) return (*env)->NewStringUTF(env, "");
    const char *h = (*env)->GetStringUTFChars(env, html, NULL);
    jsize hlen = (*env)->GetStringUTFLength(env, html);
    /* Fixed cap: never allocate huge buffer from messy webpage */
    static char out_buf[32768];
    rag_strip_html(h, (size_t)hlen, out_buf, sizeof(out_buf));
    (*env)->ReleaseStringUTFChars(env, html, h);
    return (*env)->NewStringUTF(env, out_buf);
}

JNIEXPORT jobjectArray JNICALL
Java_id_miniai_app_NativeBrain_summarizeWeb(
    JNIEnv *env, jclass cls, jstring query, jstring plainText, jstring url, jstring title
) {
    (void)cls;
    BrainResponse resp;
    const char *q = query ? (*env)->GetStringUTFChars(env, query, NULL) : "";
    const char *pt = plainText ? (*env)->GetStringUTFChars(env, plainText, NULL) : "";
    const char *u = url ? (*env)->GetStringUTFChars(env, url, NULL) : "";
    const char *t = title ? (*env)->GetStringUTFChars(env, title, NULL) : "";
    brain_summarize_web(&g_engine, q, pt, u, t, &resp);
    if (query) (*env)->ReleaseStringUTFChars(env, query, q);
    if (plainText) (*env)->ReleaseStringUTFChars(env, plainText, pt);
    if (url) (*env)->ReleaseStringUTFChars(env, url, u);
    if (title) (*env)->ReleaseStringUTFChars(env, title, t);
    return pack_response(env, &resp);
}

JNIEXPORT jint JNICALL
Java_id_miniai_app_NativeBrain_clearMemory(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    return g_loaded ? brain_clear_memory(&g_engine) : 0;
}

JNIEXPORT jstring JNICALL
Java_id_miniai_app_NativeBrain_getStats(JNIEnv *env, jclass cls) {
    (void)cls;
    char buf[256];
    brain_stats(&g_engine, buf, sizeof(buf));
    return (*env)->NewStringUTF(env, buf);
}

JNIEXPORT void JNICALL
Java_id_miniai_app_NativeBrain_close(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    if (g_loaded) {
        brain_close(&g_engine);
        g_loaded = 0;
    }
}

/* ---------------- Autonomous Agent JNI (Think -> Act -> Observe) ---------------- */

JNIEXPORT void JNICALL
Java_id_miniai_app_NativeBrain_agentStart(JNIEnv *env, jclass cls, jstring goal, jstring dateTime, jboolean webEnabled) {
    (void)cls;
    const char *g = goal ? (*env)->GetStringUTFChars(env, goal, NULL) : "";
    const char *dt = dateTime ? (*env)->GetStringUTFChars(env, dateTime, NULL) : "";
    agent_start(&g_engine, &g_agent, g, dt, webEnabled ? 1 : 0);
    if (goal) (*env)->ReleaseStringUTFChars(env, goal, g);
    if (dateTime) (*env)->ReleaseStringUTFChars(env, dateTime, dt);
}

JNIEXPORT jobjectArray JNICALL
Java_id_miniai_app_NativeBrain_agentNextStep(JNIEnv *env, jclass cls) {
    (void)cls;
    int tool = TOOL_FINISH;
    char arg[MAX_QUERY_BUF];
    char thought[AGENT_THOUGHT_LEN];
    agent_next_step(&g_engine, &g_agent, &tool, arg, sizeof(arg), thought, sizeof(thought));

    jclass str_cls = (*env)->FindClass(env, "java/lang/String");
    jobjectArray arr = (*env)->NewObjectArray(env, 4, str_cls, (*env)->NewStringUTF(env, ""));
    char tbuf[16];
    snprintf(tbuf, sizeof(tbuf), "%d", tool);
    (*env)->SetObjectArrayElement(env, arr, 0, (*env)->NewStringUTF(env, tbuf));
    (*env)->SetObjectArrayElement(env, arr, 1, (*env)->NewStringUTF(env, agent_tool_name(tool)));
    (*env)->SetObjectArrayElement(env, arr, 2, (*env)->NewStringUTF(env, arg));
    (*env)->SetObjectArrayElement(env, arr, 3, (*env)->NewStringUTF(env, thought));
    return arr;
}

JNIEXPORT jobjectArray JNICALL
Java_id_miniai_app_NativeBrain_agentExecLocal(JNIEnv *env, jclass cls, jint tool, jstring arg) {
    (void)cls;
    const char *a = arg ? (*env)->GetStringUTFChars(env, arg, NULL) : "";
    char obs[AGENT_OBS_LEN];
    char url[MAX_URL_BUF];
    float score = 0.0f;
    agent_exec_local(&g_engine, &g_agent, (int)tool, a, obs, sizeof(obs), url, sizeof(url), &score);
    if (arg) (*env)->ReleaseStringUTFChars(env, arg, a);

    jclass str_cls = (*env)->FindClass(env, "java/lang/String");
    jobjectArray arr = (*env)->NewObjectArray(env, 3, str_cls, (*env)->NewStringUTF(env, ""));
    char sbuf[24];
    snprintf(sbuf, sizeof(sbuf), "%.4f", score);
    (*env)->SetObjectArrayElement(env, arr, 0, (*env)->NewStringUTF(env, obs));
    (*env)->SetObjectArrayElement(env, arr, 1, (*env)->NewStringUTF(env, url));
    (*env)->SetObjectArrayElement(env, arr, 2, (*env)->NewStringUTF(env, sbuf));
    return arr;
}

JNIEXPORT void JNICALL
Java_id_miniai_app_NativeBrain_agentObserve(JNIEnv *env, jclass cls, jint tool, jstring arg,
                                            jstring thought, jstring obs, jstring url, jfloat score) {
    (void)cls;
    const char *a = arg ? (*env)->GetStringUTFChars(env, arg, NULL) : "";
    const char *th = thought ? (*env)->GetStringUTFChars(env, thought, NULL) : "";
    const char *ob = obs ? (*env)->GetStringUTFChars(env, obs, NULL) : "";
    const char *u = url ? (*env)->GetStringUTFChars(env, url, NULL) : "";
    agent_observe(&g_agent, (int)tool, a, th, ob, u, (float)score);
    if (arg) (*env)->ReleaseStringUTFChars(env, arg, a);
    if (thought) (*env)->ReleaseStringUTFChars(env, thought, th);
    if (obs) (*env)->ReleaseStringUTFChars(env, obs, ob);
    if (url) (*env)->ReleaseStringUTFChars(env, url, u);
}

JNIEXPORT jobjectArray JNICALL
Java_id_miniai_app_NativeBrain_agentFinish(JNIEnv *env, jclass cls) {
    (void)cls;
    char reply[MAX_REPLY_BUF];
    char url[MAX_URL_BUF];
    agent_format_report(&g_agent, reply, sizeof(reply), url, sizeof(url));
    jclass str_cls = (*env)->FindClass(env, "java/lang/String");
    jobjectArray arr = (*env)->NewObjectArray(env, 2, str_cls, (*env)->NewStringUTF(env, ""));
    (*env)->SetObjectArrayElement(env, arr, 0, (*env)->NewStringUTF(env, reply));
    (*env)->SetObjectArrayElement(env, arr, 1, (*env)->NewStringUTF(env, url));
    return arr;
}
