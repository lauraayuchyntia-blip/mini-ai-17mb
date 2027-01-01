#include "brain_engine.h"

#include <jni.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static BrainEngine g_engine;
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
