#include "brain_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>

static void print_rss_kb(const char *label) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        printf("[RAM] %s peak RSS = %ld KB (%.2f MB)\n", label, ru.ru_maxrss, ru.ru_maxrss / 1024.0);
    }
}

static int run_self_test(BrainEngine *eng) {
    const char *prompts[] = {
        "halo",
        "siapa kamu",
        "hitung 25 * 8",
        "20% dari 150",
        "sqrt(144)",
        "jam berapa sekarang",
        "ingat namaku Budi",
        "apa yang kamu ingat",
        "bagaimana kamu bisa search internet dengan ram 54 mb",
        "kenapa langit berwarna biru",
        "apa itu komodo",
        "apa itu rendang",
        "apa itu borobudur",
        "buka youtube",
        "cari harga emas hari ini",
        "wiki gravitasi",
        "hapus memori",
        "terima kasih",
        NULL
    };
    BrainResponse r;
    for (int i = 0; prompts[i]; i++) {
        brain_process(eng, prompts[i], "Selasa, 1 Jan 2027 23:00", 1, &r);
        printf("> %s\n  [%s conf=%.2f action=%d src=%s score=%.2f]\n  %s\n",
               prompts[i], r.intent_name, r.intent_conf, r.action, r.source_tag, r.qa_score, r.reply);
        if (r.url[0]) printf("  URL: %s\n", r.url);
    }

    /* Test streaming HTML stripper + fixed-buffer RAG summarizer */
    const char *sample_html =
        "<html><head><style>body{color:red}</style><script>alert(1);</script></head>"
        "<body><nav>Menu Home About</nav>"
        "<p>Cuaca di Jakarta hari ini diprakirakan cerah berawan pada pagi hari dengan suhu sekitar 30 derajat Celsius.</p>"
        "<p>Pada sore hari terdapat potensi hujan ringan di sebagian wilayah Jakarta Selatan dan Jakarta Timur.</p>"
        "<p>Iklan promo diskon belanja online gratis ongkir seluruh Indonesia.</p>"
        "<p>Kecepatan angin rata-rata berkisar 10 hingga 20 kilometer per jam.</p></body></html>";
    char clean[4096];
    rag_strip_html(sample_html, strlen(sample_html), clean, sizeof(clean));
    brain_summarize_web(eng, "cuaca jakarta hari ini", clean, "https://example.com/cuaca", "Info Cuaca", &r);
    printf("> [RAG TEST] clean_len=%zu\n  %s\n", strlen(clean), r.reply);

    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        double mb = ru.ru_maxrss / 1024.0;
        printf("[RAM] Peak RSS = %.2f MB (limit 54.00 MB)\n", mb);
        if (mb > 54.0) {
            fprintf(stderr, "FAIL: Peak RSS %.2f MB exceeds 54 MB!\n", mb);
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <brain.bin> [--test]\n", argv[0]);
        return 2;
    }
    const char *brain_path = argv[1];
    const char *mem_path = "/tmp/miniai_test_mem.txt";
    BrainEngine eng;
    int rc = brain_open_file(&eng, brain_path, mem_path);
    if (rc != 0) {
        fprintf(stderr, "Failed to open brain %s (rc=%d)\n", brain_path, rc);
        return 1;
    }

    char stats[256];
    brain_stats(&eng, stats, sizeof(stats));
    printf("[INIT] %s\n", stats);

    if (argc >= 3 && strcmp(argv[2], "--test") == 0) {
        rc = run_self_test(&eng);
        brain_clear_memory(&eng);
        brain_close(&eng);
        return rc;
    }

    char line[512];
    BrainResponse r;
    printf("MiniAI-17MB CLI siap. Ketik 'keluar' untuk berhenti.\n");
    while (fgets(line, sizeof(line), stdin)) {
        size_t n = strlen(line);
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (strcmp(line, "keluar") == 0) break;
        brain_process(&eng, line, "Local", 0, &r);
        printf("[%s | %s] %s\n", r.intent_name, r.source_tag, r.reply);
    }
    print_rss_kb("exit");
    brain_close(&eng);
    return 0;
}
