package id.miniai.app;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.res.AssetFileDescriptor;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.os.Debug;
import android.os.Handler;
import android.os.Looper;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.inputmethod.EditorInfo;
import android.widget.EditText;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final double LIMIT_DISK_MB = 150.0;
    private static final double LIMIT_RAM_MB = 1024.0;

    private LinearLayout chatContainer;
    private ScrollView chatScroll;
    private EditText inputBox;
    private TextView statsBadge;
    private TextView webToggleBtn;
    private TextView agentToggleBtn;

    private boolean webEnabled = true;
    private boolean agentEnabled = true;
    private boolean brainReady = false;
    private boolean llmReady = false;
    private int maxTokens = 256;
    private float temperature = 0.35f;
    private double apkSizeMb = 0.0;

    private final Handler uiHandler = new Handler(Looper.getMainLooper());
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Runnable statsTicker = new Runnable() {
        @Override
        public void run() {
            updateStatsBadge();
            uiHandler.postDelayed(this, 2500);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        buildUi();
        initBrain();
        uiHandler.post(statsTicker);
    }

    private int dp(int v) {
        return (int) TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics());
    }

    private GradientDrawable rounded(int fill, int stroke, int radiusDp) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(fill);
        gd.setCornerRadius(dp(radiusDp));
        if (stroke != 0) gd.setStroke(dp(1), stroke);
        return gd;
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#0D1117"));

        // --- Header ---
        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.setBackgroundColor(Color.parseColor("#161B22"));
        header.setPadding(dp(14), dp(12), dp(14), dp(10));

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        titleCol.setLayoutParams(tlp);

        TextView title = new TextView(this);
        title.setText("MiniAI 150MB");
        title.setTextColor(Color.parseColor("#F0F6FC"));
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 17);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        titleCol.addView(title);

        statsBadge = new TextView(this);
        statsBadge.setText("Memuat otak C native...");
        statsBadge.setTextColor(Color.parseColor("#38BDF8"));
        statsBadge.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        titleCol.addView(statsBadge);
        header.addView(titleCol);

        agentToggleBtn = new TextView(this);
        agentToggleBtn.setText("Agent: ON");
        agentToggleBtn.setTextColor(Color.parseColor("#0D1117"));
        agentToggleBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        agentToggleBtn.setTypeface(Typeface.DEFAULT_BOLD);
        agentToggleBtn.setPadding(dp(10), dp(7), dp(10), dp(7));
        agentToggleBtn.setBackground(rounded(Color.parseColor("#38BDF8"), 0, 14));
        LinearLayout.LayoutParams alp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        alp.rightMargin = dp(6);
        agentToggleBtn.setOnClickListener(v -> {
            agentEnabled = !agentEnabled;
            agentToggleBtn.setText(agentEnabled ? "Agent: ON" : "Agent: OFF");
            agentToggleBtn.setBackground(rounded(
                    Color.parseColor(agentEnabled ? "#38BDF8" : "#6E7681"), 0, 14));
            Toast.makeText(this, agentEnabled ? "Loop Think→Act→Observe aktif" : "Mode chat langsung", Toast.LENGTH_SHORT).show();
        });
        header.addView(agentToggleBtn, alp);

        webToggleBtn = new TextView(this);
        webToggleBtn.setText("Web: ON");
        webToggleBtn.setTextColor(Color.parseColor("#0D1117"));
        webToggleBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        webToggleBtn.setTypeface(Typeface.DEFAULT_BOLD);
        webToggleBtn.setPadding(dp(12), dp(7), dp(12), dp(7));
        webToggleBtn.setBackground(rounded(Color.parseColor("#22C55E"), 0, 14));
        webToggleBtn.setOnClickListener(v -> {
            webEnabled = !webEnabled;
            webToggleBtn.setText(webEnabled ? "Web: ON" : "Web: OFF");
            webToggleBtn.setBackground(rounded(
                    Color.parseColor(webEnabled ? "#22C55E" : "#6E7681"), 0, 14));
            Toast.makeText(this, webEnabled ? "Streaming RAG aktif" : "Mode offline murni", Toast.LENGTH_SHORT).show();
        });
        header.addView(webToggleBtn);

        TextView settingsBtn = new TextView(this);
        settingsBtn.setText("⚙");
        settingsBtn.setTextColor(Color.parseColor("#F0F6FC"));
        settingsBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        settingsBtn.setPadding(dp(10), dp(5), dp(6), dp(5));
        settingsBtn.setOnClickListener(v -> showSettingsDialog());
        header.addView(settingsBtn);

        root.addView(header);

        // --- Quick action chips ---
        HorizontalScrollView chipScroll = new HorizontalScrollView(this);
        chipScroll.setHorizontalScrollBarEnabled(false);
        chipScroll.setBackgroundColor(Color.parseColor("#161B22"));
        LinearLayout chips = new LinearLayout(this);
        chips.setOrientation(LinearLayout.HORIZONTAL);
        chips.setPadding(dp(10), dp(4), dp(10), dp(10));

        addChip(chips, "Bandingkan", () -> prefillOrSend("bandingkan mars dan jupiter", true));
        addChip(chips, "Hitung+Ingat", () -> prefillOrSend("hitung 25 * 4 lalu ingat hasil itu", true));
        addChip(chips, "Cari Web", () -> prefillOrSend("cari ", false));
        addChip(chips, "Wiki ID", () -> prefillOrSend("wiki ", false));
        addChip(chips, "Browser", () -> prefillOrSend("buka google", true));
        addChip(chips, "Memori", () -> prefillOrSend("apa yang kamu ingat", true));
        addChip(chips, "Bantuan", () -> prefillOrSend("bantuan", true));
        addChip(chips, "Clear", () -> chatContainer.removeAllViews());
        chipScroll.addView(chips);
        root.addView(chipScroll);

        // Divider
        View div = new View(this);
        div.setBackgroundColor(Color.parseColor("#30363D"));
        root.addView(div, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));

        // --- Chat list ---
        chatScroll = new ScrollView(this);
        chatScroll.setFillViewport(true);
        LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f);
        chatScroll.setLayoutParams(slp);

        chatContainer = new LinearLayout(this);
        chatContainer.setOrientation(LinearLayout.VERTICAL);
        chatContainer.setPadding(dp(12), dp(10), dp(12), dp(12));
        chatScroll.addView(chatContainer);
        root.addView(chatScroll);

        // --- Bottom Input Bar ---
        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.setBackgroundColor(Color.parseColor("#161B22"));
        bar.setPadding(dp(10), dp(8), dp(10), dp(10));

        inputBox = new EditText(this);
        inputBox.setHint("Tanya, hitung, atau cari web...");
        inputBox.setHintTextColor(Color.parseColor("#8B949E"));
        inputBox.setTextColor(Color.parseColor("#F0F6FC"));
        inputBox.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        inputBox.setBackgroundResource(R.drawable.bg_input);
        inputBox.setPadding(dp(14), dp(10), dp(14), dp(10));
        inputBox.setMaxLines(4);
        inputBox.setImeOptions(EditorInfo.IME_ACTION_SEND);
        inputBox.setOnEditorActionListener((v, actionId, event) -> {
            if (actionId == EditorInfo.IME_ACTION_SEND ||
                    (event != null && event.getKeyCode() == KeyEvent.KEYCODE_ENTER && event.getAction() == KeyEvent.ACTION_DOWN)) {
                sendCurrentInput();
                return true;
            }
            return false;
        });
        LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        ilp.rightMargin = dp(8);
        bar.addView(inputBox, ilp);

        TextView sendBtn = new TextView(this);
        sendBtn.setText("➤");
        sendBtn.setTextColor(Color.parseColor("#0D1117"));
        sendBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        sendBtn.setGravity(Gravity.CENTER);
        sendBtn.setBackgroundResource(R.drawable.bg_btn_send);
        sendBtn.setOnClickListener(v -> sendCurrentInput());
        bar.addView(sendBtn, new LinearLayout.LayoutParams(dp(44), dp(44)));

        root.addView(bar);
        setContentView(root);
    }

    private void addChip(LinearLayout parent, String label, Runnable onClick) {
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(Color.parseColor("#F0F6FC"));
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        tv.setBackgroundResource(R.drawable.bg_chip);
        tv.setPadding(dp(12), dp(6), dp(12), dp(6));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.rightMargin = dp(6);
        tv.setOnClickListener(v -> onClick.run());
        parent.addView(tv, lp);
    }

    private void prefillOrSend(String text, boolean autoSend) {
        if (autoSend) {
            handleUserMessage(text);
        } else {
            inputBox.setText(text);
            inputBox.setSelection(text.length());
            inputBox.requestFocus();
        }
    }

    private void initBrain() {
        try {
            File apkFile = new File(getApplicationInfo().sourceDir);
            apkSizeMb = apkFile.length() / (1024.0 * 1024.0);
        } catch (Exception ignored) {}

        String memPath = new File(getFilesDir(), "memory.txt").getAbsolutePath();
        try {
            // Zero-copy mmap directly from uncompressed brain.bin inside APK!
            AssetFileDescriptor afd = getAssets().openFd("brain.bin");
            int fd = afd.getParcelFileDescriptor().detachFd();
            long offset = afd.getStartOffset();
            long length = afd.getLength();
            afd.close();

            int rc = NativeBrain.initFromFd(fd, offset, length, memPath);
            if (rc == 0) {
                brainReady = true;
                addAiBubble(
                        "MiniAI-150MB siap! Memuat model LLM (SmolLM2-135M) di background...",
                        "System", null);
                worker.execute(() -> {
                    try {
                        File modelFile = new File(getFilesDir(), "model.gguf");
                        if (!modelFile.exists() || modelFile.length() < 1000000L) {
                            try (java.io.InputStream in = getAssets().open("model.gguf");
                                 java.io.FileOutputStream out = new java.io.FileOutputStream(modelFile)) {
                                byte[] buf = new byte[65536];
                                int n;
                                while ((n = in.read(buf)) != -1) out.write(buf, 0, n);
                            }
                        }
                        int lrc = LlamaBridge.initModel(modelFile.getAbsolutePath(), memPath, 4);
                        llmReady = (lrc == 0);
                        uiHandler.post(() -> {
                            addAiBubble(llmReady
                                    ? "LLM Coding & Web Reader aktif! Siap ngoding dasar, baca halaman web penuh, & mikir."
                                    : "Mode hybrid aktif (LLM fallback).", "LLM Ready", null);
                            updateStatsBadge();
                        });
                    } catch (Exception ex) {
                        uiHandler.post(() -> addAiBubble("Info LLM: " + ex.getMessage(), "Warning", null));
                    }
                });
            } else {
                addAiBubble("Gagal memuat brain.bin (rc=" + rc + ").", "Error", null);
            }
        } catch (Exception e) {
            addAiBubble("Error membuka otak AI: " + e.getMessage(), "Error", null);
        }
        updateStatsBadge();
    }

    private void updateStatsBadge() {
        double pssMb = Debug.getPss() / 1024.0;
        String text = String.format(Locale.US,
                "Disk: %.2f/%.0f MB  •  RAM: %.1f/%.0f MB",
                apkSizeMb, LIMIT_DISK_MB, pssMb, LIMIT_RAM_MB);
        statsBadge.setText(text);
        if (pssMb > LIMIT_RAM_MB) {
            statsBadge.setTextColor(Color.parseColor("#F59E0B"));
        } else {
            statsBadge.setTextColor(Color.parseColor("#38BDF8"));
        }
    }

    private void sendCurrentInput() {
        String text = inputBox.getText().toString().trim();
        if (text.isEmpty()) return;
        inputBox.setText("");
        handleUserMessage(text);
    }

    private String nowString() {
        SimpleDateFormat sdf = new SimpleDateFormat("EEEE, d MMM yyyy HH:mm", new Locale("id", "ID"));
        return sdf.format(new Date());
    }

    private void handleUserMessage(String text) {
        addUserBubble(text);
        if (!brainReady) {
            addAiBubble("Otak AI belum siap.", "Error", null);
            return;
        }
        String dt = nowString();
        boolean useWeb = webEnabled;
        boolean useAgent = agentEnabled;

        worker.execute(() -> {
            if (llmReady) {
                String webCtx = "";
                String srcUrl = null;
                if (useWeb && (text.toLowerCase().contains("cari") || text.toLowerCase().contains("http") ||
                        text.toLowerCase().contains("terbaru") || text.toLowerCase().contains("berita") ||
                        text.toLowerCase().contains("harga") || text.toLowerCase().contains("apa itu"))) {
                    final TextView pv = createPendingBubble("🌐 Mencari & membaca halaman web...");
                    WebSearcher.SearchResult sr = WebSearcher.search(text, false);
                    uiHandler.post(() -> removePendingBubble(pv));
                    if (sr != null) {
                        webCtx = sr.plainText;
                        srcUrl = sr.url;
                    }
                }
                final TextView tvGen = createPendingBubble("🧠 Berpikir & menulis jawaban...");
                String reply = LlamaBridge.generate(text, webCtx, maxTokens, temperature);
                final String fUrl = srcUrl;
                uiHandler.post(() -> {
                    removePendingBubble(tvGen);
                    addAiBubble(reply, fUrl != null ? "LLM + Web Reader" : "LLM Coding", fUrl);
                    updateStatsBadge();
                });
                return;
            }
            if (useAgent) {
                runAgentLoop(text, dt, useWeb);
                return;
            }
            String[] res = NativeBrain.chat(text, dt, useWeb);
            String reply = res[0];
            int action = 0;
            try { action = Integer.parseInt(res[1]); } catch (Exception ignored) {}
            String query = res[2];
            String url = res[3];
            String sourceTag = res[4];

            if (action == NativeBrain.ACTION_OPEN_BROWSER) {
                uiHandler.post(() -> {
                    addAiBubble(reply, sourceTag, url);
                    openExternalUrl(url);
                });
                return;
            }

            if (action == NativeBrain.ACTION_NEED_WEB || action == NativeBrain.ACTION_NEED_WIKI) {
                final TextView pendingView = createPendingBubble("Mencari \"" + query + "\" (streaming chunk 4 KB)...");
                WebSearcher.SearchResult sr = WebSearcher.search(query, action == NativeBrain.ACTION_NEED_WIKI);
                if (sr == null) {
                    uiHandler.post(() -> {
                        removePendingBubble(pendingView);
                        addAiBubble(
                                "Gagal mengambil data internet. Pastikan HP tersambung internet, atau ketik \"buka " + query + "\" untuk membuka langsung di browser.",
                                "Offline/Timeout", null);
                    });
                    return;
                }
                String[] rag = NativeBrain.summarizeWeb(query, sr.plainText, sr.url, sr.title);
                String ragReply = rag[0];
                String ragUrl = TextUtils.isEmpty(rag[3]) ? sr.url : rag[3];
                String ragTag = rag[4];
                uiHandler.post(() -> {
                    removePendingBubble(pendingView);
                    addAiBubble(ragReply, ragTag, ragUrl);
                    updateStatsBadge();
                });
                return;
            }

            uiHandler.post(() -> {
                addAiBubble(reply, sourceTag, TextUtils.isEmpty(url) ? null : url);
                updateStatsBadge();
            });
        });
    }

    private void runAgentLoop(String goal, String dt, boolean useWeb) {
        NativeBrain.agentStart(goal, dt, useWeb);
        final TextView liveView = createPendingBubble("🤖 Agent berpikir...");
        StringBuilder liveTrace = new StringBuilder();
        boolean openedBrowser = false;
        String browserUrl = null;

        for (int step = 0; step < 5; step++) {
            String[] st = NativeBrain.agentNextStep();
            int tool = 0;
            try { tool = Integer.parseInt(st[0]); } catch (Exception ignored) {}
            String toolName = st[1];
            String arg = st[2];
            String thought = st[3];
            if (tool == NativeBrain.TOOL_FINISH) break;

            final int stepNum = step + 1;
            liveTrace.append(stepNum).append(". [THINK] ").append(thought)
                     .append("\n   [ACT] ").append(toolName).append("(\"").append(arg).append("\")\n");
            final String snap = liveTrace.toString() + "   [OBS] menjalankan...";
            uiHandler.post(() -> {
                if (liveView != null) liveView.setText(snap);
                scrollToBottom();
            });

            String obs;
            String url = "";
            float score = 0f;

            if (tool == NativeBrain.TOOL_WIKI_SEARCH || tool == NativeBrain.TOOL_WEB_SEARCH) {
                WebSearcher.SearchResult sr = WebSearcher.search(arg, tool == NativeBrain.TOOL_WIKI_SEARCH);
                if (sr == null) {
                    obs = "ERROR: Gagal/timeout mengambil data web untuk \"" + arg + "\".";
                    score = 0f;
                } else {
                    String[] rag = NativeBrain.summarizeWeb(arg, sr.plainText, sr.url, sr.title);
                    obs = rag[0];
                    url = TextUtils.isEmpty(rag[3]) ? sr.url : rag[3];
                    score = 0.88f;
                }
            } else {
                String[] loc = NativeBrain.agentExecLocal(tool, arg);
                obs = loc[0];
                url = loc[1];
                try { score = Float.parseFloat(loc[2]); } catch (Exception ignored) {}
                if (tool == NativeBrain.TOOL_OPEN_BROWSER && !TextUtils.isEmpty(url)) {
                    openedBrowser = true;
                    browserUrl = url;
                }
            }

            String shortObs = obs.replace('\n', ' ');
            if (shortObs.length() > 110) shortObs = shortObs.substring(0, 107) + "...";
            liveTrace.append("   [OBS] ").append(shortObs).append("\n");
            final String snapObs = liveTrace.toString();
            uiHandler.post(() -> {
                if (liveView != null) liveView.setText(snapObs);
                scrollToBottom();
            });

            NativeBrain.agentObserve(tool, arg, thought, obs, url, score);
        }

        String[] fin = NativeBrain.agentFinish();
        String finalReply = fin[0];
        String finalUrl = TextUtils.isEmpty(fin[1]) ? null : fin[1];
        final boolean shouldOpen = openedBrowser && !TextUtils.isEmpty(browserUrl);
        final String toOpen = browserUrl;

        uiHandler.post(() -> {
            removePendingBubble(liveView);
            addAiBubble(finalReply, "Agent (Think→Act→Observe)", finalUrl);
            updateStatsBadge();
            if (shouldOpen) openExternalUrl(toOpen);
        });
    }

    private TextView createPendingBubble(String msg) {
        final TextView[] holder = new TextView[1];
        final CountDownLatch latch = new CountDownLatch(1);
        uiHandler.post(() -> {
            try {
                TextView tv = new TextView(this);
                tv.setText(msg);
                tv.setTextColor(Color.parseColor("#8B949E"));
                tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
                tv.setBackgroundResource(R.drawable.bg_msg_ai);
                tv.setPadding(dp(14), dp(10), dp(14), dp(10));
                LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                lp.bottomMargin = dp(8);
                chatContainer.addView(tv, lp);
                scrollToBottom();
                holder[0] = tv;
            } finally {
                latch.countDown();
            }
        });
        try { latch.await(); } catch (InterruptedException ignored) {}
        return holder[0];
    }

    private void removePendingBubble(TextView v) {
        if (v != null && v.getParent() == chatContainer) {
            chatContainer.removeView(v);
        }
    }

    private void addUserBubble(String text) {
        LinearLayout row = new LinearLayout(this);
        row.setGravity(Gravity.END);
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(Color.parseColor("#FFFFFF"));
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        tv.setBackgroundResource(R.drawable.bg_msg_user);
        tv.setPadding(dp(14), dp(10), dp(14), dp(10));
        tv.setMaxWidth(dp(290));
        row.addView(tv);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(8);
        chatContainer.addView(row, lp);
        scrollToBottom();
    }

    private void addAiBubble(String text, String tag, String url) {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackgroundResource(R.drawable.bg_msg_ai);
        card.setPadding(dp(14), dp(10), dp(14), dp(10));

        if (!TextUtils.isEmpty(tag)) {
            TextView tvTag = new TextView(this);
            tvTag.setText(tag);
            tvTag.setTextColor(Color.parseColor("#38BDF8"));
            tvTag.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
            tvTag.setTypeface(Typeface.DEFAULT_BOLD);
            LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            tlp.bottomMargin = dp(3);
            card.addView(tvTag, tlp);
        }

        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(Color.parseColor("#F0F6FC"));
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        tv.setLineSpacing(dp(2), 1.0f);
        card.addView(tv);

        if (!TextUtils.isEmpty(url)) {
            TextView linkBtn = new TextView(this);
            linkBtn.setText("↗ Buka Sumber di Browser");
            linkBtn.setTextColor(Color.parseColor("#22C55E"));
            linkBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            linkBtn.setTypeface(Typeface.DEFAULT_BOLD);
            linkBtn.setPadding(0, dp(8), 0, dp(2));
            linkBtn.setOnClickListener(v -> openExternalUrl(url));
            card.addView(linkBtn);
        }

        if (text != null && text.contains("```")) {
            TextView copyBtn = new TextView(this);
            copyBtn.setText("📋 Copy Kode");
            copyBtn.setTextColor(Color.parseColor("#38BDF8"));
            copyBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            copyBtn.setTypeface(Typeface.DEFAULT_BOLD);
            copyBtn.setPadding(0, dp(6), 0, dp(2));
            copyBtn.setOnClickListener(v -> {
                android.content.ClipboardManager cm = (android.content.ClipboardManager) getSystemService(CLIPBOARD_SERVICE);
                if (cm != null) {
                    cm.setPrimaryClip(android.content.ClipData.newPlainText("code", text));
                    Toast.makeText(this, "Kode disalin!", Toast.LENGTH_SHORT).show();
                }
            });
            card.addView(copyBtn);
        }

        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.rightMargin = dp(32);
        lp.bottomMargin = dp(8);
        chatContainer.addView(card, lp);
        scrollToBottom();
    }

    private void showSettingsDialog() {
        String[] items = {
            "Agent (Think→Act→Observe): " + (agentEnabled ? "ON" : "OFF"),
            "Web Search Online (Baca Halaman Web): " + (webEnabled ? "ON" : "OFF"),
            "Mode Temperature: " + (temperature < 0.4f ? "0.25 (Coding Akurat)" : "0.70 (Kreatif)"),
            "Panjang Jawaban: " + maxTokens + " token",
            "Lihat Statistik Otak & Memori",
            "Hapus Semua Memori Panjang"
        };
        new AlertDialog.Builder(this)
            .setTitle("Pengaturan MiniAI 150MB")
            .setItems(items, (d, which) -> {
                if (which == 0) {
                    agentEnabled = !agentEnabled;
                    agentToggleBtn.setText(agentEnabled ? "Agent: ON" : "Agent: OFF");
                    agentToggleBtn.setBackground(rounded(Color.parseColor(agentEnabled ? "#38BDF8" : "#6E7681"), 0, 14));
                } else if (which == 1) {
                    webEnabled = !webEnabled;
                    webToggleBtn.setText(webEnabled ? "Web: ON" : "Web: OFF");
                    webToggleBtn.setBackground(rounded(Color.parseColor(webEnabled ? "#22C55E" : "#6E7681"), 0, 14));
                } else if (which == 2) {
                    temperature = (temperature < 0.4f) ? 0.70f : 0.25f;
                    Toast.makeText(this, "Temperature: " + temperature, Toast.LENGTH_SHORT).show();
                } else if (which == 3) {
                    maxTokens = (maxTokens == 256) ? 512 : (maxTokens == 512 ? 128 : 256);
                    Toast.makeText(this, "Max tokens: " + maxTokens, Toast.LENGTH_SHORT).show();
                } else if (which == 4) {
                    addAiBubble("Statistik Otak:\n" + NativeBrain.getStats(), "Settings", null);
                } else if (which == 5) {
                    NativeBrain.clearMemory();
                    LlamaBridge.clearMemory();
                    Toast.makeText(this, "Memori panjang dihapus.", Toast.LENGTH_SHORT).show();
                }
            })
            .setNegativeButton("Tutup", null)
            .show();
    }

    private void openExternalUrl(String url) {
        if (TextUtils.isEmpty(url)) return;
        try {
            Intent i = new Intent(Intent.ACTION_VIEW, Uri.parse(url));
            startActivity(i);
        } catch (Exception e) {
            Toast.makeText(this, "Tidak ada aplikasi browser untuk membuka link", Toast.LENGTH_SHORT).show();
        }
    }

    private void scrollToBottom() {
        chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
    }

    @Override
    protected void onDestroy() {
        uiHandler.removeCallbacks(statsTicker);
        worker.shutdownNow();
        if (brainReady) {
            NativeBrain.close();
            brainReady = false;
        }
        super.onDestroy();
    }
}
