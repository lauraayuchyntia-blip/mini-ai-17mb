package id.miniai.app;

public final class NativeBrain {
    static {
        System.loadLibrary("miniai");
    }

    public static final int ACTION_NONE = 0;
    public static final int ACTION_NEED_WEB = 1;
    public static final int ACTION_NEED_WIKI = 2;
    public static final int ACTION_OPEN_BROWSER = 3;

    public static final int TOOL_FINISH = 0;
    public static final int TOOL_OFFLINE_QA = 1;
    public static final int TOOL_WIKI_SEARCH = 2;
    public static final int TOOL_WEB_SEARCH = 3;
    public static final int TOOL_CALC = 4;
    public static final int TOOL_MEM_READ = 5;
    public static final int TOOL_MEM_WRITE = 6;
    public static final int TOOL_TIME = 7;
    public static final int TOOL_OPEN_BROWSER = 8;

    public static native int initFromFd(int fd, long offset, long length, String memPath);
    public static native int initFromFile(String path, String memPath);
    public static native String[] chat(String input, String dateTime, boolean webEnabled);
    public static native String stripHtml(String html);
    public static native String[] summarizeWeb(String query, String plainText, String url, String title);
    public static native int clearMemory();
    public static native String getStats();
    public static native void close();

    // Autonomous AI Agent loop (Think -> Act -> Observe)
    public static native void agentStart(String goal, String dateTime, boolean webEnabled);
    public static native String[] agentNextStep();
    public static native String[] agentExecLocal(int tool, String arg);
    public static native void agentObserve(int tool, String arg, String thought, String obs, String url, float score);
    public static native String[] agentFinish();

    private NativeBrain() {}
}
