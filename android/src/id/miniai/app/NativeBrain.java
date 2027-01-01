package id.miniai.app;

public final class NativeBrain {
    static {
        System.loadLibrary("miniai");
    }

    public static final int ACTION_NONE = 0;
    public static final int ACTION_NEED_WEB = 1;
    public static final int ACTION_NEED_WIKI = 2;
    public static final int ACTION_OPEN_BROWSER = 3;

    public static native int initFromFd(int fd, long offset, long length, String memPath);
    public static native int initFromFile(String path, String memPath);
    public static native String[] chat(String input, String dateTime, boolean webEnabled);
    public static native String stripHtml(String html);
    public static native String[] summarizeWeb(String query, String plainText, String url, String title);
    public static native int clearMemory();
    public static native String getStats();
    public static native void close();

    private NativeBrain() {}
}
