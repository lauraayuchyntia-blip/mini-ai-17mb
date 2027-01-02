package id.miniai.app;

public final class LlamaBridge {
    static {
        System.loadLibrary("miniai_llm");
    }

    public static native int initModel(String modelPath, String memPath, int threads);
    public static native String generate(String prompt, String webContext, int maxTokens, float temp);
    public static native void saveMemory(String fact);
    public static native void clearMemory();
    public static native void closeModel();

    private LlamaBridge() {}
}
