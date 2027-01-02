package id.miniai.app;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.util.Iterator;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Ultra-low-RAM streaming web searcher.
 * Reads HTTP responses in 4 KB chunks with strict byte caps (never loads full webpage/DOM).
 */
public final class WebSearcher {
    private static final int CHUNK_SIZE = 4096;
    private static final int MAX_API_BYTES = 24 * 1024;
    private static final int MAX_HTML_BYTES = 48 * 1024;
    private static final String USER_AGENT = "MiniAI17MB/1.0 (Android; Lightweight Streaming RAG)";

    public static final class SearchResult {
        public final String plainText;
        public final String url;
        public final String title;

        public SearchResult(String plainText, String url, String title) {
            this.plainText = plainText;
            this.url = url;
            this.title = title;
        }
    }

    public static SearchResult search(String query, boolean preferWiki) {
        if (query == null || query.trim().isEmpty()) {
            return null;
        }
        String q = query.trim();
        if (preferWiki) {
            SearchResult wiki = searchWikipediaId(q);
            if (wiki != null) return wiki;
            return searchDuckDuckGoLite(q);
        } else {
            // Try DuckDuckGo Lite first for fresh/general queries, fallback to Wikipedia ID
            SearchResult ddg = searchDuckDuckGoLite(q);
            if (ddg != null && ddg.plainText.length() >= 45) return ddg;
            SearchResult wiki = searchWikipediaId(q);
            if (wiki != null) return wiki;
            return ddg;
        }
    }

    private static String fetchCapped(String urlStr, int maxBytes) {
        HttpURLConnection conn = null;
        InputStream in = null;
        try {
            URL url = new URL(urlStr);
            conn = (HttpURLConnection) url.openConnection();
            conn.setRequestMethod("GET");
            conn.setConnectTimeout(7000);
            conn.setReadTimeout(7000);
            conn.setInstanceFollowRedirects(true);
            conn.setRequestProperty("User-Agent", USER_AGENT);
            conn.setRequestProperty("Accept", "text/html,application/json;q=0.9,*/*;q=0.5");
            conn.setRequestProperty("Accept-Encoding", "identity");

            int code = conn.getResponseCode();
            if (code < 200 || code >= 300) return null;

            in = conn.getInputStream();
            byte[] buf = new byte[CHUNK_SIZE];
            ByteArrayOutputStream out = new ByteArrayOutputStream(Math.min(maxBytes, 8192));
            int total = 0;
            int n;
            while (total < maxBytes && (n = in.read(buf, 0, Math.min(CHUNK_SIZE, maxBytes - total))) != -1) {
                out.write(buf, 0, n);
                total += n;
            }
            return new String(out.toByteArray(), StandardCharsets.UTF_8);
        } catch (Exception ignored) {
            return null;
        } finally {
            try { if (in != null) in.close(); } catch (Exception ignored) {}
            if (conn != null) conn.disconnect();
        }
    }

    private static SearchResult searchWikipediaId(String query) {
        try {
            String enc = URLEncoder.encode(query, "UTF-8");
            String searchUrl = "https://id.wikipedia.org/w/api.php?action=query&list=search&srsearch="
                    + enc + "&srlimit=1&utf8=1&format=json";
            String sJson = fetchCapped(searchUrl, MAX_API_BYTES);
            if (sJson == null) return null;

            JSONObject root = new JSONObject(sJson);
            JSONArray arr = root.getJSONObject("query").getJSONArray("search");
            if (arr.length() == 0) return null;

            String title = arr.getJSONObject(0).getString("title");
            String encTitle = URLEncoder.encode(title, "UTF-8");
            String exUrl = "https://id.wikipedia.org/w/api.php?action=query&prop=extracts|info&inprop=url"
                    + "&exintro=1&explaintext=1&exsentences=6&redirects=1&titles=" + encTitle + "&format=json";
            String eJson = fetchCapped(exUrl, MAX_API_BYTES);
            if (eJson == null) return null;

            JSONObject pages = new JSONObject(eJson).getJSONObject("query").getJSONObject("pages");
            Iterator<String> keys = pages.keys();
            while (keys.hasNext()) {
                JSONObject p = pages.getJSONObject(keys.next());
                String extract = p.optString("extract", "").trim();
                String fullUrl = p.optString("fullurl", "https://id.m.wikipedia.org/wiki/" + encTitle);
                if (extract.length() >= 30) {
                    return new SearchResult(extract, fullUrl, "Wikipedia ID: " + title);
                }
            }
        } catch (Exception ignored) {}
        return null;
    }

    private static SearchResult searchDuckDuckGoLite(String query) {
        try {
            String enc = URLEncoder.encode(query, "UTF-8");
            String url = "https://lite.duckduckgo.com/lite/?q=" + enc;
            String html = fetchCapped(url, MAX_HTML_BYTES);
            if (html == null || html.length() < 64) return null;

            // Extract first external result URL (optional clickable link)
            String foundUrl = url;
            Pattern pHref = Pattern.compile("class=[\"']result-link[\"'][^>]*href=[\"']([^\"']+)[\"']",
                    Pattern.CASE_INSENSITIVE);
            Matcher m = pHref.matcher(html);
            if (m.find()) {
                String raw = m.group(1);
                if (raw.startsWith("http://") || raw.startsWith("https://")) {
                    foundUrl = raw;
                } else if (raw.startsWith("//")) {
                    foundUrl = "https:" + raw;
                }
            }

            // Strip HTML straight inside fixed C buffer (zero DOM!)
            String plain = NativeBrain.stripHtml(html);
            // Also fetch & read the actual target webpage if found!
            if (!foundUrl.equals(url)) {
                String pageHtml = fetchCapped(foundUrl, 128 * 1024);
                if (pageHtml != null && pageHtml.length() > 200) {
                    String pagePlain = NativeBrain.stripHtml(pageHtml);
                    if (pagePlain != null && pagePlain.length() > 100) {
                        return new SearchResult(pagePlain, foundUrl, "Web Page: " + foundUrl);
                    }
                }
            }
            if (plain == null || plain.length() < 30) return null;
            return new SearchResult(plain, foundUrl, "DuckDuckGo Lite");
        } catch (Exception ignored) {}
        return null;
    }

    private WebSearcher() {}
}
