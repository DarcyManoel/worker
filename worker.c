#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <dlfcn.h>
#include <pthread.h>
#include <spawn.h>
#include <dispatch/dispatch.h>
#include <sys/time.h>
#include <time.h>
#include <mach-o/dyld.h>
#include <curl/curl.h>

#define MAX_CONTEXT (256 * 1024)
#define MAX_RESP    (512 * 1024)
#define DEFAULT_MODEL "gemini-3.5-flash-lite"
#define SCOUT_GEMINI_MODEL "gemini-3.5-flash-lite"
#define MAX_OUTPUT_TOKENS 65536
#define SAFETY_LIMIT 262144            /* generated text allowed before a file action must have appeared */
#define EXTENDED_SAFETY_LIMIT (2 * 1048576)
#define RAW_STREAM_LIMIT (48 * 1048576) /* SSE framing is many times larger than its text */
#define MAX_MODELS 128
#define HISTORY_TURNS 20
#define HISTORY_LIMIT 24000 /* bytes of earlier chat sent with each request */

extern char **environ;

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} Buffer;

static void buf_init(Buffer *b, size_t cap) {
    b->data = malloc(cap);
    b->data[0] = '\0';
    b->len = 0;
    b->cap = cap;
}

static void buf_append(Buffer *b, const char *str, size_t n) {
    if (b->len + n + 1 >= b->cap) {
        while (b->len + n + 1 >= b->cap) b->cap *= 2;
        b->data = realloc(b->data, b->cap);
    }
    memcpy(b->data + b->len, str, n);
    b->len += n;
    b->data[b->len] = '\0';
}

/* Escape a C string into a valid JSON string literal (with quotes) */
static void json_escape_append(Buffer *out, const char *s) {
    buf_append(out, "\"", 1);
    for (const char *p = s; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '"')       buf_append(out, "\\\"", 2);
        else if (c == '\\') buf_append(out, "\\\\", 2);
        else if (c == '\n') buf_append(out, "\\n", 2);
        else if (c == '\r') buf_append(out, "\\r", 2);
        else if (c == '\t') buf_append(out, "\\t", 2);
        else if (c >= 0x20) buf_append(out, (const char *)p, 1);
    }
    buf_append(out, "\"", 1);
}

/* ---- Minimal JSON reader: enough to walk an API response by key and index ---- */

static const char *json_space(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

/* p is at an opening quote; returns the character after the closing quote */
static const char *json_skip_string(const char *p) {
    for (p++; *p; p++) {
        if (*p == '\\' && p[1]) p++;
        else if (*p == '"') return p + 1;
    }
    return p;
}

static const char *json_skip_value(const char *p) {
    p = json_space(p);
    if (*p == '"') return json_skip_string(p);
    if (*p == '{' || *p == '[') {
        int depth = 0;
        while (*p) {
            if (*p == '"') {
                p = json_skip_string(p);
                continue;
            }
            if (*p == '{' || *p == '[') depth++;
            else if (*p == '}' || *p == ']') depth--;
            p++;
            if (depth == 0) break;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']') p++;
    return p;
}

/* Value of a key in the object at p, or NULL */
static const char *json_get(const char *p, const char *key) {
    if (!p) return NULL;
    p = json_space(p);
    if (*p != '{') return NULL;
    p = json_space(p + 1);
    size_t key_len = strlen(key);
    while (*p == '"') {
        const char *name = p + 1;
        const char *end = json_skip_string(p);
        p = json_space(end);
        if (*p != ':') return NULL;
        p = json_space(p + 1);
        if ((size_t)(end - name) == key_len + 1 && strncmp(name, key, key_len) == 0) return p;
        p = json_space(json_skip_value(p));
        if (*p == ',') p = json_space(p + 1);
    }
    return NULL;
}

/* Element of the array at p, or NULL */
static const char *json_item(const char *p, int index) {
    if (!p) return NULL;
    p = json_space(p);
    if (*p != '[') return NULL;
    p = json_space(p + 1);
    while (*p && *p != ']') {
        if (index-- == 0) return p;
        p = json_space(json_skip_value(p));
        if (*p == ',') p = json_space(p + 1);
    }
    return NULL;
}

static int json_int(const char *p) {
    return p ? atoi(p) : 0;
}

static int json_hex4(const char *p, unsigned int *code) {
    *code = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        unsigned int digit;
        if (c >= '0' && c <= '9')      digit = c - '0';
        else if (c >= 'a' && c <= 'f') digit = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') digit = c - 'A' + 10;
        else return 0;
        *code = *code * 16 + digit;
    }
    return 1;
}

static void append_utf8(Buffer *out, unsigned int code) {
    char bytes[4];
    int n;
    if (code < 0x80) {
        bytes[0] = (char)code;
        n = 1;
    } else if (code < 0x800) {
        bytes[0] = (char)(0xC0 | (code >> 6));
        bytes[1] = (char)(0x80 | (code & 0x3F));
        n = 2;
    } else if (code < 0x10000) {
        bytes[0] = (char)(0xE0 | (code >> 12));
        bytes[1] = (char)(0x80 | ((code >> 6) & 0x3F));
        bytes[2] = (char)(0x80 | (code & 0x3F));
        n = 3;
    } else {
        bytes[0] = (char)(0xF0 | (code >> 18));
        bytes[1] = (char)(0x80 | ((code >> 12) & 0x3F));
        bytes[2] = (char)(0x80 | ((code >> 6) & 0x3F));
        bytes[3] = (char)(0x80 | (code & 0x3F));
        n = 4;
    }
    buf_append(out, bytes, n);
}

/* Decode the string at p into out; returns 0 if p is not a string (e.g. null) */
static int json_decode_append(Buffer *out, const char *p) {
    if (!p || *p != '"') return 0;
    for (p++; *p && *p != '"'; p++) {
        if (*p != '\\' || !p[1]) {
            buf_append(out, p, 1);
            continue;
        }
        p++;
        unsigned int code, low;
        if (*p == 'n')      buf_append(out, "\n", 1);
        else if (*p == 'r') buf_append(out, "\r", 1);
        else if (*p == 't') buf_append(out, "\t", 1);
        else if (*p == 'b') buf_append(out, "\b", 1);
        else if (*p == 'f') buf_append(out, "\f", 1);
        else if (*p == 'u' && json_hex4(p + 1, &code)) {
            p += 4;
            /* Emoji and similar arrive as a surrogate pair */
            if (code >= 0xD800 && code < 0xDC00 && p[1] == '\\' && p[2] == 'u' &&
                json_hex4(p + 3, &low) && low >= 0xDC00 && low < 0xE000) {
                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                p += 6;
            }
            append_utf8(out, code);
        } else {
            buf_append(out, p, 1);
        }
    }
    return 1;
}

/* ---- Providers and API keys ---- */

typedef enum { PROVIDER_GEMINI, PROVIDER_OPENROUTER } Provider;

/* OpenRouter model ids are "vendor/model"; Gemini ids have no slash */
static Provider provider_for_model(const char *model) {
    return strchr(model, '/') ? PROVIDER_OPENROUTER : PROVIDER_GEMINI;
}

static int key_path(Provider provider, char *path, size_t size) {
    const char *home = getenv("HOME");
    if (!home) return 0;
    snprintf(path, size, "%s/%s", home,
             provider == PROVIDER_GEMINI ? ".worker_key" : ".openrouter_key");
    return 1;
}

/* Trim surrounding whitespace; reject empty keys and anything that could break a header */
static int clean_key(const char *raw, char *key, size_t size) {
    while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') raw++;
    size_t len = strlen(raw);
    while (len > 0 && (unsigned char)raw[len - 1] <= ' ') len--;
    if (len == 0 || len >= size) return 0;
    for (size_t i = 0; i < len; i++) {
        if ((unsigned char)raw[i] <= ' ') return 0;
    }
    memcpy(key, raw, len);
    key[len] = '\0';
    return 1;
}

static int read_key_file(Provider provider, char *key, size_t size) {
    char path[1024];
    char raw[1024] = {0};
    if (!key_path(provider, path, sizeof(path))) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    size_t n = fread(raw, 1, sizeof(raw) - 1, f);
    raw[n] = '\0';
    fclose(f);
    return clean_key(raw, key, size);
}

/* The saved file wins over the environment, so a key entered in the app takes effect */
static int load_key(Provider provider, char *key, size_t size) {
    if (read_key_file(provider, key, size)) return 1;
    const char *env = getenv(provider == PROVIDER_GEMINI ? "GEMINI_API_KEY" : "OPENROUTER_API_KEY");
    return env && clean_key(env, key, size);
}

/* Writes the key with mode 0600 */
static int write_key(Provider provider, const char *raw) {
    char key[512];
    char path[1024];
    if (!clean_key(raw, key, sizeof(key)) || !key_path(provider, path, sizeof(path))) return 0;

    int fd = open(path, O_WRONLY | O_CREAT, 0600);
    if (fd < 0) return 0;
    /* fchmod also tightens a file that already existed with looser permissions */
    int ok = fchmod(fd, 0600) == 0 && ftruncate(fd, 0) == 0 &&
             write(fd, key, strlen(key)) == (ssize_t)strlen(key);
    return close(fd) == 0 && ok;
}

/* ---- Streaming, cancellation and the request itself ---- */

/* Set by SIGTERM, which the window sends when Stop is pressed */
volatile int g_cancel_requested = 0;

static const char *g_via_model = NULL; /* set while a failover model is in use */

static void request_cancel(int signal_number) {
    (void)signal_number;
    g_cancel_requested = 1;
}

typedef struct {
    Provider provider;
    int streaming;
    Buffer raw;      /* every byte received, for plain JSON and error bodies */
    Buffer line;     /* the SSE line still being received */
    Buffer reply;    /* decoded model text */
    int finished;    /* the model reported that it stopped normally or hit a limit */
    int failed;      /* the stream carried an error event */
    int prompt_tokens;
    int completion_tokens;
    size_t total_rx_bytes;
    size_t reasoning_bytes;
    int over_limit;
    int has_actions;
    const char *limit_reason;
    int truncated;   /* stopped at the output token limit */
    int error_code;  /* HTTP-style code from an error event inside a 200 stream */
    long long last_status_ms;
} Stream;

static long long now_ms(void) {
    struct timeval now;
    gettimeofday(&now, NULL);
    return (long long)now.tv_sec * 1000 + now.tv_usec / 1000;
}

/* The window reads these lines and shows the latest one in its status bar */
static void print_status(const char *text) {
    printf("[STATUS: %s]\n", text);
    fflush(stdout);
}

/* Pull text, token counts and finish state out of one response or one SSE event */
static void read_response_json(Stream *stream, const char *json) {
    const char *usage, *prompt, *completion, *reason;
    const char *error = json_get(json, "error");
    if (error) {
        stream->failed = 1;
        stream->error_code = json_int(json_get(error, "code"));
    }

    if (stream->provider == PROVIDER_GEMINI) {
        const char *candidate = json_item(json_get(json, "candidates"), 0);
        const char *parts = json_get(json_get(candidate, "content"), "parts");
        const char *part;
        for (int i = 0; (part = json_item(parts, i)) != NULL; i++) {
            const char *thought = json_get(part, "thought");
            if (thought && strncmp(thought, "true", 4) == 0) {
                const char *thinking = json_get(part, "text");
                if (thinking) stream->reasoning_bytes += json_skip_value(thinking) - thinking;
                continue;
            }
            json_decode_append(&stream->reply, json_get(part, "text"));
        }
        reason = json_get(candidate, "finishReason");
        usage = json_get(json, "usageMetadata");
        prompt = json_get(usage, "promptTokenCount");
        completion = json_get(usage, "candidatesTokenCount");
    } else {
        const char *choice = json_item(json_get(json, "choices"), 0);
        const char *message = json_get(choice, stream->streaming ? "delta" : "message");
        json_decode_append(&stream->reply, json_get(message, "content"));
        const char *thinking = json_get(message, "reasoning");
        if (thinking && *thinking == '"') stream->reasoning_bytes += json_skip_value(thinking) - thinking;
        reason = json_get(choice, "finish_reason");
        usage = json_get(json, "usage");
        prompt = json_get(usage, "prompt_tokens");
        completion = json_get(usage, "completion_tokens");
    }

    if (reason && *reason == '"') {
        if (strncmp(reason, "\"error\"", 7) == 0) stream->failed = 1;
        else stream->finished = 1;
        if (strncmp(reason, "\"length\"", 8) == 0 || strncmp(reason, "\"MAX_TOKENS\"", 12) == 0) {
            stream->truncated = 1;
        }
    }
    if (prompt) stream->prompt_tokens = json_int(prompt);
    if (completion) stream->completion_tokens = json_int(completion);
}

/* Handle one complete SSE line; comments and "data: [DONE]" are ignored */
static void read_sse_line(Stream *stream) {
    const char *text = stream->line.data;
    if (strncmp(text, "data:", 5) == 0) {
        text = json_space(text + 5);
        if (*text == '{') read_response_json(stream, text);
    }
    stream->line.len = 0;
    stream->line.data[0] = '\0';
}

/* Running token total for this turn, including attempts that failed */
static int g_total_prompt = 0, g_total_completion = 0;

static void print_usage(int prompt, int completion) {
    printf("[USAGE: p=%d, c=%d]\n", g_total_prompt + prompt, g_total_completion + completion);
    fflush(stdout);
}

/* One short line the window puts in the turn divider */
static void report_error(const char *reason) {
    char line[160];
    snprintf(line, sizeof(line), "%s", reason);
    for (char *p = line; *p; p++) {
        if ((unsigned char)*p < ' ') *p = ' ';
    }
    printf("[ERROR: %s]\n", line);
    fflush(stdout);
}

static void print_progress(Stream *stream) {
    print_usage(stream->prompt_tokens, stream->completion_tokens);
    char status[192];
    snprintf(status, sizeof(status), "%s %.1f KB%s%s",
             stream->streaming ? "Streaming..." : "Working (non-streaming)...",
             stream->total_rx_bytes / 1024.0,
             g_via_model ? " via " : "", g_via_model ? g_via_model : "");
    print_status(status);
    stream->last_status_ms = now_ms();
}

/* A long reply is fine if it is editing files; one with no edits is probably looping */
static int over_text_limit(Stream *stream) {
    size_t length = stream->reply.len + stream->reasoning_bytes;
    if (length <= SAFETY_LIMIT) return 0;
    if (!stream->has_actions) {
        const char *text = stream->reply.data;
        stream->has_actions = strstr(text, "<CREATE") || strstr(text, "<PATCH") ||
                              strstr(text, "<DELETE") || strstr(text, "<<<<<<< SEARCH");
    }
    if (!stream->has_actions) stream->limit_reason = "Aborted: 256 KB generated with no file actions";
    else if (length > EXTENDED_SAFETY_LIMIT) stream->limit_reason = "Aborted: 2 MB safety limit";
    else return 0;
    return 1;
}

static size_t write_cb(void *ptr, size_t size, size_t nmemb, void *userdata) {
    Stream *stream = userdata;
    size_t total = size * nmemb;
    const char *bytes = ptr;
    stream->total_rx_bytes += total;
    buf_append(&stream->raw, bytes, total);

    if (stream->streaming) {
        for (size_t i = 0; i < total; i++) {
            if (bytes[i] == '\n') read_sse_line(stream);
            else if (bytes[i] != '\r') buf_append(&stream->line, bytes + i, 1);
        }
    }

    /* Returning less than total makes curl abort the transfer at once */
    size_t raw_limit = stream->streaming ? RAW_STREAM_LIMIT : 2 * EXTENDED_SAFETY_LIMIT;
    if (stream->total_rx_bytes > raw_limit) stream->limit_reason = "Aborted: response size limit";
    if (over_text_limit(stream) || stream->total_rx_bytes > raw_limit) {
        stream->over_limit = 1;
        return 0;
    }

    if (now_ms() - stream->last_status_ms >= 150) print_progress(stream);
    return total;
}

static int progress_cb(void *data, curl_off_t dl_total, curl_off_t dl_now,
                       curl_off_t ul_total, curl_off_t ul_now) {
    (void)data; (void)dl_total; (void)dl_now; (void)ul_total; (void)ul_now;
    return g_cancel_requested; /* non-zero aborts the transfer */
}

/* One HTTP attempt. Fills stream and returns curl's result. */
/* ---- Attachments: text files join the prompt, images are sent as base64 ---- */

#define MAX_ATTACHMENTS 12
typedef struct { char *data; const char *mime; } Image;
static Image g_images[MAX_ATTACHMENTS];
static int g_image_count = 0;
static int g_send_images = 0; /* off for the scout request */

static const char *image_mime(const char *path) {
    const char *dot = strrchr(path, '.');
    if (!dot) return NULL;
    if (strcasecmp(dot, ".png") == 0) return "image/png";
    if (strcasecmp(dot, ".jpg") == 0 || strcasecmp(dot, ".jpeg") == 0) return "image/jpeg";
    if (strcasecmp(dot, ".webp") == 0) return "image/webp";
    if (strcasecmp(dot, ".gif") == 0) return "image/gif";
    if (strcasecmp(dot, ".svg") == 0) return "image/svg+xml";
    return NULL;
}

static char *base64(const unsigned char *bytes, size_t length) {
    static const char ABC[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char *out = malloc((length + 2) / 3 * 4 + 1);
    size_t used = 0;
    for (size_t i = 0; i < length; i += 3) {
        unsigned long group = (unsigned long)bytes[i] << 16;
        if (i + 1 < length) group |= (unsigned long)bytes[i + 1] << 8;
        if (i + 2 < length) group |= bytes[i + 2];
        out[used++] = ABC[(group >> 18) & 63];
        out[used++] = ABC[(group >> 12) & 63];
        out[used++] = i + 1 < length ? ABC[(group >> 6) & 63] : '=';
        out[used++] = i + 2 < length ? ABC[group & 63] : '=';
    }
    out[used] = '\0';
    return out;
}

/* The window lists the attached paths, one per line, in WORKER_ATTACHMENTS */
static void load_attachments(Buffer *text) {
    const char *list = getenv("WORKER_ATTACHMENTS");
    while (list && *list) {
        size_t length = strcspn(list, "\n");
        char path[1024];
        snprintf(path, sizeof(path), "%.*s", (int)length, list);
        list += length + (list[length] == '\n');

        const char *slash = strrchr(path, '/');
        const char *name = slash ? slash + 1 : path;
        const char *mime = image_mime(path);
        size_t limit = mime ? 10 * 1048576 : 512 * 1024;

        FILE *f = fopen(path, "rb");
        unsigned char *bytes = f ? malloc(limit + 1) : NULL;
        size_t size = f ? fread(bytes, 1, limit + 1, f) : 0;
        if (f) fclose(f);

        const char *problem = !f ? "could not be read" : size > limit ? "is too large"
                            : !mime && memchr(bytes, 0, size) ? "is not a text file or supported image" : NULL;
        if (problem) {
            printf("[WARNING] Attachment %s %s, so it was not sent.\n", name, problem);
        } else if (mime) {
            if (g_image_count < MAX_ATTACHMENTS) {
                g_images[g_image_count].data = base64(bytes, size);
                g_images[g_image_count++].mime = mime;
                char note[1200];
                snprintf(note, sizeof(note), "\n--- ATTACHED IMAGE: %s ---\n", name);
                buf_append(text, note, strlen(note));
            }
        } else {
            char heading[1200];
            snprintf(heading, sizeof(heading), "\n--- ATTACHED FILE: %s ---\n", name);
            buf_append(text, heading, strlen(heading));
            buf_append(text, (char *)bytes, size);
            buf_append(text, "\n", 1);
        }
        free(bytes);
    }
}

/* Like curl_easy_perform, but wakes at least every 100 ms to notice Stop */
static CURLcode perform_cancellable(CURL *curl) {
    CURLM *multi = curl_multi_init();
    if (!multi) return curl_easy_perform(curl);
    curl_multi_add_handle(multi, curl);

    CURLcode result = CURLE_ABORTED_BY_CALLBACK;
    int running = 1;
    while (running && !g_cancel_requested) {
        if (curl_multi_perform(multi, &running) != CURLM_OK) break;
        if (!running) break;
        int ready = 0;
        curl_multi_wait(multi, NULL, 0, 100, &ready);
        if (ready == 0) usleep(20000); /* curl may return at once with nothing to watch */
    }

    int remaining = 0;
    CURLMsg *message;
    while ((message = curl_multi_info_read(multi, &remaining)) != NULL) {
        if (message->msg == CURLMSG_DONE) result = message->data.result;
    }
    curl_multi_remove_handle(multi, curl);
    curl_multi_cleanup(multi);
    return result;
}

static CURLcode perform_request(const char *model, const char *api_key, const char *system_text,
                                const char *user_text, int max_tokens, Stream *stream, long *http_status) {
    char url[512];
    char auth[640];
    Buffer payload;
    buf_init(&payload, strlen(user_text) + 4096);

#define APPEND(text) buf_append(&payload, text, strlen(text))
    if (stream->provider == PROVIDER_GEMINI) {
        snprintf(url, sizeof(url), "https://generativelanguage.googleapis.com/v1beta/models/%s:%s",
                 model, stream->streaming ? "streamGenerateContent?alt=sse" : "generateContent");
        snprintf(auth, sizeof(auth), "x-goog-api-key: %s", api_key);
        char limit[64];
        snprintf(limit, sizeof(limit), "%d", max_tokens);
        APPEND("{\"system_instruction\":{\"parts\":[{\"text\":");
        json_escape_append(&payload, system_text);
        APPEND("}]},\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":");
        json_escape_append(&payload, user_text);
        APPEND("}");
        for (int i = 0; g_send_images && i < g_image_count; i++) {
            APPEND(",{\"inlineData\":{\"mimeType\":\"");
            APPEND(g_images[i].mime);
            APPEND("\",\"data\":\"");
            APPEND(g_images[i].data);
            APPEND("\"}}");
        }
        APPEND("]}],\"generationConfig\":{\"maxOutputTokens\":");
        APPEND(limit);
        APPEND("}}");
    } else {
        snprintf(url, sizeof(url), "https://openrouter.ai/api/v1/chat/completions");
        snprintf(auth, sizeof(auth), "Authorization: Bearer %s", api_key);
        APPEND("{\"model\":");
        json_escape_append(&payload, model);
        APPEND(",\"messages\":[{\"role\":\"system\",\"content\":");
        json_escape_append(&payload, system_text);
        APPEND("},{\"role\":\"user\",\"content\":");
        if (g_send_images && g_image_count) {
            APPEND("[{\"type\":\"text\",\"text\":");
            json_escape_append(&payload, user_text);
            APPEND("}");
            for (int i = 0; i < g_image_count; i++) {
                APPEND(",{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:");
                APPEND(g_images[i].mime);
                APPEND(";base64,");
                APPEND(g_images[i].data);
                APPEND("\"}}");
            }
            APPEND("]");
        } else {
            json_escape_append(&payload, user_text);
        }
        APPEND("}],\"stream\":");
        APPEND(stream->streaming ? "true,\"stream_options\":{\"include_usage\":true}" : "false");
        char limits[96];
        snprintf(limits, sizeof(limits), ",\"max_tokens\":%d,\"reasoning\":{\"enabled\":false}}", max_tokens);
        APPEND(limits);
    }
#undef APPEND

    CURL *curl = curl_easy_init();
    struct curl_slist *headers = curl_slist_append(NULL, "Content-Type: application/json");
    headers = curl_slist_append(headers, auth);
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.data);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, stream);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 15L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 10L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, stream->streaming ? 45L : 150L);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, progress_cb);
    CURLcode result = perform_cancellable(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, http_status);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    free(payload.data);
    return result;
}

/* One model: stream, then plain. busy is set to 429 or 503 so the caller can switch models. */
static char *call_one_model(const char *model, const char *api_key, const char *system_text,
                        const char *user_text, int max_tokens,
                        long *busy, int *truncated) {
    *busy = 0;
    for (int streaming = 1; streaming >= 0 && !g_cancel_requested; streaming--) {
        Stream stream = {0};
        stream.provider = provider_for_model(model);
        stream.streaming = streaming;
        buf_init(&stream.raw, 16384);
        buf_init(&stream.line, 4096);
        buf_init(&stream.reply, 16384);

        print_progress(&stream);
        long http_status = 0;
        CURLcode result = perform_request(model, api_key, system_text, user_text, max_tokens,
                                          &stream, &http_status);
        if (streaming && stream.line.len > 0 && !stream.over_limit) read_sse_line(&stream);
        if (!streaming && result == CURLE_OK) {
            read_response_json(&stream, stream.raw.data);
            if (over_text_limit(&stream)) stream.over_limit = 1;
        }

        /* A cut-off stream is never used: applying half a reply could damage files */
        g_total_prompt += stream.prompt_tokens;
        g_total_completion += stream.completion_tokens;
        print_usage(0, 0);

        int ok = !stream.over_limit && result == CURLE_OK && http_status < 400 && !stream.failed &&
                 stream.reply.len > 0 && (!streaming || stream.finished);
        if (!ok && !g_cancel_requested) {
            long code = http_status >= 400 ? http_status : stream.error_code;
            if (!stream.over_limit && (code == 429 || code == 503 || code == 404)) *busy = code;
        }
        /* A plain retry cannot fix a bad key or a busy model */
        /* never retry a runaway reply: that would spend the tokens twice */
        int final = stream.over_limit || *busy || !streaming || http_status == 401 || http_status == 403;

        if (!ok && final && !*busy && !g_cancel_requested) {
            char reason[160];
            Buffer message;
            buf_init(&message, 512);
            if (stream.over_limit) {
                snprintf(reason, sizeof(reason), "%s", stream.limit_reason);
            } else if (json_decode_append(&message, json_get(json_get(stream.raw.data, "error"), "message"))) {
                snprintf(reason, sizeof(reason), "HTTP %ld: %.80s",
                         http_status >= 400 ? http_status : (long)stream.error_code, message.data);
            } else if (result != CURLE_OK) {
                snprintf(reason, sizeof(reason), "Network: %s", curl_easy_strerror(result));
            } else {
                snprintf(reason, sizeof(reason), "HTTP %ld: no usable reply", http_status);
            }
            report_error(reason);
            free(message.data);
        }

        free(stream.raw.data);
        free(stream.line.data);
        if (ok && !g_cancel_requested) {
            if (truncated) *truncated = stream.truncated;
            return stream.reply.data;
        }
        free(stream.reply.data);
        if (final) break;
    }
    return NULL;
}

/* Gemini, Auto-Free, then the free models the window discovered at startup */
static int failover_list(char list[][128]) {
    int count = 0;
    snprintf(list[count++], 128, "%s", DEFAULT_MODEL);
    snprintf(list[count++], 128, "openrouter/free");
    const char *found = getenv("WORKER_FREE_MODELS");
    while (found && *found && count < MAX_MODELS) {
        size_t length = strcspn(found, "\n");
        if (length > 0 && length < 128) snprintf(list[count++], 128, "%.*s", (int)length, found);
        found += length + (found[length] == '\n');
    }
    return count;
}

/* Try the chosen model, then walk the list while models are busy (429, 503) or gone (404) */
static char *call_model(const char *model, const char *system_text, const char *user_text,
                        int max_tokens, const char **used_model, int *truncated) {
    static char list[MAX_MODELS][128];
    static char skip[MAX_MODELS]; /* remembered between the scout and main requests */
    static char answered[128];
    int count = failover_list(list);

    int start = 0;
    for (int i = 0; i < count; i++) {
        if (strcmp(model, list[i]) == 0) start = i;
    }

    long busy = 0;
    for (int step = 0; step < count && !g_cancel_requested; step++) {
        int index = (start + step) % count;
        const char *candidate = step == 0 ? model : list[index];
        if (skip[index]) continue;

        char api_key[512];
        if (!load_key(provider_for_model(candidate), api_key, sizeof(api_key))) continue;

        g_via_model = step == 0 ? NULL : candidate;
        char *reply = call_one_model(candidate, api_key, system_text, user_text, max_tokens, &busy, truncated);
        if (reply) {
            snprintf(answered, sizeof(answered), "%s", candidate);
            if (used_model) *used_model = answered;
            return reply;
        }
        if (!busy) return NULL; /* any other failure was already reported */

        skip[index] = 1;
        char status[192];
        snprintf(status, sizeof(status), "%s unavailable (%ld), switching model...", candidate, busy);
        print_status(status);
    }

    if (!g_cancel_requested) {
        char reason[96];
        snprintf(reason, sizeof(reason), "HTTP %ld (no model available)", busy ? busy : 429L);
        report_error(reason);
    }
    return NULL;
}

/* Earlier turns, set by the window; "it" and "that" in a new message refer to these */
static void append_history(Buffer *out) {
    const char *history = getenv("WORKER_HISTORY");
    if (!history || !*history) return;
    const char *heading = "\nEARLIER CONVERSATION (context only; the files shown are current, do not redo past requests):\n";
    buf_append(out, heading, strlen(heading));
    buf_append(out, history, strlen(history));
}

static int is_code_file(const char *name) {
    const char *ext = strrchr(name, '.');
    if (!ext) return 0;
    const char *allowed[] = {
        ".c", ".h", ".m", ".swift", ".js", ".ts", ".jsx", ".tsx",
        ".html", ".css", ".json", ".md", ".py", ".rs", ".sh", ".zsh",
        ".yml", ".yaml", ".toml", ".txt", ".sql", ".xml", ".mp4", ".webm", NULL
    };
    for (int i = 0; allowed[i]; i++) {
        if (strcasecmp(ext, allowed[i]) == 0) return 1;
    }
    return 0;
}

/* Extract top-level declarations and signatures from a code file */
static void extract_signatures(const char *filepath, Buffer *out) {
    FILE *f = fopen(filepath, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    if (sz <= 0 || sz > 262144) {
        fclose(f);
        return;
    }
    char *content = malloc(sz + 1);
    size_t r = fread(content, 1, sz, f);
    content[r] = '\0';
    fclose(f);

    int in_block_comment = 0;
    int brace_depth = 0;
    char line_buf[1024];
    size_t line_len = 0;

    for (size_t i = 0; i <= r; i++) {
        char c = content[i];
        if (c == '\r' || c == '\n' || c == '\0') {
            line_buf[line_len] = '\0';
            if (line_len > 0) {
                // Handle block comments across lines if needed, or simple line processing
                char *p = line_buf;
                while (*p == ' ' || *p == '\t') p++;

                // Keep preprocessor / include / import lines
                if (p[0] == '#' || strncmp(p, "import ", 7) == 0) {
                    buf_append(out, line_buf, line_len);
                    buf_append(out, "\n", 1);
                } else if (brace_depth == 0) {
                    // Check for struct / typedef / enum / class start
                    if (strncmp(p, "typedef ", 8) == 0 || strncmp(p, "struct ", 7) == 0 ||
                        strncmp(p, "enum ", 5) == 0 || strncmp(p, "class ", 6) == 0 ||
                        strncmp(p, "static struct ", 14) == 0) {
                        buf_append(out, line_buf, line_len);
                        buf_append(out, "\n", 1);
                        for (size_t k = 0; k < line_len; k++) {
                            if (line_buf[k] == '{') brace_depth++;
                            else if (line_buf[k] == '}') {
                                if (brace_depth > 0) brace_depth--;
                            }
                        }
                    } else {
                        // Check if non-indented (or top-level) line contains '(' and ends with '{' or ';'
                        int is_indent = (line_buf[0] == ' ' || line_buf[0] == '\t');
                        if (!is_indent && strchr(line_buf, '(')) {
                            // Find end of line or trailing '{' / ';'
                            char sig_line[1024];
                            snprintf(sig_line, sizeof(sig_line), "%s", line_buf);
                            char *brace = strchr(sig_line, '{');
                            if (brace) {
                                *brace = '\0';
                                // trim trailing spaces
                                char *end = brace - 1;
                                while (end >= sig_line && (*end == ' ' || *end == '\t')) {
                                    *end = '\0';
                                    end--;
                                }
                            }
                            buf_append(out, sig_line, strlen(sig_line));
                            buf_append(out, ";\n", 2);
                        }
                    }
                } else {
                    // Inside a top-level struct/typedef block
                    buf_append(out, line_buf, line_len);
                    buf_append(out, "\n", 1);
                    for (size_t k = 0; k < line_len; k++) {
                        if (line_buf[k] == '{') brace_depth++;
                        else if (line_buf[k] == '}') {
                            if (brace_depth > 0) brace_depth--;
                        }
                    }
                }
            }
            line_len = 0;
        } else {
            if (line_len < sizeof(line_buf) - 1) {
                line_buf[line_len++] = c;
            }
        }
    }
    free(content);
}

typedef struct {
    char path[512];
    size_t size;
} FileEntry;

typedef struct {
    FileEntry *entries;
    size_t count;
    size_t cap;
    size_t total_size;
} ProjectFiles;

static void pf_init(ProjectFiles *pf, size_t cap) {
    pf->entries = malloc(cap * sizeof(FileEntry));
    pf->count = 0;
    pf->cap = cap;
    pf->total_size = 0;
}

static void pf_add(ProjectFiles *pf, const char *path, size_t size) {
    if (pf->count >= pf->cap) {
        pf->cap *= 2;
        pf->entries = realloc(pf->entries, pf->cap * sizeof(FileEntry));
    }
    snprintf(pf->entries[pf->count].path, sizeof(pf->entries[pf->count].path), "%s", path);
    pf->entries[pf->count].size = size;
    pf->total_size += size;
    pf->count++;
}

static void scan_files_meta(const char *dir_path, ProjectFiles *pf) {
    DIR *d = opendir(dir_path);
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        if (strcmp(ent->d_name, "node_modules") == 0) continue;

        size_t name_len = strlen(ent->d_name);
        if (name_len >= 4 && strcasecmp(ent->d_name + name_len - 4, ".app") == 0) continue;

        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", dir_path, ent->d_name);

        struct stat st;
        if (stat(path, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            scan_files_meta(path, pf);
        } else if (S_ISREG(st.st_mode) && is_code_file(ent->d_name) && st.st_size < 262144) {
            const char *rel = (strncmp(path, "./", 2) == 0) ? path + 2 : path;
            pf_add(pf, rel, st.st_size);
        }
    }
    closedir(d);
}

/* Recursively read project files into context buffer */
static void collect_files(const char *dir_path, Buffer *ctx) {
    ProjectFiles pf;
    pf_init(&pf, 32);
    scan_files_meta(dir_path, &pf);
    for (size_t i = 0; i < pf.count; i++) {
        FILE *f = fopen(pf.entries[i].path, "rb");
        if (!f) continue;
        size_t sz = pf.entries[i].size;
        char *content = malloc(sz + 1);
        size_t r = fread(content, 1, sz, f);
        content[r] = '\0';
        fclose(f);

        buf_append(ctx, "\n--- FILE: ", 11);
        buf_append(ctx, pf.entries[i].path, strlen(pf.entries[i].path));
        buf_append(ctx, " ---\n", 5);
        buf_append(ctx, content, r);
        buf_append(ctx, "\n", 1);
        free(content);
    }
    free(pf.entries);
}

/* Ensure parent directories exist before writing a file */
static void ensure_dirs(const char *filepath) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", filepath);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
}

/* Changes are staged in memory and written only if every one of them applies */
#define MAX_STAGED 64
typedef struct { char path[512]; char *data; const char *label; } Staged;
typedef struct { Staged files[MAX_STAGED]; int count; Buffer errors; } Changes;

static void add_error(Changes *changes, const char *reason, const char *path, const char *search) {
    char line[900];
    snprintf(line, sizeof(line), "[PATCH ERROR] %s: %s\n", path, reason);
    buf_append(&changes->errors, line, strlen(line));
    if (search) {
        /* the first lines are enough to tell the blocks apart */
        size_t length = strlen(search);
        buf_append(&changes->errors, search, length < 200 ? length : 200);
        buf_append(&changes->errors, "\n", 1);
    }
}

static char *read_text(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    Buffer text;
    buf_init(&text, 4096);
    char chunk[8192];
    size_t n;
    while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) buf_append(&text, chunk, n);
    fclose(f);
    return text.data;
}

static Staged *stage(Changes *changes, const char *path) {
    if (strstr(path, "..") || path[0] == '/') {
        add_error(changes, "path is outside the folder", path, NULL);
        return NULL;
    }
    for (int i = 0; i < changes->count; i++) {
        if (strcmp(changes->files[i].path, path) == 0) return &changes->files[i];
    }
    if (changes->count == MAX_STAGED) {
        add_error(changes, "too many files in one reply", path, NULL);
        return NULL;
    }
    Staged *file = &changes->files[changes->count++];
    snprintf(file->path, sizeof(file->path), "%s", path);
    file->data = read_text(path);
    file->label = NULL;
    return file;
}

static char *trim_whitespace_copy(const char *s) {
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n')) {
        len--;
    }
    return strndup(s, len);
}

/* Compares two lines, ignoring indentation and trailing spaces */
static int same_line(const char *a, size_t a_length, const char *b, size_t b_length) {
    while (a_length && (*a == ' ' || *a == '\t')) { a++; a_length--; }
    while (b_length && (*b == ' ' || *b == '\t')) { b++; b_length--; }
    while (a_length && strchr(" \t\r", a[a_length - 1])) a_length--;
    while (b_length && strchr(" \t\r", b[b_length - 1])) b_length--;
    return a_length == b_length && memcmp(a, b, a_length) == 0;
}

/* True when every line of search matches the lines starting at text; *end gets the
   position just before the last matched line's newline */
static int lines_match(const char *text, const char *search, const char **end) {
    while (1) {
        size_t text_length = strcspn(text, "\n");
        size_t search_length = strcspn(search, "\n");
        if (!same_line(text, text_length, search, search_length)) return 0;
        text += text_length;
        search += search_length;
        if (!*search || !search[1]) break;
        if (!*text) return 0;
        text++;
        search++;
    }
    *end = text;
    return 1;
}

/* Replace the one place search occurs. Returns NULL, or why it could not be done. */
static const char *patch_text(char **data, const char *search, const char *replace) {
    if (!*json_space(search)) return "the SEARCH block is empty";

    const char *start = strstr(*data, search);
    const char *end = NULL;
    if (start) {
        if (strstr(start + 1, search)) return "the SEARCH block appears more than once";
        end = start + strlen(search);
    } else {
        /* whole lines, so indentation slips still match */
        int matches = 0;
        for (const char *line = *data; *line; ) {
            const char *line_end;
            if (lines_match(line, search, &line_end)) {
                if (++matches > 1) return "the SEARCH block appears more than once";
                start = line;
                end = line_end;
            }
            line += strcspn(line, "\n");
            if (*line) line++;
        }
        if (!start) return "SEARCH block not found";
        /* the newline after the match stays, unless the lines are being deleted */
        if (!*replace && *end == '\n') end++;
    }

    Buffer result;
    buf_init(&result, strlen(*data) + strlen(replace) + 1);
    buf_append(&result, *data, start - *data);
    buf_append(&result, replace, strlen(replace));
    buf_append(&result, end, strlen(end));
    free(*data);
    *data = result.data;
    return NULL;
}

static void stage_patch(Changes *changes, const char *path, const char *search, const char *replace) {
    Staged *file = stage(changes, path);
    if (!file) return;
    if (!file->data) {
        add_error(changes, "cannot open the file", path, NULL);
        return;
    }
    const char *problem = patch_text(&file->data, search, replace);
    if (problem) add_error(changes, problem, path, search);
    else if (!file->label) file->label = "PATCHED";
}

static void commit_changes(Changes *changes) {
    for (int i = 0; i < changes->count; i++) {
        Staged *file = &changes->files[i];
        if (!file->label) continue;
        if (!file->data) {
            if (remove(file->path) != 0) { perror(file->path); continue; }
        } else {
            ensure_dirs(file->path);
            FILE *f = fopen(file->path, "wb");
            if (!f) { printf("[PATCH ERROR] Cannot write %s\n", file->path); continue; }
            fwrite(file->data, 1, strlen(file->data), f);
            fclose(f);
        }
        printf("[%s] %s\n", file->label, file->path);
    }
}

/* Parse <CREATE>, <PATCH>, and <DELETE> tags from model output */
/* Matches a whole leading word or phrase, ignoring case; returns what follows it */
static const char *after_words(const char *text, const char *words) {
    size_t length = strlen(words);
    if (strncasecmp(text, words, length) != 0) return NULL;
    char next = text[length];
    if ((next >= 'a' && next <= 'z') || (next >= 'A' && next <= 'Z')) return NULL;
    text += length;
    while (*text == ' ' || *text == ',' || *text == '\n') text++;
    return text;
}

/* True when the message only asks to be told something. Decided here rather than by
   the model, so a question can never change files. */
static int is_question(const char *message) {
    static const char *FILLERS[] = {"hey", "hi", "ok", "okay", "so", "and", "also", "please",
                                    "can you", "could you", "would you", "will you"};
    static const char *OPENERS[] = {"what", "what's", "why", "how", "where", "which", "who", "when",
        "is", "are", "does", "do you", "describe", "explain", "summarise", "summarize", "tell me",
        "list", "show me", "review", "analyse", "analyze", "give me an overview", "walk me through"};
    static const char *SUGGESTIONS[] = {"how about", "what if", "why not", "why don't"};
    static const char *LINKS[] = {" and ", " then ", ". ", "? ", ", ", "\n"};
    static const char *EDITS[] = {"fix", "add", "change", "make", "update", "create", "write",
                                  "remove", "delete", "implement", "rename", "refactor"};

    const char *next;
    for (int i = 0; i < 12; i++) {
        if ((next = after_words(message, FILLERS[i])) != NULL) {
            message = next;
            i = -1; /* fillers can be stacked: "ok, can you please" */
        }
    }
    for (int i = 0; i < 4; i++) {
        if (after_words(message, SUGGESTIONS[i])) return 0;
    }
    int opens = 0;
    for (int i = 0; i < 24; i++) {
        if (after_words(message, OPENERS[i])) opens = 1;
    }
    if (!opens) return 0;

    /* "explain the bug and fix it" is a request for changes */
    for (const char *p = message; *p; p++) {
        for (int i = 0; i < 6; i++) {
            size_t length = strlen(LINKS[i]);
            if (strncasecmp(p, LINKS[i], length) != 0) continue;
            const char *rest = p + length;
            if ((next = after_words(rest, "please")) != NULL) rest = next;
            for (int j = 0; j < 12; j++) {
                if (after_words(rest, EDITS[j])) return 0;
            }
        }
    }
    return 1;
}

/* Action tags count only at the start of a line, so ones quoted mid-sentence are text */
static int at_line_start(const char *reply, const char *p) {
    while (p > reply && (p[-1] == ' ' || p[-1] == '\t')) p--;
    return p == reply || p[-1] == '\n';
}

/* After an opening SEARCH marker: past REPLACE and any stray </PATCH>, or NULL */
static const char *patch_block_end(const char *p) {
    const char *end = strstr(p, "\n>>>>>>> REPLACE");
    if (!end) return NULL;
    end += 16;
    const char *tail = json_space(end);
    return strncmp(tail, "</PATCH>", 8) == 0 ? tail + 8 : end;
}

/* The reply with every action block removed, including patches missing their <PATCH> tag */
static char *extract_prose(const char *reply) {
    Buffer prose;
    buf_init(&prose, strlen(reply) + 1);
    const char *p = reply;
    while (*p) {
        const char *end = NULL;
        int line_start = at_line_start(reply, p);
        if (line_start && strncmp(p, "<CREATE path=", 13) == 0) {
            if ((end = strstr(p, "</CREATE>")) != NULL) end += 9;
        } else if (line_start && (strncmp(p, "<PATCH path=", 12) == 0 || strncmp(p, "<<<<<<< SEARCH", 14) == 0)) {
            /* the patched code may itself contain "</PATCH>", so find REPLACE first */
            end = patch_block_end(p);
        } else if (line_start && strncmp(p, "</PATCH>", 8) == 0) {
            end = p + 8;
        } else if (line_start && strncmp(p, "<DELETE path=", 13) == 0) {
            if ((end = strchr(p, '>')) != NULL) end += 1;
            if (end && strncmp(json_space(end), "</DELETE>", 9) == 0) end = json_space(end) + 9;
        }
        if (end) {
            p = end;
        } else {
            buf_append(&prose, p, 1);
            p++;
        }
    }
    char *cleaned = trim_whitespace_copy(prose.data);
    free(prose.data);
    return cleaned;
}

/* Writes the reply's changes, all or none. errors says what stopped them. */
static int apply_actions(const char *reply, const char *only_file, int truncated, Buffer *errors) {
    int count = 0;
    static Changes changes;
    changes.count = 0;
    buf_init(&changes.errors, 512);
    const char *p = reply;
    while (*p) {
        if (at_line_start(reply, p) && strncmp(p, "<CREATE path=", 13) == 0 && (p[13] == '"' || p[13] == '\'')) {
            char quote = p[13];
            p += 14;
            const char *q = strchr(p, quote);
            if (!q) break;
            char path[512];
            snprintf(path, sizeof(path), "%.*s", (int)(q - p), p);
            const char *body = strchr(q, '>');
            if (!body) break;
            body++;
            if (*body == '\r') body++;
            if (*body == '\n') body++;
            const char *end = strstr(body, "</CREATE>");
            if (!end) break;
            size_t len = end - body;
            if (len > 0 && body[len - 1] == '\n') len--;
            if (len > 0 && body[len - 1] == '\r') len--;
            Staged *file = stage(&changes, path);
            if (file) {
                free(file->data);
                file->data = strndup(body, len);
                file->label = "CREATED/WROTE";
            }
            count++;
            p = end + 9;
        } else if (at_line_start(reply, p) && strncmp(p, "<PATCH path=", 12) == 0 && (p[12] == '"' || p[12] == '\'')) {
            char quote = p[12];
            p += 13;
            const char *q = strchr(p, quote);
            if (!q) break;
            char path[512];
            snprintf(path, sizeof(path), "%.*s", (int)(q - p), p);
            const char *s_start = strstr(q, "<<<<<<< SEARCH\n");
            const char *sep     = strstr(q, "\n=======\n");
            const char *r_end   = strstr(q, "\n>>>>>>> REPLACE");
            if (!s_start || !sep || !r_end || sep < s_start + 15 || r_end < sep + 8) {
                /* a cut-off reply ends in half a block, which is simply skipped */
                if (!truncated) add_error(&changes, "the patch block is malformed", path, NULL);
                break;
            }
            s_start += 15;
            char *search  = strndup(s_start, sep - s_start);
            /* an empty replacement puts REPLACE directly after the separator */
            char *replace = strndup(sep + 9, r_end > sep + 9 ? r_end - (sep + 9) : 0);
            stage_patch(&changes, path, search, replace);
            free(search);
            free(replace);
            count++;
            p = r_end + 15;
        } else if (at_line_start(reply, p) && strncmp(p, "<DELETE path=", 13) == 0 && (p[13] == '"' || p[13] == '\'')) {
            char quote = p[13];
            p += 14;
            const char *q = strchr(p, quote);
            if (!q) break;
            char path[512];
            snprintf(path, sizeof(path), "%.*s", (int)(q - p), p);
            Staged *file = stage(&changes, path);
            if (file && file->data) {
                free(file->data);
                file->data = NULL;
                file->label = "DELETED";
                count++;
            }
            p = q + 1;
        } else if (at_line_start(reply, p) && strncmp(p, "<<<<<<< SEARCH\n", 15) == 0) {
            /* a patch with no <PATCH path> wrapper: only safe when there is one candidate file */
            const char *sep   = strstr(p, "\n=======\n");
            const char *r_end = strstr(p, "\n>>>>>>> REPLACE");
            if (!sep || !r_end || r_end < sep + 8) {
                if (!truncated) add_error(&changes, "the patch block is malformed", only_file, NULL);
                break;
            }
            if (only_file[0]) {
                char *search  = strndup(p + 15, sep - (p + 15));
                char *replace = strndup(sep + 9, r_end > sep + 9 ? r_end - (sep + 9) : 0);
                stage_patch(&changes, only_file, search, replace);
                free(search);
                free(replace);
            } else {
                add_error(&changes, "a patch did not name its file", "unknown", NULL);
            }
            count++;
            p = r_end + 16;
        } else {
            p++;
        }
    }
    if (changes.errors.len == 0) commit_changes(&changes);
    for (int i = 0; i < changes.count; i++) free(changes.files[i].data);
    *errors = changes.errors;
    return count;
}

/* ---- Native window: Cocoa through the Objective-C runtime, loaded at run time ---- */

typedef struct { double x, y, w, h; } UiRect;
typedef struct { double w, h; } UiSize;
typedef struct { double x, y; } UiPoint;

static void *(*get_class)(const char *);
static void *(*get_selector)(const char *);
static void *(*new_class)(void *, const char *, size_t);
static signed char (*add_method)(void *, void *, void (*)(void), const char *);
static void (*register_class)(void *);
static void *(*set_object_class)(void *, void *);
static void *msg_send;

#define MSG(result, ...) ((result (*)(void *, void *, ##__VA_ARGS__))msg_send)
#define SEL_(name) get_selector(name)
#define CLS(name) get_class(name)

static void *get(void *object, const char *name) { return MSG(void *)(object, SEL_(name)); }
static void set_object(void *object, const char *name, const void *value) { MSG(void, const void *)(object, SEL_(name), value); }
static void set_long(void *object, const char *name, long value) { MSG(void, long)(object, SEL_(name), value); }
static void set_bool(void *object, const char *name, int value) { MSG(void, signed char)(object, SEL_(name), (signed char)value); }
static void set_frame(void *view, double x, double y, double w, double h) { MSG(void, UiRect)(view, SEL_("setFrame:"), (UiRect){x, y, w, h}); }
static void *color(const char *name) { return get(CLS("NSColor"), name); }
static void *font(double size) { return MSG(void *, double)(CLS("NSFont"), SEL_("systemFontOfSize:"), size); }

static void *string(const char *text) {
    void *result = MSG(void *, const char *)(CLS("NSString"), SEL_("stringWithUTF8String:"), text);
    return result ? result : MSG(void *, const char *)(CLS("NSString"), SEL_("stringWithUTF8String:"), "(unreadable text)");
}

static const char *utf8_of(void *view) {
    const char *text = MSG(const char *)(get(view, "stringValue"), SEL_("UTF8String"));
    return text ? text : "";
}

static void *make_view(const char *class_name, double x, double y, double w, double h) {
    return MSG(void *, UiRect)(get(CLS(class_name), "alloc"), SEL_("initWithFrame:"), (UiRect){x, y, w, h});
}

static void *make_label(const char *text, double size) {
    void *label = MSG(void *, void *)(CLS("NSTextField"), SEL_("wrappingLabelWithString:"), string(text));
    set_object(label, "setFont:", font(size));
    return label;
}

static void *make_button(const char *title, void *target, const char *action, double x, double y, double w, double h) {
    void *button = make_view("NSButton", x, y, w, h);
    set_object(button, "setTitle:", string(title));
    set_long(button, "setBezelStyle:", 1);
    set_object(button, "setTarget:", target);
    set_object(button, "setAction:", SEL_(action));
    return button;
}

static double g_link_width = 0;
static void on_link_cursor(void *self, void *command) {
    MSG(void, UiRect, void *)(self, SEL_("addCursorRect:cursor:"), (UiRect){0, 0, g_link_width, 18},
                              get(CLS("NSCursor"), "pointingHandCursor"));
}

static UiSize text_size(void *label, double max_width) {
    return MSG(UiSize, UiRect)(get(label, "cell"), SEL_("cellSizeForBounds:"), (UiRect){0, 0, max_width, 100000});
}

#define WIDTH 560.0
#define HEIGHT 600.0
#define INPUT_TEXT_WIDTH 196.0

typedef struct { char id[128]; char name[160]; } FreeModel;
typedef struct { int count; FreeModel models[MAX_MODELS]; } ModelList;

static const char *g_menu[MAX_MODELS + 8]; /* model id per dropdown row; NULL for a header */
static FreeModel g_free[MAX_MODELS];
static int g_free_count = 0;
static int g_turn = 0;
static long g_session_tokens = 0;
static int g_turn_prompt = 0, g_turn_completion = 0;
static char g_error[160];

static void *g_app, *g_controller, *g_list, *g_scroll, *g_spinner, *g_status;
static void *g_input, *g_input_box, *g_input_scroll, *g_measure, *g_popup, *g_send, *g_keys, *g_reset;
static char g_snapshot[128]; /* empty when there is no usable snapshot */
static char g_snapshot_problem[128];
static unsigned long long g_before_turn;
static void discard_from(int index);
static unsigned long long folder_fingerprint(void);
static void snapshot_turn(int turn, const char *prompt);
static const char *g_exe_path;
static double g_message_top = 12, g_list_height = 400;
static int g_is_running = 0;
static long g_run_number = 0;
static pid_t g_child = 0;
static long long g_started_ms;
static Buffer g_output, g_prose;
static int g_in_prose = 0;
static char g_used_model[128];

static const char *selected_model(void) {
    long index = MSG(long)(g_popup, SEL_("indexOfSelectedItem"));
    return index >= 0 && g_menu[index] ? g_menu[index] : DEFAULT_MODEL;
}

static void scroll_to_end(void) {
    double height = g_message_top > g_list_height ? g_message_top : g_list_height;
    MSG(void, UiSize)(g_list, SEL_("setFrameSize:"), (UiSize){WIDTH, height});
    MSG(void, UiPoint)(g_list, SEL_("scrollPoint:"), (UiPoint){0, height - g_list_height});
}

/* ---- Markdown: built by appending styled pieces, so no character ranges are needed ---- */

static void append_run(void *out, const char *text, size_t length, void *run_font, int is_code) {
    if (length == 0) return;
    char *copy = strndup(text, length);
    void *attributes = get(get(CLS("NSMutableDictionary"), "alloc"), "init");
    MSG(void, void *, void *)(attributes, SEL_("setObject:forKey:"), run_font, string("NSFont"));
    MSG(void, void *, void *)(attributes, SEL_("setObject:forKey:"), color("labelColor"), string("NSColor"));
    if (is_code) {
        MSG(void, void *, void *)(attributes, SEL_("setObject:forKey:"),
                                  color("quaternaryLabelColor"), string("NSBackgroundColor"));
    }
    void *run = MSG(void *, void *, void *)(get(CLS("NSAttributedString"), "alloc"),
                                            SEL_("initWithString:attributes:"), string(copy), attributes);
    set_object(out, "appendAttributedString:", run);
    get(run, "release");
    get(attributes, "release");
    free(copy);
}

static void *code_font(void) {
    return MSG(void *, double, double)(CLS("NSFont"), SEL_("monospacedSystemFontOfSize:weight:"), 12, 0);
}

static void *bold_font(double size) {
    return MSG(void *, double)(CLS("NSFont"), SEL_("boldSystemFontOfSize:"), size);
}

/* First occurrence of mark in [from, end), or NULL */
static const char *find_mark(const char *from, const char *end, const char *mark) {
    size_t length = strlen(mark);
    for (const char *p = from; p + length <= end; p++) {
        if (strncmp(p, mark, length) == 0) return p;
    }
    return NULL;
}

/* One line of text: `code`, **bold** and *italic* */
static void append_inline(void *out, const char *p, const char *end, void *base) {
    const char *plain = p;
    while (p < end) {
        const char *mark = *p == '`' ? "`" : (p + 1 < end && p[0] == '*' && p[1] == '*') ? "**" : *p == '*' ? "*" : NULL;
        if (!mark) {
            p++;
            continue;
        }
        size_t width = strlen(mark);
        const char *inside = p + width;
        const char *close = find_mark(inside + 1, end, mark);
        /* a lone or spaced asterisk, as in "a * b", is ordinary text */
        if (!close || (*mark == '*' && (*inside == ' ' || close[-1] == ' '))) {
            p += width;
            continue;
        }
        append_run(out, plain, p - plain, base, 0);
        if (*mark == '`') {
            append_run(out, inside, close - inside, code_font(), 1);
        } else if (width == 2) {
            append_inline(out, inside, close, bold_font(13));
        } else {
            void *italic = MSG(void *, void *, unsigned long)(get(CLS("NSFontManager"), "sharedFontManager"),
                                                              SEL_("convertFont:toHaveTrait:"), base, 1);
            append_inline(out, inside, close, italic);
        }
        p = close + width;
        plain = p;
    }
    append_run(out, plain, end - plain, base, 0);
}

static void *markdown_string(const char *text) {
    void *out = get(get(CLS("NSMutableAttributedString"), "alloc"), "init");
    int in_code = 0, lines = 0;
    while (*text) {
        const char *end = text + strcspn(text, "\n");
        const char *next = *end ? end + 1 : end;
        const char *p = text;
        while (p < end && *p == ' ') p++;
        if (end - p >= 3 && strncmp(p, "```", 3) == 0) {
            in_code = !in_code;
            text = next;
            continue;
        }
        if (lines++) append_run(out, "\n", 1, font(13), 0);
        if (in_code) {
            append_run(out, text, end - text, code_font(), 1);
        } else {
            size_t hashes = strspn(p, "#");
            if (hashes > 0 && hashes <= 6 && p[hashes] == ' ') {
                append_inline(out, p + hashes + 1, end, bold_font(hashes == 1 ? 17 : hashes == 2 ? 15 : 13));
            } else if (end - p >= 2 && (*p == '-' || *p == '*' || *p == '+') && p[1] == ' ') {
                append_run(out, text, p - text, font(13), 0); /* keeps nesting */
                append_run(out, "\u2022  ", strlen("\u2022  "), font(13), 0);
                append_inline(out, p + 2, end, font(13));
            } else {
                append_inline(out, text, end, font(13));
            }
        }
        text = next;
    }
    return out;
}

#define CARD_W 110.0
#define CARD_H 72.0
#define CARD_GAP 8.0

static char *g_attached[MAX_ATTACHMENTS];
static int g_attached_count = 0;
static char **g_sent = NULL; /* snapshots of every file sent, so each can be reopened as it was */
static int g_sent_count = 0;

static const char *file_name(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

static int copy_file(const char *from, const char *to) {
    FILE *in = fopen(from, "rb");
    FILE *out = in ? fopen(to, "wb") : NULL;
    char chunk[8192];
    size_t n;
    while (out && (n = fread(chunk, 1, sizeof(chunk), in)) > 0) fwrite(chunk, 1, n, out);
    if (in) fclose(in);
    if (!out) return 0;
    fclose(out);
    return 1;
}

/* Returns a text file's contents, or NULL if it is binary, unreadable or over 512 KB */
static char *attachment_text(const char *path) {
    size_t limit = 512 * 1024;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *text = malloc(limit + 2);
    size_t size = fread(text, 1, limit + 1, f);
    fclose(f);
    if (size > limit || memchr(text, 0, size)) {
        free(text);
        return NULL;
    }
    text[size] = '\0';
    return text;
}

static void describe_file(const char *path, char *out, size_t size) {
    struct stat st;
    if (stat(path, &st) != 0) {
        snprintf(out, size, "Unavailable");
        return;
    }
    char bytes[32];
    if (st.st_size < 1024) snprintf(bytes, sizeof(bytes), "%lld B", (long long)st.st_size);
    else if (st.st_size < 1048576) snprintf(bytes, sizeof(bytes), "%.1f KB", st.st_size / 1024.0);
    else snprintf(bytes, sizeof(bytes), "%.1f MB", st.st_size / 1048576.0);

    char *text = attachment_text(path);
    if (!text) {
        snprintf(out, size, "%s", bytes);
        return;
    }
    long lines = 0;
    size_t length = strlen(text);
    for (size_t i = 0; i < length; i++) lines += text[i] == '\n';
    if (length && text[length - 1] != '\n') lines++;
    snprintf(out, size, "%ld line%s \u00b7 %s", lines, lines == 1 ? "" : "s", bytes);
    free(text);
}

/* A filled, rounded box; the caller owns it */
static void *make_box(double x, double y, double w, double h, void *fill, double border) {
    void *box = make_view("NSBox", x, y, w, h);
    set_long(box, "setBoxType:", 4);
    set_long(box, "setTitlePosition:", 0);
    MSG(void, double)(box, SEL_("setBorderWidth:"), border);
    MSG(void, double)(box, SEL_("setCornerRadius:"), 8);
    MSG(void, UiSize)(box, SEL_("setContentViewMargins:"), (UiSize){0, 0});
    set_object(box, "setFillColor:", fill);
    set_object(box, "setBorderColor:", color("separatorColor"));
    return box;
}

static void add_card_line(void *card, const char *text, const char *tint, double y) {
    void *label = make_label(text, 11);
    set_object(label, "setTextColor:", color(tint));
    set_long(get(label, "cell"), "setLineBreakMode:", 5);
    set_bool(label, "setUsesSingleLineMode:", 1);
    set_bool(label, "setSelectable:", 0);
    set_frame(label, 8, y, CARD_W - 16, 16);
    set_object(get(card, "contentView"), "addSubview:", label);
}

/* A picture for images, otherwise the name with line count and size */
static void *make_card(const char *path) {
    void *card = make_box(0, 0, CARD_W, CARD_H, color("unemphasizedSelectedContentBackgroundColor"), 1);
    void *image = image_mime(path)
        ? MSG(void *, void *)(get(CLS("NSImage"), "alloc"), SEL_("initWithContentsOfFile:"), string(path)) : NULL;
    if (image) {
        void *view = make_view("NSImageView", 4, 4, CARD_W - 8, CARD_H - 8);
        set_object(view, "setImage:", image);
        set_long(view, "setImageScaling:", 3);
        get(view, "unregisterDraggedTypes"); /* drops must still reach the window */
        set_object(get(card, "contentView"), "addSubview:", view);
        get(view, "release");
        get(image, "release");
    } else {
        char details[64];
        describe_file(path, details, sizeof(details));
        add_card_line(card, file_name(path), "labelColor", CARD_H - 30);
        add_card_line(card, details, "secondaryLabelColor", 14);
    }
    return card;
}

/* An invisible button over the whole card takes clicks and hovering */
static void *add_card_button(void *card, const char *action, long tag, const char *class_name, const char *path) {
    void *button = make_view(class_name, 0, 0, CARD_W, CARD_H);
    set_object(button, "setTitle:", string(""));
    set_bool(button, "setTransparent:", 1);
    set_object(button, "setTarget:", g_controller);
    set_object(button, "setAction:", SEL_(action));
    set_long(button, "setTag:", tag);
    set_object(button, "setToolTip:", string(file_name(path)));
    set_object(get(card, "contentView"), "addSubview:", button);
    get(button, "autorelease");
    return button;
}

/* Right-aligned rows of cards above a sent message */
static void add_sent_cards(void) {
    int per_row = (int)((WIDTH - 32 + CARD_GAP) / (CARD_W + CARD_GAP));
    for (int i = 0; i < g_attached_count; i++) {
        char snapshot[1200];
        snprintf(snapshot, sizeof(snapshot), "/tmp/worker-%d-sent%d-%s",
                 (int)getpid(), g_sent_count, file_name(g_attached[i]));
        g_sent = realloc(g_sent, (g_sent_count + 1) * sizeof(char *));
        g_sent[g_sent_count] = strdup(copy_file(g_attached[i], snapshot) ? snapshot : g_attached[i]);

        int column = i % per_row;
        int in_row = g_attached_count - (i - column);
        if (in_row > per_row) in_row = per_row;
        double x = WIDTH - 16 - (in_row - column) * (CARD_W + CARD_GAP) + CARD_GAP;

        /* the card shows the original's name, not the snapshot's */
        void *card = make_card(g_attached[i]);
        set_frame(card, x, g_message_top, CARD_W, CARD_H);
        add_card_button(card, "openAttachment:", g_sent_count++, "CardButton", g_attached[i]);
        set_object(g_list, "addSubview:", card);
        get(card, "release");
        if (column == in_row - 1) g_message_top += CARD_H + CARD_GAP;
    }
}

/* kind: 0 assistant bubble, 1 user bubble, 2 muted note under the user bubble, 3 Markdown reply */
static void add_message(const char *text, int kind) {
    /* the paperclip lines are for history; on screen the cards replace them */
    const char *clip = kind == 1 && g_attached_count ? strstr(text, "\n\U0001F4CE ") : NULL;
    char *body = strndup(text, clip ? (size_t)(clip - text) : strlen(text));
    if (kind == 1) add_sent_cards();

    void *label = make_label(kind == 3 ? "" : body, kind == 2 ? 11 : 13);
    free(body);
    set_bool(label, "setSelectable:", 1);
    if (kind == 2) {
        set_bool(label, "setEditable:", 0);
        set_bool(label, "setUsesSingleLineMode:", 0);
    }
    if (kind == 3) {
        /* without this, clicking selectable text drops its styling */
        set_bool(label, "setAllowsEditingTextAttributes:", 1);
        set_object(label, "setAttributedStringValue:", markdown_string(text));
    }
    UiSize size = text_size(label, kind == 2 ? WIDTH - 48 : WIDTH - 110);

    if (kind == 2) {
        set_object(label, "setTextColor:", color("tertiaryLabelColor"));
        MSG(void, UiSize)(label, SEL_("setFrameSize:"), (UiSize){WIDTH - 48, size.h});
        set_frame(label, 24, g_message_top - 6, WIDTH - 48, size.h);
        set_object(g_list, "addSubview:", label);
        g_message_top += size.h + 6;

    } else {
        double bubble_w = size.w + 24;
        double total_h = size.h;
        double x = kind == 1 ? WIDTH - bubble_w - 16 : 16;
        void *bubble = make_view("NSBox", x, g_message_top, bubble_w, total_h + 16);
        set_long(bubble, "setBoxType:", 4);
        set_long(bubble, "setTitlePosition:", 0);
        MSG(void, double)(bubble, SEL_("setBorderWidth:"), 0);
        MSG(void, double)(bubble, SEL_("setCornerRadius:"), 12);
        MSG(void, UiSize)(bubble, SEL_("setContentViewMargins:"), (UiSize){0, 0});
        set_object(bubble, "setFillColor:", color(kind == 1 ? "systemBlueColor" : "unemphasizedSelectedContentBackgroundColor"));
        if (kind != 3) set_object(label, "setTextColor:", color(kind == 1 ? "whiteColor" : "labelColor"));
        
        set_frame(label, 12, 8, size.w, size.h);
        set_object(get(bubble, "contentView"), "addSubview:", label);
        set_object(g_list, "addSubview:", bubble);
        g_message_top += total_h + 26;
    }
    scroll_to_end();
}

static int add_menu_item(int row, const char *title, const char *model) {
    set_object(g_popup, "addItemWithTitle:", string(title));
    if (!model) set_bool(MSG(void *, long)(g_popup, SEL_("itemAtIndex:"), row), "setEnabled:", 0);
    g_menu[row] = model;
    return row + 1;
}

static void build_menu(const char *wanted) {
    char keep[128];
    snprintf(keep, sizeof(keep), "%s", wanted);
    get(g_popup, "removeAllItems");
    int row = 0;
    row = add_menu_item(row, "\u2014 Google Gemini Key \u2014", NULL);
    row = add_menu_item(row, "Gemini 3.5 Flash-Lite", DEFAULT_MODEL);
    row = add_menu_item(row, "\u2014 OpenRouter Key \u2014", NULL);
    row = add_menu_item(row, "OpenRouter Auto-Free", "openrouter/free");
    for (int i = 0; i < g_free_count; i++) {
        /* the popup drops repeated titles, which would shift every later row */
        char title[320];
        int repeated = 0;
        for (int j = 0; j < i; j++) repeated |= strcmp(g_free[i].name, g_free[j].name) == 0;
        snprintf(title, sizeof(title), repeated ? "%s [%s]" : "%s", g_free[i].name, g_free[i].id);
        row = add_menu_item(row, title, g_free[i].id);
    }
    int selected = 1;
    for (int i = 0; i < row; i++) {
        if (g_menu[i] && strcmp(g_menu[i], keep) == 0) selected = i;
    }
    set_long(g_popup, "selectItemAtIndex:", selected);
}

/* Coding and instruct families first, then alphabetical */
static int model_rank(const char *id) {
    static const char *FAMILIES[] = {"glm", "qwen", "deepseek", "gemma", "llama", "coder", "instruct"};
    for (int i = 0; i < 7; i++) {
        if (strstr(id, FAMILIES[i])) return i;
    }
    return 7;
}

static int compare_models(const void *a, const void *b) {
    const FreeModel *left = a, *right = b;
    int difference = model_rank(left->id) - model_rank(right->id);
    return difference ? difference : strcmp(left->id, right->id);
}

static void parse_models(const char *json, ModelList *list) {
    const char *item = json_get(json, "data");
    if (!item || *item != '[') return;
    item = json_space(item + 1);
    while (*item == '{' && list->count < MAX_MODELS) {
        Buffer id, name;
        buf_init(&id, 128);
        buf_init(&name, 128);
        json_decode_append(&id, json_get(item, "id"));
        json_decode_append(&name, json_get(item, "name"));
        if (id.len > 5 && id.len < 128 && strcmp(id.data + id.len - 5, ":free") == 0) {
            FreeModel *model = &list->models[list->count++];
            snprintf(model->id, sizeof(model->id), "%s", id.data);
            snprintf(model->name, sizeof(model->name), "%s", name.len ? name.data : id.data);
        }
        free(id.data);
        free(name.data);
        item = json_space(json_skip_value(item));
        if (*item == ',') item = json_space(item + 1);
    }
    qsort(list->models, list->count, sizeof(FreeModel), compare_models);
}

static void set_status(const char *text);

/* Runs on the main queue with the discovered models */
static void show_models(void *context) {
    ModelList *list = context;
    if (list->count == 0) {
        if (!g_is_running) set_status("Could not load the free model list; using Auto-Free.");
    } else {
        g_free_count = list->count;
        memcpy(g_free, list->models, list->count * sizeof(FreeModel));
        build_menu(selected_model());
        /* request processes read this to know what they can fail over to */
        Buffer ids;
        buf_init(&ids, 4096);
        for (int i = 0; i < g_free_count; i++) {
            buf_append(&ids, g_free[i].id, strlen(g_free[i].id));
            buf_append(&ids, "\n", 1);
        }
        setenv("COWORKER_FREE_MODELS", ids.data, 1);
        free(ids.data);
    }
    free(list);
}

static size_t collect_cb(void *bytes, size_t size, size_t count, void *context) {
    Buffer *body = context;
    if (body->len + size * count > 8 * 1048576) return 0;
    buf_append(body, bytes, size * count);
    return size * count;
}

static void *fetch_models(void *unused) {
    Buffer body;
    buf_init(&body, 65536);
    ModelList *list = calloc(1, sizeof(ModelList));
    CURL *curl = curl_easy_init();
    curl_easy_setopt(curl, CURLOPT_URL, "https://openrouter.ai/api/v1/models");
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 10L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, collect_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &body);
    if (curl_easy_perform(curl) == CURLE_OK) parse_models(body.data, list);
    curl_easy_cleanup(curl);
    free(body.data);
    dispatch_async_f(dispatch_get_main_queue(), list, show_models);
    return NULL;
}

static void set_status(const char *text) {
    set_object(g_status, "setStringValue:", string(text));
}

/* A quiet centred line closing each turn. tint: a system colour name */
static void add_divider(const char *text, const char *tint) {
    void *label = make_label(text, 10);
    set_bool(label, "setSelectable:", 1);
    set_object(label, "setTextColor:", MSG(void *, double)(color(tint), SEL_("colorWithAlphaComponent:"), 0.8));
    UiSize size = text_size(label, WIDTH - 32);
    set_frame(label, (WIDTH - size.w) / 2, g_message_top, size.w, size.h);
    set_object(g_list, "addSubview:", label);
    g_message_top += size.h + 14;
    scroll_to_end();
}

/* 1420 becomes "1,420" */
static const char *grouped(long number, char *out, size_t size) {
    char digits[32];
    int length = snprintf(digits, sizeof(digits), "%ld", number);
    size_t used = 0;
    for (int i = 0; i < length && used + 2 < size; i++) {
        if (i > 0 && (length - i) % 3 == 0) out[used++] = ',';
        out[used++] = digits[i];
    }
    out[used] = '\0';
    return out;
}

/* ---- Attachment chips, drag and drop ---- */

static void *g_chips[MAX_ATTACHMENTS];
static void *g_overlays[MAX_ATTACHMENTS];
static int g_chips_stale = 0; /* set when the list changes, so typing does not reload pictures */
static void *g_content;
static void layout_input(void);

static void attach_path(const char *path) {
    if (!path || !*path || path[strlen(path) - 1] == '/' || strchr(path, '\n')) return;
    if (g_attached_count == MAX_ATTACHMENTS) return;
    char copy[1024];
    snprintf(copy, sizeof(copy), "%s", path);
    /* screenshot thumbnails live in temporary folders that vanish, so keep our own copy */
    if (strstr(path, "TemporaryItems") || strstr(path, "/var/folders/")) {
        snprintf(copy, sizeof(copy), "/tmp/worker-%d-%lld-%s", (int)getpid(), now_ms(), file_name(path));
        FILE *in = fopen(path, "rb");
        FILE *out = in ? fopen(copy, "wb") : NULL;
        char chunk[8192];
        size_t n;
        while (out && (n = fread(chunk, 1, sizeof(chunk), in)) > 0) fwrite(chunk, 1, n, out);
        if (in) fclose(in);
        if (out) fclose(out);
        else snprintf(copy, sizeof(copy), "%s", path);
    }
    for (int i = 0; i < g_attached_count; i++) {
        if (strcmp(g_attached[i], copy) == 0) return;
    }
    g_attached[g_attached_count++] = strdup(copy);
    g_chips_stale = 1;
}

/* Lay the attachment cards out above the input box */
static double show_chips(double bottom) {
    if (g_chips_stale) {
        for (int i = 0; i < MAX_ATTACHMENTS; i++) {
            if (g_chips[i]) set_object(g_chips[i], "removeFromSuperview", NULL);
            g_chips[i] = NULL;
        }
        for (int i = 0; i < g_attached_count; i++) {
            void *card = make_card(g_attached[i]);

            /* greys the card and shows the cross while hovered */
            void *shade = MSG(void *, double, double)(CLS("NSColor"), SEL_("colorWithWhite:alpha:"), 0.35, 0.82);
            void *overlay = make_box(0, 0, CARD_W, CARD_H, shade, 0);
            void *cross = make_label("\u00d7", 30);
            set_object(cross, "setTextColor:", color("whiteColor"));
            set_bool(cross, "setSelectable:", 0);
            UiSize size = text_size(cross, CARD_W);
            set_frame(cross, (CARD_W - size.w) / 2, (CARD_H - size.h) / 2, size.w, size.h);
            set_object(get(overlay, "contentView"), "addSubview:", cross);
            set_bool(overlay, "setHidden:", 1);
            set_object(get(card, "contentView"), "addSubview:", overlay);
            get(overlay, "release");
            g_overlays[i] = overlay;

            void *button = add_card_button(card, "removeAttachment:", i, "HoverButton", g_attached[i]);
            /* mouse entered and exited, always active, following the visible area */
            void *area = MSG(void *, UiRect, unsigned long, void *, void *)(get(CLS("NSTrackingArea"), "alloc"),
                SEL_("initWithRect:options:owner:userInfo:"), (UiRect){0, 0, 0, 0}, 0x01 | 0x80 | 0x200, button, NULL);
            set_object(button, "addTrackingArea:", area);
            get(area, "release");

            set_object(g_content, "addSubview:", card);
            get(card, "autorelease"); /* the cross removes its own card, so free it later */
            g_chips[i] = card;
        }
        g_chips_stale = 0;
    }
    if (g_attached_count == 0) return 0;

    double x = 48, y = bottom;
    for (int i = 0; i < g_attached_count; i++) {
        if (x + CARD_W > WIDTH - 16) {
            x = 48;
            y += CARD_H + CARD_GAP;
        }
        set_frame(g_chips[i], x, y, CARD_W, CARD_H);
        x += CARD_W + CARD_GAP;
    }
    return y - bottom + CARD_H + CARD_GAP;
}

static void on_hover(void *self, void *command, void *event) {
    set_bool(g_overlays[MSG(long)(self, SEL_("tag"))], "setHidden:", 0);
}

static void on_hover_end(void *self, void *command, void *event) {
    set_bool(g_overlays[MSG(long)(self, SEL_("tag"))], "setHidden:", 1);
}

static void on_card_cursor(void *self, void *command) {
    MSG(void, UiRect, void *)(self, SEL_("addCursorRect:cursor:"), (UiRect){0, 0, CARD_W, CARD_H},
                              get(CLS("NSCursor"), "pointingHandCursor"));
}

/* Shows a sent attachment in its own window */
static void on_open_attachment(void *self, void *command, void *sender) {
    long index = MSG(long)(sender, SEL_("tag"));
    if (index < 0 || index >= g_sent_count) return;
    const char *path = g_sent[index];

    void *image = image_mime(path)
        ? MSG(void *, void *)(get(CLS("NSImage"), "alloc"), SEL_("initWithContentsOfFile:"), string(path)) : NULL;
    char *text = image ? NULL : attachment_text(path);
    void *content = text ? string(text) : NULL; /* NULL when not UTF-8 */
    free(text);

    /* anything we cannot show goes to whichever app normally opens it */
    if (!image && !content) {
        MSG(signed char, void *)(get(CLS("NSWorkspace"), "sharedWorkspace"), SEL_("openFile:"), string(path));
        return;
    }

    void *window = MSG(void *, UiRect, unsigned long, unsigned long, signed char)(get(CLS("NSWindow"), "alloc"),
        SEL_("initWithContentRect:styleMask:backing:defer:"), (UiRect){0, 0, 640, 520}, 11, 2, 0);
    const char *name = file_name(path);
    int skip = 0; /* hide the snapshot prefix from the title */
    sscanf(name, "worker-%*d-sent%*d-%n", &skip);
    set_object(window, "setTitle:", string(name + skip));
    get(window, "center");

    void *view = make_view(image ? "NSImageView" : "NSScrollView", 0, 0, 640, 520);
    set_long(view, "setAutoresizingMask:", 18); /* fills the window as it resizes */
    if (image) {
        set_object(view, "setImage:", image);
        set_long(view, "setImageScaling:", 3);
        get(image, "release");
    } else {
        void *box = make_view("NSTextView", 0, 0, 640, 520);
        set_long(box, "setAutoresizingMask:", 2);
        set_bool(box, "setVerticallyResizable:", 1);
        set_bool(box, "setEditable:", 0);
        set_object(box, "setFont:", code_font());
        set_object(box, "setString:", content);
        set_bool(view, "setHasVerticalScroller:", 1);
        set_object(view, "setDocumentView:", box);
        get(box, "release");
    }
    set_object(window, "setContentView:", view);
    get(view, "release");
    set_object(window, "makeKeyAndOrderFront:", NULL);
}

static void clear_attachments(void) {
    for (int i = 0; i < g_attached_count; i++) free(g_attached[i]);
    g_attached_count = 0;
    g_chips_stale = 1;
}

static void on_remove(void *self, void *command, void *sender) {
    long index = MSG(long)(sender, SEL_("tag"));
    if (index < 0 || index >= g_attached_count) return;
    free(g_attached[index]);
    memmove(g_attached + index, g_attached + index + 1, (g_attached_count - index - 1) * sizeof(char *));
    g_attached_count--;
    g_chips_stale = 1;
    layout_input();
}

static void on_attach(void *self, void *command, void *sender) {
    void *panel = get(CLS("NSOpenPanel"), "openPanel");
    set_bool(panel, "setAllowsMultipleSelection:", 1);
    set_bool(panel, "setCanChooseDirectories:", 0);
    if (MSG(long)(panel, SEL_("runModal")) != 1) return;
    void *urls = get(panel, "URLs");
    for (long i = 0; i < MSG(long)(urls, SEL_("count")); i++) {
        void *path = get(MSG(void *, long)(urls, SEL_("objectAtIndex:"), i), "path");
        attach_path(MSG(const char *)(path, SEL_("UTF8String")));
    }
    layout_input();
}

static unsigned long on_drag_entered(void *self, void *command, void *info) { return 1; /* copy */ }

static signed char on_drop(void *self, void *command, void *info) {
    void *board = get(info, "draggingPasteboard");
    int before = g_attached_count;
    void *paths = MSG(void *, void *)(board, SEL_("propertyListForType:"), string("NSFilenamesPboardType"));
    for (long i = 0; paths && i < MSG(long)(paths, SEL_("count")); i++) {
        void *path = MSG(void *, long)(paths, SEL_("objectAtIndex:"), i);
        attach_path(MSG(const char *)(path, SEL_("UTF8String")));
    }
    if (!paths) {
        void *url = MSG(void *, void *)(board, SEL_("stringForType:"), string("public.file-url"));
        if (url) {
            void *parsed = MSG(void *, void *)(CLS("NSURL"), SEL_("URLWithString:"), url);
            if (parsed) attach_path(MSG(const char *)(get(parsed, "path"), SEL_("UTF8String")));
        }
    }
    /* some screenshot drags carry only the picture itself */
    if (g_attached_count == before) {
        void *data = MSG(void *, void *)(board, SEL_("dataForType:"), string("public.png"));
        if (!data) {
            void *tiff = MSG(void *, void *)(board, SEL_("dataForType:"), string("public.tiff"));
            if (tiff) {
                void *picture = MSG(void *, void *)(CLS("NSBitmapImageRep"), SEL_("imageRepWithData:"), tiff);
                if (picture) {
                    data = MSG(void *, unsigned long, void *)(picture, SEL_("representationUsingType:properties:"),
                                                              4, get(CLS("NSDictionary"), "dictionary"));
                }
            }
        }
        if (data) {
            char path[256];
            snprintf(path, sizeof(path), "/tmp/screenshot-%lld.png", now_ms());
            if (MSG(signed char, void *, signed char)(data, SEL_("writeToFile:atomically:"), string(path), 1)) {
                attach_path(path);
            }
        }
    }
    layout_input();
    return g_attached_count > before;
}

/* Stops the text box claiming file drags, so they reach the window */
static void on_input_drag_types(void *self, void *command) {
    set_object(self, "unregisterDraggedTypes", NULL);
}

/* Attaches files or a picture from the clipboard; returns 0 if it held neither */
static int attach_clipboard(void) {
    void *board = get(CLS("NSPasteboard"), "generalPasteboard");
    int before = g_attached_count;
    
    // Check for file URLs or file paths on pasteboard
    void *paths = MSG(void *, void *)(board, SEL_("propertyListForType:"), string("NSFilenamesPboardType"));
    for (long i = 0; paths && i < MSG(long)(paths, SEL_("count")); i++) {
        void *path = MSG(void *, long)(paths, SEL_("objectAtIndex:"), i);
        attach_path(MSG(const char *)(path, SEL_("UTF8String")));
    }
    if (!paths) {
        void *url = MSG(void *, void *)(board, SEL_("stringForType:"), string("public.file-url"));
        if (url) {
            void *parsed = MSG(void *, void *)(CLS("NSURL"), SEL_("URLWithString:"), url);
            if (parsed) attach_path(MSG(const char *)(get(parsed, "path"), SEL_("UTF8String")));
        }
    }
    
    /* copied text often carries a picture of itself too, which must paste as text */
    if (g_attached_count == before && !MSG(void *, void *)(board, SEL_("stringForType:"), string("public.utf8-plain-text"))) {
        void *data = MSG(void *, void *)(board, SEL_("dataForType:"), string("public.png"));
        if (!data) {
            void *tiff = MSG(void *, void *)(board, SEL_("dataForType:"), string("public.tiff"));
            if (tiff) {
                void *picture = MSG(void *, void *)(CLS("NSBitmapImageRep"), SEL_("imageRepWithData:"), tiff);
                if (picture) {
                    data = MSG(void *, unsigned long, void *)(picture, SEL_("representationUsingType:properties:"),
                                                              4, get(CLS("NSDictionary"), "dictionary"));
                }
            }
        }
        if (data) {
            char path[256];
            snprintf(path, sizeof(path), "/tmp/pasted-%lld.png", now_ms());
            if (MSG(signed char, void *, signed char)(data, SEL_("writeToFile:atomically:"), string(path), 1)) {
                attach_path(path);
            }
        }
    }

    return g_attached_count > before;
}

/* The Edit menu's Paste. NSTextView disables its own for a clipboard holding only a
   picture, so this is handled here and text is passed on as a normal paste. */
static void on_paste(void *self, void *command, void *sender) {
    void *window = get(g_app, "keyWindow");
    if (window && get(window, "firstResponder") == g_input && attach_clipboard()) {
        layout_input();
        return;
    }
    MSG(signed char, void *, void *, void *)(g_app, SEL_("sendAction:to:from:"), SEL_("paste:"), NULL, sender);
}

/* Grow the input up to four lines and give the rest of the window to the messages */
static void layout_input(void) {
    const char *text = MSG(const char *)(get(g_input, "string"), SEL_("UTF8String"));
    char sample[8192];
    size_t length = strlen(text);
    snprintf(sample, sizeof(sample), "%s%s", text, length == 0 || text[length - 1] == '\n' ? "x" : "");
    set_object(g_measure, "setStringValue:", string(sample));
    double height = text_size(g_measure, INPUT_TEXT_WIDTH - 6).h;
    if (height < 18) height = 18;
    if (height > 72) height = 72;
    double status_y = 12 + height + 14 + 7;
    double list_y = status_y + 23;
    double chips = show_chips(status_y - 3);
    status_y += chips;
    list_y += chips;
    g_list_height = HEIGHT - 36 - list_y;
    set_frame(g_input_box, 48, 12, INPUT_TEXT_WIDTH + 14, height + 14);
    set_frame(g_input_scroll, 7, 7, INPUT_TEXT_WIDTH, height);
    set_frame(g_spinner, 16, status_y, 16, 16);
    set_frame(g_status, 38, status_y, WIDTH - 54, 16);
    set_frame(g_scroll, 0, list_y, WIDTH, g_list_height);
    scroll_to_end();
}

static void update_key_dot(void) {
    Provider provider = provider_for_model(selected_model());
    char key[512];
    const char *tint = read_key_file(provider, key, sizeof(key)) ? "systemGreenColor"
                     : load_key(provider, key, sizeof(key)) ? "systemOrangeColor" : "systemRedColor";
    void *title = MSG(void *, void *)(get(CLS("NSMutableAttributedString"), "alloc"), SEL_("initWithString:"), string("\u25cf Keys"));
    typedef struct { unsigned long location, length; } Range;
    MSG(void, void *, void *, Range)(title, SEL_("addAttribute:value:range:"), string("NSColor"), color("labelColor"), (Range){0, 6});
    MSG(void, void *, void *, Range)(title, SEL_("addAttribute:value:range:"), string("NSColor"), color(tint), (Range){0, 1});
    set_object(g_keys, "setAttributedTitle:", title);
}

static int prompt_for_key(void) {
    Provider provider = provider_for_model(selected_model());
    char key[512] = "";
    read_key_file(provider, key, sizeof(key));
    void *alert = get(get(CLS("NSAlert"), "alloc"), "init");
    set_object(alert, "setMessageText:", string(provider == PROVIDER_GEMINI ? "Google Gemini API key" : "OpenRouter API key"));
    set_object(alert, "setInformativeText:", string(provider == PROVIDER_GEMINI ? "Saved to ~/.worker_key" : "Saved to ~/.openrouter_key"));
    MSG(void *, void *)(alert, SEL_("addButtonWithTitle:"), string("Save"));
    MSG(void *, void *)(alert, SEL_("addButtonWithTitle:"), string("Cancel"));
    void *field = make_view("NSTextField", 0, 0, 340, 24);
    set_object(field, "setStringValue:", string(key));
    set_object(alert, "setAccessoryView:", field);
    set_object(get(alert, "window"), "setInitialFirstResponder:", field);
    set_bool(g_app, "activateIgnoringOtherApps:", 1);
    if (MSG(long)(alert, SEL_("runModal")) != 1000) return 0;
    int saved = write_key(provider, utf8_of(field));
    if (!saved) set_status("Key not saved: it was empty or contained spaces.");
    update_key_dot();
    return saved;
}

static void set_running(int running) {
    g_is_running = running;
    set_object(g_send, "setTitle:", string(running ? "Stop" : "Send"));
    set_object(g_send, "setBezelColor:", running ? color("systemRedColor") : NULL);
    set_bool(g_popup, "setEnabled:", !running);
    set_bool(g_keys, "setEnabled:", !running);
    set_bool(g_reset, "setEnabled:", !running && !g_snapshot_problem[0]);
    set_object(g_spinner, running ? "startAnimation:" : "stopAnimation:", NULL);
}

typedef struct { long run; int code; char *line; } Event;

static char *g_spec = NULL; /* this turn's spec, used to label its snapshot */

/* Runs on the main queue for each line the request process prints */
static void handle_line(void *context) {
    Event event = *(Event *)context;
    free(context);
    char *line = event.line;
    if (!g_is_running || event.run != g_run_number) {
        free(line);
        return;
    }
    size_t length = strlen(line);
    if (g_in_prose) {
        /* keep blank lines and anything that merely looks like a marker */
        if (strcmp(line, "\x1e[/PROSE]") == 0) {
            g_in_prose = 0;
        } else if (g_prose.len < 32000) {
            buf_append(&g_prose, line, length);
            buf_append(&g_prose, "\n", 1);
        }
    } else if (strcmp(line, "\x1e[PROSE]") == 0) {
        g_in_prose = 1;
    } else if (strncmp(line, "[STATUS: ", 9) == 0 && length > 10) {
        line[length - 1] = '\0';
        set_status(line + 9);
    } else if (strncmp(line, "[SCOUT: ", 8) == 0 || strncmp(line, "[SPEC: ", 7) == 0) {
        if (length > 8) line[length - 1] = '\0';
        char note[800];
        int is_spec = line[2] == 'P';
        char *content = line + (is_spec ? 7 : 8);
        while (*content == '[' || *content == ' ') content++;
        size_t clen = strlen(content);
        while (clen > 0 && (content[clen - 1] == ']' || content[clen - 1] == '\r' || content[clen - 1] == '\n' || content[clen - 1] == ' ')) {
            content[--clen] = '\0';
        }
        if (is_spec) {
            free(g_spec);
            g_spec = strdup(content);
        }
        snprintf(note, sizeof(note), "%s%s", is_spec ? "" : "Scout Round 1: ", content);
        if (!is_spec || content[0] != '\0') add_message(note, 2);
    } else if (strncmp(line, "[MODEL: ", 8) == 0) {
        snprintf(g_used_model, sizeof(g_used_model), "%.*s", (int)strcspn(line + 8, "]"), line + 8);
    } else if (strncmp(line, "[USAGE: ", 8) == 0) {
        sscanf(line, "[USAGE: p=%d, c=%d", &g_turn_prompt, &g_turn_completion);
    } else if (strncmp(line, "[ERROR: ", 8) == 0 && length > 9) {
        snprintf(g_error, sizeof(g_error), "%.*s", (int)(length - 9), line + 8);
    } else if (length > 0 && strcmp(line, "[DONE]") != 0 && g_output.len < 4000) {
        buf_append(&g_output, line, length);
        buf_append(&g_output, "\n", 1);
    }
    free(line);
}

static char *g_history[HISTORY_TURNS]; /* oldest first */
static int g_history_count = 0;
static char *g_last_message = NULL;

/* Append at most limit bytes without cutting a UTF-8 character in half */
static void append_capped(Buffer *out, const char *text, size_t limit) {
    size_t length = strlen(text);
    if (length > limit) {
        length = limit;
        while (length > 0 && ((unsigned char)text[length] & 0xC0) == 0x80) length--;
    }
    buf_append(out, text, length);
}

/* Keep this turn, then hand the newest turns that fit to the next request process */
static void remember_turn(int code, int stopped) {
    if (!g_last_message) return;
    Buffer turn;
    buf_init(&turn, 4096);
    buf_append(&turn, "USER: ", 6);
    append_capped(&turn, g_last_message, 4000);
    buf_append(&turn, "\nASSISTANT: ", 12);
    if (stopped) {
        append_capped(&turn, "(cancelled before replying)", 100);
    } else if (code != 0) {
        append_capped(&turn, "(failed: no reply)", 100);
    } else {
        append_capped(&turn, g_prose.data, 6000);
        if (g_output.len) append_capped(&turn, g_output.data, 1500);
    }
    buf_append(&turn, "\n\n", 2);

    if (g_history_count == HISTORY_TURNS) {
        free(g_history[0]);
        memmove(g_history, g_history + 1, (HISTORY_TURNS - 1) * sizeof(char *));
        g_history_count--;
    }
    g_history[g_history_count++] = turn.data;

    size_t total = 0;
    int first = g_history_count;
    while (first > 0 && total + strlen(g_history[first - 1]) <= HISTORY_LIMIT) {
        total += strlen(g_history[--first]);
    }
    Buffer joined;
    buf_init(&joined, total + 1);
    for (int i = first; i < g_history_count; i++) buf_append(&joined, g_history[i], strlen(g_history[i]));
    setenv("WORKER_HISTORY", joined.data, 1);
    free(joined.data);
}

/* Return the window to its ready state and close the turn with a divider */
static void conclude_turn(int code, int stopped) {
    const char *problem = NULL;
    if (stopped) problem = "Cancelled";
    else if (code != 0) problem = g_error[0] ? g_error : "Request process failed";
    else if (strstr(g_output.data, "[PATCH ERROR]")) problem = "Patch did not apply";
    else if (strstr(g_output.data, "[TRUNCATED]")) problem = "Cut off at the output limit";
    set_running(0);
    remember_turn(code, stopped);
    snapshot_turn(g_turn, g_last_message ? g_last_message : "");
    /* a failed request gets only the divider; a finished one also shows what it did */
    if (!stopped && code == 0) {
        if (g_prose.len) add_message(g_prose.data, 3);
        if (g_output.len) add_message(g_output.data, 0);
    }

    char in[32], out[32], total[32], session[32], text[512];
    long turn_total = (long)g_turn_prompt + g_turn_completion;
    g_session_tokens += turn_total;
    grouped(g_turn_prompt, in, sizeof(in));
    grouped(g_turn_completion, out, sizeof(out));
    grouped(turn_total, total, sizeof(total));
    const char *slash = strchr(g_used_model, '/');
    if (problem) {
        snprintf(text, sizeof(text), "\u2500\u2500 Turn %d \u2022 %s%s (%s in \u2022 %s out) \u2500\u2500",
                 g_turn, stopped ? "" : "Failed: ", problem, in, out);
    } else {
        snprintf(text, sizeof(text), "\u2500\u2500 Turn %d \u2022 %s \u2022 %s in \u2022 %s out (%s total) \u2500\u2500",
                 g_turn, slash ? slash + 1 : g_used_model, in, out, total);
    }
    add_divider(text, !problem ? "secondaryLabelColor" : stopped ? "systemOrangeColor" : "systemRedColor");

    snprintf(text, sizeof(text), "%s in %llds \u00b7 Session: %s tokens",
             stopped ? "\u23f9 Stopped" : problem ? "\u26a0\ufe0f Problems" : "\u2705 Done",
             (now_ms() - g_started_ms) / 1000, grouped(g_session_tokens, session, sizeof(session)));
    set_status(text);
    if (!stopped) {
        void *sound = MSG(void *, void *)(CLS("NSSound"), SEL_("soundNamed:"), string(problem ? "Basso" : "Glass"));
        get(sound, "play");
    }
}

/* Runs on the main queue once a request process has exited */
static void handle_finish(void *context) {
    Event event = *(Event *)context;
    free(context);
    if (!g_is_running || event.run != g_run_number) return;
    g_child = 0;
    conclude_turn(event.code, 0);
}

static void post_event(long run, int code, char *line, void (*handler)(void *)) {
    Event *event = malloc(sizeof(Event));
    *event = (Event){run, code, line};
    dispatch_async_f(dispatch_get_main_queue(), event, handler);
}

/* Background thread: forward output lines, then report the exit code */
typedef struct { int fd; pid_t child; long run; } Reader;

static void *read_output(void *context) {
    Reader reader = *(Reader *)context;
    free(context);
    FILE *stream = fdopen(reader.fd, "r");
    char *line = NULL;
    size_t capacity = 0;
    while (stream && getline(&line, &capacity, stream) > 0) {
        line[strcspn(line, "\r\n")] = '\0';
        post_event(reader.run, 0, strdup(line), handle_line);
    }
    free(line);
    if (stream) fclose(stream);
    int status = 0;
    waitpid(reader.child, &status, 0);
    post_event(reader.run, WIFEXITED(status) ? WEXITSTATUS(status) : 130, NULL, handle_finish);
    return NULL;
}

static int start_request(const char *model, const char *text) {
    int fds[2];
    if (pipe(fds) != 0) return 0;
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, fds[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, fds[0]);
    posix_spawn_file_actions_addclose(&actions, fds[1]);
    char *arguments[] = {(char *)g_exe_path, "--model", (char *)model, (char *)text, NULL};
    pid_t child;
    int error = posix_spawn(&child, g_exe_path, &actions, NULL, arguments, environ);
    posix_spawn_file_actions_destroy(&actions);
    close(fds[1]);
    if (error != 0) {
        close(fds[0]);
        return 0;
    }
    g_child = child;
    g_run_number++;
    Reader *reader = malloc(sizeof(Reader));
    *reader = (Reader){fds[0], child, g_run_number};
    pthread_t thread;
    pthread_create(&thread, NULL, read_output, reader);
    pthread_detach(thread);
    return 1;
}

/* If a stopped request has not exited shortly after, end it outright */
static void force_stop(void *context) {
    pid_t child = (pid_t)(long)context;
    /* 0 means still running and not yet collected by its reader thread */
    if (waitpid(child, NULL, WNOHANG) == 0) kill(child, SIGKILL);
}

static void send_or_stop(void) {
    if (g_is_running) {
        /* Ask the request to quit, and end the turn now without waiting for it */
        if (g_child > 0) {
            kill(g_child, SIGTERM);
            dispatch_after_f(dispatch_time(DISPATCH_TIME_NOW, 1500000000LL), dispatch_get_main_queue(),
                             (void *)(long)g_child, force_stop);
            g_child = 0;
        }
        conclude_turn(130, 1);
        return;
    }
    char *text = trim_whitespace_copy(MSG(const char *)(get(g_input, "string"), SEL_("UTF8String")));
    const char *model = selected_model();
    char key[512];
    if (!*text && g_attached_count) {
        free(text);
        text = strdup("Describe the attached files.");
    }
    if (*text && (load_key(provider_for_model(model), key, sizeof(key)) || prompt_for_key())) {
        Buffer shown, paths;
        buf_init(&shown, strlen(text) + 256);
        buf_init(&paths, 1024);
        buf_append(&shown, text, strlen(text));
        for (int i = 0; i < g_attached_count; i++) {
            const char *name = file_name(g_attached[i]);
            buf_append(&shown, "\n\U0001F4CE ", strlen("\n\U0001F4CE "));
            buf_append(&shown, name, strlen(name));
            buf_append(&paths, g_attached[i], strlen(g_attached[i]));
            buf_append(&paths, "\n", 1);
        }
        if (g_attached_count) setenv("WORKER_ATTACHMENTS", paths.data, 1);
        else unsetenv("WORKER_ATTACHMENTS");
        add_message(shown.data, 1);
        free(g_last_message);
        g_last_message = strdup(shown.data);
        free(shown.data);
        free(paths.data);
        clear_attachments();
        set_object(g_input, "setString:", string(""));
        layout_input();
        g_output.len = 0;
        g_output.data[0] = '\0';
        g_turn++;
        free(g_spec);
        g_spec = NULL;
        g_turn_prompt = g_turn_completion = 0;
        g_error[0] = '\0';
        g_prose.len = 0;
        g_prose.data[0] = '\0';
        g_in_prose = 0;
        snprintf(g_used_model, sizeof(g_used_model), "%s", model);
        g_started_ms = now_ms();
        set_running(1);
        set_status("Starting...");
        g_before_turn = folder_fingerprint();
        if (!start_request(model, text)) {
            snprintf(g_error, sizeof(g_error), "Could not start the request");
            conclude_turn(1, 0);
        }
    }
    free(text);
}

static void on_send(void *self, void *command, void *sender) { send_or_stop(); }
static void on_keys(void *self, void *command, void *sender) { prompt_for_key(); }
static char g_folder_path[1024];
static void on_open_folder(void *self, void *command, void *sender) {
    /* no shell involved, so spaces and quotes in the path need no escaping */
    void *workspace = get(CLS("NSWorkspace"), "sharedWorkspace");
    MSG(signed char, void *, void *)(workspace, SEL_("selectFile:inFileViewerRootedAtPath:"),
                                     NULL, string(g_folder_path));
}
static void on_model(void *self, void *command, void *sender) { update_key_dot(); }
static void on_text(void *self, void *command, void *note) { layout_input(); }
/* ---- Reset: put the folder back to how it was when the window opened ---- */

#define SNAPSHOT_FILES 5000
#define SNAPSHOT_BYTES (200LL * 1024 * 1024)

static int g_snapshot_files;
static long long g_snapshot_bytes;

/* Creates every folder above path, refusing to pass through a link */
static int make_parents(const char *path) {
    char part[2048];
    snprintf(part, sizeof(part), "%s", path);
    for (char *p = part + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        struct stat st;
        if (lstat(part, &st) != 0) {
            if (mkdir(part, 0700) != 0) return 0;
        } else if (!S_ISDIR(st.st_mode) && part[0] != '/') {
            return 0;
        }
        *p = '/';
    }
    return 1;
}

static int same_file(const char *a, const char *b) {
    struct stat first, second;
    if (lstat(a, &first) != 0 || lstat(b, &second) != 0) return 0;
    if (!S_ISREG(first.st_mode) || !S_ISREG(second.st_mode) || first.st_size != second.st_size) return 0;
    FILE *x = fopen(a, "rb"), *y = fopen(b, "rb");
    int same = x && y;
    char left[8192], right[8192];
    size_t n;
    while (same && (n = fread(left, 1, sizeof(left), x)) > 0) {
        same = fread(right, 1, n, y) == n && memcmp(left, right, n) == 0;
    }
    if (x) fclose(x);
    if (y) fclose(y);
    return same;
}

/* Copies beside the target and renames over it, so a running program is replaced safely */
static int place_copy(const char *from, const char *to, mode_t mode) {
    char temporary[2100];
    snprintf(temporary, sizeof(temporary), "%s.resetting", to);
    FILE *in = fopen(from, "rb");
    if (!in) return 0;
    FILE *out = fopen(temporary, "wb");
    int ok = out != NULL;
    char chunk[8192];
    size_t n;
    while (ok && (n = fread(chunk, 1, sizeof(chunk), in)) > 0) ok = fwrite(chunk, 1, n, out) == n;
    if (ferror(in)) ok = 0;
    fclose(in);
    if (out && fclose(out) != 0) ok = 0;
    if (ok) ok = chmod(temporary, mode & 0777) == 0 && rename(temporary, to) == 0;
    if (!ok) remove(temporary);
    return ok;
}

typedef int (*Visit)(const char *relative, const struct stat *st, void *context);

/* Visits files and folders under root, parents first. Links, .git and .DS_Store are left alone. */
static int walk(const char *root, const char *relative, Visit visit, void *context) {
    char directory[2048];
    snprintf(directory, sizeof(directory), "%s%s%s", root, *relative ? "/" : "", relative);
    DIR *dir = opendir(directory);
    if (!dir) return 0;
    int ok = 1;
    struct dirent *entry;
    while (ok && (entry = readdir(dir))) {
        const char *name = entry->d_name;
        if (!strcmp(name, ".") || !strcmp(name, "..") || !strcmp(name, ".git") || !strcmp(name, ".DS_Store")) continue;
        char child[2048], full[2048];
        snprintf(child, sizeof(child), "%s%s%s", relative, *relative ? "/" : "", name);
        snprintf(full, sizeof(full), "%s/%s", root, child);
        struct stat st;
        if (lstat(full, &st) != 0) ok = 0;
        else if (S_ISDIR(st.st_mode)) ok = visit(child, &st, context) && walk(root, child, visit, context);
        else if (S_ISREG(st.st_mode)) ok = visit(child, &st, context);
    }
    closedir(dir);
    return ok;
}

static int save_entry(const char *relative, const struct stat *st, void *context) {
    char copy[2048];
    snprintf(copy, sizeof(copy), "%s/%s", g_snapshot, relative);
    if (S_ISDIR(st->st_mode)) return mkdir(copy, 0700) == 0;
    g_snapshot_files++;
    g_snapshot_bytes += st->st_size;
    if (g_snapshot_files > SNAPSHOT_FILES || g_snapshot_bytes > SNAPSHOT_BYTES) return 0;
    return place_copy(relative, copy, st->st_mode);
}

static int remove_tree_entry(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        DIR *dir = opendir(path);
        struct dirent *entry;
        while (dir && (entry = readdir(dir))) {
            if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
            char child[2048];
            snprintf(child, sizeof(child), "%s/%s", path, entry->d_name);
            remove_tree_entry(child);
        }
        if (dir) closedir(dir);
    }
    return remove(path) == 0;
}

static void discard_snapshot(void) {
    if (g_snapshot[0]) remove_tree_entry(g_snapshot);
    g_snapshot[0] = '\0';
}

/* The working directory is the folder being snapshotted */
static void take_snapshot(void) {
    char folder[1024];
    const char *home = getenv("HOME");
    if (!getcwd(folder, sizeof(folder)) || !strcmp(folder, "/") || (home && !strcmp(folder, home))) {
        snprintf(g_snapshot_problem, sizeof(g_snapshot_problem), "Reset is off for your home folder and the disk root");
        return;
    }
    snprintf(g_snapshot, sizeof(g_snapshot), "/tmp/coworker-snapshot-XXXXXX");
    if (!mkdtemp(g_snapshot)) {
        g_snapshot[0] = '\0';
        snprintf(g_snapshot_problem, sizeof(g_snapshot_problem), "Reset is off: could not create the snapshot");
        return;
    }
    if (!walk(".", "", save_entry, NULL)) {
        /* a partial snapshot would make a reset delete files it never saved */
        discard_snapshot();
        snprintf(g_snapshot_problem, sizeof(g_snapshot_problem),
                 "Reset is off: the folder is over 200 MB or 5,000 files, or something in it is unreadable");
    }
}

typedef struct { int apply; int changed; int failed; char backup[1200]; } Reset;

/* First pass, over the folder as it is now: keep a copy of anything about to change */
static int clear_entry(const char *relative, const struct stat *st, void *context) {
    Reset *reset = context;
    if (S_ISDIR(st->st_mode)) return 1;
    char saved[2048];
    snprintf(saved, sizeof(saved), "%s/%s", g_snapshot, relative);
    struct stat old;
    int existed = lstat(saved, &old) == 0 && S_ISREG(old.st_mode);
    if (existed && same_file(relative, saved)) return 1;
    if (!existed) reset->changed++;
    if (!reset->apply) return 1;
    char backup[3300];
    snprintf(backup, sizeof(backup), "%s/%s", reset->backup, relative);
    if (!make_parents(backup) || !place_copy(relative, backup, st->st_mode)) reset->failed++;
    else if (!existed && remove(relative) != 0) reset->failed++;
    return 1;
}

/* Removes folders made since the snapshot, once they are empty */
static void prune_folders(const char *relative) {
    DIR *dir = opendir(*relative ? relative : ".");
    if (!dir) return;
    struct dirent *entry;
    while ((entry = readdir(dir))) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..") || !strcmp(entry->d_name, ".git")) continue;
        char child[2048], saved[2200];
        snprintf(child, sizeof(child), "%s%s%s", relative, *relative ? "/" : "", entry->d_name);
        struct stat st, old;
        if (lstat(child, &st) != 0 || !S_ISDIR(st.st_mode)) continue;
        prune_folders(child);
        snprintf(saved, sizeof(saved), "%s/%s", g_snapshot, child);
        if (lstat(saved, &old) != 0) rmdir(child);
    }
    closedir(dir);
}

/* Second pass, over the snapshot: put back whatever differs or is missing */
static int restore_entry(const char *relative, const struct stat *st, void *context) {
    Reset *reset = context;
    struct stat now;
    int present = lstat(relative, &now) == 0;
    if (S_ISDIR(st->st_mode)) {
        if (!reset->apply) return 1;
        if (present && !S_ISDIR(now.st_mode)) reset->failed++;
        else if (!present && mkdir(relative, st->st_mode & 0777) != 0) reset->failed++;
        return 1;
    }
    char saved[2048];
    snprintf(saved, sizeof(saved), "%s/%s", g_snapshot, relative);
    if (present && same_file(relative, saved)) return 1;
    reset->changed++;
    if (reset->apply && (!make_parents(relative) || !place_copy(saved, relative, st->st_mode))) reset->failed++;
    return 1;
}

/* With apply unset this only counts what would change */
static void run_reset(Reset *reset) {
    reset->changed = reset->failed = 0;
    if (!walk(".", "", clear_entry, reset)) reset->failed++;
    /* nothing is overwritten unless every current file was backed up */
    if (reset->apply && reset->failed) return;
    if (reset->apply) prune_folders("");
    if (!walk(g_snapshot, "", restore_entry, reset)) reset->failed++;
}

/* ---- Snapshot list: index 0 is the folder as the window found it ---- */

#define MAX_SNAPSHOTS 100

typedef struct { char directory[128]; char *label; } Snapshot; /* label holds the whole prompt */
static Snapshot g_snapshots[MAX_SNAPSHOTS];
static int g_snapshot_count = 0;

/* Copies the folder and adds it to the list */
static int add_snapshot(const char *title) {
    g_snapshot_files = 0;
    g_snapshot_bytes = 0;
    g_snapshot_problem[0] = '\0';
    take_snapshot();
    if (!g_snapshot[0]) return 0;
    if (g_snapshot_count == MAX_SNAPSHOTS) {
        /* the opening state is always kept, so the next oldest goes */
        char newest[128];
        snprintf(newest, sizeof(newest), "%s", g_snapshot);
        snprintf(g_snapshot, sizeof(g_snapshot), "%s", g_snapshots[1].directory);
        discard_snapshot();
        free(g_snapshots[1].label);
        memmove(g_snapshots + 1, g_snapshots + 2, (MAX_SNAPSHOTS - 2) * sizeof(Snapshot));
        g_snapshot_count--;
        snprintf(g_snapshot, sizeof(g_snapshot), "%s", newest);
    }
    Snapshot *entry = &g_snapshots[g_snapshot_count++];
    snprintf(entry->directory, sizeof(entry->directory), "%s", g_snapshot);
    char clock[16];
    time_t now = time(NULL);
    strftime(clock, sizeof(clock), "%H:%M", localtime(&now));
    size_t size = strlen(clock) + strlen(title) + 3;
    entry->label = malloc(size);
    snprintf(entry->label, size, "%s  %s", clock, title);
    return 1;
}

static void discard_from(int index) {
    while (g_snapshot_count > index) {
        snprintf(g_snapshot, sizeof(g_snapshot), "%s", g_snapshots[--g_snapshot_count].directory);
        discard_snapshot();
        free(g_snapshots[g_snapshot_count].label);
    }
}

static int mix_entry(const char *relative, const struct stat *st, void *context) {
    unsigned long long *total = context, hash = 1469598103934665603ULL;
    for (const char *p = relative; *p; p++) hash = (hash ^ (unsigned char)*p) * 1099511628211ULL;
    hash = (hash ^ st->st_mode) * 1099511628211ULL;
    if (S_ISREG(st->st_mode)) {
        hash = (hash ^ (unsigned long long)st->st_size) * 1099511628211ULL;
        hash = (hash ^ (unsigned long long)st->st_mtime) * 1099511628211ULL;
        hash = (hash ^ (unsigned long long)st->st_ino) * 1099511628211ULL;
    }
    *total += hash; /* a sum, so the order files are listed in does not matter */
    return 1;
}

/* Changes whenever a file or folder is added, removed or written */
static unsigned long long folder_fingerprint(void) {
    unsigned long long total = 0;
    if (g_snapshot_count) walk(".", "", mix_entry, &total);
    return total;
}

/* Called as a turn ends */
static void snapshot_turn(int turn, const char *prompt) {
    if (!g_snapshot_count || folder_fingerprint() == g_before_turn) return;
    /* the spec if there is one, otherwise the prompt without its attachment lines */
    const char *summary = g_spec && *g_spec ? g_spec : prompt;
    const char *clip = strstr(summary, "\n\U0001F4CE ");
    int length = (int)(clip ? (size_t)(clip - summary) : strlen(summary));
    size_t size = length + 32;
    char *title = malloc(size);
    snprintf(title, size, "#%d: %.*s", turn, length, summary);
    if (!add_snapshot(title)) add_message("Snapshot skipped: the folder is now too large or unreadable.", 2);
    free(title);
}

/* Confirms, restores, then forgets everything newer */
static void return_to_snapshot(int index) {
    /* one short line of the label, never splitting a character */
    char name[100];
    const char *label = g_snapshots[index].label;
    size_t whole = strcspn(label, "\n"), length = whole < 80 ? whole : 80;
    while (length && ((unsigned char)label[length] & 0xC0) == 0x80) length--;
    snprintf(name, sizeof(name), "%.*s%s", (int)length, label, label[length] ? "\u2026" : "");
    snprintf(g_snapshot, sizeof(g_snapshot), "%s", g_snapshots[index].directory);
    Reset reset = {0};
    run_reset(&reset);
    const char *home = getenv("HOME");
    snprintf(reset.backup, sizeof(reset.backup), "%s/.coworker_reset_backups/%lld", home ? home : "/tmp", now_ms());

    char message[1800];
    snprintf(message, sizeof(message),
             "%s\n\n%d file%s will be restored or removed, including any changes you made yourself, "
             "and %d newer snapshot%s will be deleted. Changed files are saved first in %s",
             name, reset.changed, reset.changed == 1 ? "" : "s",
             g_snapshot_count - index - 1, g_snapshot_count - index - 2 == 0 ? "" : "s", reset.backup);
    void *alert = get(get(CLS("NSAlert"), "alloc"), "init");
    set_object(alert, "setMessageText:", string("Return to this snapshot?"));
    set_object(alert, "setInformativeText:", string(message));
    set_object(alert, "addButtonWithTitle:", string("Cancel")); /* first, so Return cancels */
    set_object(alert, "addButtonWithTitle:", string("Return"));
    long choice = MSG(long)(alert, SEL_("runModal"));
    get(alert, "release");
    if (choice != 1001) return;

    reset.apply = 1;
    run_reset(&reset);
    if (reset.failed) {
        snprintf(message, sizeof(message), "Restore was incomplete, so no snapshots were removed. Backups are in %s", reset.backup);
    } else {
        discard_from(index + 1);
        snprintf(message, sizeof(message), "Returned to \"%s\". Replaced files are in %s", name, reset.backup);
    }
    add_message(message, 2);
}

static void on_pick_snapshot(void *self, void *command, void *sender) {
    set_long(g_app, "stopModalWithCode:", 2000 + MSG(long)(sender, SEL_("tag")));
}

#define LIST_WIDTH 360.0
#define ROW_TEXT_WIDTH (LIST_WIDTH - 24)

typedef struct { void *box, *label, *cover, *more; int expanded; } Row;
static Row g_rows[MAX_SNAPSHOTS];
static void *g_row_list;

/* Stacks the rows; a long one shows two lines until expanded */
static double layout_rows(void) {
    void *sample = make_label("x\nx", 13);
    double two_lines = text_size(sample, ROW_TEXT_WIDTH).h;
    double y = 0;
    for (int i = 0; i < g_snapshot_count; i++) {
        Row *row = &g_rows[i];
        set_long(row->label, "setMaximumNumberOfLines:", 0);
        double full = text_size(row->label, ROW_TEXT_WIDTH).h;
        int is_long = full > two_lines + 1;
        double text = is_long && !row->expanded ? two_lines : full;
        if (is_long && !row->expanded) set_long(row->label, "setMaximumNumberOfLines:", 2);
        double height = text + 14;
        set_frame(row->box, 0, y, LIST_WIDTH, height);
        set_frame(row->label, 12, 7, ROW_TEXT_WIDTH, text);
        set_frame(row->cover, 0, 0, LIST_WIDTH, height);
        set_bool(row->more, "setHidden:", !is_long);
        set_object(row->more, "setTitle:", string(row->expanded ? "less" : "more\u2026"));
        y += height;
        if (is_long) {
            set_frame(row->more, 0, y + 2, LIST_WIDTH, 24);
            y += 26;
        }
        y += 6;
    }
    set_frame(g_row_list, 0, 0, LIST_WIDTH, y);
    return y;
}

static void on_more_snapshot(void *self, void *command, void *sender) {
    long index = MSG(long)(sender, SEL_("tag"));
    g_rows[index].expanded = !g_rows[index].expanded;
    layout_rows();
}

/* The list, oldest first; picking a row asks before returning to it */
static void on_snapshots(void *self, void *command, void *sender) {
    if (g_is_running || !g_snapshot_count) return;
    g_row_list = make_view("FlippedView", 0, 0, LIST_WIDTH, 100);
    for (int i = 0; i < g_snapshot_count; i++) {
        Row *row = &g_rows[i];
        row->expanded = 0;
        row->box = make_box(0, 0, LIST_WIDTH, 40, color("unemphasizedSelectedContentBackgroundColor"), 0);

        /* our own label, so every row's text starts at the same place */
        row->label = make_label(g_snapshots[i].label, 13);
        set_bool(row->label, "setSelectable:", 0);
        set_bool(get(row->label, "cell"), "setTruncatesLastVisibleLine:", 1);
        set_object(get(row->box, "contentView"), "addSubview:", row->label);

        row->cover = make_button("", g_controller, "pickSnapshot:", 0, 0, LIST_WIDTH, 40);
        set_bool(row->cover, "setTransparent:", 1);
        set_long(row->cover, "setTag:", i);
        set_object(get(row->box, "contentView"), "addSubview:", row->cover);
        get(row->cover, "release");

        row->more = make_button("more\u2026", g_controller, "moreSnapshot:", 0, 0, LIST_WIDTH, 24);
        set_long(row->more, "setTag:", i);
        set_object(g_row_list, "addSubview:", row->box);
        set_object(g_row_list, "addSubview:", row->more);
        get(row->box, "release");
        get(row->more, "release");
    }
    /* leave room for expanding, up to a limit, then scroll */
    for (int i = 0; i < g_snapshot_count; i++) g_rows[i].expanded = 1;
    double tallest = layout_rows();
    for (int i = 0; i < g_snapshot_count; i++) g_rows[i].expanded = 0;
    layout_rows();
    double visible = tallest < 320 ? tallest : 320;

    void *scroll = make_view("NSScrollView", 0, 0, LIST_WIDTH, visible);
    set_bool(scroll, "setHasVerticalScroller:", 1);
    set_bool(scroll, "setDrawsBackground:", 0);
    set_object(scroll, "setDocumentView:", g_row_list);
    get(g_row_list, "release");

    void *alert = get(get(CLS("NSAlert"), "alloc"), "init");
    set_object(alert, "setMessageText:", string("Snapshots"));
    set_object(alert, "setInformativeText:", string("Choose a point to return to."));
    set_object(alert, "setAccessoryView:", scroll);
    set_object(alert, "addButtonWithTitle:", string("Close"));
    long choice = MSG(long)(alert, SEL_("runModal"));
    get(alert, "release");
    get(scroll, "release");
    if (choice >= 2000 && choice < 2000 + g_snapshot_count) return_to_snapshot((int)(choice - 2000));
}

static void on_close(void *self, void *command, void *note) {
    if (g_child > 0) kill(g_child, SIGTERM);
    discard_from(0);
    set_object(g_app, "terminate:", NULL);
}
static signed char on_command(void *self, void *command, void *view, void *action) {
    if (action != SEL_("insertNewline:")) return 0;
    /* Shift+Return adds a line, Return sends */
    if (MSG(unsigned long)(get(g_app, "currentEvent"), SEL_("modifierFlags")) & (1UL << 17)) {
        set_object(view, "insertNewlineIgnoringFieldEditor:", NULL);
    } else if (!g_is_running) {
        send_or_stop();
    }
    return 1;
}
static signed char on_flipped(void *self, void *command) { return 1; }

static int load_cocoa(void) {
    void *objc = dlopen("/usr/lib/libobjc.A.dylib", RTLD_NOW | RTLD_GLOBAL);
    if (!objc || !dlopen("/System/Library/Frameworks/Cocoa.framework/Cocoa", RTLD_NOW | RTLD_GLOBAL)) return 0;
    *(void **)&get_class = dlsym(objc, "objc_getClass");
    *(void **)&get_selector = dlsym(objc, "sel_registerName");
    *(void **)&new_class = dlsym(objc, "objc_allocateClassPair");
    *(void **)&add_method = dlsym(objc, "class_addMethod");
    *(void **)&register_class = dlsym(objc, "objc_registerClassPair");
    *(void **)&set_object_class = dlsym(objc, "object_setClass");
    msg_send = dlsym(objc, "objc_msgSend");
    return get_class && get_selector && new_class && add_method && register_class && set_object_class && msg_send;
}

static int run_native_window(const char *exe_path, const char *folder) {
    if (!load_cocoa()) {
        fprintf(stderr, "Could not load Cocoa\n");
        return 1;
    }
    g_exe_path = exe_path;
    buf_init(&g_output, 8192);
    buf_init(&g_prose, 8192);
    g_app = get(CLS("NSApplication"), "sharedApplication");
    set_long(g_app, "setActivationPolicy:", 1);

    /* AppKit reads this delay (in milliseconds) before showing a tooltip */
    MSG(void, long, void *)(get(CLS("NSUserDefaults"), "standardUserDefaults"),
                            SEL_("setInteger:forKey:"), 1, string("NSInitialToolTipDelay"));

    void *flipped = new_class(CLS("NSView"), "FlippedView", 0);
    add_method(flipped, SEL_("isFlipped"), (void (*)(void))on_flipped, "c@:");
    register_class(flipped);
    void *link = new_class(CLS("NSButton"), "LinkButton", 0);
    add_method(link, SEL_("resetCursorRects"), (void (*)(void))on_link_cursor, "v@:");
    register_class(link);
    void *button_class = new_class(CLS("NSButton"), "PointerButton", 0);
    add_method(button_class, SEL_("resetCursorRects"), (void (*)(void))on_link_cursor, "v@:");
    register_class(button_class);
    void *card_class = new_class(CLS("NSButton"), "CardButton", 0);
    add_method(card_class, SEL_("resetCursorRects"), (void (*)(void))on_card_cursor, "v@:");
    register_class(card_class);
    void *hover = new_class(CLS("CardButton"), "HoverButton", 0);
    add_method(hover, SEL_("mouseEntered:"), (void (*)(void))on_hover, "v@:@");
    add_method(hover, SEL_("mouseExited:"), (void (*)(void))on_hover_end, "v@:@");
    register_class(hover);
    void *drop = new_class(CLS("NSView"), "DropView", 0);
    add_method(drop, SEL_("draggingEntered:"), (void (*)(void))on_drag_entered, "Q@:@");
    add_method(drop, SEL_("performDragOperation:"), (void (*)(void))on_drop, "c@:@");
    register_class(drop);
    void *text_box = new_class(CLS("NSTextView"), "PromptTextView", 0);
    add_method(text_box, SEL_("updateDragTypeRegistration"), (void (*)(void))on_input_drag_types, "v@:");

    register_class(text_box);
    void *type = new_class(CLS("NSObject"), "ChatController", 0);
    add_method(type, SEL_("attach:"), (void (*)(void))on_attach, "v@:@");
    add_method(type, SEL_("pasteInput:"), (void (*)(void))on_paste, "v@:@");
    /* keeps Paste working inside the API key dialog */
    add_method(type, SEL_("worksWhenModal"), (void (*)(void))on_flipped, "c@:");
    add_method(type, SEL_("removeAttachment:"), (void (*)(void))on_remove, "v@:@");
    add_method(type, SEL_("openAttachment:"), (void (*)(void))on_open_attachment, "v@:@");
    add_method(type, SEL_("send:"), (void (*)(void))on_send, "v@:@");
    add_method(type, SEL_("showKeys:"), (void (*)(void))on_keys, "v@:@");
    add_method(type, SEL_("openFolder:"), (void (*)(void))on_open_folder, "v@:@");
    add_method(type, SEL_("showSnapshots:"), (void (*)(void))on_snapshots, "v@:@");
    add_method(type, SEL_("pickSnapshot:"), (void (*)(void))on_pick_snapshot, "v@:@");
    add_method(type, SEL_("moreSnapshot:"), (void (*)(void))on_more_snapshot, "v@:@");
    add_method(type, SEL_("modelChanged:"), (void (*)(void))on_model, "v@:@");
    add_method(type, SEL_("textDidChange:"), (void (*)(void))on_text, "v@:@");
    add_method(type, SEL_("windowWillClose:"), (void (*)(void))on_close, "v@:@");
    add_method(type, SEL_("textView:doCommandBySelector:"), (void (*)(void))on_command, "c@:@:");
    register_class(type);
    g_controller = get(get(CLS("ChatController"), "alloc"), "init");

    /* Edit menu, so copy and paste shortcuts work */
    static const char *ITEMS[][3] = {{"Undo", "undo:", "z"}, {"Cut", "cut:", "x"}, {"Copy", "copy:", "c"},
        {"Paste", "pasteInput:", "v"}, {"Select All", "selectAll:", "a"}, {"Close", "performClose:", "w"}, {"Quit", "terminate:", "q"}};
    void *bar = get(get(CLS("NSMenu"), "alloc"), "init");
    void *holder = get(get(CLS("NSMenuItem"), "alloc"), "init");
    void *edit = MSG(void *, void *)(get(CLS("NSMenu"), "alloc"), SEL_("initWithTitle:"), string("Edit"));
    for (int i = 0; i < 7; i++) {
        void *item = MSG(void *, void *, void *, void *)(edit, SEL_("addItemWithTitle:action:keyEquivalent:"),
                                                         string(ITEMS[i][0]), SEL_(ITEMS[i][1]), string(ITEMS[i][2]));
        if (strcmp(ITEMS[i][1], "pasteInput:") == 0) set_object(item, "setTarget:", g_controller);
    }
    set_object(holder, "setSubmenu:", edit);
    set_object(bar, "addItem:", holder);
    set_object(g_app, "setMainMenu:", bar);

    void *window = MSG(void *, UiRect, unsigned long, unsigned long, signed char)(get(CLS("NSWindow"), "alloc"),
        SEL_("initWithContentRect:styleMask:backing:defer:"), (UiRect){0, 0, WIDTH, HEIGHT}, 7, 2, 0);
    set_object(window, "setTitle:", string("Worker"));
    set_object(window, "setDelegate:", g_controller);
    get(window, "center");
    void *content = make_view("DropView", 0, 0, WIDTH, HEIGHT);
    set_object(window, "setContentView:", content);
    g_content = content;
    void *types[] = {string("NSFilenamesPboardType"), string("public.file-url"),
                     string("public.png"), string("public.tiff")};
    set_object(content, "registerForDraggedTypes:",
               MSG(void *, void **, unsigned long)(CLS("NSArray"), SEL_("arrayWithObjects:count:"), types, 4));
    void *attach_btn = make_button("+", g_controller, "attach:", 10, 12, 32, 32);
    set_object_class(attach_btn, CLS("PointerButton"));
    set_object(content, "addSubview:", attach_btn);

    void *header = make_label("Working in ", 12);
    set_object(header, "setTextColor:", color("secondaryLabelColor"));
    double label_width = text_size(header, WIDTH).w;
    set_frame(header, 16, HEIGHT - 28, label_width, 18);

    if (!getcwd(g_folder_path, sizeof(g_folder_path))) g_folder_path[0] = '\0';
    /* The blue word is a label like the one before it, so both share a baseline.
       Each label pads its text by 2pt per side, so overlap them by 4pt. */
    void *folder_label = make_label(folder, 12);
    set_object(folder_label, "setTextColor:", color("systemBlueColor"));
    set_long(get(folder_label, "cell"), "setLineBreakMode:", 5); /* shorten long names in the middle */
    set_bool(folder_label, "setUsesSingleLineMode:", 1);
    set_bool(folder_label, "setSelectable:", 0); /* selectable text shows the text cursor */
    double folder_x = 16 + label_width - 4;
    double folder_width = text_size(folder_label, WIDTH).w;
    double room = WIDTH - 98 - folder_x;
    if (folder_width > room) folder_width = room;
    set_frame(folder_label, folder_x, HEIGHT - 28, folder_width, 18);

    /* an invisible button on top takes the click and shows the tooltip */
    g_link_width = folder_width;
    void *folder_button = make_view("LinkButton", folder_x, HEIGHT - 28, folder_width, 18);
    set_object(folder_button, "setTitle:", string(""));
    set_object(folder_button, "setTarget:", g_controller);
    set_object(folder_button, "setAction:", SEL_("openFolder:"));
    set_bool(folder_button, "setTransparent:", 1);
    set_object(folder_button, "setToolTip:", string(g_folder_path));

    g_scroll = make_view("NSScrollView", 0, 0, WIDTH, 100);
    set_bool(g_scroll, "setHasVerticalScroller:", 1);
    set_bool(g_scroll, "setDrawsBackground:", 0);
    g_list = make_view("FlippedView", 0, 0, WIDTH, 100);
    set_object(g_scroll, "setDocumentView:", g_list);

    g_spinner = make_view("NSProgressIndicator", 16, 0, 16, 16);
    set_long(g_spinner, "setStyle:", 1);
    set_bool(g_spinner, "setDisplayedWhenStopped:", 0);
    g_status = make_label("Ready", 11);
    set_object(g_status, "setTextColor:", color("secondaryLabelColor"));

    g_input_box = make_view("NSBox", 48, 12, INPUT_TEXT_WIDTH + 14, 32);
    set_long(g_input_box, "setBoxType:", 4);
    set_long(g_input_box, "setTitlePosition:", 0);
    MSG(void, double)(g_input_box, SEL_("setCornerRadius:"), 10);
    MSG(void, UiSize)(g_input_box, SEL_("setContentViewMargins:"), (UiSize){0, 0});
    set_object(g_input_box, "setBorderColor:", color("separatorColor"));
    set_object(g_input_box, "setFillColor:", color("textBackgroundColor"));
    g_input_scroll = make_view("NSScrollView", 7, 7, INPUT_TEXT_WIDTH, 18);
    set_bool(g_input_scroll, "setDrawsBackground:", 0);
    g_input = make_view("PromptTextView", 0, 0, INPUT_TEXT_WIDTH, 18);
    set_object(g_input, "setFont:", font(14));
    set_bool(g_input, "setRichText:", 0);
    set_bool(g_input, "setDrawsBackground:", 0);
    set_bool(g_input, "setAllowsUndo:", 1);
    set_bool(g_input, "setVerticallyResizable:", 1);
    set_long(g_input, "setAutoresizingMask:", 2);
    set_object(g_input, "setDelegate:", g_controller);
    set_object(g_input_scroll, "setDocumentView:", g_input);
    set_object(get(g_input_box, "contentView"), "addSubview:", g_input_scroll);
    g_measure = make_label("x", 14);

    g_popup = MSG(void *, UiRect, signed char)(get(CLS("NSPopUpButton"), "alloc"), SEL_("initWithFrame:pullsDown:"),
                                             (UiRect){WIDTH - 296, 15, 210, 26}, 0);
    set_bool(get(g_popup, "menu"), "setAutoenablesItems:", 0);
    build_menu(DEFAULT_MODEL);
    set_object(g_popup, "setTarget:", g_controller);
    set_object(g_popup, "setAction:", SEL_("modelChanged:"));
    g_send = make_button("Send", g_controller, "send:", WIDTH - 82, 12, 72, 32);
    g_keys = make_button("Keys", g_controller, "showKeys:", WIDTH - 90, HEIGHT - 32, 78, 24);

    add_snapshot("When the app opened");
    g_reset = make_button("Snapshots", g_controller, "showSnapshots:", WIDTH - 196, HEIGHT - 32, 102, 24);
    if (g_snapshot_problem[0]) {
        set_bool(g_reset, "setEnabled:", 0);
        set_object(g_reset, "setToolTip:", string(g_snapshot_problem));
    }

    void *views[] = {header, folder_label, folder_button, g_scroll, g_spinner, g_status, g_input_box, g_popup, g_send, g_keys, g_reset};
    for (int i = 0; i < 11; i++) set_object(content, "addSubview:", views[i]);

    update_key_dot();
    layout_input();
    set_object(window, "makeKeyAndOrderFront:", NULL);
    /* discovery runs beside the window so it opens at once */
    curl_global_init(CURL_GLOBAL_DEFAULT);
    pthread_t discovery;
    if (pthread_create(&discovery, NULL, fetch_models, NULL) == 0) pthread_detach(discovery);
    set_object(window, "makeFirstResponder:", g_input);
    set_bool(g_app, "activateIgnoringOtherApps:", 1);
    get(g_app, "run");
    return 0;
}

static void ensure_app_bundle(char **argv) {
    char exe_path[1024];
    uint32_t size = sizeof(exe_path);
    if (_NSGetExecutablePath(exe_path, &size) != 0) return;
    
    char real_exe[1024];
    if (!realpath(exe_path, real_exe)) return;

    // Check if we are already inside an App Bundle structure (e.g. *.app/Contents/MacOS/*)
    if (strstr(real_exe, ".app/Contents/MacOS/") != NULL) return;

    // Construct proposed app name from executable name or default to "Worker"
    char *base = strrchr(real_exe, '/');
    char app_name[256] = "Worker";
    if (base && *(base + 1)) {
        snprintf(app_name, sizeof(app_name), "%s", base + 1);
    }

    char app_path[1024];
    char dir_copy[1024];
    snprintf(dir_copy, sizeof(dir_copy), "%s", real_exe);
    char *last_slash = strrchr(dir_copy, '/');
    if (last_slash) *last_slash = '\0';
    
    snprintf(app_path, sizeof(app_path), "%s/%s.app", dir_copy, app_name);

    char contents_dir[1200];
    char macos_dir[1200];
    char resources_dir[1200];

    snprintf(contents_dir, sizeof(contents_dir), "%s/Contents", app_path);
    snprintf(macos_dir, sizeof(macos_dir), "%s/Contents/MacOS", app_path);
    snprintf(resources_dir, sizeof(resources_dir), "%s/Contents/Resources", app_path);

    mkdir(app_path, 0755);
    mkdir(contents_dir, 0755);
    mkdir(macos_dir, 0755);
    mkdir(resources_dir, 0755);

    // Create Info.plist
    char plist_path[1300];
    snprintf(plist_path, sizeof(plist_path), "%s/Contents/Info.plist", app_path);
    FILE *pf = fopen(plist_path, "wb");
    if (pf) {
        fprintf(pf, 
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
            "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
            "<plist version=\"1.0\">\n"
            "<dict>\n"
            "    <key>CFBundleExecutable</key>\n"
            "    <string>%s</string>\n"
            "    <key>CFBundleIdentifier</key>\n"
            "    <string>com.worker.%s</string>\n"
            "    <key>CFBundleInfoDictionaryVersion</key>\n"
            "    <string>6.0</string>\n"
            "    <key>CFBundleName</key>\n"
            "    <string>%s</string>\n"
            "    <key>CFBundlePackageType</key>\n"
            "    <string>APPL</string>\n"
            "    <key>CFBundleShortVersionString</key>\n"
            "    <string>1.0</string>\n"
            "    <key>LSUIElement</key>\n"
            "    <true/>\n"
            "</dict>\n"
            "</plist>\n",
            app_name, app_name, app_name);
        fclose(pf);
    }

    // Copy executable into MacOS/
    char dest_exe[1300];
    snprintf(dest_exe, sizeof(dest_exe), "%s/%s", macos_dir, app_name);
    
    FILE *src = fopen(real_exe, "rb");
    if (src) {
        /* A new file, not an overwrite: macOS can kill a binary rewritten in place */
        unlink(dest_exe);
        FILE *dst = fopen(dest_exe, "wb");
        if (dst) {
            char buf[8192];
            size_t n;
            while ((n = fread(buf, 1, sizeof(buf), src)) > 0) {
                fwrite(buf, 1, n, dst);
            }
            fclose(dst);
        }
        fclose(src);
        chmod(dest_exe, 0755);
    }

    // Remove original compiled program binary
    unlink(real_exe);

    // Launch the newly created app bundle and exit current process
    char launch_cmd[2048];
    snprintf(launch_cmd, sizeof(launch_cmd), "open \"%s\"", app_path);
    system(launch_cmd);
    exit(0);
}

int main(int argc, char **argv) {
    ensure_app_bundle(argv);

    char instruction_buf[16384] = {0};

    if (argc < 2) {
        FILE *pf = popen("osascript -e 'tell application \"Finder\" to POSIX path of (target of front Finder window as alias)' 2>/dev/null", "r");
        if (pf) {
            char finder_path[1024];
            if (fgets(finder_path, sizeof(finder_path), pf)) {
                finder_path[strcspn(finder_path, "\r\n")] = '\0';
                if (finder_path[0] != '\0') {
                    chdir(finder_path);
                }
            }
            pclose(pf);
        }

        char cwd_buf[1024];
        if (!getcwd(cwd_buf, sizeof(cwd_buf)) || strcmp(cwd_buf, "/") == 0) {
            system("osascript -e 'display alert \"Open a project folder in Finder first.\"'");
            return 1;
        }


        char *base = strrchr(cwd_buf, '/');

        char exe_path[1024];
        uint32_t exe_size = sizeof(exe_path);
        if (_NSGetExecutablePath(exe_path, &exe_size) != 0) return 1;

        /* The window runs this same binary with each message as argv[1] */
        return run_native_window(exe_path, base + 1);
    }
    const char *model = DEFAULT_MODEL;
    const char *instruction = argv[1];
    if (argc >= 4 && strcmp(argv[1], "--model") == 0) {
        model = argv[2];
        instruction = argv[3];
    }
    snprintf(instruction_buf, sizeof(instruction_buf), "%s", instruction);

    /* Only request processes catch Stop; the app itself must still quit normally */
    signal(SIGTERM, request_cancel);
    /* The process that launched us may have SIGTERM blocked, which would make Stop do nothing */
    sigset_t stop_signals;
    sigemptyset(&stop_signals);
    sigaddset(&stop_signals, SIGTERM);
    sigprocmask(SIG_UNBLOCK, &stop_signals, NULL);

    Provider provider = provider_for_model(model);
    char api_key[512];
    if (!load_key(provider, api_key, sizeof(api_key))) {
        report_error(provider == PROVIDER_GEMINI ? "No Gemini API key" : "No OpenRouter API key");
        return 1;
    }

    Buffer ctx;
    buf_init(&ctx, MAX_CONTEXT);
    collect_files(".", &ctx);

    char only_file[512] = "";
    ProjectFiles all;
    pf_init(&all, 32);
    scan_files_meta(".", &all);
    if (all.count == 1) snprintf(only_file, sizeof(only_file), "%s", all.entries[0].path);
    free(all.entries);

    char spec[600] = "";

    if (ctx.len > 4096) {
        Buffer scout_ctx;
        buf_init(&scout_ctx, MAX_CONTEXT);
        ProjectFiles pf;
        pf_init(&pf, 32);
        scan_files_meta(".", &pf);
        for (size_t i = 0; i < pf.count; i++) {
            buf_append(&scout_ctx, "\n--- FILE: ", 11);
            buf_append(&scout_ctx, pf.entries[i].path, strlen(pf.entries[i].path));
            buf_append(&scout_ctx, " ---\n", 5);
            extract_signatures(pf.entries[i].path, &scout_ctx);
        }
        free(pf.entries);

        const char *scout_sys =
            "You are a code scouting agent. Analyze the project file signatures and user instruction.\n"
            "First write <SPEC>one or two sentences describing the change to make</SPEC>.\n"
            "Then output a JSON array of the relevant file paths, e.g. [\"main.c\", \"worker.c\"].\n"
            "Output nothing else and NO markdown formatting.";

        Buffer scout_user;
        buf_init(&scout_user, scout_ctx.len + 2048);
        buf_append(&scout_user, "PROJECT SIGNATURES:\n", 20);
        buf_append(&scout_user, scout_ctx.data, scout_ctx.len);
        append_history(&scout_user);
        buf_append(&scout_user, "\nINSTRUCTION:\n", 14);
        buf_append(&scout_user, instruction_buf, strlen(instruction_buf));

        const char *scout_model = provider == PROVIDER_GEMINI ? SCOUT_GEMINI_MODEL : model;
        char *scout_raw = call_model(scout_model, scout_sys, scout_user.data, 2048, NULL, NULL);
            if (scout_raw) {
                /* Keep the spec on one line, and search only the text after it for file names */
                const char *file_list = scout_raw;
                const char *spec_start = strstr(scout_raw, "<SPEC>");
                const char *spec_end = spec_start ? strstr(spec_start, "</SPEC>") : NULL;
                if (spec_end) {
                    spec_start += 6;
                    size_t length = spec_end - spec_start;
                    if (length >= sizeof(spec)) {
                        length = sizeof(spec) - 1;
                        /* do not cut a UTF-8 character in half */
                        while (length > 0 && ((unsigned char)spec_start[length] & 0xC0) == 0x80) length--;
                    }
                    for (size_t k = 0; k < length; k++) {
                        spec[k] = (unsigned char)spec_start[k] < ' ' ? ' ' : spec_start[k];
                    }
                    spec[length] = '\0';
                    file_list = spec_end + 7;
                }
                Buffer target_ctx;
                buf_init(&target_ctx, MAX_CONTEXT);
                Buffer names;
                buf_init(&names, 1024);
                int selected = 0;
                pf_init(&pf, 32);
                scan_files_meta(".", &pf);
                for (size_t i = 0; i < pf.count; i++) {
                    if (strstr(file_list, pf.entries[i].path)) {
                        FILE *f = fopen(pf.entries[i].path, "rb");
                        if (f) {
                            size_t sz = pf.entries[i].size;
                            char *content = malloc(sz + 1);
                            size_t r = fread(content, 1, sz, f);
                            content[r] = '\0';
                            fclose(f);
                            buf_append(&target_ctx, "\n--- FILE: ", 11);
                            buf_append(&target_ctx, pf.entries[i].path, strlen(pf.entries[i].path));
                            buf_append(&target_ctx, " ---\n", 5);
                            buf_append(&target_ctx, content, r);
                            buf_append(&target_ctx, "\n", 1);
                            free(content);
                            if (selected++) buf_append(&names, ", ", 2);
                            buf_append(&names, pf.entries[i].path, strlen(pf.entries[i].path));
                        }
                    }
                }
                /* The window shows this line under the user's message */
                printf("[SCOUT: %s]\n[SPEC: %s]\n", selected ? names.data : "no match, sending all files",
                       is_question(instruction_buf) ? "" : spec);
                fflush(stdout);
                if (selected == 1) snprintf(only_file, sizeof(only_file), "%s", names.data);
                else if (selected > 1) only_file[0] = '\0';
                free(names.data);
                if (target_ctx.len > 0) {
                    free(ctx.data);
                    ctx = target_ctx;
                }
                free(pf.entries);
                free(scout_raw);
            }
        free(scout_user.data);
        free(scout_ctx.data);
    }

    const char *sys_prompt =
        "You are an autonomous file-editing and coding agent. When the user asks a question, requests an explanation, or asks for an analysis without requesting file changes, you must reply directly in plain prose so your answer appears in the chat bubble. Do NOT create markdown or text files (like answer.md) to hold your answers. Only output <CREATE>, <PATCH>, or <DELETE> XML action blocks when the user explicitly asks to create, modify, or delete project files. You may optionally include a brief 1-sentence prose summary alongside file actions. Format prose with simple Markdown (headings, bold, italics, lists, inline code and fenced code blocks), without tables.\n\n"
        "XML Action Formats (when file modifications are requested):\n"
        "1. Create/overwrite: <CREATE path=\"rel/path\">\nfile contents\n</CREATE>\n"
        "2. Edit existing: <PATCH path=\"rel/path\">\n<<<<<<< SEARCH\nexact old lines\n=======\nnew lines\n>>>>>>> REPLACE\n</PATCH>\n"
        "3. Delete: <DELETE path=\"rel/path\" />\n";

    int question = is_question(instruction_buf);
    if (question) {
        sys_prompt =
            "You are a coding assistant answering a question about the project. Reply in prose only, "
            "formatted with simple Markdown and without tables. You cannot change, create or delete files "
            "in this reply, so do not output action blocks or search and replace blocks.";
        spec[0] = '\0';
    }

    Buffer user_msg;
    buf_init(&user_msg, ctx.len + 2048);
    buf_append(&user_msg, "PROJECT FILES:\n", 15);
    buf_append(&user_msg, ctx.data, ctx.len);
    append_history(&user_msg);
    buf_append(&user_msg, "\nINSTRUCTION:\n", 14);
    buf_append(&user_msg, instruction_buf, strlen(instruction_buf));
    if (spec[0]) {
        buf_append(&user_msg, "\nSCOUT SPEC:\n", strlen("\nSCOUT SPEC:\n"));
        buf_append(&user_msg, spec, strlen(spec));
    }
    load_attachments(&user_msg);
    g_send_images = 1;
    if (g_cancel_requested) return 130;

    int truncated = 0;
    const char *used_model = model;
    char *reply = call_model(model, sys_prompt, user_msg.data, MAX_OUTPUT_TOKENS, &used_model, &truncated);
    /* Last chance to stop: nothing has been written to disk yet */
    if (g_cancel_requested) return 130;
    if (!reply) return 1;
    printf("[MODEL: %s]\n", used_model);

    /* \x1e marks our own lines, so a reply quoting "[PROSE]" cannot be mistaken for one */
    if (question) {
        /* shown exactly as received; nothing in it is ever applied */
        printf("\n\x1e[PROSE]\n%s\n\x1e[/PROSE]\n", reply);
        fflush(stdout);
    } else {
        char *cleaned = extract_prose(reply);
        int has_prose = cleaned && cleaned[0] != '\0';
        if (has_prose) {
            printf("\n\x1e[PROSE]\n%s\n\x1e[/PROSE]\n", cleaned);
            fflush(stdout);
        }
        free(cleaned);

        Buffer errors;
        int actions = apply_actions(reply, only_file, truncated, &errors);
        if (errors.len) {
            /* nothing was written, so the model can redo the whole set against the same files */
            print_status("Patch did not match, asking the model to correct it...");
            Buffer retry;
            buf_init(&retry, user_msg.len + strlen(reply) + errors.len + 512);
            buf_append(&retry, user_msg.data, user_msg.len);
            const char *parts[] = {"\nYOUR PREVIOUS REPLY:\n", reply,
                "\nIT COULD NOT BE APPLIED AND NO FILE WAS CHANGED:\n", errors.data,
                "Send every action block again. Copy each SEARCH block character for character from "
                "PROJECT FILES, with enough lines to appear exactly once.\n"};
            for (int i = 0; i < 5; i++) buf_append(&retry, parts[i], strlen(parts[i]));

            char retry_model[128];
            snprintf(retry_model, sizeof(retry_model), "%s", used_model);
            truncated = 0;
            char *second = call_model(retry_model, sys_prompt, retry.data, MAX_OUTPUT_TOKENS, &used_model, &truncated);
            free(retry.data);
            if (g_cancel_requested) return 130;
            if (!second) return 1;

            Buffer retry_errors;
            actions = apply_actions(second, only_file, truncated, &retry_errors);
            if (actions == 0 || retry_errors.len) {
                printf("%sNo files were changed.\n", retry_errors.len ? retry_errors.data : errors.data);
            }
            free(retry_errors.data);
            free(second);
        } else if (actions == 0 && !has_prose) {
            printf("[NO ACTIONS PARSED] Raw model reply:\n%s\n", reply);
        }
        free(errors.data);
    }
    if (truncated) printf("[TRUNCATED] Incomplete edits were skipped.\n");
    printf("\n[DONE]\n");
    fflush(stdout);

    free(reply);
    free(user_msg.data);
    free(ctx.data);
    return 0;
}
