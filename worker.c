#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <curl/curl.h>

#define MAX_CONTEXT (256 * 1024)
#define MAX_RESP    (512 * 1024)
#define DEFAULT_MODEL "gemini-3.8-flash"
#define SCOUT_GEMINI_MODEL "gemini-3.5-flash-lite"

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

static size_t write_cb(void *ptr, size_t size, size_t nmemb, void *userdata) {
    size_t total = size * nmemb;
    buf_append((Buffer *)userdata, (const char *)ptr, total);
    return total;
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
             provider == PROVIDER_GEMINI ? ".coworker_key" : ".openrouter_key");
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

/* The saved file wins over the environment, so a key entered in the app takes effect */
static int load_key(Provider provider, char *key, size_t size) {
    char path[1024];
    char raw[1024] = {0};
    if (key_path(provider, path, sizeof(path))) {
        FILE *f = fopen(path, "r");
        if (f) {
            size_t n = fread(raw, 1, sizeof(raw) - 1, f);
            raw[n] = '\0';
            fclose(f);
            if (clean_key(raw, key, size)) return 1;
        }
    }
    const char *env = getenv(provider == PROVIDER_GEMINI ? "GEMINI_API_KEY" : "OPENROUTER_API_KEY");
    return env && clean_key(env, key, size);
}

/* Reads the key from stdin and writes it with mode 0600 */
static int save_key(Provider provider) {
    char raw[1024] = {0};
    char key[512];
    char path[1024];
    size_t n = fread(raw, 1, sizeof(raw) - 1, stdin);
    raw[n] = '\0';
    if (!clean_key(raw, key, sizeof(key)) || !key_path(provider, path, sizeof(path))) return 0;

    int fd = open(path, O_WRONLY | O_CREAT, 0600);
    if (fd < 0) return 0;
    /* fchmod also tightens a file that already existed with looser permissions */
    int ok = fchmod(fd, 0600) == 0 && ftruncate(fd, 0) == 0 &&
             write(fd, key, strlen(key)) == (ssize_t)strlen(key);
    return close(fd) == 0 && ok;
}

/* One request to either provider. Returns the reply text, or NULL after printing why. */
static char *call_model(const char *model, const char *api_key, const char *system_text,
                        const char *user_text, int max_tokens,
                        int *prompt_tokens, int *completion_tokens) {
    Provider provider = provider_for_model(model);
    char url[512];
    char auth[640];

    Buffer payload;
    buf_init(&payload, strlen(user_text) + 4096);

#define APPEND(text) buf_append(&payload, text, strlen(text))
    if (provider == PROVIDER_GEMINI) {
        snprintf(url, sizeof(url),
                 "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent", model);
        snprintf(auth, sizeof(auth), "x-goog-api-key: %s", api_key);
        char limit[64];
        snprintf(limit, sizeof(limit), "%d", max_tokens);
        APPEND("{\"system_instruction\":{\"parts\":[{\"text\":");
        json_escape_append(&payload, system_text);
        APPEND("}]},\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":");
        json_escape_append(&payload, user_text);
        APPEND("}]}],\"generationConfig\":{\"maxOutputTokens\":");
        APPEND(limit);
        APPEND("}}");
    } else {
        snprintf(url, sizeof(url), "https://openrouter.ai/api/v1/chat/completions");
        snprintf(auth, sizeof(auth), "Authorization: Bearer %s", api_key);
        /* No max_tokens: free models have differing limits */
        APPEND("{\"model\":");
        json_escape_append(&payload, model);
        APPEND(",\"messages\":[{\"role\":\"system\",\"content\":");
        json_escape_append(&payload, system_text);
        APPEND("},{\"role\":\"user\",\"content\":");
        json_escape_append(&payload, user_text);
        APPEND("}]}");
    }
#undef APPEND

    Buffer resp;
    buf_init(&resp, MAX_RESP);

    CURL *curl = curl_easy_init();
    struct curl_slist *headers = curl_slist_append(NULL, "Content-Type: application/json");
    headers = curl_slist_append(headers, auth);
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.data);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &resp);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 600L);
    CURLcode result = curl_easy_perform(curl);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    Buffer reply;
    buf_init(&reply, 16384);
    int found = 0;

    if (result != CURLE_OK) {
        fprintf(stderr, "Network error: %s\n", curl_easy_strerror(result));
    } else if (provider == PROVIDER_GEMINI) {
        const char *candidate = json_item(json_get(resp.data, "candidates"), 0);
        const char *parts = json_get(json_get(candidate, "content"), "parts");
        const char *part;
        for (int i = 0; (part = json_item(parts, i)) != NULL; i++) {
            const char *thought = json_get(part, "thought");
            if (thought && strncmp(thought, "true", 4) == 0) continue;
            if (json_decode_append(&reply, json_get(part, "text"))) found = 1;
        }
        const char *usage = json_get(resp.data, "usageMetadata");
        if (prompt_tokens) *prompt_tokens = json_int(json_get(usage, "promptTokenCount"));
        if (completion_tokens) *completion_tokens = json_int(json_get(usage, "candidatesTokenCount"));
    } else {
        const char *choice = json_item(json_get(resp.data, "choices"), 0);
        found = json_decode_append(&reply, json_get(json_get(choice, "message"), "content"));
        const char *usage = json_get(resp.data, "usage");
        if (prompt_tokens) *prompt_tokens = json_int(json_get(usage, "prompt_tokens"));
        if (completion_tokens) *completion_tokens = json_int(json_get(usage, "completion_tokens"));
    }

    if (result == CURLE_OK && !found) {
        Buffer message;
        buf_init(&message, 512);
        if (json_decode_append(&message, json_get(json_get(resp.data, "error"), "message"))) {
            fprintf(stderr, "API error from %s: %s\n", model, message.data);
        } else {
            fprintf(stderr, "Unexpected response from %s:\n%s\n", model, resp.data);
        }
        free(message.data);
    }

    free(resp.data);
    free(payload.data);
    if (!found) {
        free(reply.data);
        return NULL;
    }
    return reply.data;
}

static int is_code_file(const char *name) {
    const char *ext = strrchr(name, '.');
    if (!ext) return 0;
    const char *allowed[] = {
        ".c", ".h", ".m", ".swift", ".js", ".ts", ".jsx", ".tsx",
        ".html", ".css", ".json", ".md", ".py", ".rs", ".sh", ".zsh",
        ".yml", ".yaml", ".toml", ".txt", ".sql", ".xml", NULL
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

static void write_file(const char *path, const char *content, size_t len) {
    if (strstr(path, "..") || path[0] == '/') return; /* Path jail */
    ensure_dirs(path);
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return; }
    fwrite(content, 1, len, f);
    fclose(f);
    printf("[CREATED/WROTE] %s\n", path);
}

static char *trim_whitespace_copy(const char *s) {
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n')) {
        len--;
    }
    return strndup(s, len);
}

static void patch_file(const char *path, const char *search, const char *replace) {
    if (strstr(path, "..") || path[0] == '/') return;
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[PATCH ERROR] Cannot open %s\n", path); return; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    char *buf = malloc(sz + 1);
    fread(buf, 1, sz, f);
    buf[sz] = '\0';
    fclose(f);

    char *pos = strstr(buf, search);
    char *match_start = pos;
    char *match_end = NULL;

    if (!match_start) {
        // Fallback: line-by-line trimmed comparison
        // Split search into lines
        int s_lines_count = 0;
        for (const char *p = search; *p; p++) {
            if (*p == '\n') s_lines_count++;
        }
        if (*search && search[strlen(search) - 1] != '\n') s_lines_count++;

        if (s_lines_count > 0) {
            char **s_lines = malloc(s_lines_count * sizeof(char *));
            int idx = 0;
            char *s_dup = strdup(search);
            char *line = strtok(s_dup, "\n");
            while (line && idx < s_lines_count) {
                s_lines[idx++] = trim_whitespace_copy(line);
                line = strtok(NULL, "\n");
            }
            int actual_s_lines = idx;

            // Split buf into lines (pointers to buf lines)
            // We can scan through buf line by line to find a contiguous block matching s_lines
            // Let's copy buf or use a line offset array
            // A simple approach: count lines in buf
            int b_lines_count = 0;
            for (const char *p = buf; *p; p++) {
                if (*p == '\n') b_lines_count++;
            }
            b_lines_count += 2;

            char **b_line_starts = malloc(b_lines_count * sizeof(char *));
            char **b_trimmed = malloc(b_lines_count * sizeof(char *));
            int b_idx = 0;
            
            char *buf_dup = strdup(buf);
            char *b_cursor = buf_dup;
            // We need original pointers corresponding to buf_dup lines
            // Let's do it safely:
            free(buf_dup);

            // Let's create an array of line starts in the original `buf`
            const char **orig_line_starts = malloc(b_lines_count * sizeof(char *));
            int orig_count = 0;
            orig_line_starts[orig_count++] = buf;
            for (char *p = buf; *p; p++) {
                if (*p == '\n') {
                    orig_line_starts[orig_count++] = p + 1;
                }
            }

            char **orig_trimmed = malloc(orig_count * sizeof(char *));
            for (int i = 0; i < orig_count; i++) {
                // copy line until \n or \r or \0
                char line_buf[2048];
                int l_len = 0;
                const char *lp = orig_line_starts[i];
                while (*lp && *lp != '\n' && *lp != '\r' && l_len < (int)sizeof(line_buf) - 1) {
                    line_buf[l_len++] = *lp++;
                }
                line_buf[l_len] = '\0';
                orig_trimmed[i] = trim_whitespace_copy(line_buf);
            }

            // Search for contiguous block of actual_s_lines
            int found_start_line = -1;
            int found_end_line = -1;

            for (int i = 0; i <= orig_count - actual_s_lines; i++) {
                int match = 1;
                for (int j = 0; j < actual_s_lines; j++) {
                    if (strcmp(orig_trimmed[i + j], s_lines[j]) != 0) {
                        match = 0;
                        break;
                    }
                }
                if (match) {
                    found_start_line = i;
                    found_end_line = i + actual_s_lines;
                    break;
                }
            }

            if (found_start_line != -1) {
                match_start = (char *)orig_line_starts[found_start_line];
                if (found_end_line < orig_count) {
                    match_end = (char *)orig_line_starts[found_end_line];
                } else {
                    match_end = buf + strlen(buf);
                }
            }

            // Cleanup fallback allocations
            for (int i = 0; i < actual_s_lines; i++) free(s_lines[i]);
            free(s_lines);
            free(s_dup);
            for (int i = 0; i < orig_count; i++) free(orig_trimmed[i]);
            free(orig_trimmed);
            free(orig_line_starts);
            free(b_line_starts);
            free(b_trimmed);
        }
    }

    if (!match_start) {
        fprintf(stderr, "[PATCH ERROR] SEARCH block not found in %s\n", path);
        free(buf);
        return;
    }

    if (!match_end) {
        match_end = match_start + strlen(search);
    }

    FILE *out = fopen(path, "wb");
    fwrite(buf, 1, match_start - buf, out);
    fwrite(replace, 1, strlen(replace), out);
    fwrite(match_end, 1, strlen(match_end), out);
    fclose(out);
    free(buf);
    printf("[PATCHED] %s\n", path);
}

/* Parse <CREATE>, <PATCH>, and <DELETE> tags from model output */
static int apply_actions(const char *reply) {
    int count = 0;
    const char *p = reply;
    while (*p) {
        if (strncmp(p, "<CREATE path=", 13) == 0 && (p[13] == '"' || p[13] == '\'')) {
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
            write_file(path, body, len);
            count++;
            p = end + 9;
        } else if (strncmp(p, "<PATCH path=", 12) == 0 && (p[12] == '"' || p[12] == '\'')) {
            char quote = p[12];
            p += 13;
            const char *q = strchr(p, quote);
            if (!q) break;
            char path[512];
            snprintf(path, sizeof(path), "%.*s", (int)(q - p), p);
            const char *s_start = strstr(q, "<<<<<<< SEARCH\n");
            const char *sep     = strstr(q, "\n=======\n");
            const char *r_end   = strstr(q, "\n>>>>>>> REPLACE");
            if (!s_start || !sep || !r_end) break;
            s_start += 15;
            char *search  = strndup(s_start, sep - s_start);
            char *replace = strndup(sep + 9, r_end - (sep + 9));
            patch_file(path, search, replace);
            free(search);
            free(replace);
            count++;
            p = r_end + 15;
        } else if (strncmp(p, "<DELETE path=", 13) == 0 && (p[13] == '"' || p[13] == '\'')) {
            char quote = p[13];
            p += 14;
            const char *q = strchr(p, quote);
            if (!q) break;
            char path[512];
            snprintf(path, sizeof(path), "%.*s", (int)(q - p), p);
            if (!strstr(path, "..") && path[0] != '/' && remove(path) == 0) {
                printf("[DELETED] %s\n", path);
                count++;
            }
            p = q + 1;
        } else {
            p++;
        }
    }
    return count;
}

/* Chat window, run by macOS's built-in JavaScript for Automation */
static const char *CHAT_UI =
    "ObjC.import('Cocoa')\n"
    "\n"
    "function run(argv) {\n"
    "	let executablePath = argv[0]\n"
    "	let folderName = argv[1]\n"
    "	let width = 560\n"
    "	let height = 600\n"
    "	let headerHeight = 36\n"
    "	let statusHeight = 26\n"
    "	let lineHeight = 18\n"
    "	let maxLines = 4\n"
    "	let messageTop = 12\n"
    "	let task = null\n"
    "	let outputPath = ''\n"
    "	let startTime = 0\n"
    "	let activeModel = null\n"
    "	let scoutShown = false\n"
    "\n"
    "	let models = [\n"
    "		{ title: 'Gemini 3.8 Flash', id: 'gemini-3.8-flash', provider: 'gemini' },\n"
    "		{ title: 'Gemini 3.5 Flash-Lite', id: 'gemini-3.5-flash-lite', provider: 'gemini' },\n"
    "		{ title: 'OpenRouter Free', id: 'openrouter/free', provider: 'openrouter' },\n"
    "		{ title: 'Qwen3 Coder (Free)', id: 'qwen/qwen3-coder:free', provider: 'openrouter' }\n"
    "	]\n"
    "\n"
    "	let app = $.NSApplication.sharedApplication\n"
    "	app.setActivationPolicy($.NSApplicationActivationPolicyAccessory)\n"
    "\n"
    "	// Edit menu, so copy and paste shortcuts work\n"
    "	let mainMenu = $.NSMenu.alloc.init\n"
    "	let editItem = $.NSMenuItem.alloc.init\n"
    "	let editMenu = $.NSMenu.alloc.initWithTitle('Edit')\n"
    "	let shortcuts = [['Undo', 'undo:', 'z'], ['Cut', 'cut:', 'x'], ['Copy', 'copy:', 'c'], ['Paste', 'paste:', 'v'], ['Select All', 'selectAll:', 'a'], ['Close', 'performClose:', 'w'], ['Quit', 'terminate:', 'q']]\n"
    "	shortcuts.forEach(([title, action, key]) => editMenu.addItemWithTitleActionKeyEquivalent(title, action, key))\n"
    "	editItem.setSubmenu(editMenu)\n"
    "	mainMenu.addItem(editItem)\n"
    "	app.setMainMenu(mainMenu)\n"
    "\n"
    "	let window = $.NSWindow.alloc.initWithContentRectStyleMaskBackingDefer($.NSMakeRect(0, 0, width, height), 7, 2, false)\n"
    "	window.setTitle('Coworker AI')\n"
    "	window.center\n"
    "	let content = window.contentView\n"
    "\n"
    "	let makeLabel = (text, size) => {\n"
    "		let label = $.NSTextField.wrappingLabelWithString(text)\n"
    "		label.setFont($.NSFont.systemFontOfSize(size))\n"
    "		return label\n"
    "	}\n"
    "\n"
    "	let header = makeLabel('Working in ' + folderName, 12)\n"
    "	header.setTextColor($.NSColor.secondaryLabelColor)\n"
    "	header.setFrame($.NSMakeRect(16, height - 28, width - 100, 18))\n"
    "	content.addSubview(header)\n"
    "\n"
    "	ObjC.registerSubclass({\n"
    "		name: 'FlippedView',\n"
    "		superclass: 'NSView',\n"
    "		methods: {\n"
    "			'isFlipped': {\n"
    "				types: ['bool', []],\n"
    "				implementation: () => true\n"
    "			}\n"
    "		}\n"
    "	})\n"
    "\n"
    "	let messageScroll = $.NSScrollView.alloc.initWithFrame($.NSMakeRect(0, 0, width, 100))\n"
    "	messageScroll.setHasVerticalScroller(true)\n"
    "	messageScroll.setDrawsBackground(false)\n"
    "	let messageList = $.FlippedView.alloc.initWithFrame($.NSMakeRect(0, 0, width, 100))\n"
    "	messageScroll.setDocumentView(messageList)\n"
    "	content.addSubview(messageScroll)\n"
    "\n"
    "	let scrollToEnd = () => {\n"
    "		let visibleHeight = messageScroll.contentSize.height\n"
    "		messageList.setFrameSize($.NSMakeSize(width, Math.max(messageTop, visibleHeight)))\n"
    "		messageList.scrollPoint($.NSMakePoint(0, Math.max(0, messageTop - visibleHeight)))\n"
    "	}\n"
    "\n"
    "	let addMessage = (text, isUser) => {\n"
    "		let maxTextWidth = width - 110\n"
    "		let label = makeLabel(text, 13)\n"
    "		label.setSelectable(true)\n"
    "		let size = label.cell.cellSizeForBounds($.NSMakeRect(0, 0, maxTextWidth, 100000))\n"
    "		let textWidth = Math.ceil(size.width)\n"
    "		let textHeight = Math.ceil(size.height)\n"
    "		let bubbleWidth = textWidth + 24\n"
    "		let bubble = $.NSBox.alloc.initWithFrame($.NSMakeRect(isUser ? width - bubbleWidth - 20 : 16, messageTop, bubbleWidth, textHeight + 16))\n"
    "		bubble.setBoxType(4)\n"
    "		bubble.setTitlePosition(0)\n"
    "		bubble.setBorderWidth(0)\n"
    "		bubble.setCornerRadius(12)\n"
    "		bubble.setContentViewMargins($.NSMakeSize(0, 0))\n"
    "		bubble.setFillColor(isUser ? $.NSColor.systemBlueColor : $.NSColor.unemphasizedSelectedContentBackgroundColor)\n"
    "		label.setTextColor(isUser ? $.NSColor.whiteColor : $.NSColor.labelColor)\n"
    "		label.setFrame($.NSMakeRect(12, 8, textWidth, textHeight))\n"
    "		bubble.contentView.addSubview(label)\n"
    "		messageList.addSubview(bubble)\n"
    "		messageTop += textHeight + 26\n"
    "		scrollToEnd()\n"
    "	}\n"
    "\n"
    "	let spinner = $.NSProgressIndicator.alloc.initWithFrame($.NSMakeRect(16, 0, 16, 16))\n"
    "	spinner.setStyle(1)\n"
    "	spinner.setDisplayedWhenStopped(false)\n"
    "	content.addSubview(spinner)\n"
    "\n"
    "	let status = makeLabel('Ready', 11)\n"
    "	status.setTextColor($.NSColor.secondaryLabelColor)\n"
    "	content.addSubview(status)\n"
    "\n"
    "	let inputBox = $.NSBox.alloc.initWithFrame($.NSMakeRect(12, 12, width - 274, lineHeight + 14))\n"
    "	inputBox.setBoxType(4)\n"
    "	inputBox.setTitlePosition(0)\n"
    "	inputBox.setCornerRadius(10)\n"
    "	inputBox.setContentViewMargins($.NSMakeSize(0, 0))\n"
    "	inputBox.setBorderColor($.NSColor.separatorColor)\n"
    "	inputBox.setFillColor($.NSColor.textBackgroundColor)\n"
    "	content.addSubview(inputBox)\n"
    "\n"
    "	let inputWidth = width - 290\n"
    "	let inputScroll = $.NSScrollView.alloc.initWithFrame($.NSMakeRect(7, 6, inputWidth, lineHeight))\n"
    "	inputScroll.setDrawsBackground(false)\n"
    "	inputScroll.setHasVerticalScroller(true)\n"
    "	inputScroll.setAutohidesScrollers(true)\n"
    "	inputScroll.setScrollerStyle(1)\n"
    "	let input = $.NSTextView.alloc.initWithFrame($.NSMakeRect(0, 0, inputWidth, lineHeight))\n"
    "	input.setFont($.NSFont.systemFontOfSize(14))\n"
    "	input.setRichText(false)\n"
    "	input.setDrawsBackground(false)\n"
    "	input.setAllowsUndo(true)\n"
    "	input.setVerticallyResizable(true)\n"
    "	input.setAutoresizingMask(2)\n"
    "	inputScroll.setDocumentView(input)\n"
    "	inputBox.contentView.addSubview(inputScroll)\n"
    "\n"
    "	let sendButton = $.NSButton.alloc.initWithFrame($.NSMakeRect(width - 82, 12, 72, 32))\n"
    "	sendButton.setTitle('Send')\n"
    "	sendButton.setBezelStyle(1)\n"
    "	content.addSubview(sendButton)\n"
    "\n"
    "	let modelPopup = $.NSPopUpButton.alloc.initWithFramePullsDown($.NSMakeRect(width - 256, 15, 170, 26), false)\n"
    "	modelPopup.setControlSize(1)\n"
    "	modelPopup.setFont($.NSFont.systemFontOfSize(11))\n"
    "	models.forEach(model => modelPopup.addItemWithTitle(model.title))\n"
    "	content.addSubview(modelPopup)\n"
    "\n"
    "	let keysButton = $.NSButton.alloc.initWithFrame($.NSMakeRect(width - 70, height - 32, 58, 24))\n"
    "	keysButton.setTitle('Keys')\n"
    "	keysButton.setBezelStyle(1)\n"
    "	keysButton.setControlSize(1)\n"
    "	keysButton.setFont($.NSFont.systemFontOfSize(11))\n"
    "	content.addSubview(keysButton)\n"
    "\n"
    "	let selectedModel = () => models[Number(modelPopup.indexOfSelectedItem)]\n"
    "\n"
    "	// The C program owns key lookup and storage, so the key never appears in a process argument\n"
    "	let runKeyCommand = (command, provider, inputText) => {\n"
    "		let keyTask = $.NSTask.alloc.init\n"
    "		keyTask.setLaunchPath(executablePath)\n"
    "		keyTask.setArguments($([command, provider]))\n"
    "		let pipe = $.NSPipe.pipe\n"
    "		keyTask.setStandardInput(pipe)\n"
    "		keyTask.launch\n"
    "		if (inputText) pipe.fileHandleForWriting.writeData($(inputText).dataUsingEncoding($.NSUTF8StringEncoding))\n"
    "		pipe.fileHandleForWriting.closeFile\n"
    "		keyTask.waitUntilExit\n"
    "		return keyTask.terminationStatus == 0\n"
    "	}\n"
    "\n"
    "	let showAlert = (title, detail) => {\n"
    "		let alert = $.NSAlert.alloc.init\n"
    "		alert.setMessageText(title)\n"
    "		alert.setInformativeText(detail)\n"
    "		alert.runModal\n"
    "	}\n"
    "\n"
    "	let promptForKey = provider => {\n"
    "		let providerName = provider == 'gemini' ? 'Google Gemini' : 'OpenRouter'\n"
    "		let fileName = provider == 'gemini' ? '~/.coworker_key' : '~/.openrouter_key'\n"
    "		let alert = $.NSAlert.alloc.init\n"
    "		alert.setMessageText(providerName + ' API key')\n"
    "		alert.setInformativeText('Saved to ' + fileName + ', readable only by you.')\n"
    "		alert.addButtonWithTitle('Save')\n"
    "		alert.addButtonWithTitle('Cancel')\n"
    "		let field = $.NSSecureTextField.alloc.initWithFrame($.NSMakeRect(0, 0, 300, 24))\n"
    "		alert.setAccessoryView(field)\n"
    "		alert.window.setInitialFirstResponder(field)\n"
    "		app.activateIgnoringOtherApps(true)\n"
    "		if (alert.runModal != 1000) return false\n"
    "		let key = ObjC.unwrap(field.stringValue).trim()\n"
    "		if (key && runKeyCommand('--save-key', provider, key)) return true\n"
    "		showAlert('Key not saved', 'The key was empty, contained spaces, or the file could not be written.')\n"
    "		return false\n"
    "	}\n"
    "\n"
    "	// Small muted line under the user's bubble\n"
    "	let addSubtext = text => {\n"
    "		let attributes = $.NSMutableDictionary.alloc.init\n"
    "		attributes.setObjectForKey($.NSColor.tertiaryLabelColor, $.NSForegroundColorAttributeName)\n"
    "		attributes.setObjectForKey($.NSFont.systemFontOfSize(11), $.NSFontAttributeName)\n"
    "		let label = makeLabel('', 11)\n"
    "		label.setAttributedStringValue($.NSAttributedString.alloc.initWithStringAttributes(text, attributes))\n"
    "		let size = label.cell.cellSizeForBounds($.NSMakeRect(0, 0, width - 110, 100000))\n"
    "		let textWidth = Math.ceil(size.width)\n"
    "		let textHeight = Math.ceil(size.height)\n"
    "		label.setFrame($.NSMakeRect(width - textWidth - 24, messageTop - 6, textWidth, textHeight))\n"
    "		messageList.addSubview(label)\n"
    "		messageTop += textHeight + 6\n"
    "		scrollToEnd()\n"
    "	}\n"
    "\n"
    "	let readOutput = () => {\n"
    "		let raw = $.NSString.stringWithContentsOfFileEncodingError(outputPath, $.NSUTF8StringEncoding, $())\n"
    "		return ObjC.unwrap(raw) || ''\n"
    "	}\n"
    "\n"
    "	let showScout = text => {\n"
    "		if (scoutShown) return\n"
    "		let match = text.match(/\\[SCOUT: ([^\\n]*)\\]\\n/)\n"
    "		if (!match) return\n"
    "		scoutShown = true\n"
    "		addSubtext('Scout Round 1: ' + match[1])\n"
    "	}\n"
    "\n"
    "	// Grow the input with its text, then give the remaining space to the messages\n"
    "	let layoutInput = () => {\n"
    "		input.layoutManager.ensureLayoutForTextContainer(input.textContainer)\n"
    "		let usedHeight = input.layoutManager.usedRectForTextContainer(input.textContainer).size.height\n"
    "		let oneLine = Math.ceil(input.layoutManager.defaultLineHeightForFont(input.font))\n"
    "		let visibleHeight = Math.min(Math.max(Math.ceil(usedHeight), oneLine), oneLine * maxLines)\n"
    "		let boxHeight = visibleHeight + 14\n"
    "		let statusBottom = 12 + boxHeight + 4\n"
    "		inputBox.setFrameSize($.NSMakeSize(width - 274, boxHeight))\n"
    "		inputScroll.setFrame($.NSMakeRect(7, 7, inputWidth, visibleHeight))\n"
    "		spinner.setFrameOrigin($.NSMakePoint(16, statusBottom + 3))\n"
    "		status.setFrame($.NSMakeRect(38, statusBottom + 3, width - 54, 16))\n"
    "		let listBottom = statusBottom + statusHeight\n"
    "		messageScroll.setFrame($.NSMakeRect(0, listBottom, width, height - headerHeight - listBottom))\n"
    "		scrollToEnd()\n"
    "		input.scrollRangeToVisible(input.selectedRange)\n"
    "		content.setNeedsDisplay(true)\n"
    "	}\n"
    "\n"
    "	let send = () => {\n"
    "		if (task) return\n"
    "		let text = ObjC.unwrap(input.string).trim()\n"
    "		if (!text) return\n"
    "		let model = selectedModel()\n"
    "		// Ask before clearing the input, so cancelling keeps the message\n"
    "		if (!runKeyCommand('--has-key', model.provider) && !promptForKey(model.provider)) return\n"
    "		activeModel = model\n"
    "		scoutShown = false\n"
    "		addMessage(text, true)\n"
    "		input.setString('')\n"
    "		layoutInput()\n"
    "\n"
    "		outputPath = ObjC.unwrap($.NSTemporaryDirectory()) + 'coworker-' + Date.now() + '.log'\n"
    "		$.NSFileManager.defaultManager.createFileAtPathContentsAttributes(outputPath, $(), $())\n"
    "		let outputHandle = $.NSFileHandle.fileHandleForWritingAtPath(outputPath)\n"
    "		task = $.NSTask.alloc.init\n"
    "		task.setLaunchPath(executablePath)\n"
    "		task.setArguments($(['--model', model.id, text]))\n"
    "		task.setStandardOutput(outputHandle)\n"
    "		task.setStandardError(outputHandle)\n"
    "		task.launch\n"
    "\n"
    "		startTime = Date.now()\n"
    "		sendButton.setEnabled(false)\n"
    "		modelPopup.setEnabled(false)\n"
    "		keysButton.setEnabled(false)\n"
    "		spinner.startAnimation(null)\n"
    "		status.setStringValue('Working\\u2026')\n"
    "	}\n"
    "\n"
    "	let finish = () => {\n"
    "		let rawText = readOutput()\n"
    "		showScout(rawText)\n"
    "		rawText = rawText.replace(/\\[SCOUT: [^\\n]*\\]\\n/, '')\n"
    "		let tokenStr = ''\n"
    "		let tokenMatch = rawText.match(/\\[TOKENS: p=(\\d+), c=(\\d+), t=(\\d+)\\]/)\n"
    "		if (tokenMatch) {\n"
    "			tokenStr = ' \\u00b7 ' + tokenMatch[1] + ' in / ' + tokenMatch[2] + ' out tokens'\n"
    "			rawText = rawText.replace(tokenMatch[0], '')\n"
    "		}\n"
    "		let output = rawText.replace('Scouting project... ', '').replace('Thinking/Operating... ', '').trim()\n"
    "		let failed = task.terminationStatus != 0 || output.includes('[PATCH ERROR]') || output.includes('[NO ACTIONS PARSED]')\n"
    "		$.NSFileManager.defaultManager.removeItemAtPathError(outputPath, $())\n"
    "		task = null\n"
    "\n"
    "		if (output.length > 4000) output = output.slice(0, 4000) + '\\u2026'\n"
    "		addMessage(output || 'Finished with no output.', false)\n"
    "		spinner.stopAnimation(null)\n"
    "		sendButton.setEnabled(true)\n"
    "		modelPopup.setEnabled(true)\n"
    "		keysButton.setEnabled(true)\n"
    "		let seconds = Math.round((Date.now() - startTime) / 1000)\n"
    "		status.setStringValue((failed ? '\\u26a0\\ufe0f Finished with problems' : '\\u2705 Done') + ' in ' + seconds + 's \\u00b7 ' + activeModel.title + tokenStr)\n"
    "		let sound = $.NSSound.soundNamed(failed ? 'Basso' : 'Glass')\n"
    "		sound.play\n"
    "	}\n"
    "\n"
    "	ObjC.registerSubclass({\n"
    "		name: 'ChatController',\n"
    "		superclass: 'NSObject',\n"
    "		methods: {\n"
    "			'send:': {\n"
    "				types: ['void', ['id']],\n"
    "				implementation: () => send()\n"
    "			},\n"
    "			'poll:': {\n"
    "				types: ['void', ['id']],\n"
    "				implementation: () => {\n"
    "					if (!task) return\n"
    "					if (!task.isRunning) finish()\n"
    "					else if (!scoutShown) showScout(readOutput())\n"
    "				}\n"
    "			},\n"
    "			'showKeys:': {\n"
    "				types: ['void', ['id']],\n"
    "				implementation: () => promptForKey(selectedModel().provider)\n"
    "			},\n"
    "			'textDidChange:': {\n"
    "				types: ['void', ['id']],\n"
    "				implementation: () => layoutInput()\n"
    "			},\n"
    "			'textView:doCommandBySelector:': {\n"
    "				types: ['bool', ['id', 'selector']],\n"
    "				implementation: (textView, selector) => {\n"
    "					if (selector != 'insertNewline:') return false\n"
    "					// Shift+Return adds a line, Return sends\n"
    "					if (app.currentEvent.modifierFlags & (1 << 17)) {\n"
    "						textView.insertNewlineIgnoringFieldEditor(null)\n"
    "					} else {\n"
    "						send()\n"
    "					}\n"
    "					return true\n"
    "				}\n"
    "			},\n"
    "			'windowWillClose:': {\n"
    "				types: ['void', ['id']],\n"
    "				implementation: () => app.terminate(null)\n"
    "			}\n"
    "		}\n"
    "	})\n"
    "\n"
    "	let controller = $.ChatController.alloc.init\n"
    "	input.setDelegate(controller)\n"
    "	window.setDelegate(controller)\n"
    "	sendButton.setTarget(controller)\n"
    "	sendButton.setAction('send:')\n"
    "	keysButton.setTarget(controller)\n"
    "	keysButton.setAction('showKeys:')\n"
    "	$.NSTimer.scheduledTimerWithTimeIntervalTargetSelectorUserInfoRepeats(0.2, controller, 'poll:', null, true)\n"
    "\n"
    "	layoutInput()\n"
    "	window.makeKeyAndOrderFront(null)\n"
    "	window.makeFirstResponder(input)\n"
    "	app.activateIgnoringOtherApps(true)\n"
    "	app.run\n"
    "}\n";

static void ensure_app_bundle(char **argv) {
    char exe_path[1024];
    uint32_t size = sizeof(exe_path);
    if (_NSGetExecutablePath(exe_path, &size) != 0) return;
    
    char real_exe[1024];
    if (!realpath(exe_path, real_exe)) return;

    // Check if we are already inside an App Bundle structure (e.g. *.app/Contents/MacOS/*)
    if (strstr(real_exe, ".app/Contents/MacOS/") != NULL) return;

    // Construct proposed app name from executable name or default to "Coworker"
    char *base = strrchr(real_exe, '/');
    char app_name[256] = "Coworker";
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
            "    <string>com.coworker.%s</string>\n"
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
    /* Key helpers used by the chat window */
    if (argc == 3 && (strcmp(argv[1], "--has-key") == 0 || strcmp(argv[1], "--save-key") == 0)) {
        Provider provider = strcmp(argv[2], "openrouter") == 0 ? PROVIDER_OPENROUTER : PROVIDER_GEMINI;
        char key[512];
        int ok = strcmp(argv[1], "--has-key") == 0 ? load_key(provider, key, sizeof(key)) : save_key(provider);
        return ok ? 0 : 1;
    }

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
        execl("/usr/bin/osascript", "osascript", "-l", "JavaScript", "-e", CHAT_UI,
              exe_path, base + 1, (char *)NULL);
        perror("osascript");
        return 1;
    }
    const char *model = DEFAULT_MODEL;
    const char *instruction = argv[1];
    if (argc >= 4 && strcmp(argv[1], "--model") == 0) {
        model = argv[2];
        instruction = argv[3];
    }
    snprintf(instruction_buf, sizeof(instruction_buf), "%s", instruction);

    Provider provider = provider_for_model(model);
    char api_key[512];
    if (!load_key(provider, api_key, sizeof(api_key))) {
        fprintf(stderr, "Error: no API key for %s. Use the Keys button.\n",
                provider == PROVIDER_GEMINI ? "Gemini" : "OpenRouter");
        return 1;
    }

    Buffer ctx;
    buf_init(&ctx, MAX_CONTEXT);
    collect_files(".", &ctx);

    if (ctx.len > 4096) {
        printf("Scouting project... ");
        fflush(stdout);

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
            "Output a JSON array of relevant file paths needed to fulfill the instruction, e.g. [\"main.c\", \"worker.c\"].\n"
            "Output ONLY valid JSON and NO markdown formatting or prose.";

        Buffer scout_user;
        buf_init(&scout_user, scout_ctx.len + 2048);
        buf_append(&scout_user, "PROJECT SIGNATURES:\n", 20);
        buf_append(&scout_user, scout_ctx.data, scout_ctx.len);
        buf_append(&scout_user, "\nINSTRUCTION:\n", 14);
        buf_append(&scout_user, instruction_buf, strlen(instruction_buf));

        const char *scout_model = provider == PROVIDER_GEMINI ? SCOUT_GEMINI_MODEL : model;
        char *scout_raw = call_model(scout_model, api_key, scout_sys, scout_user.data, 2048, NULL, NULL);
            if (scout_raw) {
                Buffer target_ctx;
                buf_init(&target_ctx, MAX_CONTEXT);
                Buffer names;
                buf_init(&names, 1024);
                int selected = 0;
                pf_init(&pf, 32);
                scan_files_meta(".", &pf);
                for (size_t i = 0; i < pf.count; i++) {
                    if (strstr(scout_raw, pf.entries[i].path)) {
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
                printf("\n[SCOUT: %s]\n", selected ? names.data : "no match, sending all files");
                fflush(stdout);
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
        "You are an autonomous file-editing agent. Output ONLY XML action blocks and NO prose.\n"
        "1. Create/overwrite: <CREATE path=\"rel/path\">\nfile contents\n</CREATE>\n"
        "2. Edit existing: <PATCH path=\"rel/path\">\n<<<<<<< SEARCH\nexact old lines\n=======\nnew lines\n>>>>>>> REPLACE\n</PATCH>\n"
        "3. Delete: <DELETE path=\"rel/path\" />\n";

    Buffer user_msg;
    buf_init(&user_msg, ctx.len + 2048);
    buf_append(&user_msg, "PROJECT FILES:\n", 15);
    buf_append(&user_msg, ctx.data, ctx.len);
    buf_append(&user_msg, "\nINSTRUCTION:\n", 14);
    buf_append(&user_msg, instruction_buf, strlen(instruction_buf));

    printf("Thinking/Operating... ");
    fflush(stdout);

    int p_tokens = 0, c_tokens = 0;
    char *reply = call_model(model, api_key, sys_prompt, user_msg.data, 65536, &p_tokens, &c_tokens);
    if (!reply) return 1;

    if (p_tokens > 0 || c_tokens > 0) {
        printf("[TOKENS: p=%d, c=%d, t=%d]\n", p_tokens, c_tokens, p_tokens + c_tokens);
        fflush(stdout);
    }

    if (apply_actions(reply) == 0) {
        printf("[NO ACTIONS PARSED] Raw model reply:\n%s\n", reply);
    }

    free(reply);
    free(user_msg.data);
    free(ctx.data);
    return 0;
}
