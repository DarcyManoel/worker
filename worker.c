#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#include <mach-o/dyld.h>
#include <curl/curl.h>

#define MAX_CONTEXT (256 * 1024)
#define MAX_RESP    (512 * 1024)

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

/* Extract and concatenate all non-thought "text": "..." fields from Gemini's JSON response, and optional usage metadata */
static char *extract_gemini_response(const char *json, int *prompt_tokens, int *completion_tokens) {
    if (prompt_tokens) *prompt_tokens = 0;
    if (completion_tokens) *completion_tokens = 0;

    // Parse usageMetadata if present
    const char *usage = strstr(json, "\"usageMetadata\"");
    if (usage) {
        const char *pt = strstr(usage, "\"promptTokenCount\"");
        if (pt) {
            const char *colon = strchr(pt, ':');
            if (colon) {
                if (prompt_tokens) *prompt_tokens = atoi(colon + 1);
            }
        }
        const char *ct = strstr(usage, "\"candidatesTokenCount\"");
        if (ct) {
            const char *colon = strchr(ct, ':');
            if (colon) {
                if (completion_tokens) *completion_tokens = atoi(colon + 1);
            }
        }
    }

    Buffer out;
    buf_init(&out, 16384);
    int found = 0;

    const char *p = json;
    while ((p = strstr(p, "\"text\"")) != NULL) {
        const char *ahead = p + 6;
        const char *next_brace = strchr(ahead, '}');
        const char *thought = strstr(ahead, "\"thought\"");
        if (thought && (!next_brace || thought < next_brace)) {
            p = ahead;
            continue;
        }

        const char *colon = strchr(ahead, ':');
        if (!colon) break;
        const char *q = strchr(colon, '"');
        if (!q) break;
        q++;
        found = 1;

        while (*q && *q != '"') {
            if (*q == '\\' && *(q + 1)) {
                q++;
                if (*q == 'n')      buf_append(&out, "\n", 1);
                else if (*q == 'r') buf_append(&out, "\r", 1);
                else if (*q == 't') buf_append(&out, "\t", 1);
                else if (*q == 'u' && q[1] && q[2] && q[3] && q[4]) {
                    char hex[5] = { q[1], q[2], q[3], q[4], '\0' };
                    unsigned int code = (unsigned int)strtoul(hex, NULL, 16);
                    if (code < 0x80) {
                        char ch = (char)code;
                        buf_append(&out, &ch, 1);
                    } else if (code < 0x800) {
                        char utf8[2] = {
                            (char)(0xC0 | (code >> 6)),
                            (char)(0x80 | (code & 0x3F))
                        };
                        buf_append(&out, utf8, 2);
                    } else {
                        char utf8[3] = {
                            (char)(0xE0 | (code >> 12)),
                            (char)(0x80 | ((code >> 6) & 0x3F)),
                            (char)(0x80 | (code & 0x3F))
                        };
                        buf_append(&out, utf8, 3);
                    }
                    q += 4;
                } else {
                    buf_append(&out, q, 1);
                }
            } else {
                buf_append(&out, q, 1);
            }
            q++;
        }
        p = (*q == '"') ? q + 1 : q;
    }

    if (!found) {
        free(out.data);
        return NULL;
    }
    return out.data;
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

/* Recursively read project files into context buffer */
static void collect_files(const char *dir_path, Buffer *ctx) {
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
            collect_files(path, ctx);
        } else if (S_ISREG(st.st_mode) && is_code_file(ent->d_name) && st.st_size < 262144) {
            FILE *f = fopen(path, "rb");
            if (!f) continue;
            char *content = malloc(st.st_size + 1);
            size_t r = fread(content, 1, st.st_size, f);
            content[r] = '\0';
            fclose(f);

            const char *rel = (strncmp(path, "./", 2) == 0) ? path + 2 : path;
            buf_append(ctx, "\n--- FILE: ", 11);
            buf_append(ctx, rel, strlen(rel));
            buf_append(ctx, " ---\n", 5);
            buf_append(ctx, content, r);
            buf_append(ctx, "\n", 1);
            free(content);
        }
    }
    closedir(d);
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
    if (!pos) {
        fprintf(stderr, "[PATCH ERROR] SEARCH block not found in %s\n", path);
        free(buf);
        return;
    }

    FILE *out = fopen(path, "wb");
    fwrite(buf, 1, pos - buf, out);
    fwrite(replace, 1, strlen(replace), out);
    const char *tail = pos + strlen(search);
    fwrite(tail, 1, strlen(tail), out);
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
    "	let width = 480\n"
    "	let height = 600\n"
    "	let headerHeight = 36\n"
    "	let statusHeight = 26\n"
    "	let lineHeight = 18\n"
    "	let maxLines = 4\n"
    "	let messageTop = 12\n"
    "	let task = null\n"
    "	let outputPath = ''\n"
    "	let startTime = 0\n"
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
    "	header.setFrame($.NSMakeRect(16, height - 28, width - 32, 18))\n"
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
    "	let inputBox = $.NSBox.alloc.initWithFrame($.NSMakeRect(12, 12, width - 100, lineHeight + 14))\n"
    "	inputBox.setBoxType(4)\n"
    "	inputBox.setTitlePosition(0)\n"
    "	inputBox.setCornerRadius(10)\n"
    "	inputBox.setContentViewMargins($.NSMakeSize(0, 0))\n"
    "	inputBox.setBorderColor($.NSColor.separatorColor)\n"
    "	inputBox.setFillColor($.NSColor.textBackgroundColor)\n"
    "	content.addSubview(inputBox)\n"
    "\n"
    "	let inputWidth = width - 116\n"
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
    "	// Grow the input with its text, then give the remaining space to the messages\n"
    "	let layoutInput = () => {\n"
    "		input.layoutManager.ensureLayoutForTextContainer(input.textContainer)\n"
    "		let usedHeight = input.layoutManager.usedRectForTextContainer(input.textContainer).size.height\n"
    "		let oneLine = Math.ceil(input.layoutManager.defaultLineHeightForFont(input.font))\n"
    "		let visibleHeight = Math.min(Math.max(Math.ceil(usedHeight), oneLine), oneLine * maxLines)\n"
    "		let boxHeight = visibleHeight + 14\n"
    "		let statusBottom = 12 + boxHeight + 4\n"
    "		inputBox.setFrameSize($.NSMakeSize(width - 100, boxHeight))\n"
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
    "		addMessage(text, true)\n"
    "		input.setString('')\n"
    "		layoutInput()\n"
    "\n"
    "		outputPath = ObjC.unwrap($.NSTemporaryDirectory()) + 'coworker-' + Date.now() + '.log'\n"
    "		$.NSFileManager.defaultManager.createFileAtPathContentsAttributes(outputPath, $(), $())\n"
    "		let outputHandle = $.NSFileHandle.fileHandleForWritingAtPath(outputPath)\n"
    "		task = $.NSTask.alloc.init\n"
    "		task.setLaunchPath(executablePath)\n"
    "		task.setArguments($([text]))\n"
    "		task.setStandardOutput(outputHandle)\n"
    "		task.setStandardError(outputHandle)\n"
    "		task.launch\n"
    "\n"
    "		startTime = Date.now()\n"
    "		sendButton.setEnabled(false)\n"
    "		spinner.startAnimation(null)\n"
    "		status.setStringValue('Working\\u2026')\n"
    "	}\n"
    "\n"
    "	let finish = () => {\n"
    "		let raw = $.NSString.stringWithContentsOfFileEncodingError(outputPath, $.NSUTF8StringEncoding, $())\n"
    "		let rawText = (ObjC.unwrap(raw) || '')\n"
    "		let tokenMatch = rawText.match(/\\[TOKENS: p=(\\d+), c=(\\d+), t=(\\d+)\\]/)\n"
    "		let tokenStr = ''\n"
    "		if (tokenMatch) {\n"
    "			tokenStr = ' (Tokens: ' + tokenMatch[1] + ' prompt, ' + tokenMatch[2] + ' completion, ' + tokenMatch[3] + ' total)'\n"
    "			rawText = rawText.replace(tokenMatch[0], '')\n"
    "		}\n"
    "		let output = rawText.replace('Thinking/Operating... ', '').trim()\n"
    "		let failed = task.terminationStatus != 0 || output.includes('[PATCH ERROR]') || output.includes('[NO ACTIONS PARSED]')\n"
    "		$.NSFileManager.defaultManager.removeItemAtPathError(outputPath, $())\n"
    "		task = null\n"
    "\n"
    "		if (output.length > 4000) output = output.slice(0, 4000) + '\\u2026'\n"
    "		addMessage(output || 'Finished with no output.', false)\n"
    "		spinner.stopAnimation(null)\n"
    "		sendButton.setEnabled(true)\n"
    "		let seconds = Math.round((Date.now() - startTime) / 1000)\n"
    "		status.setStringValue((failed ? '\\u26a0\\ufe0f Finished with problems' : '\\u2705 Done') + ' in ' + seconds + 's' + tokenStr)\n"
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
    "					if (task && !task.isRunning) finish()\n"
    "				}\n"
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
    snprintf(instruction_buf, sizeof(instruction_buf), "%s", argv[1]);

    char key_buf[256] = {0};
    const char *api_key = getenv("GEMINI_API_KEY");
    if (!api_key || !*api_key) {
        const char *home = getenv("HOME");
        if (home) {
            char key_path[512];
            snprintf(key_path, sizeof(key_path), "%s/.coworker_key", home);
            FILE *kf = fopen(key_path, "r");
            if (kf) {
                if (fgets(key_buf, sizeof(key_buf), kf)) {
                    key_buf[strcspn(key_buf, "\r\n")] = '\0';
                    api_key = key_buf;
                }
                fclose(kf);
            }
        }
    }
    if (!api_key || !*api_key) {
        fprintf(stderr, "Error: GEMINI_API_KEY not set and ~/.coworker_key not found.\n");
        return 1;
    }

    Buffer ctx;
    buf_init(&ctx, MAX_CONTEXT);
    collect_files(".", &ctx);

    const char *sys_prompt =
        "You are an autonomous file-editing agent. Output ONLY XML action blocks and NO prose.\n"
        "1. Create/overwrite: <CREATE path=\"rel/path\">\\nfile contents\\n</CREATE>\n"
        "2. Edit existing: <PATCH path=\"rel/path\">\\n<<<<<<< SEARCH\\nexact old lines\\n=======\\nnew lines\\n>>>>>>> REPLACE\\n</PATCH>\n"
        "3. Delete: <DELETE path=\"rel/path\" />\n";

    Buffer user_msg;
    buf_init(&user_msg, ctx.len + 2048);
    buf_append(&user_msg, "PROJECT FILES:\n", 15);
    buf_append(&user_msg, ctx.data, ctx.len);
    buf_append(&user_msg, "\nINSTRUCTION:\n", 14);
    buf_append(&user_msg, instruction_buf, strlen(instruction_buf));

    Buffer payload;
    buf_init(&payload, user_msg.len + 2048);
    buf_append(&payload, "{\"system_instruction\":{\"parts\":[{\"text\":", 40);
    json_escape_append(&payload, sys_prompt);
    buf_append(&payload, "}]},\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":", 48);
    json_escape_append(&payload, user_msg.data);
    buf_append(&payload, "}]}],\"generationConfig\":{\"maxOutputTokens\":65536}}", 51);


    char url[512];
    snprintf(url, sizeof(url),
             "https://generativelanguage.%s/v1beta/models/gemini-3.5-flash-lite:generateContent",
             "googleapis.com");

    char key_header[256];
    snprintf(key_header, sizeof(key_header), "x-goog-api-key: %s", api_key);

    CURL *curl = curl_easy_init();
    Buffer resp;
    buf_init(&resp, MAX_RESP);

    struct curl_slist *headers = curl_slist_append(NULL, "Content-Type: application/json");
    headers = curl_slist_append(headers, key_header);

    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.data);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &resp);

    printf("Thinking/Operating... ");
    fflush(stdout);

    CURLcode res = curl_easy_perform(curl);

    char *reply = NULL;
    int p_tokens = 0, c_tokens = 0;
    if (res == CURLE_OK) {
        reply = extract_gemini_response(resp.data, &p_tokens, &c_tokens);
    }

    if (!reply) {
        fprintf(stderr, "API response error:\n%s\n", resp.data);
        return 1;
    }

    if (p_tokens > 0 || c_tokens > 0) {
        printf("[TOKENS: p=%d, c=%d, t=%d]\n", p_tokens, c_tokens, p_tokens + c_tokens);
        fflush(stdout);
    }

    if (apply_actions(reply) == 0) {
        printf("[NO ACTIONS PARSED] Raw model reply:\n%s\n", reply);
    }

    free(reply);
    free(resp.data);
    free(payload.data);
    free(user_msg.data);
    free(ctx.data);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    return 0;
}
