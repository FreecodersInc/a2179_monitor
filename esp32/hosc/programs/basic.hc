// Handheld OS BASIC Interpreter (BK-0010 / ZX Spectrum style)
// Written in Handheld OS C (hosc) and compiled directly to native Xtensa LX6 .hos.
// All I/O, memory, screen, haptic, and file access goes strictly through hos_api_t.

#define MAX_SRC 2048
#define MAX_LINES 96
#define MAX_STACK 8
#define HOS_O_RDONLY 1

int line_num[96];
int line_off[96];
int n_lines;

int vars[26];
int gosub_sp;
int gosub_ret[8];

int for_sp;
int for_var[8];
int for_end[8];
int for_step[8];
int for_line[8];

int rng_state = 12345;
char *src_buf;
int src_len;
char *p;
int cur_idx;
int halted;
int epd_dirty;
char out_buf[96];
int out_len;

void out_flush() {
    if (out_len > 0) {
        out_buf[out_len] = 0;
        hos_stdout_write(out_buf, out_len);
        out_len = 0;
    }
}

void out_ch(int c) {
    if (out_len >= 94) {
        out_flush();
    }
    out_buf[out_len] = c;
    out_len++;
}

void out_str(char *s) {
    while (*s) {
        out_ch(*s);
        s++;
    }
}

void out_int(int v) {
    char tmp[16];
    int n = 0;
    if (v < 0) {
        out_ch('-');
        v = -v;
    }
    if (v == 0) {
        out_ch('0');
        return;
    }
    while (v > 0) {
        tmp[n] = '0' + (v % 10);
        n++;
        v = v / 10;
    }
    while (n > 0) {
        n--;
        out_ch(tmp[n]);
    }
}

void int_to_str(int v, char *dst) {
    char tmp[16];
    int n = 0;
    int k = 0;
    if (v < 0) {
        dst[k] = '-';
        k++;
        v = -v;
    }
    if (v == 0) {
        dst[k] = '0';
        k++;
        dst[k] = 0;
        return;
    }
    while (v > 0) {
        tmp[n] = '0' + (v % 10);
        n++;
        v = v / 10;
    }
    while (n > 0) {
        n--;
        dst[k] = tmp[n];
        k++;
    }
    dst[k] = 0;
}

int upper(int c) {
    if (c >= 'a' && c <= 'z') return c - 32;
    return c;
}

int is_alpha(int c) {
    int u = upper(c);
    return u >= 'A' && u <= 'Z';
}

int is_digit(int c) {
    return c >= '0' && c <= '9';
}

void skip_ws() {
    while (*p == ' ' || *p == '\t') p++;
}

int match_kw(char *kw) {
    skip_ws();
    char *q = p;
    int i = 0;
    while (kw[i]) {
        if (upper(*q) != kw[i]) return 0;
        q++;
        i++;
    }
    if (is_alpha(*q) || is_digit(*q)) return 0;
    p = q;
    return 1;
}

int parse_int() {
    skip_ws();
    int v = 0;
    while (is_digit(*p)) {
        v = v * 10 + (*p - '0');
        p++;
    }
    return v;
}

int next_rnd(int n) {
    rng_state = rng_state * 1103515245 + 12345;
    int r = (rng_state >> 16) & 32767;
    if (n <= 0) return 0;
    return r % n;
}

int find_line(int num) {
    for (int i = 0; i < n_lines; i++) {
        if (line_num[i] == num) return i;
    }
    return -1;
}

// Forward declarations for recursive-descent expression parser
int eval_expr();

int eval_atom() {
    skip_ws();
    if (*p == '-') {
        p++;
        return -eval_atom();
    }
    if (*p == '(') {
        p++;
        int v = eval_expr();
        skip_ws();
        if (*p == ')') p++;
        return v;
    }
    if (is_digit(*p)) {
        return parse_int();
    }
    if (match_kw("RND")) {
        skip_ws();
        if (*p == '(') p++;
        int n = eval_expr();
        skip_ws();
        if (*p == ')') p++;
        return next_rnd(n);
    }
    if (match_kw("ABS")) {
        skip_ws();
        if (*p == '(') p++;
        int v = eval_expr();
        skip_ws();
        if (*p == ')') p++;
        if (v < 0) return -v;
        return v;
    }
    if (match_kw("INKEY")) {
        skip_ws();
        if (*p == '(') p++;
        int id = eval_expr();
        skip_ws();
        if (*p == ')') p++;
        if (id == 3) return hos_encoder_position();
        return hos_button_pressed(id);
    }
    if (match_kw("MILLIS")) {
        skip_ws();
        if (*p == '(') { p++; skip_ws(); if (*p == ')') p++; }
        return hos_millis();
    }
    if (is_alpha(*p)) {
        int idx = upper(*p) - 'A';
        p++;
        return vars[idx];
    }
    return 0;
}

int eval_term() {
    int v = eval_atom();
    while (1) {
        skip_ws();
        if (*p == '*') { p++; v = v * eval_atom(); }
        else if (*p == '/') {
            p++;
            int d = eval_atom();
            if (d != 0) v = v / d;
        }
        else if (*p == '%') {
            p++;
            int d = eval_atom();
            if (d != 0) v = v % d;
        }
        else break;
    }
    return v;
}

int eval_add() {
    int v = eval_term();
    while (1) {
        skip_ws();
        if (*p == '+') { p++; v = v + eval_term(); }
        else if (*p == '-') { p++; v = v - eval_term(); }
        else break;
    }
    return v;
}

int eval_expr() {
    int l = eval_add();
    skip_ws();
    if (*p == '=') {
        p++;
        return l == eval_add();
    }
    if (*p == '<') {
        p++;
        if (*p == '>') { p++; return l != eval_add(); }
        if (*p == '=') { p++; return l <= eval_add(); }
        return l < eval_add();
    }
    if (*p == '>') {
        p++;
        if (*p == '=') { p++; return l >= eval_add(); }
        return l > eval_add();
    }
    return l;
}

void exec_stmt() {
    skip_ws();
    if (*p == 0) return;

    if (match_kw("REM")) {
        return;
    }
    if (match_kw("END") || match_kw("STOP")) {
        halted = 1;
        return;
    }
    if (match_kw("CLS")) {
        hos_screen_clear(0);
        epd_dirty = 1;
        return;
    }
    if (match_kw("SHOW") || match_kw("FLUSH")) {
        hos_screen_flush();
        epd_dirty = 0;
        return;
    }
    if (match_kw("PLOT")) {
        int x = eval_expr();
        skip_ws(); if (*p == ',') p++;
        int y = eval_expr();
        hos_screen_pixel(x, y, 1);
        epd_dirty = 1;
        return;
    }
    if (match_kw("DRAW")) {
        int x = eval_expr();
        skip_ws(); if (*p == ',') p++;
        int y = eval_expr();
        skip_ws(); if (*p == ',') p++;
        int w = eval_expr();
        skip_ws(); if (*p == ',') p++;
        int h = eval_expr();
        hos_screen_rect(x, y, w, h, 1);
        epd_dirty = 1;
        return;
    }
    if (match_kw("TEXT") || match_kw("AT")) {
        int x = eval_expr();
        skip_ws(); if (*p == ',') p++;
        int y = eval_expr();
        skip_ws(); if (*p == ',') p++;
        skip_ws();
        char tbuf[48];
        if (*p == '"') {
            p++;
            int k = 0;
            while (*p && *p != '"' && k < 46) {
                tbuf[k] = *p;
                k++;
                p++;
            }
            tbuf[k] = 0;
            if (*p == '"') p++;
        } else {
            int val = eval_expr();
            int_to_str(val, tbuf);
        }
        hos_screen_text(x, y, tbuf);
        epd_dirty = 1;
        return;
    }
    if (match_kw("BEEP")) {
        int eff = 1;
        skip_ws();
        if (*p != 0) eff = eval_expr();
        hos_haptic_pulse(eff);
        return;
    }
    if (match_kw("WAIT")) {
        int ms = eval_expr();
        if (ms > 0 && ms <= 500) hos_sleep_ms(ms);
        return;
    }
    if (match_kw("PRINT")) {
        int need_nl = 1;
        while (1) {
            skip_ws();
            if (*p == 0) break;
            if (*p == '"') {
                p++;
                while (*p && *p != '"') {
                    out_ch(*p);
                    p++;
                }
                if (*p == '"') p++;
            } else {
                int v = eval_expr();
                out_int(v);
            }
            skip_ws();
            if (*p == ';') {
                p++;
                skip_ws();
                if (*p == 0) { need_nl = 0; break; }
            } else if (*p == ',') {
                p++;
                out_ch(' ');
            } else {
                break;
            }
        }
        if (need_nl) out_ch('\n');
        out_flush();
        return;
    }
    if (match_kw("GOTO")) {
        int target = eval_expr();
        int idx = find_line(target);
        if (idx >= 0) cur_idx = idx;
        else halted = 1;
        return;
    }
    if (match_kw("GOSUB")) {
        int target = eval_expr();
        int idx = find_line(target);
        if (idx >= 0 && gosub_sp < MAX_STACK) {
            gosub_ret[gosub_sp] = cur_idx;
            gosub_sp++;
            cur_idx = idx;
        } else {
            halted = 1;
        }
        return;
    }
    if (match_kw("RETURN")) {
        if (gosub_sp > 0) {
            gosub_sp--;
            cur_idx = gosub_ret[gosub_sp];
        } else {
            halted = 1;
        }
        return;
    }
    if (match_kw("FOR")) {
        skip_ws();
        int v = upper(*p) - 'A';
        p++;
        skip_ws(); if (*p == '=') p++;
        int start = eval_expr();
        match_kw("TO");
        int end = eval_expr();
        int step = 1;
        if (match_kw("STEP")) {
            step = eval_expr();
        }
        vars[v] = start;
        if (for_sp < MAX_STACK) {
            for_var[for_sp] = v;
            for_end[for_sp] = end;
            for_step[for_sp] = step;
            for_line[for_sp] = cur_idx;
            for_sp++;
        }
        return;
    }
    if (match_kw("NEXT")) {
        if (for_sp > 0) {
            int top = for_sp - 1;
            int v = for_var[top];
            int st = for_step[top];
            int nv = vars[v] + st;
            vars[v] = nv;
            int cont = 0;
            if (st >= 0 && nv <= for_end[top]) cont = 1;
            if (st < 0 && nv >= for_end[top]) cont = 1;
            if (cont) {
                cur_idx = for_line[top];
            } else {
                for_sp--;
            }
        }
        return;
    }
    if (match_kw("IF")) {
        int cond = eval_expr();
        match_kw("THEN");
        if (cond) {
            skip_ws();
            if (is_digit(*p)) {
                int target = parse_int();
                int idx = find_line(target);
                if (idx >= 0) cur_idx = idx;
                else halted = 1;
            } else {
                exec_stmt();
            }
        }
        return;
    }

    // LET V = expr  or bare V = expr
    match_kw("LET");
    skip_ws();
    if (is_alpha(*p)) {
        int v = upper(*p) - 'A';
        p++;
        skip_ws();
        if (*p == '=') {
            p++;
            vars[v] = eval_expr();
        }
    }
}

void index_lines() {
    n_lines = 0;
    int i = 0;
    while (i < src_len && n_lines < MAX_LINES) {
        while (i < src_len && (src_buf[i] == ' ' || src_buf[i] == '\t' || src_buf[i] == '\r' || src_buf[i] == '\n')) {
            i++;
        }
        if (i >= src_len) break;
        int num = 0;
        int has_num = 0;
        while (i < src_len && is_digit(src_buf[i])) {
            num = num * 10 + (src_buf[i] - '0');
            has_num = 1;
            i++;
        }
        int body_start = i;
        while (i < src_len && src_buf[i] != '\n' && src_buf[i] != '\r') {
            i++;
        }
        src_buf[i] = 0;
        if (i < src_len) i++;
        if (has_num) {
            line_num[n_lines] = num;
            line_off[n_lines] = body_start;
            n_lines++;
        }
    }
    // Insertion sort lines by line number
    for (int a = 1; a < n_lines; a++) {
        int kn = line_num[a];
        int ko = line_off[a];
        int b = a - 1;
        while (b >= 0 && line_num[b] > kn) {
            line_num[b + 1] = line_num[b];
            line_off[b + 1] = line_off[b];
            b--;
        }
        line_num[b + 1] = kn;
        line_off[b + 1] = ko;
    }
}

int main() {
    src_buf = hos_mem_alloc(MAX_SRC);
    if (!src_buf) {
        hos_log("basic: no mem");
        return 1;
    }
    src_len = 0;
    if (hos_stdin_avail() > 0) {
        int got = hos_stdin_read(src_buf, MAX_SRC - 1);
        if (got > 0) src_len = got;
    } else {
        int fd = hos_fs_open("program.bas", HOS_O_RDONLY);
        if (fd >= 0) {
            int got = hos_fs_read(fd, src_buf, MAX_SRC - 1);
            hos_fs_close(fd);
            if (got > 0) src_len = got;
        }
    }
    src_buf[src_len] = 0;
    if (src_len == 0) {
        hos_log("basic: empty program");
        hos_mem_free(src_buf);
        return 2;
    }

    index_lines();
    cur_idx = 0;
    gosub_sp = 0;
    for_sp = 0;
    halted = 0;
    epd_dirty = 0;
    out_len = 0;

    int steps = 0;
    while (!halted && cur_idx < n_lines && steps < 50000) {
        p = src_buf + line_off[cur_idx];
        cur_idx++;
        exec_stmt();
        steps++;
        if ((steps & 63) == 0) hos_yield();
    }
    out_flush();
    if (epd_dirty) {
        hos_screen_flush();
    }
    hos_mem_free(src_buf);
    return 0;
}
