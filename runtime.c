/* kalang native runtime.
 *
 * Compiled kalang programs are a single C file: this runtime followed by
 * generated code. No Python is involved at run time.
 *
 * Values are tagged structs. Heap objects (strings, lists, dicts,
 * tagged ok/err, functions) are allocated and never freed: a deliberate
 * arena/leak policy for a toy language. Integers are signed 64-bit;
 * overflow is a runtime error (the seed interpreter has arbitrary
 * precision integers, compiled programs do not).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <unistd.h>
#include <setjmp.h>
#include <ctype.h>

enum {
    K_UNBOUND = 0, K_NAP, K_BOOL, K_INT, K_FLOAT, K_STRING, K_LIST,
    K_DICT, K_TAGGED, K_FUNC, K_DURATION, K_TAILCALL
};

typedef struct Value Value;
struct Value {
    int kind;
    int64_t i;
    double f;
    void *ptr;
};

typedef struct {
    size_t len;          /* bytes */
    int ascii;
    char data[];
} KString;

typedef struct {
    size_t len, cap;
    Value *items;
} KList;

typedef struct {
    char *key;
    size_t klen;
    Value val;
} KEntry;

typedef struct {
    size_t len, cap;
    KEntry *entries;     /* insertion order, like the seed's dicts */
} KDict;

typedef struct {
    int tag;             /* 0 = ok, 1 = err */
    Value val;
} KTagged;

typedef struct KFunc KFunc;
struct KFunc {
    Value (*code)(Value *captured, Value *args);
    Value *captured;
    int ncaptured;
    const char *name;
    int arity;
    const char *const *param_names;   /* NULL entries for pattern params */
    Value *defaults;
    const int *has_default;
    const char *const *arg_types;
    int n_arg_types;
    const char *ret_type;
    int is_builtin;
};

typedef struct {
    Value func;
    Value *args;
    int nargs;
    const char *const *kwnames;
    Value *kwvals;
    int nkw;
    int line;
} KTailCall;

/* ---------------- errors and ? propagation ---------------- */
typedef struct KHandler {
    jmp_buf buf;
    int is_function;     /* 1: catches ? propagation; 0: catches errors */
    int active;
    struct KHandler *prev;
} KHandler;

static KHandler *k_handlers = NULL;
static char k_error_msg[1024];
static Value k_propagate_value;
static int k_call_line = 0;   /* call-site line for built-in errors */
static int k_propagate_line = 0;

/* Arena allocator: bump-allocate from large chunks, never free.
 * A 16-byte header records the size so k_realloc can copy. */
static char *k_arena = NULL;
static size_t k_arena_left = 0;
static void *k_malloc(size_t n) {
    if (n == 0) n = 1;
    size_t total = (n + 16 + 15) & ~(size_t)15;
    if (total > k_arena_left) {
        size_t chunk = total > (16u << 20) ? total : (16u << 20);
        k_arena = malloc(chunk);
        if (!k_arena) { fprintf(stderr, "kalang: out of memory\n"); exit(1); }
        k_arena_left = chunk;
    }
    char *base = k_arena;
    k_arena += total;
    k_arena_left -= total;
    *(size_t *)base = n;
    return base + 16;
}
static void *k_realloc(void *p, size_t n) {
    if (!p) return k_malloc(n);
    size_t old = *(size_t *)((char *)p - 16);
    void *fresh = k_malloc(n);
    memcpy(fresh, p, old < n ? old : n);
    return fresh;
}
static char *k_strdup_n(const char *s, size_t n) {
    char *p = k_malloc(n + 1);
    memcpy(p, s, n); p[n] = 0;
    return p;
}

static Value k_nap(void) { Value v = {K_NAP, 0, 0, NULL}; return v; }
static Value k_bool(int b) { Value v = {K_BOOL, b ? 1 : 0, 0, NULL}; return v; }
static Value k_int(int64_t i) { Value v = {K_INT, i, 0, NULL}; return v; }
static Value k_float(double f) { Value v = {K_FLOAT, 0, f, NULL}; return v; }
static Value k_duration(double s) { Value v = {K_DURATION, 0, s, NULL}; return v; }

static const char *k_type_name(Value v) {
    switch (v.kind) {
        case K_NAP: return "nap";
        case K_BOOL: return "bool";
        case K_INT: return "int";
        case K_FLOAT: return "float";
        case K_STRING: return "string";
        case K_LIST: return "list";
        case K_DICT: return "dict";
        case K_TAGGED: return ((KTagged *)v.ptr)->tag ? "err" : "ok";
        case K_FUNC: return "function";
        case K_DURATION: return "duration";
        default: return "value";
    }
}

static void k_error(int line, const char *fmt, ...) {
    char body[768];
    va_list ap; va_start(ap, fmt);
    vsnprintf(body, sizeof body, fmt, ap);
    va_end(ap);
    if (line > 0) snprintf(k_error_msg, sizeof k_error_msg, "%s at line %d", body, line);
    else snprintf(k_error_msg, sizeof k_error_msg, "%s", body);
    for (KHandler *h = k_handlers; h; h = h->prev)
        if (!h->is_function) longjmp(h->buf, 1);
    fprintf(stderr, "kalang: %s\n", k_error_msg);
    exit(1);
}

/* forward */
static char *k_show(Value v);
static char *k_show_quoted(Value v);

static Value k_propagate(Value v, int line) {
    if (v.kind == K_TAGGED) {
        KTagged *t = v.ptr;
        if (t->tag == 0) return t->val;
        k_propagate_value = t->val;
        k_propagate_line = line;
        for (KHandler *h = k_handlers; h; h = h->prev)
            if (h->is_function && h->active) longjmp(h->buf, 1);
        char *s = k_show(k_propagate_value);
        k_error(0, "error: %s", s);
    }
    k_error(line, "? needs an ok/err value");
    return k_nap();
}

/* ---------------- strings (UTF-8) ---------------- */
static int k_is_ascii(const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) if ((unsigned char)s[i] >= 128) return 0;
    return 1;
}
static Value k_string_n(const char *s, size_t n) {
    KString *str = k_malloc(sizeof(KString) + n + 1);
    str->len = n;
    str->ascii = k_is_ascii(s, n);
    memcpy(str->data, s, n); str->data[n] = 0;
    Value v = {K_STRING, 0, 0, str};
    return v;
}
static Value k_string(const char *s) { return k_string_n(s, strlen(s)); }
static KString *k_str(Value v) { return (KString *)v.ptr; }

/* byte offset of character index idx (0..charlen), or -1 */
static long k_char_offset(KString *s, long idx) {
    if (s->ascii) return idx <= (long)s->len ? idx : -1;
    long count = 0;
    size_t i = 0;
    while (i < s->len) {
        if (count == idx) return (long)i;
        unsigned char c = s->data[i];
        i += (c < 128) ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        count++;
    }
    return count == idx ? (long)s->len : -1;
}
static long k_char_len(KString *s) {
    if (s->ascii) return (long)s->len;
    long count = 0;
    for (size_t i = 0; i < s->len; i++)
        if (((unsigned char)s->data[i] & 0xC0) != 0x80) count++;
    return count;
}
static Value k_string_concat(Value a, Value b) {
    KString *x = k_str(a), *y = k_str(b);
    KString *r = k_malloc(sizeof(KString) + x->len + y->len + 1);
    r->len = x->len + y->len;
    r->ascii = x->ascii && y->ascii;
    memcpy(r->data, x->data, x->len);
    memcpy(r->data + x->len, y->data, y->len);
    r->data[r->len] = 0;
    Value v = {K_STRING, 0, 0, r};
    return v;
}

/* ---------------- lists and dicts ---------------- */
static KList *k_new_list(void) {
    KList *l = k_malloc(sizeof(KList));
    l->len = l->cap = 0; l->items = NULL;
    return l;
}
static void k_list_push_raw(KList *l, Value v) {
    if (l->len == l->cap) {
        l->cap = l->cap ? l->cap * 2 : 8;
        l->items = k_realloc(l->items, l->cap * sizeof(Value));
    }
    l->items[l->len++] = v;
}
static Value k_list_from(Value *items, int n) {
    KList *l = k_new_list();
    for (int i = 0; i < n; i++) k_list_push_raw(l, items[i]);
    Value v = {K_LIST, 0, 0, l};
    return v;
}
static Value k_list_slice_copy(KList *l, long start, long end) {
    KList *r = k_new_list();
    for (long i = start; i < end; i++) k_list_push_raw(r, l->items[i]);
    Value v = {K_LIST, 0, 0, r};
    return v;
}

static KDict *k_new_dict(void) {
    KDict *d = k_malloc(sizeof(KDict));
    d->len = d->cap = 0; d->entries = NULL;
    return d;
}
static long k_dict_find(KDict *d, const char *key, size_t klen) {
    for (size_t i = 0; i < d->len; i++)
        if (d->entries[i].klen == klen && memcmp(d->entries[i].key, key, klen) == 0)
            return (long)i;
    return -1;
}
static void k_dict_set(KDict *d, const char *key, size_t klen, Value val) {
    long i = k_dict_find(d, key, klen);
    if (i >= 0) { d->entries[i].val = val; return; }
    if (d->len == d->cap) {
        d->cap = d->cap ? d->cap * 2 : 8;
        d->entries = k_realloc(d->entries, d->cap * sizeof(KEntry));
    }
    d->entries[d->len].key = k_strdup_n(key, klen);
    d->entries[d->len].klen = klen;
    d->entries[d->len].val = val;
    d->len++;
}
static Value k_dict_from(Value *keys, Value *vals, int n, int line) {
    KDict *d = k_new_dict();
    for (int i = 0; i < n; i++) {
        if (keys[i].kind != K_STRING) k_error(line, "dict keys must be strings");
        KString *k = k_str(keys[i]);
        k_dict_set(d, k->data, k->len, vals[i]);
    }
    Value v = {K_DICT, 0, 0, d};
    return v;
}

static Value k_tagged(int tag, Value inner) {
    KTagged *t = k_malloc(sizeof(KTagged));
    t->tag = tag; t->val = inner;
    Value v = {K_TAGGED, 0, 0, t};
    return v;
}

/* ---------------- show ---------------- */
typedef struct { char *buf; size_t len, cap; } KBuf;
static void k_buf_add(KBuf *b, const char *s, size_t n) {
    if (b->len + n + 1 > b->cap) {
        b->cap = (b->len + n + 1) * 2;
        b->buf = k_realloc(b->buf, b->cap);
    }
    memcpy(b->buf + b->len, s, n);
    b->len += n; b->buf[b->len] = 0;
}
static void k_buf_adds(KBuf *b, const char *s) { k_buf_add(b, s, strlen(s)); }

/* Python-repr-style float: shortest round-trip, 1.0 not 1,
   fixed notation for exponents in [-4, 16), scientific outside. */
static void k_format_float(char *out, size_t outsz, double f) {
    if (isinf(f)) { snprintf(out, outsz, "%s", f > 0 ? "inf" : "-inf"); return; }
    if (isnan(f)) { snprintf(out, outsz, "nan"); return; }
    char sci[64];
    int prec = 17;
    for (int p = 1; p <= 17; p++) {
        snprintf(sci, sizeof sci, "%.*e", p - 1, f);
        if (strtod(sci, NULL) == f) { prec = p; break; }
    }
    snprintf(sci, sizeof sci, "%.*e", prec - 1, f);
    char *epos = strchr(sci, 'e');
    int exp10 = atoi(epos + 1);
    char digits[32];
    int nd = 0, neg = 0;
    for (char *c = sci; c < epos; c++) {
        if (*c == '-') neg = 1;
        else if (*c != '.') digits[nd++] = *c;
    }
    digits[nd] = 0;
    while (nd > 1 && digits[nd - 1] == '0') digits[--nd] = 0;
    char *o = out;
    char *end = out + outsz - 1;
    if (neg && o < end) *o++ = '-';
    if (exp10 >= -4 && exp10 < 16) {
        if (exp10 >= nd - 1) {
            for (int i = 0; i < nd && o < end; i++) *o++ = digits[i];
            for (int i = nd - 1; i < exp10 && o < end; i++) *o++ = '0';
            if (o + 2 <= end) { *o++ = '.'; *o++ = '0'; }
        } else if (exp10 >= 0) {
            for (int i = 0; i <= exp10 && o < end; i++) *o++ = digits[i];
            if (o < end) *o++ = '.';
            for (int i = exp10 + 1; i < nd && o < end; i++) *o++ = digits[i];
        } else {
            if (o + 2 <= end) { *o++ = '0'; *o++ = '.'; }
            for (int i = 0; i < -exp10 - 1 && o < end; i++) *o++ = '0';
            for (int i = 0; i < nd && o < end; i++) *o++ = digits[i];
        }
    } else {
        if (o < end) *o++ = digits[0];
        if (nd > 1) {
            if (o < end) *o++ = '.';
            for (int i = 1; i < nd && o < end; i++) *o++ = digits[i];
        }
        o += snprintf(o, (size_t)(end - o + 1), "e%+03d", exp10);
    }
    *o = 0;
}

static void k_show_into(KBuf *b, Value v, int quoted);
static void k_show_into(KBuf *b, Value v, int quoted) {
    char tmp[128];
    switch (v.kind) {
        case K_NAP: k_buf_adds(b, "nap"); break;
        case K_BOOL: k_buf_adds(b, v.i ? "true" : "false"); break;
        case K_INT: snprintf(tmp, sizeof tmp, "%lld", (long long)v.i); k_buf_adds(b, tmp); break;
        case K_FLOAT: k_format_float(tmp, sizeof tmp, v.f); k_buf_adds(b, tmp); break;
        case K_DURATION: {
            /* seed: f"{seconds}s" with Python float str */
            k_format_float(tmp, sizeof tmp, v.f);
            k_buf_adds(b, tmp); k_buf_adds(b, "s");
            break;
        }
        case K_STRING: {
            KString *s = k_str(v);
            if (quoted) k_buf_adds(b, "\"");
            k_buf_add(b, s->data, s->len);
            if (quoted) k_buf_adds(b, "\"");
            break;
        }
        case K_LIST: {
            KList *l = v.ptr;
            k_buf_adds(b, "[");
            for (size_t i = 0; i < l->len; i++) {
                if (i) k_buf_adds(b, " ");
                k_show_into(b, l->items[i], 1);
            }
            k_buf_adds(b, "]");
            break;
        }
        case K_DICT: {
            KDict *d = v.ptr;
            k_buf_adds(b, "{");
            for (size_t i = 0; i < d->len; i++) {
                if (i) k_buf_adds(b, " ");
                k_buf_adds(b, "\"");
                k_buf_add(b, d->entries[i].key, d->entries[i].klen);
                k_buf_adds(b, "\" ");
                k_show_into(b, d->entries[i].val, 1);
            }
            k_buf_adds(b, "}");
            break;
        }
        case K_TAGGED: {
            KTagged *t = v.ptr;
            k_buf_adds(b, t->tag ? "err " : "ok ");
            k_show_into(b, t->val, 1);
            break;
        }
        case K_FUNC:
            snprintf(tmp, sizeof tmp, "<function %s>", ((KFunc *)v.ptr)->name);
            k_buf_adds(b, tmp);
            break;
        default: k_buf_adds(b, "value"); break;
    }
}
static char *k_show(Value v) {
    KBuf b = {NULL, 0, 0};
    k_show_into(&b, v, 0);
    return b.buf ? b.buf : k_strdup_n("", 0);
}
static char *k_show_quoted(Value v) {
    KBuf b = {NULL, 0, 0};
    k_show_into(&b, v, 1);
    return b.buf ? b.buf : k_strdup_n("", 0);
}

/* ---------------- equality and operators ---------------- */
static int k_strict_equal(Value a, Value b) {
    if (a.kind != b.kind) return 0;
    switch (a.kind) {
        case K_NAP: return 1;
        case K_BOOL: case K_INT: return a.i == b.i;
        case K_FLOAT: case K_DURATION: return a.f == b.f;
        case K_STRING: {
            KString *x = k_str(a), *y = k_str(b);
            return x->len == y->len && memcmp(x->data, y->data, x->len) == 0;
        }
        case K_LIST: {
            KList *x = a.ptr, *y = b.ptr;
            if (x->len != y->len) return 0;
            for (size_t i = 0; i < x->len; i++)
                if (!k_strict_equal(x->items[i], y->items[i])) return 0;
            return 1;
        }
        case K_DICT: {
            KDict *x = a.ptr, *y = b.ptr;
            if (x->len != y->len) return 0;
            for (size_t i = 0; i < x->len; i++) {
                long j = k_dict_find(y, x->entries[i].key, x->entries[i].klen);
                if (j < 0 || !k_strict_equal(x->entries[i].val, y->entries[j].val)) return 0;
            }
            return 1;
        }
        case K_TAGGED: {
            KTagged *x = a.ptr, *y = b.ptr;
            return x->tag == y->tag && k_strict_equal(x->val, y->val);
        }
        case K_FUNC: return a.ptr == b.ptr;
        default: return 0;
    }
}

static int k_is_number(Value v) { return v.kind == K_INT || v.kind == K_FLOAT; }
static double k_as_double(Value v) { return v.kind == K_INT ? (double)v.i : v.f; }

enum { KOP_ADD, KOP_SUB, KOP_MUL, KOP_DIV, KOP_FLOORDIV, KOP_MOD,
       KOP_EQ, KOP_LT, KOP_GT, KOP_LE, KOP_GE, KOP_CONCAT };
static const char *k_op_names[] = {"+", "-", "*", "/", "//", "%",
                                   "=", "<", ">", "<=", ">=", "++"};

static Value k_binary(int op, Value l, Value r, int line) {
    if (op == KOP_EQ) return k_bool(k_strict_equal(l, r));
    if (op == KOP_CONCAT) {
        if (l.kind == K_STRING && r.kind == K_STRING) return k_string_concat(l, r);
        if (l.kind == K_LIST && r.kind == K_LIST) {
            KList *x = l.ptr, *y = r.ptr, *out = k_new_list();
            for (size_t i = 0; i < x->len; i++) k_list_push_raw(out, x->items[i]);
            for (size_t i = 0; i < y->len; i++) k_list_push_raw(out, y->items[i]);
            Value v = {K_LIST, 0, 0, out};
            return v;
        }
        k_error(line, "++ needs two strings or two lists, got %s and %s",
                k_type_name(l), k_type_name(r));
    }
    if (op >= KOP_LT && op <= KOP_GE) {
        if (l.kind != r.kind ||
            (l.kind != K_INT && l.kind != K_FLOAT && l.kind != K_STRING))
            k_error(line, "cannot compare %s and %s", k_type_name(l), k_type_name(r));
        int cmp;
        if (l.kind == K_STRING) {
            KString *x = k_str(l), *y = k_str(r);
            size_t n = x->len < y->len ? x->len : y->len;
            cmp = memcmp(x->data, y->data, n);
            if (cmp == 0) cmp = x->len < y->len ? -1 : x->len > y->len ? 1 : 0;
        } else {
            double x = k_as_double(l), y = k_as_double(r);
            cmp = x < y ? -1 : x > y ? 1 : 0;
            if (l.kind == K_INT) cmp = l.i < r.i ? -1 : l.i > r.i ? 1 : 0;
        }
        return k_bool(op == KOP_LT ? cmp < 0 : op == KOP_GT ? cmp > 0 :
                      op == KOP_LE ? cmp <= 0 : cmp >= 0);
    }
    if (!k_is_number(l) || !k_is_number(r))
        k_error(line, "%s needs numbers, got %s and %s",
                k_op_names[op], k_type_name(l), k_type_name(r));
    if (l.kind == K_INT && r.kind == K_INT && op != KOP_DIV) {
        int64_t out;
        switch (op) {
            case KOP_ADD:
                if (__builtin_add_overflow(l.i, r.i, &out)) k_error(line, "integer overflow");
                return k_int(out);
            case KOP_SUB:
                if (__builtin_sub_overflow(l.i, r.i, &out)) k_error(line, "integer overflow");
                return k_int(out);
            case KOP_MUL:
                if (__builtin_mul_overflow(l.i, r.i, &out)) k_error(line, "integer overflow");
                return k_int(out);
            case KOP_FLOORDIV:
                if (r.i == 0) k_error(line, "division by zero");
                if (l.i == INT64_MIN && r.i == -1) k_error(line, "integer overflow");
                out = l.i / r.i;
                if ((l.i % r.i != 0) && ((l.i < 0) != (r.i < 0))) out--;
                return k_int(out);
            case KOP_MOD:
                if (r.i == 0) k_error(line, "division by zero");
                if (l.i == INT64_MIN && r.i == -1) return k_int(0);
                out = l.i % r.i;
                if (out != 0 && ((out < 0) != (r.i < 0))) out += r.i;
                return k_int(out);
        }
    }
    double x = k_as_double(l), y = k_as_double(r);
    switch (op) {
        case KOP_ADD: return k_float(x + y);
        case KOP_SUB: return k_float(x - y);
        case KOP_MUL: return k_float(x * y);
        case KOP_DIV:
            if (y == 0) k_error(line, "division by zero");
            return k_float(x / y);
        case KOP_FLOORDIV:
            if (y == 0) k_error(line, "division by zero");
            return k_float(floor(x / y));
        case KOP_MOD: {
            if (y == 0) k_error(line, "division by zero");
            double m = fmod(x, y);
            if (m != 0 && ((m < 0) != (y < 0))) m += y;
            return k_float(m);
        }
    }
    k_error(line, "unknown operator");
    return k_nap();
}

static Value k_negate(Value v, int line) {
    if (v.kind == K_INT) {
        if (v.i == INT64_MIN) k_error(line, "integer overflow");
        return k_int(-v.i);
    }
    if (v.kind == K_FLOAT) return k_float(-v.f);
    k_error(line, "- needs a number, got %s", k_type_name(v));
    return k_nap();
}
static int k_need_bool(Value v, const char *what, int line) {
    if (v.kind != K_BOOL) k_error(line, "%s needs true or false", what);
    return (int)v.i;
}

/* ---------------- index, mutate, range ---------------- */
static Value k_index(Value obj, Value key, int byte_mode, int line) {
    if (obj.kind == K_DICT) {
        KDict *d = obj.ptr;
        if (key.kind == K_STRING) {
            KString *k = k_str(key);
            long i = k_dict_find(d, k->data, k->len);
            if (i >= 0) return d->entries[i].val;
        }
        char *s = k_show_quoted(key);
        k_error(line, "no such key: %s", s);
    }
    if (obj.kind == K_LIST || obj.kind == K_STRING) {
        if (key.kind != K_INT) k_error(line, "index must be an integer");
        int64_t idx = key.i;
        if (obj.kind == K_LIST) {
            KList *l = obj.ptr;
            if (idx < 0) idx += (int64_t)l->len;
            if (idx < 0 || idx >= (int64_t)l->len)
                k_error(line, "index out of range: %lld", (long long)key.i);
            return l->items[idx];
        }
        KString *s = k_str(obj);
        if (byte_mode) {
            if (idx < 0) idx += (int64_t)s->len;
            if (idx < 0 || idx >= (int64_t)s->len)
                k_error(line, "index out of range: %lld", (long long)key.i);
            return k_int((unsigned char)s->data[idx]);
        }
        long clen = k_char_len(s);
        if (idx < 0) idx += clen;
        if (idx < 0 || idx >= clen)
            k_error(line, "index out of range: %lld", (long long)key.i);
        long start = k_char_offset(s, idx);
        long end = k_char_offset(s, idx + 1);
        return k_string_n(s->data + start, (size_t)(end - start));
    }
    k_error(line, "cannot index %s", k_type_name(obj));
    return k_nap();
}

static void k_mutate(Value obj, Value key, Value val, int line) {
    if (obj.kind == K_DICT && key.kind == K_STRING) {
        KString *k = k_str(key);
        k_dict_set(obj.ptr, k->data, k->len, val);
        return;
    }
    if (obj.kind == K_LIST && key.kind == K_INT) {
        KList *l = obj.ptr;
        int64_t idx = key.i;
        if (idx < 0) idx += (int64_t)l->len;
        if (idx < 0 || idx >= (int64_t)l->len)
            k_error(line, "index out of range: %lld", (long long)key.i);
        l->items[idx] = val;
        return;
    }
    k_error(line, "cannot assign into %s", k_type_name(obj));
}

static Value k_range(Value lo_v, Value hi_v, int line) {
    if (lo_v.kind != K_INT || hi_v.kind != K_INT)
        k_error(line, "range needs integers");
    int64_t lo = lo_v.i, hi = hi_v.i;
    int64_t step = hi >= lo ? 1 : -1;
    KList *l = k_new_list();
    for (int64_t i = lo;; i += step) {
        k_list_push_raw(l, k_int(i));
        if (i == hi) break;
    }
    Value v = {K_LIST, 0, 0, l};
    return v;
}

static Value k_bound(Value v, const char *name, int line) {
    if (v.kind == K_UNBOUND) k_error(line, "unbound name: %s", name);
    return v;
}

/* ---------------- functions and calls ---------------- */
static Value k_make_func(Value (*code)(Value *, Value *), Value *captured,
                         int ncaptured, const char *name, int arity,
                         const char *const *param_names, Value *defaults,
                         const int *has_default,
                         const char *const *arg_types, int n_arg_types,
                         const char *ret_type, int is_builtin) {
    KFunc *f = k_malloc(sizeof(KFunc));
    f->code = code; f->captured = captured; f->ncaptured = ncaptured;
    f->name = name; f->arity = arity; f->param_names = param_names;
    f->defaults = defaults; f->has_default = has_default;
    f->arg_types = arg_types; f->n_arg_types = n_arg_types;
    f->ret_type = ret_type; f->is_builtin = is_builtin;
    Value v = {K_FUNC, 0, 0, f};
    return v;
}

static Value *k_capture(int n, ...) {
    if (n == 0) return NULL;
    Value *arr = k_malloc(n * sizeof(Value));
    va_list ap; va_start(ap, n);
    for (int i = 0; i < n; i++) arr[i] = va_arg(ap, Value);
    va_end(ap);
    return arr;
}
static Value *k_value_array(int n, ...) {
    Value *arr = k_malloc((n ? n : 1) * sizeof(Value));
    va_list ap; va_start(ap, n);
    for (int i = 0; i < n; i++) arr[i] = va_arg(ap, Value);
    va_end(ap);
    return arr;
}

static void k_check_type(Value v, const char *wanted, const char *what, int line) {
    if (!wanted || strcmp(wanted, "any") == 0) return;
    if (strcmp(k_type_name(v), wanted) != 0)
        k_error(line, "type mismatch for %s: expected %s, got %s",
                what, wanted, k_type_name(v));
}

static Value k_apply(Value func_v, Value *args, int nargs,
                     const char *const *kwnames, Value *kwvals, int nkw,
                     int line);

static Value k_tailcall(Value func_v, Value *args, int nargs,
                        const char *const *kwnames, Value *kwvals, int nkw,
                        int line) {
    if (func_v.kind != K_FUNC) {
        char *s = k_show(func_v);
        k_error(line, "%s is not a function", s);
    }
    KTailCall *tc = k_malloc(sizeof(KTailCall));
    tc->func = func_v;
    tc->args = k_malloc((nargs ? nargs : 1) * sizeof(Value));
    memcpy(tc->args, args, nargs * sizeof(Value));
    tc->nargs = nargs; tc->kwnames = kwnames;
    tc->kwvals = kwvals; tc->nkw = nkw; tc->line = line;
    Value v = {K_TAILCALL, 0, 0, tc};
    return v;
}

static Value k_apply(Value func_v, Value *args, int nargs,
                     const char *const *kwnames, Value *kwvals, int nkw,
                     int line) {
    if (func_v.kind != K_FUNC) {
        char *s = k_show(func_v);
        k_error(line, "%s is not a function", s);
    }
    KHandler handler;
    handler.is_function = 1;
    handler.active = 1;
    handler.prev = k_handlers;
    k_handlers = &handler;
    if (setjmp(handler.buf)) {
        k_handlers = handler.prev;
        return k_tagged(1, k_propagate_value);
    }
    Value result;
    for (;;) {
        KFunc *f = func_v.ptr;
        if (nargs > f->arity) {
            k_handlers = handler.prev;
            k_error(line, "%s takes %d arguments, got %d", f->name, f->arity, nargs);
        }
        Value *slots = k_malloc((f->arity ? f->arity : 1) * sizeof(Value));
        int *filled = k_malloc((f->arity ? f->arity : 1) * sizeof(int));
        for (int i = 0; i < f->arity; i++) filled[i] = 0;
        for (int i = 0; i < nargs; i++) { slots[i] = args[i]; filled[i] = 1; }
        for (int i = 0; i < nkw; i++) {
            int idx = -1;
            if (f->param_names)
                for (int j = 0; j < f->arity; j++)
                    if (f->param_names[j] && strcmp(f->param_names[j], kwnames[i]) == 0)
                        idx = j;
            if (idx < 0) {
                k_handlers = handler.prev;
                k_error(line, "%s has no parameter named %s", f->name, kwnames[i]);
            }
            if (filled[idx]) {
                k_handlers = handler.prev;
                k_error(line, "%s got %s twice", f->name, kwnames[i]);
            }
            slots[idx] = kwvals[i]; filled[idx] = 1;
        }
        for (int i = 0; i < f->arity; i++) {
            if (!filled[i]) {
                if (f->has_default && f->has_default[i]) slots[i] = f->defaults[i];
                else {
                    const char *pname = (f->param_names && f->param_names[i])
                        ? f->param_names[i] : "argument";
                    char buf[128];
                    if (!(f->param_names && f->param_names[i]))
                        snprintf(buf, sizeof buf, "argument %d", i + 1), pname = buf;
                    k_handlers = handler.prev;
                    k_error(line, "missing argument: %s", pname);
                }
            }
        }
        for (int i = 0; i < f->n_arg_types && i < f->arity; i++)
            k_check_type(slots[i], f->arg_types[i], f->name, line);
        { int saved_line = k_call_line; k_call_line = line;
          result = f->code(f->captured, slots); k_call_line = saved_line; }
        if (result.kind != K_TAILCALL) {
            if (f->ret_type) k_check_type(result, f->ret_type, f->name, line);
            break;
        }
        KTailCall *tc = result.ptr;
        func_v = tc->func; args = tc->args; nargs = tc->nargs;
        kwnames = tc->kwnames; kwvals = tc->kwvals; nkw = tc->nkw;
        line = tc->line;
    }
    k_handlers = handler.prev;
    return result;
}

/* guard evaluation: ? inside a guard propagates past this function,
 * matching the seed, so the current function handler is muted. */
static void k_mute_handler(void) { if (k_handlers) k_handlers->active = 0; }
static void k_unmute_handler(void) { if (k_handlers) k_handlers->active = 1; }

/* ---------------- built-ins ---------------- */
static void k_need(Value v, const char *kind, const char *what, int line) {
    if (strcmp(k_type_name(v), kind) != 0)
        k_error(line, "%s needs %s, got %s", what, kind, k_type_name(v));
}
static void k_need2(Value v, const char *k1, const char *k2,
                    const char *what, int line) {
    const char *t = k_type_name(v);
    if (strcmp(t, k1) != 0 && strcmp(t, k2) != 0)
        k_error(line, "%s needs %s or %s, got %s", what, k1, k2, t);
}

static Value k_b_kana(Value *cap, Value *args) {
    (void)cap;
    char *s = k_show(args[0]);
    printf("%s\n", s);
    return k_nap();
}
static Value k_b_ask(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "string", "ask", k_call_line);
    KString *p = k_str(args[0]);
    fwrite(p->data, 1, p->len, stdout);
    fflush(stdout);
    char *line = NULL; size_t capn = 0;
    ssize_t n = getline(&line, &capn, stdin);
    if (n < 0) return k_string("");
    while (n > 0 && (line[n-1] == '\n' || line[n-1] == '\r')) n--;
    return k_string_n(line, (size_t)n);
}
static Value k_os_err(const char *path) {
    char buf[1024];
    snprintf(buf, sizeof buf, "[Errno %d] %s: '%s'", errno, strerror(errno), path);
    return k_tagged(1, k_string(buf));
}
static Value k_b_read(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "string", "read", k_call_line);
    const char *path = k_str(args[0])->data;
    FILE *f = fopen(path, "rb");
    if (!f) return k_os_err(path);
    KBuf b = {NULL, 0, 0};
    char chunk[8192]; size_t n;
    while ((n = fread(chunk, 1, sizeof chunk, f)) > 0) k_buf_add(&b, chunk, n);
    fclose(f);
    return k_tagged(0, k_string_n(b.buf ? b.buf : "", b.len));
}
static Value k_b_write(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "string", "write", k_call_line);
    k_need(args[1], "string", "write", k_call_line);
    const char *path = k_str(args[0])->data;
    FILE *f = fopen(path, "wb");
    if (!f) return k_os_err(path);
    KString *text = k_str(args[1]);
    fwrite(text->data, 1, text->len, f);
    fclose(f);
    return k_tagged(0, k_nap());
}
static Value k_b_env(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "string", "env", k_call_line);
    const char *name = k_str(args[0])->data;
    const char *val = getenv(name);
    if (val) return k_tagged(0, k_string(val));
    char buf[512];
    snprintf(buf, sizeof buf, "no such environment variable: %s", name);
    return k_tagged(1, k_string(buf));
}
static Value k_b_now(Value *cap, Value *args) {
    (void)cap; (void)args;
    time_t t = time(NULL);
    struct tm tmv;
    localtime_r(&t, &tmv);
    KDict *d = k_new_dict();
    k_dict_set(d, "year", 4, k_int(tmv.tm_year + 1900));
    k_dict_set(d, "month", 5, k_int(tmv.tm_mon + 1));
    k_dict_set(d, "day", 3, k_int(tmv.tm_mday));
    k_dict_set(d, "hour", 4, k_int(tmv.tm_hour));
    k_dict_set(d, "minute", 6, k_int(tmv.tm_min));
    k_dict_set(d, "second", 6, k_int(tmv.tm_sec));
    Value v = {K_DICT, 0, 0, d};
    return v;
}
static Value k_b_rand(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "int", "rand", k_call_line);
    if (args[0].i <= 0) k_error(k_call_line, "rand needs a positive integer");
    static int seeded = 0;
    if (!seeded) {
        seeded = 1;
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        srandom((unsigned)(ts.tv_nsec ^ ts.tv_sec ^ (getpid() << 16)));
    }
    int64_t n = args[0].i;
    int64_t limit = INT64_MAX - (INT64_MAX % n);
    int64_t r;
    do { r = ((int64_t)random() << 32) | (uint32_t)random(); } while (r >= limit);
    return k_int(r % n);
}
static Value k_b_sleep(Value *cap, Value *args) {
    (void)cap;
    double secs;
    if (args[0].kind == K_DURATION) secs = args[0].f;
    else if (k_is_number(args[0])) secs = k_as_double(args[0]);
    else { k_error(k_call_line, "sleep needs a duration like 1s or 500ms"); return k_nap(); }
    if (secs > 0) {
        struct timespec ts;
        ts.tv_sec = (time_t)secs;
        ts.tv_nsec = (long)((secs - (double)ts.tv_sec) * 1e9);
        nanosleep(&ts, NULL);
    }
    return k_nap();
}
static Value k_b_chars(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "string", "chars", k_call_line);
    KString *s = k_str(args[0]);
    KList *l = k_new_list();
    long clen = k_char_len(s);
    for (long i = 0; i < clen; i++) {
        long a = k_char_offset(s, i), b = k_char_offset(s, i + 1);
        k_list_push_raw(l, k_string_n(s->data + a, (size_t)(b - a)));
    }
    Value v = {K_LIST, 0, 0, l};
    return v;
}
static Value k_b_contains(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "string", "contains", k_call_line);
    k_need(args[1], "string", "contains", k_call_line);
    KString *s = k_str(args[0]), *sub = k_str(args[1]);
    if (sub->len == 0) return k_bool(1);
    if (sub->len > s->len) return k_bool(0);
    for (size_t i = 0; i + sub->len <= s->len; i++)
        if (memcmp(s->data + i, sub->data, sub->len) == 0) return k_bool(1);
    return k_bool(0);
}
static Value k_b_split(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "string", "split", k_call_line);
    k_need(args[1], "string", "split", k_call_line);
    KString *s = k_str(args[0]), *sep = k_str(args[1]);
    if (sep->len == 0) k_error(k_call_line, "empty separator");
    KList *l = k_new_list();
    size_t start = 0;
    for (size_t i = 0; i + sep->len <= s->len;) {
        if (memcmp(s->data + i, sep->data, sep->len) == 0) {
            k_list_push_raw(l, k_string_n(s->data + start, i - start));
            i += sep->len; start = i;
        } else i++;
    }
    k_list_push_raw(l, k_string_n(s->data + start, s->len - start));
    Value v = {K_LIST, 0, 0, l};
    return v;
}
static Value k_b_trim(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "string", "trim", k_call_line);
    KString *s = k_str(args[0]);
    size_t a = 0, b = s->len;
    while (a < b && isspace((unsigned char)s->data[a])) a++;
    while (b > a && isspace((unsigned char)s->data[b-1])) b--;
    return k_string_n(s->data + a, b - a);
}
static Value k_b_bytes(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "string", "bytes", k_call_line);
    KString *s = k_str(args[0]);
    KList *l = k_new_list();
    for (size_t i = 0; i < s->len; i++)
        k_list_push_raw(l, k_int((unsigned char)s->data[i]));
    Value v = {K_LIST, 0, 0, l};
    return v;
}
static Value k_b_join(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "string", "join", k_call_line);
    k_need(args[1], "list", "join", k_call_line);
    KString *sep = k_str(args[0]);
    KList *l = args[1].ptr;
    KBuf b = {NULL, 0, 0};
    for (size_t i = 0; i < l->len; i++) {
        k_need(l->items[i], "string", "join", k_call_line);
        if (i) k_buf_add(&b, sep->data, sep->len);
        KString *s = k_str(l->items[i]);
        k_buf_add(&b, s->data, s->len);
    }
    return k_string_n(b.buf ? b.buf : "", b.len);
}
static Value k_b_len(Value *cap, Value *args) {
    int byte_mode = cap && cap[0].i;
    if (args[0].kind == K_STRING) {
        KString *s = k_str(args[0]);
        return k_int(byte_mode ? (int64_t)s->len : k_char_len(s));
    }
    if (args[0].kind == K_LIST) return k_int((int64_t)((KList *)args[0].ptr)->len);
    if (args[0].kind == K_DICT) return k_int((int64_t)((KDict *)args[0].ptr)->len);
    k_error(k_call_line, "len needs string or list or dict, got %s", k_type_name(args[0]));
    return k_nap();
}
static Value k_b_num(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "string", "num", k_call_line);
    const char *s = k_str(args[0])->data;
    char *end;
    errno = 0;
    long long iv = strtoll(s, &end, 10);
    while (*end && isspace((unsigned char)*end)) end++;
    if (end != s && *end == 0 && errno != ERANGE) return k_tagged(0, k_int(iv));
    double fv = strtod(s, &end);
    while (*end && isspace((unsigned char)*end)) end++;
    if (end != s && *end == 0) return k_tagged(0, k_float(fv));
    char buf[512];
    snprintf(buf, sizeof buf, "not a number: %s", s);
    return k_tagged(1, k_string(buf));
}
static Value k_b_text(Value *cap, Value *args) {
    (void)cap;
    return k_string(k_show(args[0]));
}
static Value k_b_kind(Value *cap, Value *args) {
    (void)cap;
    return k_string(k_type_name(args[0]));
}
static Value k_b_keys(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "dict", "keys", k_call_line);
    KDict *d = args[0].ptr;
    KList *l = k_new_list();
    for (size_t i = 0; i < d->len; i++)
        k_list_push_raw(l, k_string_n(d->entries[i].key, d->entries[i].klen));
    Value v = {K_LIST, 0, 0, l};
    return v;
}
static Value k_b_has(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "dict", "has", k_call_line);
    if (args[1].kind != K_STRING) return k_bool(0);
    KString *k = k_str(args[1]);
    return k_bool(k_dict_find(args[0].ptr, k->data, k->len) >= 0);
}
static Value k_b_push(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "list", "push", k_call_line);
    k_list_push_raw(args[0].ptr, args[1]);
    return k_nap();
}
static long k_slice_bound(int64_t v, long len) {
    if (v < 0) v += len;
    if (v < 0) v = 0;
    if (v > len) v = len;
    return (long)v;
}
static Value k_b_slice(Value *cap, Value *args) {
    (void)cap;
    k_need2(args[0], "string", "list", "slice", k_call_line);
    k_need(args[1], "int", "slice", k_call_line);
    k_need(args[2], "int", "slice", k_call_line);
    if (args[0].kind == K_LIST) {
        KList *l = args[0].ptr;
        long a = k_slice_bound(args[1].i, (long)l->len);
        long b = k_slice_bound(args[2].i, (long)l->len);
        if (b < a) b = a;
        return k_list_slice_copy(l, a, b);
    }
    KString *s = k_str(args[0]);
    long clen = k_char_len(s);
    long a = k_slice_bound(args[1].i, clen);
    long b = k_slice_bound(args[2].i, clen);
    if (b < a) b = a;
    long ba = k_char_offset(s, a), bb = k_char_offset(s, b);
    return k_string_n(s->data + ba, (size_t)(bb - ba));
}
/* stable merge sort over an index array with a comparator context */
typedef int (*KCmp)(void *ctx, Value a, Value b);
static void k_mergesort(Value *items, Value *tmp, size_t lo, size_t hi,
                        KCmp cmp, void *ctx) {
    if (hi - lo < 2) return;
    size_t mid = lo + (hi - lo) / 2;
    k_mergesort(items, tmp, lo, mid, cmp, ctx);
    k_mergesort(items, tmp, mid, hi, cmp, ctx);
    size_t i = lo, j = mid, k = lo;
    while (i < mid && j < hi)
        tmp[k++] = cmp(ctx, items[i], items[j]) <= 0 ? items[i++] : items[j++];
    while (i < mid) tmp[k++] = items[i++];
    while (j < hi) tmp[k++] = items[j++];
    for (i = lo; i < hi; i++) items[i] = tmp[i];
}
static int k_cmp_scalar(void *ctx, Value a, Value b) {
    (void)ctx;
    if (a.kind == K_STRING) {
        KString *x = k_str(a), *y = k_str(b);
        size_t n = x->len < y->len ? x->len : y->len;
        int c = memcmp(x->data, y->data, n);
        if (c) return c;
        return x->len < y->len ? -1 : x->len > y->len ? 1 : 0;
    }
    if (a.kind == K_FLOAT) return a.f < b.f ? -1 : a.f > b.f ? 1 : 0;
    return a.i < b.i ? -1 : a.i > b.i ? 1 : 0;
}
static Value k_b_sort(Value *cap, Value *args) {
    (void)cap;
    k_need(args[0], "list", "sort", k_call_line);
    KList *l = args[0].ptr;
    int kind = -1;
    for (size_t i = 0; i < l->len; i++) {
        int k = l->items[i].kind;
        if (k != K_INT && k != K_FLOAT && k != K_STRING && k != K_BOOL)
            k_error(k_call_line, "sort needs a list of one comparable type");
        if (kind < 0) kind = k;
        else if (k != kind) k_error(k_call_line, "sort needs a list of one comparable type");
    }
    Value out = k_list_slice_copy(l, 0, (long)l->len);
    KList *r = out.ptr;
    if (r->len > 1) {
        Value *tmp = k_malloc(r->len * sizeof(Value));
        k_mergesort(r->items, tmp, 0, r->len, k_cmp_scalar, NULL);
    }
    return out;
}
typedef struct { Value *keys; Value *items; } KSortByCtx;
static int k_cmp_sort_by(void *ctx_v, Value a, Value b) {
    /* a and b are indices encoded as ints into ctx arrays */
    KSortByCtx *ctx = ctx_v;
    Value ka = ctx->keys[a.i], kb = ctx->keys[b.i];
    int c = strcmp(k_type_name(ka), k_type_name(kb));
    if (c) return c;
    if (ka.kind == K_INT || ka.kind == K_FLOAT || ka.kind == K_STRING ||
        ka.kind == K_BOOL)
        return k_cmp_scalar(NULL, ka, kb);
    return strcmp(k_show(ka), k_show(kb));
}
static Value k_b_sort_by(Value *cap, Value *args) {
    (void)cap;
    k_need(args[1], "list", "sort_by", k_call_line);
    KList *l = args[1].ptr;
    size_t n = l->len;
    Value *keys = k_malloc((n ? n : 1) * sizeof(Value));
    Value *order = k_malloc((n ? n : 1) * sizeof(Value));
    for (size_t i = 0; i < n; i++) {
        Value one[1] = {l->items[i]};
        keys[i] = k_apply(args[0], one, 1, NULL, NULL, 0, k_call_line);
        order[i] = k_int((int64_t)i);
    }
    KSortByCtx ctx = {keys, l->items};
    if (n > 1) {
        Value *tmp = k_malloc(n * sizeof(Value));
        k_mergesort(order, tmp, 0, n, k_cmp_sort_by, &ctx);
    }
    KList *r = k_new_list();
    for (size_t i = 0; i < n; i++) k_list_push_raw(r, l->items[order[i].i]);
    Value v = {K_LIST, 0, 0, r};
    return v;
}
static Value k_b_ok(Value *cap, Value *args) { (void)cap; return k_tagged(0, args[0]); }
static Value k_b_err(Value *cap, Value *args) { (void)cap; return k_tagged(1, args[0]); }

typedef struct {
    const char *name;
    int arity;
    const char *const *params;
    Value (*code)(Value *, Value *);
} KBuiltinDef;
static const char *const k_p_value[] = {"value"};
static const char *const k_p_prompt[] = {"prompt"};
static const char *const k_p_path[] = {"path"};
static const char *const k_p_path_text[] = {"path", "text"};
static const char *const k_p_name[] = {"name"};
static const char *const k_p_n[] = {"n"};
static const char *const k_p_duration[] = {"duration"};
static const char *const k_p_s[] = {"s"};
static const char *const k_p_s_sub[] = {"s", "sub"};
static const char *const k_p_s_sep[] = {"s", "sep"};
static const char *const k_p_sep_xs[] = {"sep", "xs"};
static const char *const k_p_x[] = {"x"};
static const char *const k_p_d[] = {"d"};
static const char *const k_p_d_key[] = {"d", "key"};
static const char *const k_p_xs_x[] = {"xs", "x"};
static const char *const k_p_slice[] = {"x", "start", "end"};
static const char *const k_p_xs[] = {"xs"};
static const char *const k_p_f_xs[] = {"f", "xs"};
static const KBuiltinDef k_builtins[] = {
    {"kana", 1, k_p_value, k_b_kana},
    {"ask", 1, k_p_prompt, k_b_ask},
    {"read", 1, k_p_path, k_b_read},
    {"write", 2, k_p_path_text, k_b_write},
    {"env", 1, k_p_name, k_b_env},
    {"now", 0, NULL, k_b_now},
    {"rand", 1, k_p_n, k_b_rand},
    {"sleep", 1, k_p_duration, k_b_sleep},
    {"chars", 1, k_p_s, k_b_chars},
    {"contains", 2, k_p_s_sub, k_b_contains},
    {"split", 2, k_p_s_sep, k_b_split},
    {"trim", 1, k_p_s, k_b_trim},
    {"bytes", 1, k_p_s, k_b_bytes},
    {"join", 2, k_p_sep_xs, k_b_join},
    {"len", 1, k_p_x, k_b_len},
    {"num", 1, k_p_s, k_b_num},
    {"text", 1, k_p_x, k_b_text},
    {"kind", 1, k_p_x, k_b_kind},
    {"keys", 1, k_p_d, k_b_keys},
    {"has", 2, k_p_d_key, k_b_has},
    {"push", 2, k_p_xs_x, k_b_push},
    {"slice", 3, k_p_slice, k_b_slice},
    {"sort", 1, k_p_xs, k_b_sort},
    {"sort_by", 2, k_p_f_xs, k_b_sort_by},
    {"ok", 1, k_p_value, k_b_ok},
    {"err", 1, k_p_value, k_b_err},
    {NULL, 0, NULL, NULL}
};
static Value k_builtin(const char *name, int byte_mode) {
    for (int i = 0; k_builtins[i].name; i++) {
        if (strcmp(k_builtins[i].name, name) == 0) {
            Value *cap = k_malloc(sizeof(Value));
            cap[0] = k_bool(byte_mode);
            return k_make_func(k_builtins[i].code, cap, 1, k_builtins[i].name,
                               k_builtins[i].arity, k_builtins[i].params,
                               NULL, NULL, NULL, 0, NULL, 1);
        }
    }
    k_error(0, "unbound name: %s", name);
    return k_nap();
}

/* pattern-match helpers used by generated code */
static int k_match_str_head(Value v, const char *prefix, size_t plen, Value *rest) {
    if (v.kind != K_STRING) return 0;
    KString *s = k_str(v);
    if (s->len < plen || memcmp(s->data, prefix, plen) != 0) return 0;
    *rest = k_string_n(s->data + plen, s->len - plen);
    return 1;
}
static int k_match_range(Value v, double lo, double hi) {
    if (!k_is_number(v)) return 0;
    double x = k_as_double(v);
    return lo <= x && x <= hi;
}
static int k_dict_get(Value v, const char *key, size_t klen, Value *out) {
    if (v.kind != K_DICT) return 0;
    long i = k_dict_find(v.ptr, key, klen);
    if (i < 0) return 0;
    *out = ((KDict *)v.ptr)->entries[i].val;
    return 1;
}
static void k_no_match(const char *name, Value *args, int nargs, int line) {
    KBuf b = {NULL, 0, 0};
    k_buf_adds(&b, "no matching rule for ");
    k_buf_adds(&b, name);
    k_buf_adds(&b, "(");
    for (int i = 0; i < nargs; i++) {
        if (i) k_buf_adds(&b, " ");
        k_show_into(&b, args[i], 1);
    }
    k_buf_adds(&b, ")");
    k_error(line, "%s", b.buf ? b.buf : "");
}
static void k_pattern_fail(Value v, int line) {
    char *s = k_show_quoted(v);
    k_error(line, "pattern does not match %s", s);
}
