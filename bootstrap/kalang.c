/* kalang native runtime.
 *
 * Compiled kalang programs are a single C file: this runtime followed by
 * generated code. Compiled programs stand alone.
 *
 * Values are tagged structs. Heap objects (strings, lists, dicts,
 * tagged ok/err, functions) are allocated and never freed: a deliberate
 * arena/leak policy for a toy language. Integers are signed 64-bit;
 * overflow is a runtime error.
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

/* Repr-style float: shortest round-trip, 1.0 not 1,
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
            /* duration text: "<seconds>s" */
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



/* ---- generated by kalang compiler ---- */


static Value fn_m0_map(Value *captured, Value *args);
static Value fn_m0_filter(Value *captured, Value *args);
static Value fn_m0_fold(Value *captured, Value *args);
static Value fn_m0_sum(Value *captured, Value *args);
static Value fn_m0_product(Value *captured, Value *args);
static Value fn_m0__reverse_acc(Value *captured, Value *args);
static Value fn_m0_reverse(Value *captured, Value *args);
static Value fn_m0_any(Value *captured, Value *args);
static Value fn_m0_all(Value *captured, Value *args);
static Value fn_m1_make_nap(Value *captured, Value *args);
static Value fn_m1_make_tag(Value *captured, Value *args);
static Value fn_m1_tag_of(Value *captured, Value *args);
static Value fn_m1_tagged_value(Value *captured, Value *args);
static Value fn_m1_make_tok(Value *captured, Value *args);
static Value fn_m1_make_node(Value *captured, Value *args);
static Value fn_m1_make_part(Value *captured, Value *args);
static Value fn_m1_is_tagged(Value *captured, Value *args);
static Value fn_m1_kind_of(Value *captured, Value *args);
static Value fn_m1_is_nap(Value *captured, Value *args);
static Value fn_m1_show_value(Value *captured, Value *args);
static Value fn_m1_show_quoted(Value *captured, Value *args);
static Value fn_m1_show_dict(Value *captured, Value *args);
static Value fn_lambda_1(Value *captured, Value *args);
static Value fn_m1_strict_eq(Value *captured, Value *args);
static Value fn_m1_list_eq(Value *captured, Value *args);
static Value fn_lambda_2(Value *captured, Value *args);
static Value fn_m1_zip_pairs(Value *captured, Value *args);
static Value fn_m1_dict_eq(Value *captured, Value *args);
static Value fn_lambda_3(Value *captured, Value *args);
static Value fn_m1_is_digit(Value *captured, Value *args);
static Value fn_m1_is_alpha(Value *captured, Value *args);
static Value fn_m1_is_ident_char(Value *captured, Value *args);
static Value fn_m1_is_space(Value *captured, Value *args);
static Value fn_m1_starts_at(Value *captured, Value *args);
static Value fn_m1_char_in(Value *captured, Value *args);
static Value fn_m1_lex_all(Value *captured, Value *args);
static Value fn_m1_lex_loop(Value *captured, Value *args);
static Value fn_m1_finish_lex(Value *captured, Value *args);
static Value fn_m1_lex_more(Value *captured, Value *args);
static Value fn_m1_lex_step(Value *captured, Value *args);
static Value fn_m1_lex_eof(Value *captured, Value *args);
static Value fn_m1_lex_dispatch(Value *captured, Value *args);
static Value fn_m1_skip_comment(Value *captured, Value *args);
static Value fn_m1_scan_ident(Value *captured, Value *args);
static Value fn_m1_lex_ident(Value *captured, Value *args);
static Value fn_m1_scan_digits(Value *captured, Value *args);
static Value fn_m1_lex_number(Value *captured, Value *args);
static Value fn_m1_duration_unit(Value *captured, Value *args);
static Value fn_m1_ident_at(Value *captured, Value *args);
static Value fn_m1_lex_duration(Value *captured, Value *args);
static Value fn_m1_lex_plain_number(Value *captured, Value *args);
static Value fn_m1_lex_symbol(Value *captured, Value *args);
static Value fn_m1_lex_two_symbol(Value *captured, Value *args);
static Value fn_m1_lex_one_symbol(Value *captured, Value *args);
static Value fn_m1_lex_push_symbol(Value *captured, Value *args);
static Value fn_m1_lex_bad_char(Value *captured, Value *args);
static Value fn_m1_lex_string(Value *captured, Value *args);
static Value fn_m1_scan_string(Value *captured, Value *args);
static Value fn_m1_finish_string(Value *captured, Value *args);
static Value fn_m1_flush_buf(Value *captured, Value *args);
static Value fn_m1_scan_string_char(Value *captured, Value *args);
static Value fn_m1_scan_escape(Value *captured, Value *args);
static Value fn_m1_scan_interp(Value *captured, Value *args);
static Value fn_m1_scan_brace_escape(Value *captured, Value *args);
static Value fn_m1_scan_interp_expr(Value *captured, Value *args);
static Value fn_m1_find_close_brace(Value *captured, Value *args);
static Value fn_m1_scan_plain_char(Value *captured, Value *args);
static Value fn_m1_make_line(Value *captured, Value *args);
static Value fn_m1_trim_left(Value *captured, Value *args);
static Value fn_m1_scan_spaces(Value *captured, Value *args);
static Value fn_m1_trim_right(Value *captured, Value *args);
static Value fn_m1_scan_spaces_back(Value *captured, Value *args);
static Value fn_m1_strip_text(Value *captured, Value *args);
static Value fn_m1_expand_tabs(Value *captured, Value *args);
static Value fn_lambda_4(Value *captured, Value *args);
static Value fn_m1_count_indent(Value *captured, Value *args);
static Value fn_m1_split_physical(Value *captured, Value *args);
static Value fn_m1_split_physical_loop(Value *captured, Value *args);
static Value fn_m1_finish_physical(Value *captured, Value *args);
static Value fn_m1_split_at_newline(Value *captured, Value *args);
static Value fn_m1_count_triple(Value *captured, Value *args);
static Value fn_m1_bracket_depth(Value *captured, Value *args);
static Value fn_m1_scan_depth(Value *captured, Value *args);
static Value fn_m1_scan_depth_char(Value *captured, Value *args);
static Value fn_m1_scan_depth_bracket(Value *captured, Value *args);
static Value fn_m1_has_brackets(Value *captured, Value *args);
static Value fn_m1_logical_lines(Value *captured, Value *args);
static Value fn_m1_process_lines(Value *captured, Value *args);
static Value fn_m1_finish_lines(Value *captured, Value *args);
static Value fn_m1_push_line(Value *captured, Value *args);
static Value fn_m1_process_one_line(Value *captured, Value *args);
static Value fn_m1_start_logical(Value *captured, Value *args);
static Value fn_m1_emit_start(Value *captured, Value *args);
static Value fn_m1_continue_logical(Value *captured, Value *args);
static Value fn_m1_emit_logical(Value *captured, Value *args);
static Value fn_m1_make_parser(Value *captured, Value *args);
static Value fn_m1_min_int(Value *captured, Value *args);
static Value fn_m1_peek_at(Value *captured, Value *args);
static Value fn_m1_peek_tok(Value *captured, Value *args);
static Value fn_m1_next_tok(Value *captured, Value *args);
static Value fn_m1_at_sym(Value *captured, Value *args);
static Value fn_m1_at_kw(Value *captured, Value *args);
static Value fn_m1_set_error(Value *captured, Value *args);
static Value fn_m1_assign_error(Value *captured, Value *args);
static Value fn_m1_expect_sym(Value *captured, Value *args);
static Value fn_m1_expect_kw(Value *captured, Value *args);
static Value fn_m1_expect_fail(Value *captured, Value *args);
static Value fn_m1_lex_all_at(Value *captured, Value *args);
static Value fn_m1_parse_expr_text(Value *captured, Value *args);
static Value fn_m1_parse_expr_toks(Value *captured, Value *args);
static Value fn_m1_parse_pipe(Value *captured, Value *args);
static Value fn_m1_pipe_loop(Value *captured, Value *args);
static Value fn_m1_pipe_step(Value *captured, Value *args);
static Value fn_m1_parse_binary(Value *captured, Value *args);
static Value fn_m1_binary_loop(Value *captured, Value *args);
static Value fn_lambda_5(Value *captured, Value *args);
static Value fn_m1_binary_step(Value *captured, Value *args);
static Value fn_m1_parse_or(Value *captured, Value *args);
static Value fn_m1_parse_and(Value *captured, Value *args);
static Value fn_m1_parse_cmp(Value *captured, Value *args);
static Value fn_m1_parse_concat(Value *captured, Value *args);
static Value fn_m1_parse_add(Value *captured, Value *args);
static Value fn_m1_parse_mul(Value *captured, Value *args);
static Value fn_m1_parse_unary(Value *captured, Value *args);
static Value fn_m1_unary_node(Value *captured, Value *args);
static Value fn_m1_parse_postfix(Value *captured, Value *args);
static Value fn_m1_postfix_loop(Value *captured, Value *args);
static Value fn_m1_postfix_index(Value *captured, Value *args);
static Value fn_m1_postfix_propagate(Value *captured, Value *args);
static Value fn_m1_postfix_range(Value *captured, Value *args);
static Value fn_m1_starts_argument(Value *captured, Value *args);
static Value fn_m1_parse_call(Value *captured, Value *args);
static Value fn_m1_call_loop(Value *captured, Value *args);
static Value fn_m1_glued_bracket(Value *captured, Value *args);
static Value fn_m1_is_named_arg(Value *captured, Value *args);
static Value fn_m1_call_named(Value *captured, Value *args);
static Value fn_m1_call_arg(Value *captured, Value *args);
static Value fn_m1_finish_call(Value *captured, Value *args);
static Value fn_m1_parse_argument(Value *captured, Value *args);
static Value fn_m1_argument_loop(Value *captured, Value *args);
static Value fn_m1_argument_index(Value *captured, Value *args);
static Value fn_m1_argument_range(Value *captured, Value *args);
static Value fn_m1_make_duration(Value *captured, Value *args);
static Value fn_m1_parse_primary(Value *captured, Value *args);
static Value fn_m1_bad_primary(Value *captured, Value *args);
static Value fn_m1_string_node(Value *captured, Value *args);
static Value fn_lambda_6(Value *captured, Value *args);
static Value fn_lambda_7(Value *captured, Value *args);
static Value fn_m1_convert_parts(Value *captured, Value *args);
static Value fn_lambda_8(Value *captured, Value *args);
static Value fn_m1_convert_part(Value *captured, Value *args);
static Value fn_m1_convert_expr_part(Value *captured, Value *args);
static Value fn_m1_convert_expr_fail(Value *captured, Value *args);
static Value fn_m1_ident_node(Value *captured, Value *args);
static Value fn_m1_is_keyword(Value *captured, Value *args);
static Value fn_lambda_9(Value *captured, Value *args);
static Value fn_m1_member_or_var(Value *captured, Value *args);
static Value fn_m1_member_node(Value *captured, Value *args);
static Value fn_m1_if_node(Value *captured, Value *args);
static Value fn_m1_paren_node(Value *captured, Value *args);
static Value fn_m1_scan_lambda_params(Value *captured, Value *args);
static Value fn_m1_scan_lambda_more(Value *captured, Value *args);
static Value fn_m1_lambda_node(Value *captured, Value *args);
static Value fn_lambda_10(Value *captured, Value *args);
static Value fn_m1_grouped_node(Value *captured, Value *args);
static Value fn_m1_list_node(Value *captured, Value *args);
static Value fn_m1_list_loop(Value *captured, Value *args);
static Value fn_m1_list_more(Value *captured, Value *args);
static Value fn_m1_dict_node(Value *captured, Value *args);
static Value fn_m1_dict_loop(Value *captured, Value *args);
static Value fn_m1_dict_more(Value *captured, Value *args);
static Value fn_m1_parse_params(Value *captured, Value *args);
static Value fn_m1_params_loop(Value *captured, Value *args);
static Value fn_m1_params_more(Value *captured, Value *args);
static Value fn_m1_param_default(Value *captured, Value *args);
static Value fn_m1_read_default(Value *captured, Value *args);
static Value fn_m1_parse_literal_expr(Value *captured, Value *args);
static Value fn_lambda_11(Value *captured, Value *args);
static Value fn_m1_neg_literal(Value *captured, Value *args);
static Value fn_m1_bad_literal(Value *captured, Value *args);
static Value fn_m1_parse_pattern(Value *captured, Value *args);
static Value fn_m1_cons_pattern(Value *captured, Value *args);
static Value fn_m1_strhead_pattern(Value *captured, Value *args);
static Value fn_m1_parse_pattern_primary(Value *captured, Value *args);
static Value fn_lambda_12(Value *captured, Value *args);
static Value fn_m1_num_pattern(Value *captured, Value *args);
static Value fn_m1_range_pattern(Value *captured, Value *args);
static Value fn_m1_ident_pattern(Value *captured, Value *args);
static Value fn_m1_neg_pattern(Value *captured, Value *args);
static Value fn_m1_list_pattern(Value *captured, Value *args);
static Value fn_m1_list_pattern_loop(Value *captured, Value *args);
static Value fn_m1_list_pattern_more(Value *captured, Value *args);
static Value fn_m1_dict_pattern(Value *captured, Value *args);
static Value fn_m1_dict_pattern_loop(Value *captured, Value *args);
static Value fn_m1_dict_pattern_more(Value *captured, Value *args);
static Value fn_lambda_13(Value *captured, Value *args);
static Value fn_m1_paren_pattern(Value *captured, Value *args);
static Value fn_m1_bad_pattern(Value *captured, Value *args);
static Value fn_m1_make_prog_state(Value *captured, Value *args);
static Value fn_m1_prog_error(Value *captured, Value *args);
static Value fn_m1_assign_prog_error(Value *captured, Value *args);
static Value fn_m1_unwrap(Value *captured, Value *args);
static Value fn_m1_unwrap_fail(Value *captured, Value *args);
static Value fn_m1_find_top(Value *captured, Value *args);
static Value fn_m1_find_top_loop(Value *captured, Value *args);
static Value fn_m1_find_top_char(Value *captured, Value *args);
static Value fn_m1_parse_program(Value *captured, Value *args);
static Value fn_m1_program_loop(Value *captured, Value *args);
static Value fn_m1_program_step(Value *captured, Value *args);
static Value fn_m1_program_indent_error(Value *captured, Value *args);
static Value fn_m1_program_dispatch(Value *captured, Value *args);
static Value fn_m1_tokenize_line(Value *captured, Value *args);
static Value fn_m1_preset_item(Value *captured, Value *args);
static Value fn_m1_use_item(Value *captured, Value *args);
static Value fn_lambda_14(Value *captured, Value *args);
static Value fn_m1_test_item(Value *captured, Value *args);
static Value fn_lambda_15(Value *captured, Value *args);
static Value fn_m1_is_annotation(Value *captured, Value *args);
static Value fn_m1_annotation_item(Value *captured, Value *args);
static Value fn_lambda_16(Value *captured, Value *args);
static Value fn_lambda_17(Value *captured, Value *args);
static Value fn_lambda_18(Value *captured, Value *args);
static Value fn_lambda_19(Value *captured, Value *args);
static Value fn_m1_pending_annotation(Value *captured, Value *args);
static Value fn_m1_annotated_group(Value *captured, Value *args);
static Value fn_m1_group_item(Value *captured, Value *args);
static Value fn_m1_take_pending(Value *captured, Value *args);
static Value fn_m1_parse_rules(Value *captured, Value *args);
static Value fn_m1_rules_loop(Value *captured, Value *args);
static Value fn_m1_rules_more(Value *captured, Value *args);
static Value fn_m1_parse_rule(Value *captured, Value *args);
static Value fn_m1_parse_params_from(Value *captured, Value *args);
static Value fn_m1_params_fail(Value *captured, Value *args);
static Value fn_m1_rule_body(Value *captured, Value *args);
static Value fn_m1_def_or_const_item(Value *captured, Value *args);
static Value fn_m1_toplevel_error(Value *captured, Value *args);
static Value fn_m1_oneline_def(Value *captured, Value *args);
static Value fn_m1_const_item(Value *captured, Value *args);
static Value fn_m1_parse_block(Value *captured, Value *args);
static Value fn_m1_block_loop(Value *captured, Value *args);
static Value fn_m1_block_more(Value *captured, Value *args);
static Value fn_m1_left_is_expr(Value *captured, Value *args);
static Value fn_lambda_20(Value *captured, Value *args);
static Value fn_m1_parse_statement(Value *captured, Value *args);
static Value fn_m1_binding_or_mutate(Value *captured, Value *args);
static Value fn_lambda_21(Value *captured, Value *args);
static Value fn_m1_mutate_statement(Value *captured, Value *args);
static Value fn_m1_bind_statement(Value *captured, Value *args);
static Value fn_m1_bind_fallback(Value *captured, Value *args);
static Value fn_m1_make_module(Value *captured, Value *args);
static Value fn_m1_make_function(Value *captured, Value *args);
static Value fn_lambda_22(Value *captured, Value *args);
static Value fn_lambda_23(Value *captured, Value *args);
static Value fn_m1_collect_defaults(Value *captured, Value *args);
static Value fn_m1_collect_default(Value *captured, Value *args);
static Value fn_m1_store_default(Value *captured, Value *args);
static Value fn_m1_make_builtin(Value *captured, Value *args);
static Value fn_m1_lookup_name(Value *captured, Value *args);
static Value fn_m1_lookup_scopes(Value *captured, Value *args);
static Value fn_m1_eval_node(Value *captured, Value *args);
static Value fn_m1_eval_interp(Value *captured, Value *args);
static Value fn_lambda_24(Value *captured, Value *args);
static Value fn_lambda_25(Value *captured, Value *args);
static Value fn_lambda_26(Value *captured, Value *args);
static Value fn_m1_interp_part(Value *captured, Value *args);
static Value fn_m1_interp_expr_part(Value *captured, Value *args);
static Value fn_m1_first_err(Value *captured, Value *args);
static Value fn_lambda_27(Value *captured, Value *args);
static Value fn_m1_eval_args(Value *captured, Value *args);
static Value fn_m1_eval_args_loop(Value *captured, Value *args);
static Value fn_m1_eval_arg_more(Value *captured, Value *args);
static Value fn_m1_eval_list(Value *captured, Value *args);
static Value fn_m1_eval_dict(Value *captured, Value *args);
static Value fn_m1_eval_dict_loop(Value *captured, Value *args);
static Value fn_m1_eval_dict_more(Value *captured, Value *args);
static Value fn_m1_store_dict(Value *captured, Value *args);
static Value fn_m1_eval_range(Value *captured, Value *args);
static Value fn_m1_build_range(Value *captured, Value *args);
static Value fn_m1_push_and_return(Value *captured, Value *args);
static Value fn_m1_build_range_step(Value *captured, Value *args);
static Value fn_m1_eval_lambda(Value *captured, Value *args);
static Value fn_m1_eval_if(Value *captured, Value *args);
static Value fn_m1_eval_block(Value *captured, Value *args);
static Value fn_m1_eval_statements(Value *captured, Value *args);
static Value fn_m1_eval_statement(Value *captured, Value *args);
static Value fn_m1_eval_bind(Value *captured, Value *args);
static Value fn_m1_bind_locals(Value *captured, Value *args);
static Value fn_lambda_28(Value *captured, Value *args);
static Value fn_m1_store_locals(Value *captured, Value *args);
static Value fn_m1_store_local(Value *captured, Value *args);
static Value fn_m1_eval_mutate(Value *captured, Value *args);
static Value fn_m1_mutate_dict(Value *captured, Value *args);
static Value fn_m1_mutate_list(Value *captured, Value *args);
static Value fn_m1_eval_expr_stmt(Value *captured, Value *args);
static Value fn_m1_eval_call(Value *captured, Value *args);
static Value fn_m1_eval_kwargs(Value *captured, Value *args);
static Value fn_m1_eval_kwargs_loop(Value *captured, Value *args);
static Value fn_m1_eval_kwarg_more(Value *captured, Value *args);
static Value fn_m1_call_value(Value *captured, Value *args);
static Value fn_m1_make_tailcall(Value *captured, Value *args);
static Value fn_m1_eval_pipe(Value *captured, Value *args);
static Value fn_m1_eval_pipe_func(Value *captured, Value *args);
static Value fn_m1_eval_pipe_call(Value *captured, Value *args);
static Value fn_m1_eval_propagate(Value *captured, Value *args);
static Value fn_m1_make_propagate(Value *captured, Value *args);
static Value fn_m1_eval_member(Value *captured, Value *args);
static Value fn_m1_member_value(Value *captured, Value *args);
static Value fn_m1_eval_index(Value *captured, Value *args);
static Value fn_m1_index_dict(Value *captured, Value *args);
static Value fn_m1_index_seq(Value *captured, Value *args);
static Value fn_m1_index_plain(Value *captured, Value *args);
static Value fn_m1_index_bytes(Value *captured, Value *args);
static Value fn_m1_eval_unary(Value *captured, Value *args);
static Value fn_m1_unary_not(Value *captured, Value *args);
static Value fn_m1_unary_neg(Value *captured, Value *args);
static Value fn_m1_eval_binary_node(Value *captured, Value *args);
static Value fn_m1_eval_and(Value *captured, Value *args);
static Value fn_m1_eval_or(Value *captured, Value *args);
static Value fn_m1_eval_bool_right(Value *captured, Value *args);
static Value fn_m1_eval_binary_values(Value *captured, Value *args);
static Value fn_m1_binary_op(Value *captured, Value *args);
static Value fn_m1_concat_op(Value *captured, Value *args);
static Value fn_m1_compare_op(Value *captured, Value *args);
static Value fn_m1_apply_compare(Value *captured, Value *args);
static Value fn_m1_arith_op(Value *captured, Value *args);
static Value fn_m1_arith_checked(Value *captured, Value *args);
static Value fn_m1_apply_arith(Value *captured, Value *args);
static Value fn_m1_match_pattern(Value *captured, Value *args);
static Value fn_m1_match_var(Value *captured, Value *args);
static Value fn_m1_bind_var(Value *captured, Value *args);
static Value fn_m1_match_range(Value *captured, Value *args);
static Value fn_m1_match_list(Value *captured, Value *args);
static Value fn_m1_match_list_loop(Value *captured, Value *args);
static Value fn_m1_match_cons(Value *captured, Value *args);
static Value fn_m1_match_dict(Value *captured, Value *args);
static Value fn_m1_match_dict_loop(Value *captured, Value *args);
static Value fn_m1_match_strhead(Value *captured, Value *args);
static Value fn_m1_match_tag(Value *captured, Value *args);
static Value fn_m1_apply_function(Value *captured, Value *args);
static Value fn_m1_unique_names(Value *captured, Value *args);
static Value fn_m1_mark_name(Value *captured, Value *args);
static Value fn_m1_apply_simple(Value *captured, Value *args);
static Value fn_m1_bind_simple(Value *captured, Value *args);
static Value fn_m1_bind_simple_one(Value *captured, Value *args);
static Value fn_m1_store_simple(Value *captured, Value *args);
static Value fn_m1_apply_user(Value *captured, Value *args);
static Value fn_m1_finish_apply(Value *captured, Value *args);
static Value fn_m1_finish_apply_ok(Value *captured, Value *args);
static Value fn_m1_check_annotation_args(Value *captured, Value *args);
static Value fn_m1_check_arg_types(Value *captured, Value *args);
static Value fn_m1_check_annotation_ret(Value *captured, Value *args);
static Value fn_m1_fill_args(Value *captured, Value *args);
static Value fn_m1_make_slots(Value *captured, Value *args);
static Value fn_m1_make_filled(Value *captured, Value *args);
static Value fn_m1_fill_list(Value *captured, Value *args);
static Value fn_m1_push_fill(Value *captured, Value *args);
static Value fn_m1_fill_slots(Value *captured, Value *args);
static Value fn_lambda_29(Value *captured, Value *args);
static Value fn_m1_place_positional(Value *captured, Value *args);
static Value fn_m1_place_one(Value *captured, Value *args);
static Value fn_m1_place_kwargs(Value *captured, Value *args);
static Value fn_m1_place_kwargs_loop(Value *captured, Value *args);
static Value fn_m1_place_kwarg(Value *captured, Value *args);
static Value fn_m1_store_kwarg(Value *captured, Value *args);
static Value fn_m1_index_of(Value *captured, Value *args);
static Value fn_m1_fill_defaults(Value *captured, Value *args);
static Value fn_m1_fill_default(Value *captured, Value *args);
static Value fn_m1_store_default_value(Value *captured, Value *args);
static Value fn_m1_missing_arg(Value *captured, Value *args);
static Value fn_m1_try_rules(Value *captured, Value *args);
static Value fn_m1_try_rule(Value *captured, Value *args);
static Value fn_m1_match_params(Value *captured, Value *args);
static Value fn_m1_try_guard(Value *captured, Value *args);
static Value fn_m1_guard_then(Value *captured, Value *args);
static Value fn_m1_apply_builtin(Value *captured, Value *args);
static Value fn_m1_dispatch_builtin(Value *captured, Value *args);
static Value fn_m1_wrap_tagged(Value *captured, Value *args);
static Value fn_m1_builtin_kana(Value *captured, Value *args);
static Value fn_m1_builtin_sleep(Value *captured, Value *args);
static Value fn_m1_builtin_len(Value *captured, Value *args);
static Value fn_m1_builtin_push(Value *captured, Value *args);
static Value fn_m1_compare_values(Value *captured, Value *args);
static Value fn_m1_compare_bools(Value *captured, Value *args);
static Value fn_m1_insert_sorted(Value *captured, Value *args);
static Value fn_m1_builtin_sort(Value *captured, Value *args);
static Value fn_m1_builtin_sort_by(Value *captured, Value *args);
static Value fn_lambda_30(Value *captured, Value *args);
static Value fn_m1_sort_pairs(Value *captured, Value *args);
static Value fn_m1_sort_pair_more(Value *captured, Value *args);
static Value fn_m1_insert_pair(Value *captured, Value *args);
static Value fn_m1_make_interp(Value *captured, Value *args);
static Value fn_m1_stdlib_globals(Value *captured, Value *args);
static Value fn_m1_load_stdlib(Value *captured, Value *args);
static Value fn_m1_dirname(Value *captured, Value *args);
static Value fn_m1_last_slash(Value *captured, Value *args);
static Value fn_m1_basename_noext(Value *captured, Value *args);
static Value fn_m1_last_dot(Value *captured, Value *args);
static Value fn_m1_join_path(Value *captured, Value *args);
static Value fn_m1_load_file(Value *captured, Value *args);
static Value fn_m1_load_file_fresh(Value *captured, Value *args);
static Value fn_m1_load_source(Value *captured, Value *args);
static Value fn_m1_process_items(Value *captured, Value *args);
static Value fn_m1_copy_stdlib(Value *captured, Value *args);
static Value fn_m1_copy_globals(Value *captured, Value *args);
static Value fn_m1_copy_global(Value *captured, Value *args);
static Value fn_m1_store_global(Value *captured, Value *args);
static Value fn_m1_process_presets_uses(Value *captured, Value *args);
static Value fn_m1_process_preset_use(Value *captured, Value *args);
static Value fn_m1_store_preset(Value *captured, Value *args);
static Value fn_m1_load_use(Value *captured, Value *args);
static Value fn_m1_process_defs(Value *captured, Value *args);
static Value fn_m1_process_def(Value *captured, Value *args);
static Value fn_m1_register_def(Value *captured, Value *args);
static Value fn_lambda_31(Value *captured, Value *args);
static Value fn_m1_store_def(Value *captured, Value *args);
static Value fn_m1_process_consts_tests(Value *captured, Value *args);
static Value fn_m1_process_const_test(Value *captured, Value *args);
static Value fn_m1_eval_const(Value *captured, Value *args);
static Value fn_m1_store_consts(Value *captured, Value *args);
static Value fn_m1_copy_bindings(Value *captured, Value *args);
static Value fn_m1_copy_binding(Value *captured, Value *args);
static Value fn_m1_collect_test(Value *captured, Value *args);
static Value fn_m1_run_program(Value *captured, Value *args);
static Value fn_m1_run_tests(Value *captured, Value *args);
static Value fn_m1_run_test_list(Value *captured, Value *args);
static Value fn_m1_run_one_test(Value *captured, Value *args);
static Value fn_m1_test_passed(Value *captured, Value *args);
static Value fn_m1_test_failed(Value *captured, Value *args);
static Value fn_m1_main(Value *captured, Value *args);
static Value fn_m1_usage(Value *captured, Value *args);
static Value fn_m1_finish(Value *captured, Value *args);
static Value fn_m1_finish_ok(Value *captured, Value *args);
static Value fn_m1_report_error(Value *captured, Value *args);

static const char *const fn_m0_map_params[] = {"f", NULL};
static const char *const fn_m0_filter_params[] = {"f", NULL};
static const char *const fn_m0_fold_params[] = {"f", "acc", NULL};
static const char *const fn_m0_sum_params[] = {NULL};
static const char *const fn_m0_product_params[] = {NULL};
static const char *const fn_m0__reverse_acc_params[] = {"acc", NULL};
static const char *const fn_m0_reverse_params[] = {"xs"};
static const char *const fn_m0_any_params[] = {"f", NULL};
static const char *const fn_m0_all_params[] = {"f", NULL};
static const char *const fn_m1_make_nap_params[] = {NULL};
static const char *const fn_m1_make_tag_params[] = {"tag", "value"};
static const char *const fn_m1_tag_of_params[] = {NULL};
static const char *const fn_m1_tagged_value_params[] = {NULL};
static const char *const fn_m1_make_tok_params[] = {"kind", "value", "line", "start", "end"};
static const char *const fn_m1_make_node_params[] = {"kind", "a", "b", "c", "d", "line"};
static const char *const fn_m1_make_part_params[] = {"kind", "value"};
static const char *const fn_m1_is_tagged_params[] = {"v", "tag"};
static const char *const fn_m1_kind_of_params[] = {"v"};
static const char *const fn_m1_is_nap_params[] = {"v"};
static const char *const fn_m1_show_value_params[] = {"v"};
static const char *const fn_m1_show_quoted_params[] = {"v"};
static const char *const fn_lambda_1_params[] = {"k"};
static const char *const fn_m1_show_dict_params[] = {"d"};
static const char *const fn_m1_strict_eq_params[] = {"a", "b"};
static const char *const fn_lambda_2_params[] = {"pair"};
static const char *const fn_m1_list_eq_params[] = {"a", "b"};
static const char *const fn_m1_zip_pairs_params[] = {"a", "b"};
static const char *const fn_lambda_3_params[] = {"k"};
static const char *const fn_m1_dict_eq_params[] = {"a", "b"};
static const char *const fn_m1_is_digit_params[] = {"c"};
static const char *const fn_m1_is_alpha_params[] = {"c"};
static const char *const fn_m1_is_ident_char_params[] = {"c"};
static const char *const fn_m1_is_space_params[] = {"c"};
static const char *const fn_m1_starts_at_params[] = {"src", "i", "text"};
static const char *const fn_m1_char_in_params[] = {"c", "s"};
static const char *const fn_m1_lex_all_params[] = {"src"};
static const char *const fn_m1_lex_loop_params[] = {"src", "i", "line", "acc"};
static const char *const fn_m1_finish_lex_params[] = {"src", "i", "line", "acc"};
static const char *const fn_m1_lex_more_params[] = {"src", "i", "line", "acc"};
static const char *const fn_m1_lex_step_params[] = {"src", "i", "line", "acc"};
static const char *const fn_m1_lex_eof_params[] = {"src", "i", "line", "acc"};
static const char *const fn_m1_lex_dispatch_params[] = {"src", "i", "line", "acc", "c"};
static const char *const fn_m1_skip_comment_params[] = {"src", "i", "line"};
static const char *const fn_m1_scan_ident_params[] = {"src", "i"};
static const char *const fn_m1_lex_ident_params[] = {"src", "i", "line", "acc"};
static const char *const fn_m1_scan_digits_params[] = {"src", "i"};
static const char *const fn_m1_lex_number_params[] = {"src", "i", "line", "acc"};
static const char *const fn_m1_duration_unit_params[] = {"src", "k"};
static const char *const fn_m1_ident_at_params[] = {"src", "i"};
static const char *const fn_m1_lex_duration_params[] = {"src", "i", "line", "acc", "k", "unit"};
static const char *const fn_m1_lex_plain_number_params[] = {"src", "i", "line", "acc", "k"};
static const char *const fn_m1_lex_symbol_params[] = {"src", "i", "line", "acc"};
static const char *const fn_m1_lex_two_symbol_params[] = {"src", "i", "line", "acc", "two"};
static const char *const fn_m1_lex_one_symbol_params[] = {"src", "i", "line", "acc"};
static const char *const fn_m1_lex_push_symbol_params[] = {"src", "i", "line", "acc", "c"};
static const char *const fn_m1_lex_bad_char_params[] = {"src", "i", "line", "acc", "c"};
static const char *const fn_m1_lex_string_params[] = {"src", "i", "line", "acc"};
static const char *const fn_m1_scan_string_params[] = {"src", "i", "line", "triple", "parts", "buf"};
static const char *const fn_m1_finish_string_params[] = {"i", "line", "parts", "buf"};
static const char *const fn_m1_flush_buf_params[] = {"parts", "buf"};
static const char *const fn_m1_scan_string_char_params[] = {"src", "i", "line", "triple", "parts", "buf", "c"};
static const char *const fn_m1_scan_escape_params[] = {"src", "i", "line", "triple", "parts", "buf"};
static const char *const fn_m1_scan_interp_params[] = {"src", "i", "line", "triple", "parts", "buf"};
static const char *const fn_m1_scan_brace_escape_params[] = {"src", "i", "line", "triple", "parts", "buf", "ch"};
static const char *const fn_m1_scan_interp_expr_params[] = {"src", "i", "line", "triple", "parts", "buf"};
static const char *const fn_m1_find_close_brace_params[] = {"src", "i"};
static const char *const fn_m1_scan_plain_char_params[] = {"src", "i", "line", "triple", "parts", "buf", "c"};
static const char *const fn_m1_make_line_params[] = {"indent", "text", "no"};
static const char *const fn_m1_trim_left_params[] = {"s"};
static const char *const fn_m1_scan_spaces_params[] = {"s", "i"};
static const char *const fn_m1_trim_right_params[] = {"s"};
static const char *const fn_m1_scan_spaces_back_params[] = {"s", "j"};
static const char *const fn_m1_strip_text_params[] = {"s"};
static const char *const fn_lambda_4_params[] = {"c"};
static const char *const fn_m1_expand_tabs_params[] = {"s"};
static const char *const fn_m1_count_indent_params[] = {"s"};
static const char *const fn_m1_split_physical_params[] = {"src"};
static const char *const fn_m1_split_physical_loop_params[] = {"src", "start", "i", "acc"};
static const char *const fn_m1_finish_physical_params[] = {"src", "start", "acc"};
static const char *const fn_m1_split_at_newline_params[] = {"src", "start", "i", "acc"};
static const char *const fn_m1_count_triple_params[] = {"s", "i", "acc"};
static const char *const fn_m1_bracket_depth_params[] = {"s"};
static const char *const fn_m1_scan_depth_params[] = {"s", "i", "depth", "in_str", "escape"};
static const char *const fn_m1_scan_depth_char_params[] = {"s", "i", "depth", "in_str", "escape", "c"};
static const char *const fn_m1_scan_depth_bracket_params[] = {"s", "i", "depth", "c"};
static const char *const fn_m1_has_brackets_params[] = {"text"};
static const char *const fn_m1_logical_lines_params[] = {"src"};
static const char *const fn_m1_process_lines_params[] = {"phys", "i", "acc", "current", "start_no", "indent", "triple"};
static const char *const fn_m1_finish_lines_params[] = {"acc", "current", "start_no", "indent"};
static const char *const fn_m1_push_line_params[] = {"acc", "text", "start_no", "indent"};
static const char *const fn_m1_process_one_line_params[] = {"phys", "i", "acc", "current", "start_no", "indent", "triple"};
static const char *const fn_m1_start_logical_params[] = {"phys", "i", "acc", "raw"};
static const char *const fn_m1_emit_start_params[] = {"phys", "i", "acc", "raw", "text"};
static const char *const fn_m1_continue_logical_params[] = {"phys", "i", "acc", "current", "start_no", "indent", "triple", "raw"};
static const char *const fn_m1_emit_logical_params[] = {"phys", "i", "acc", "text", "start_no", "indent"};
static const char *const fn_m1_make_parser_params[] = {"toks", "line"};
static const char *const fn_m1_min_int_params[] = {"a", "b"};
static const char *const fn_m1_peek_at_params[] = {"p", "offset"};
static const char *const fn_m1_peek_tok_params[] = {"p"};
static const char *const fn_m1_next_tok_params[] = {"p"};
static const char *const fn_m1_at_sym_params[] = {"p", "sym"};
static const char *const fn_m1_at_kw_params[] = {"p", "kw"};
static const char *const fn_m1_set_error_params[] = {"p", "msg"};
static const char *const fn_m1_assign_error_params[] = {"p", "msg"};
static const char *const fn_m1_expect_sym_params[] = {"p", "sym"};
static const char *const fn_m1_expect_kw_params[] = {"p", "kw"};
static const char *const fn_m1_expect_fail_params[] = {"p", "msg"};
static const char *const fn_m1_lex_all_at_params[] = {"src", "line"};
static const char *const fn_m1_parse_expr_text_params[] = {"text", "line"};
static const char *const fn_m1_parse_expr_toks_params[] = {"toks", "line"};
static const char *const fn_m1_parse_pipe_params[] = {"p"};
static const char *const fn_m1_pipe_loop_params[] = {"p", "node"};
static const char *const fn_m1_pipe_step_params[] = {"p", "node"};
static const char *const fn_m1_parse_binary_params[] = {"p", "sub", "ops"};
static const char *const fn_lambda_5_params[] = {"op"};
static const char *const fn_m1_binary_loop_params[] = {"p", "sub", "ops", "node"};
static const char *const fn_m1_binary_step_params[] = {"p", "sub", "ops", "node", "t"};
static const char *const fn_m1_parse_or_params[] = {"p"};
static const char *const fn_m1_parse_and_params[] = {"p"};
static const char *const fn_m1_parse_cmp_params[] = {"p"};
static const char *const fn_m1_parse_concat_params[] = {"p"};
static const char *const fn_m1_parse_add_params[] = {"p"};
static const char *const fn_m1_parse_mul_params[] = {"p"};
static const char *const fn_m1_parse_unary_params[] = {"p"};
static const char *const fn_m1_unary_node_params[] = {"p", "op"};
static const char *const fn_m1_parse_postfix_params[] = {"p"};
static const char *const fn_m1_postfix_loop_params[] = {"p", "node"};
static const char *const fn_m1_postfix_index_params[] = {"p", "node"};
static const char *const fn_m1_postfix_propagate_params[] = {"p", "node"};
static const char *const fn_m1_postfix_range_params[] = {"p", "node"};
static const char *const fn_m1_starts_argument_params[] = {"t"};
static const char *const fn_m1_parse_call_params[] = {"p"};
static const char *const fn_m1_call_loop_params[] = {"p", "node", "args", "kwargs"};
static const char *const fn_m1_glued_bracket_params[] = {"p", "t"};
static const char *const fn_m1_is_named_arg_params[] = {"p", "t"};
static const char *const fn_m1_call_named_params[] = {"p", "node", "args", "kwargs", "t"};
static const char *const fn_m1_call_arg_params[] = {"p", "node", "args", "kwargs"};
static const char *const fn_m1_finish_call_params[] = {"p", "node", "args", "kwargs"};
static const char *const fn_m1_parse_argument_params[] = {"p"};
static const char *const fn_m1_argument_loop_params[] = {"p", "node"};
static const char *const fn_m1_argument_index_params[] = {"p", "node"};
static const char *const fn_m1_argument_range_params[] = {"p", "node"};
static const char *const fn_m1_make_duration_params[] = {"seconds"};
static const char *const fn_m1_parse_primary_params[] = {"p"};
static const char *const fn_m1_bad_primary_params[] = {"p", "t"};
static const char *const fn_lambda_6_params[] = {"part"};
static const char *const fn_lambda_7_params[] = {"part"};
static const char *const fn_m1_string_node_params[] = {"p", "t"};
static const char *const fn_lambda_8_params[] = {"part"};
static const char *const fn_m1_convert_parts_params[] = {"p", "parts"};
static const char *const fn_m1_convert_part_params[] = {"p", "part"};
static const char *const fn_m1_convert_expr_part_params[] = {"p", "part"};
static const char *const fn_m1_convert_expr_fail_params[] = {"p", "result"};
static const char *const fn_m1_ident_node_params[] = {"p", "t"};
static const char *const fn_lambda_9_params[] = {"k"};
static const char *const fn_m1_is_keyword_params[] = {"s"};
static const char *const fn_m1_member_or_var_params[] = {"p", "t"};
static const char *const fn_m1_member_node_params[] = {"p", "t"};
static const char *const fn_m1_if_node_params[] = {"p"};
static const char *const fn_m1_paren_node_params[] = {"p"};
static const char *const fn_m1_scan_lambda_params_params[] = {"p", "acc"};
static const char *const fn_m1_scan_lambda_more_params[] = {"p", "acc", "t"};
static const char *const fn_lambda_10_params[] = {"name"};
static const char *const fn_m1_lambda_node_params[] = {"p", "params"};
static const char *const fn_m1_grouped_node_params[] = {"p", "save"};
static const char *const fn_m1_list_node_params[] = {"p"};
static const char *const fn_m1_list_loop_params[] = {"p", "elems"};
static const char *const fn_m1_list_more_params[] = {"p", "elems"};
static const char *const fn_m1_dict_node_params[] = {"p"};
static const char *const fn_m1_dict_loop_params[] = {"p", "pairs"};
static const char *const fn_m1_dict_more_params[] = {"p", "pairs"};
static const char *const fn_m1_parse_params_params[] = {"p"};
static const char *const fn_m1_params_loop_params[] = {"p", "acc"};
static const char *const fn_m1_params_more_params[] = {"p", "acc"};
static const char *const fn_m1_param_default_params[] = {"p", "pat"};
static const char *const fn_m1_read_default_params[] = {"p"};
static const char *const fn_lambda_11_params[] = {"part"};
static const char *const fn_m1_parse_literal_expr_params[] = {"p"};
static const char *const fn_m1_neg_literal_params[] = {"p"};
static const char *const fn_m1_bad_literal_params[] = {"p"};
static const char *const fn_m1_parse_pattern_params[] = {"p"};
static const char *const fn_m1_cons_pattern_params[] = {"p", "pat"};
static const char *const fn_m1_strhead_pattern_params[] = {"p", "pat"};
static const char *const fn_lambda_12_params[] = {"part"};
static const char *const fn_m1_parse_pattern_primary_params[] = {"p"};
static const char *const fn_m1_num_pattern_params[] = {"p", "t"};
static const char *const fn_m1_range_pattern_params[] = {"p", "t"};
static const char *const fn_m1_ident_pattern_params[] = {"p", "t"};
static const char *const fn_m1_neg_pattern_params[] = {"p"};
static const char *const fn_m1_list_pattern_params[] = {"p"};
static const char *const fn_m1_list_pattern_loop_params[] = {"p", "pats"};
static const char *const fn_m1_list_pattern_more_params[] = {"p", "pats"};
static const char *const fn_m1_dict_pattern_params[] = {"p"};
static const char *const fn_m1_dict_pattern_loop_params[] = {"p", "pairs"};
static const char *const fn_lambda_13_params[] = {"part"};
static const char *const fn_m1_dict_pattern_more_params[] = {"p", "pairs"};
static const char *const fn_m1_paren_pattern_params[] = {"p"};
static const char *const fn_m1_bad_pattern_params[] = {"p", "t"};
static const char *const fn_m1_make_prog_state_params[] = {"lines"};
static const char *const fn_m1_prog_error_params[] = {"state", "msg", "line"};
static const char *const fn_m1_assign_prog_error_params[] = {"state", "msg", "line"};
static const char *const fn_m1_unwrap_params[] = {"state", "result", "line"};
static const char *const fn_m1_unwrap_fail_params[] = {"state", "result", "line"};
static const char *const fn_m1_find_top_params[] = {"toks", "sym"};
static const char *const fn_m1_find_top_loop_params[] = {"toks", "sym", "i", "depth"};
static const char *const fn_m1_find_top_char_params[] = {"toks", "sym", "i", "depth", "t"};
static const char *const fn_m1_parse_program_params[] = {"src"};
static const char *const fn_m1_program_loop_params[] = {"state", "items"};
static const char *const fn_m1_program_step_params[] = {"state", "items"};
static const char *const fn_m1_program_indent_error_params[] = {"state", "items", "ln"};
static const char *const fn_m1_program_dispatch_params[] = {"state", "items", "ln"};
static const char *const fn_m1_tokenize_line_params[] = {"ln"};
static const char *const fn_m1_preset_item_params[] = {"state", "items", "ln", "toks"};
static const char *const fn_lambda_14_params[] = {"part"};
static const char *const fn_m1_use_item_params[] = {"state", "items", "ln", "toks"};
static const char *const fn_lambda_15_params[] = {"part"};
static const char *const fn_m1_test_item_params[] = {"state", "items", "ln", "toks"};
static const char *const fn_m1_is_annotation_params[] = {"toks"};
static const char *const fn_lambda_16_params[] = {"t"};
static const char *const fn_lambda_17_params[] = {"t"};
static const char *const fn_lambda_18_params[] = {"t"};
static const char *const fn_lambda_19_params[] = {"t"};
static const char *const fn_m1_annotation_item_params[] = {"state", "items", "ln", "toks"};
static const char *const fn_m1_pending_annotation_params[] = {"state", "items", "ann"};
static const char *const fn_m1_annotated_group_params[] = {"state", "items", "ln", "ann"};
static const char *const fn_m1_group_item_params[] = {"state", "items", "ln", "first"};
static const char *const fn_m1_take_pending_params[] = {"state", "name"};
static const char *const fn_m1_parse_rules_params[] = {"state"};
static const char *const fn_m1_rules_loop_params[] = {"state", "rules"};
static const char *const fn_m1_rules_more_params[] = {"state", "rules"};
static const char *const fn_m1_parse_rule_params[] = {"state", "ln"};
static const char *const fn_m1_parse_params_from_params[] = {"state", "toks", "line"};
static const char *const fn_m1_params_fail_params[] = {"state", "p", "params", "line"};
static const char *const fn_m1_rule_body_params[] = {"state", "right", "ln"};
static const char *const fn_m1_def_or_const_item_params[] = {"state", "items", "ln", "toks", "first"};
static const char *const fn_m1_toplevel_error_params[] = {"state", "items", "ln"};
static const char *const fn_m1_oneline_def_params[] = {"state", "items", "ln", "first"};
static const char *const fn_m1_const_item_params[] = {"state", "items", "ln", "toks", "eq"};
static const char *const fn_m1_parse_block_params[] = {"state", "parent_indent"};
static const char *const fn_m1_block_loop_params[] = {"state", "parent_indent", "stmts"};
static const char *const fn_m1_block_more_params[] = {"state", "parent_indent", "stmts"};
static const char *const fn_lambda_20_params[] = {"t"};
static const char *const fn_m1_left_is_expr_params[] = {"toks", "eq"};
static const char *const fn_m1_parse_statement_params[] = {"state", "ln"};
static const char *const fn_lambda_21_params[] = {"t"};
static const char *const fn_m1_binding_or_mutate_params[] = {"state", "ln", "toks", "eq"};
static const char *const fn_m1_mutate_statement_params[] = {"state", "ln", "left", "right"};
static const char *const fn_m1_bind_statement_params[] = {"state", "ln", "toks", "left", "right"};
static const char *const fn_m1_bind_fallback_params[] = {"state", "ln", "left", "right"};
static const char *const fn_m1_make_module_params[] = {"name", "path"};
static const char *const fn_lambda_22_params[] = {"param"};
static const char *const fn_lambda_23_params[] = {"param"};
static const char *const fn_m1_make_function_params[] = {"name", "rules", "module", "ann", "env"};
static const char *const fn_m1_collect_defaults_params[] = {"params", "i", "acc"};
static const char *const fn_m1_collect_default_params[] = {"params", "i", "acc"};
static const char *const fn_m1_store_default_params[] = {"params", "i", "acc"};
static const char *const fn_m1_make_builtin_params[] = {"name"};
static const char *const fn_m1_lookup_name_params[] = {"env", "module", "name", "line"};
static const char *const fn_m1_lookup_scopes_params[] = {"env", "name", "i"};
static const char *const fn_m1_eval_node_params[] = {"node", "env", "module", "tail"};
static const char *const fn_lambda_24_params[] = {"part"};
static const char *const fn_lambda_25_params[] = {"part"};
static const char *const fn_lambda_26_params[] = {"part"};
static const char *const fn_m1_eval_interp_params[] = {"node", "env", "module"};
static const char *const fn_m1_interp_part_params[] = {"part", "env", "module"};
static const char *const fn_m1_interp_expr_part_params[] = {"part", "env", "module"};
static const char *const fn_lambda_27_params[] = {"part"};
static const char *const fn_m1_first_err_params[] = {"parts"};
static const char *const fn_m1_eval_args_params[] = {"nodes", "env", "module"};
static const char *const fn_m1_eval_args_loop_params[] = {"nodes", "env", "module", "i", "acc"};
static const char *const fn_m1_eval_arg_more_params[] = {"nodes", "env", "module", "i", "acc"};
static const char *const fn_m1_eval_list_params[] = {"node", "env", "module"};
static const char *const fn_m1_eval_dict_params[] = {"node", "env", "module"};
static const char *const fn_m1_eval_dict_loop_params[] = {"pairs", "env", "module", "i", "d"};
static const char *const fn_m1_eval_dict_more_params[] = {"pairs", "env", "module", "i", "d"};
static const char *const fn_m1_store_dict_params[] = {"pairs", "env", "module", "i", "d", "key", "value"};
static const char *const fn_m1_eval_range_params[] = {"node", "env", "module"};
static const char *const fn_m1_build_range_params[] = {"lo", "hi", "acc"};
static const char *const fn_m1_push_and_return_params[] = {"acc", "value"};
static const char *const fn_m1_build_range_step_params[] = {"lo", "hi", "acc"};
static const char *const fn_m1_eval_lambda_params[] = {"node", "env", "module"};
static const char *const fn_m1_eval_if_params[] = {"node", "env", "module", "tail"};
static const char *const fn_m1_eval_block_params[] = {"node", "env", "module", "tail"};
static const char *const fn_m1_eval_statements_params[] = {"stmts", "env", "module", "tail", "i", "result"};
static const char *const fn_m1_eval_statement_params[] = {"stmts", "env", "module", "tail", "i"};
static const char *const fn_m1_eval_bind_params[] = {"stmts", "env", "module", "tail", "i", "stmt"};
static const char *const fn_lambda_28_params[] = {"name"};
static const char *const fn_m1_bind_locals_params[] = {"stmts", "env", "module", "tail", "i", "bindings"};
static const char *const fn_m1_store_locals_params[] = {"stmts", "env", "module", "tail", "i", "bindings", "names", "j"};
static const char *const fn_m1_store_local_params[] = {"stmts", "env", "module", "tail", "i", "bindings", "names", "j"};
static const char *const fn_m1_eval_mutate_params[] = {"stmts", "env", "module", "tail", "i", "stmt"};
static const char *const fn_m1_mutate_dict_params[] = {"stmts", "env", "module", "tail", "i", "obj", "key", "value"};
static const char *const fn_m1_mutate_list_params[] = {"stmts", "env", "module", "tail", "i", "obj", "key", "value"};
static const char *const fn_m1_eval_expr_stmt_params[] = {"stmts", "env", "module", "tail", "i", "stmt", "last"};
static const char *const fn_m1_eval_call_params[] = {"node", "env", "module", "tail"};
static const char *const fn_m1_eval_kwargs_params[] = {"kwarg_nodes", "env", "module"};
static const char *const fn_m1_eval_kwargs_loop_params[] = {"names", "kwarg_nodes", "env", "module", "i", "d"};
static const char *const fn_m1_eval_kwarg_more_params[] = {"names", "kwarg_nodes", "env", "module", "i", "d"};
static const char *const fn_m1_call_value_params[] = {"func", "args", "kwargs", "env", "module", "line", "tail"};
static const char *const fn_m1_make_tailcall_params[] = {"func", "args", "kwargs", "env", "module", "line"};
static const char *const fn_m1_eval_pipe_params[] = {"node", "env", "module", "tail"};
static const char *const fn_m1_eval_pipe_func_params[] = {"node", "env", "module", "tail", "value"};
static const char *const fn_m1_eval_pipe_call_params[] = {"node", "env", "module", "tail", "value"};
static const char *const fn_m1_eval_propagate_params[] = {"node", "env", "module"};
static const char *const fn_m1_make_propagate_params[] = {"value"};
static const char *const fn_m1_eval_member_params[] = {"node", "env", "module"};
static const char *const fn_m1_member_value_params[] = {"module", "ns", "member", "line"};
static const char *const fn_m1_eval_index_params[] = {"node", "env", "module"};
static const char *const fn_m1_index_dict_params[] = {"obj", "key", "line"};
static const char *const fn_m1_index_seq_params[] = {"obj", "key", "module", "line"};
static const char *const fn_m1_index_plain_params[] = {"obj", "key", "line"};
static const char *const fn_m1_index_bytes_params[] = {"obj", "key", "line"};
static const char *const fn_m1_eval_unary_params[] = {"node", "env", "module"};
static const char *const fn_m1_unary_not_params[] = {"value", "line"};
static const char *const fn_m1_unary_neg_params[] = {"value", "line"};
static const char *const fn_m1_eval_binary_node_params[] = {"node", "env", "module"};
static const char *const fn_m1_eval_and_params[] = {"node", "env", "module"};
static const char *const fn_m1_eval_or_params[] = {"node", "env", "module"};
static const char *const fn_m1_eval_bool_right_params[] = {"node", "env", "module"};
static const char *const fn_m1_eval_binary_values_params[] = {"node", "env", "module", "op"};
static const char *const fn_m1_binary_op_params[] = {"op", "left", "right", "line"};
static const char *const fn_m1_concat_op_params[] = {"left", "right", "line"};
static const char *const fn_m1_compare_op_params[] = {"op", "left", "right", "line"};
static const char *const fn_m1_apply_compare_params[] = {"op", "left", "right"};
static const char *const fn_m1_arith_op_params[] = {"op", "left", "right", "line"};
static const char *const fn_m1_arith_checked_params[] = {"op", "left", "right", "line"};
static const char *const fn_m1_apply_arith_params[] = {"op", "left", "right"};
static const char *const fn_m1_match_pattern_params[] = {"pat", "value", "bindings"};
static const char *const fn_m1_match_var_params[] = {"pat", "value", "bindings"};
static const char *const fn_m1_bind_var_params[] = {"pat", "value", "bindings"};
static const char *const fn_m1_match_range_params[] = {"pat", "value"};
static const char *const fn_m1_match_list_params[] = {"pat", "value", "bindings"};
static const char *const fn_m1_match_list_loop_params[] = {"pats", "value", "bindings", "i"};
static const char *const fn_m1_match_cons_params[] = {"pat", "value", "bindings"};
static const char *const fn_m1_match_dict_params[] = {"pat", "value", "bindings"};
static const char *const fn_m1_match_dict_loop_params[] = {"pairs", "value", "bindings", "i"};
static const char *const fn_m1_match_strhead_params[] = {"pat", "value", "bindings"};
static const char *const fn_m1_match_tag_params[] = {"pat", "value", "bindings"};
static const char *const fn_m1_apply_function_params[] = {"func", "args", "kwargs", "env", "module", "line"};
static const char *const fn_m1_unique_names_params[] = {"names", "i", "seen"};
static const char *const fn_m1_mark_name_params[] = {"names", "i", "seen"};
static const char *const fn_m1_apply_simple_params[] = {"func", "args", "line"};
static const char *const fn_m1_bind_simple_params[] = {"names", "args", "bindings", "i"};
static const char *const fn_m1_bind_simple_one_params[] = {"names", "args", "bindings", "i"};
static const char *const fn_m1_store_simple_params[] = {"names", "args", "bindings", "i"};
static const char *const fn_m1_apply_user_params[] = {"func", "args", "kwargs", "env", "module", "line"};
static const char *const fn_m1_finish_apply_params[] = {"func", "result", "line"};
static const char *const fn_m1_finish_apply_ok_params[] = {"func", "result", "line"};
static const char *const fn_m1_check_annotation_args_params[] = {"func", "args", "line"};
static const char *const fn_m1_check_arg_types_params[] = {"types", "args", "i", "name", "line"};
static const char *const fn_m1_check_annotation_ret_params[] = {"func", "result", "line"};
static const char *const fn_m1_fill_args_params[] = {"func", "args", "kwargs", "env", "module", "line"};
static const char *const fn_m1_make_slots_params[] = {"arity"};
static const char *const fn_m1_make_filled_params[] = {"arity"};
static const char *const fn_m1_fill_list_params[] = {"acc", "n", "value"};
static const char *const fn_m1_push_fill_params[] = {"acc", "n", "value"};
static const char *const fn_lambda_29_params[] = {"f"};
static const char *const fn_m1_fill_slots_params[] = {"func", "args", "kwargs", "env", "module", "line", "slots", "filled"};
static const char *const fn_m1_place_positional_params[] = {"args", "slots", "filled", "i"};
static const char *const fn_m1_place_one_params[] = {"args", "slots", "filled", "i"};
static const char *const fn_m1_place_kwargs_params[] = {"func", "kwargs", "slots", "filled", "line"};
static const char *const fn_m1_place_kwargs_loop_params[] = {"func", "names", "kwargs", "slots", "filled", "line", "i"};
static const char *const fn_m1_place_kwarg_params[] = {"func", "names", "kwargs", "slots", "filled", "line", "i"};
static const char *const fn_m1_store_kwarg_params[] = {"func", "names", "kwargs", "slots", "filled", "line", "i", "idx"};
static const char *const fn_m1_index_of_params[] = {"xs", "value", "i"};
static const char *const fn_m1_fill_defaults_params[] = {"func", "slots", "filled", "env", "module", "line", "i"};
static const char *const fn_m1_fill_default_params[] = {"func", "slots", "filled", "env", "module", "line", "i"};
static const char *const fn_m1_store_default_value_params[] = {"func", "slots", "filled", "env", "module", "line", "i"};
static const char *const fn_m1_missing_arg_params[] = {"func", "filled", "i", "line"};
static const char *const fn_m1_try_rules_params[] = {"func", "args", "i", "line"};
static const char *const fn_m1_try_rule_params[] = {"func", "args", "i", "line"};
static const char *const fn_m1_match_params_params[] = {"params", "args", "bindings", "i"};
static const char *const fn_m1_try_guard_params[] = {"func", "args", "i", "line", "rule", "bindings"};
static const char *const fn_m1_guard_then_params[] = {"func", "args", "i", "line", "rule", "local_env"};
static const char *const fn_m1_apply_builtin_params[] = {"name", "args", "kwargs", "env", "module", "line"};
static const char *const fn_m1_dispatch_builtin_params[] = {"name", "args", "env", "module", "line"};
static const char *const fn_m1_wrap_tagged_params[] = {"result"};
static const char *const fn_m1_builtin_kana_params[] = {"args"};
static const char *const fn_m1_builtin_sleep_params[] = {"args"};
static const char *const fn_m1_builtin_len_params[] = {"args", "module"};
static const char *const fn_m1_builtin_push_params[] = {"args"};
static const char *const fn_m1_compare_values_params[] = {"a", "b"};
static const char *const fn_m1_compare_bools_params[] = {"a", "b"};
static const char *const fn_m1_insert_sorted_params[] = {"xs", "value"};
static const char *const fn_m1_builtin_sort_params[] = {"args", "line"};
static const char *const fn_lambda_30_params[] = {"pair"};
static const char *const fn_m1_builtin_sort_by_params[] = {"args", "env", "module", "line"};
static const char *const fn_m1_sort_pairs_params[] = {"f", "xs", "env", "module", "line", "i", "acc"};
static const char *const fn_m1_sort_pair_more_params[] = {"f", "xs", "env", "module", "line", "i", "acc"};
static const char *const fn_m1_insert_pair_params[] = {"acc", "pair"};
static const char *const fn_m1_make_interp_params[] = {NULL};
static const char *const fn_m1_stdlib_globals_params[] = {"state"};
static const char *const fn_m1_load_stdlib_params[] = {"state"};
static const char *const fn_m1_dirname_params[] = {"path"};
static const char *const fn_m1_last_slash_params[] = {"path", "i"};
static const char *const fn_m1_basename_noext_params[] = {"path"};
static const char *const fn_m1_last_dot_params[] = {"s", "i"};
static const char *const fn_m1_join_path_params[] = {"dir", "file"};
static const char *const fn_m1_load_file_params[] = {"state", "path"};
static const char *const fn_m1_load_file_fresh_params[] = {"state", "path"};
static const char *const fn_m1_load_source_params[] = {"state", "path", "src"};
static const char *const fn_m1_process_items_params[] = {"state", "module", "items", "include_stdlib"};
static const char *const fn_m1_copy_stdlib_params[] = {"state", "module"};
static const char *const fn_m1_copy_globals_params[] = {"globals", "module", "names", "i"};
static const char *const fn_m1_copy_global_params[] = {"globals", "module", "names", "i"};
static const char *const fn_m1_store_global_params[] = {"globals", "module", "names", "i"};
static const char *const fn_m1_process_presets_uses_params[] = {"state", "module", "items", "i"};
static const char *const fn_m1_process_preset_use_params[] = {"state", "module", "items", "i"};
static const char *const fn_m1_store_preset_params[] = {"state", "module", "items", "i", "item"};
static const char *const fn_m1_load_use_params[] = {"state", "module", "items", "i", "item"};
static const char *const fn_m1_process_defs_params[] = {"module", "items", "i"};
static const char *const fn_m1_process_def_params[] = {"module", "items", "i"};
static const char *const fn_lambda_31_params[] = {"rule"};
static const char *const fn_m1_register_def_params[] = {"module", "items", "i", "item"};
static const char *const fn_m1_store_def_params[] = {"module", "items", "i", "item"};
static const char *const fn_m1_process_consts_tests_params[] = {"module", "items", "i"};
static const char *const fn_m1_process_const_test_params[] = {"module", "items", "i"};
static const char *const fn_m1_eval_const_params[] = {"module", "items", "i", "item"};
static const char *const fn_m1_store_consts_params[] = {"module", "items", "i", "bindings"};
static const char *const fn_m1_copy_bindings_params[] = {"module", "bindings", "names", "j"};
static const char *const fn_m1_copy_binding_params[] = {"module", "bindings", "names", "j"};
static const char *const fn_m1_collect_test_params[] = {"module", "items", "i", "item"};
static const char *const fn_m1_run_program_params[] = {"path", "args"};
static const char *const fn_m1_run_tests_params[] = {"path"};
static const char *const fn_m1_run_test_list_params[] = {"module", "i", "failed"};
static const char *const fn_m1_run_one_test_params[] = {"module", "i", "failed"};
static const char *const fn_m1_test_passed_params[] = {"module", "i", "failed", "item"};
static const char *const fn_m1_test_failed_params[] = {"module", "i", "failed", "item", "result"};
static const char *const fn_m1_main_params[] = {"args"};
static const char *const fn_m1_usage_params[] = {NULL};
static const char *const fn_m1_finish_params[] = {"result"};
static const char *const fn_m1_finish_ok_params[] = {"value"};
static const char *const fn_m1_report_error_params[] = {"msg"};

static Value g_m0__reverse_acc;
static Value g_m0_all;
static Value g_m0_any;
static Value g_m0_filter;
static Value g_m0_fold;
static Value g_m0_map;
static Value g_m0_product;
static Value g_m0_reverse;
static Value g_m0_sum;
static Value g_m1_annotated_group;
static Value g_m1_annotation_item;
static Value g_m1_apply_arith;
static Value g_m1_apply_builtin;
static Value g_m1_apply_compare;
static Value g_m1_apply_function;
static Value g_m1_apply_simple;
static Value g_m1_apply_user;
static Value g_m1_argument_index;
static Value g_m1_argument_loop;
static Value g_m1_argument_range;
static Value g_m1_arith_checked;
static Value g_m1_arith_op;
static Value g_m1_assign_error;
static Value g_m1_assign_prog_error;
static Value g_m1_at_kw;
static Value g_m1_at_sym;
static Value g_m1_bad_literal;
static Value g_m1_bad_pattern;
static Value g_m1_bad_primary;
static Value g_m1_basename_noext;
static Value g_m1_binary_loop;
static Value g_m1_binary_op;
static Value g_m1_binary_step;
static Value g_m1_bind_fallback;
static Value g_m1_bind_locals;
static Value g_m1_bind_simple;
static Value g_m1_bind_simple_one;
static Value g_m1_bind_statement;
static Value g_m1_bind_var;
static Value g_m1_binding_or_mutate;
static Value g_m1_block_loop;
static Value g_m1_block_more;
static Value g_m1_bracket_depth;
static Value g_m1_build_range;
static Value g_m1_build_range_step;
static Value g_m1_builtin_kana;
static Value g_m1_builtin_len;
static Value g_m1_builtin_names;
static Value g_m1_builtin_params;
static Value g_m1_builtin_push;
static Value g_m1_builtin_set;
static Value g_m1_builtin_sleep;
static Value g_m1_builtin_sort;
static Value g_m1_builtin_sort_by;
static Value g_m1_call_arg;
static Value g_m1_call_loop;
static Value g_m1_call_named;
static Value g_m1_call_value;
static Value g_m1_char_in;
static Value g_m1_check_annotation_args;
static Value g_m1_check_annotation_ret;
static Value g_m1_check_arg_types;
static Value g_m1_collect_default;
static Value g_m1_collect_defaults;
static Value g_m1_collect_test;
static Value g_m1_compare_bools;
static Value g_m1_compare_op;
static Value g_m1_compare_values;
static Value g_m1_concat_op;
static Value g_m1_cons_pattern;
static Value g_m1_const_item;
static Value g_m1_continue_logical;
static Value g_m1_convert_expr_fail;
static Value g_m1_convert_expr_part;
static Value g_m1_convert_part;
static Value g_m1_convert_parts;
static Value g_m1_copy_binding;
static Value g_m1_copy_bindings;
static Value g_m1_copy_global;
static Value g_m1_copy_globals;
static Value g_m1_copy_stdlib;
static Value g_m1_count_indent;
static Value g_m1_count_triple;
static Value g_m1_def_or_const_item;
static Value g_m1_dict_eq;
static Value g_m1_dict_loop;
static Value g_m1_dict_more;
static Value g_m1_dict_node;
static Value g_m1_dict_pattern;
static Value g_m1_dict_pattern_loop;
static Value g_m1_dict_pattern_more;
static Value g_m1_dirname;
static Value g_m1_dispatch_builtin;
static Value g_m1_duration_unit;
static Value g_m1_emit_logical;
static Value g_m1_emit_start;
static Value g_m1_eval_and;
static Value g_m1_eval_arg_more;
static Value g_m1_eval_args;
static Value g_m1_eval_args_loop;
static Value g_m1_eval_binary_node;
static Value g_m1_eval_binary_values;
static Value g_m1_eval_bind;
static Value g_m1_eval_block;
static Value g_m1_eval_bool_right;
static Value g_m1_eval_call;
static Value g_m1_eval_const;
static Value g_m1_eval_dict;
static Value g_m1_eval_dict_loop;
static Value g_m1_eval_dict_more;
static Value g_m1_eval_expr_stmt;
static Value g_m1_eval_if;
static Value g_m1_eval_index;
static Value g_m1_eval_interp;
static Value g_m1_eval_kwarg_more;
static Value g_m1_eval_kwargs;
static Value g_m1_eval_kwargs_loop;
static Value g_m1_eval_lambda;
static Value g_m1_eval_list;
static Value g_m1_eval_member;
static Value g_m1_eval_mutate;
static Value g_m1_eval_node;
static Value g_m1_eval_or;
static Value g_m1_eval_pipe;
static Value g_m1_eval_pipe_call;
static Value g_m1_eval_pipe_func;
static Value g_m1_eval_propagate;
static Value g_m1_eval_range;
static Value g_m1_eval_statement;
static Value g_m1_eval_statements;
static Value g_m1_eval_unary;
static Value g_m1_expand_tabs;
static Value g_m1_expect_fail;
static Value g_m1_expect_kw;
static Value g_m1_expect_sym;
static Value g_m1_fill_args;
static Value g_m1_fill_default;
static Value g_m1_fill_defaults;
static Value g_m1_fill_list;
static Value g_m1_fill_slots;
static Value g_m1_find_close_brace;
static Value g_m1_find_top;
static Value g_m1_find_top_char;
static Value g_m1_find_top_loop;
static Value g_m1_finish;
static Value g_m1_finish_apply;
static Value g_m1_finish_apply_ok;
static Value g_m1_finish_call;
static Value g_m1_finish_lex;
static Value g_m1_finish_lines;
static Value g_m1_finish_ok;
static Value g_m1_finish_physical;
static Value g_m1_finish_string;
static Value g_m1_first_err;
static Value g_m1_flush_buf;
static Value g_m1_glued_bracket;
static Value g_m1_group_item;
static Value g_m1_grouped_node;
static Value g_m1_guard_then;
static Value g_m1_has_brackets;
static Value g_m1_ident_at;
static Value g_m1_ident_node;
static Value g_m1_ident_pattern;
static Value g_m1_if_node;
static Value g_m1_index_bytes;
static Value g_m1_index_dict;
static Value g_m1_index_of;
static Value g_m1_index_plain;
static Value g_m1_index_seq;
static Value g_m1_insert_pair;
static Value g_m1_insert_sorted;
static Value g_m1_interp_expr_part;
static Value g_m1_interp_part;
static Value g_m1_is_alpha;
static Value g_m1_is_annotation;
static Value g_m1_is_digit;
static Value g_m1_is_ident_char;
static Value g_m1_is_keyword;
static Value g_m1_is_named_arg;
static Value g_m1_is_nap;
static Value g_m1_is_space;
static Value g_m1_is_tagged;
static Value g_m1_join_path;
static Value g_m1_kind_of;
static Value g_m1_lambda_node;
static Value g_m1_last_dot;
static Value g_m1_last_slash;
static Value g_m1_left_is_expr;
static Value g_m1_lex_all;
static Value g_m1_lex_all_at;
static Value g_m1_lex_bad_char;
static Value g_m1_lex_dispatch;
static Value g_m1_lex_duration;
static Value g_m1_lex_eof;
static Value g_m1_lex_ident;
static Value g_m1_lex_loop;
static Value g_m1_lex_more;
static Value g_m1_lex_number;
static Value g_m1_lex_one_symbol;
static Value g_m1_lex_plain_number;
static Value g_m1_lex_push_symbol;
static Value g_m1_lex_step;
static Value g_m1_lex_string;
static Value g_m1_lex_symbol;
static Value g_m1_lex_two_symbol;
static Value g_m1_list_eq;
static Value g_m1_list_loop;
static Value g_m1_list_more;
static Value g_m1_list_node;
static Value g_m1_list_pattern;
static Value g_m1_list_pattern_loop;
static Value g_m1_list_pattern_more;
static Value g_m1_load_file;
static Value g_m1_load_file_fresh;
static Value g_m1_load_source;
static Value g_m1_load_stdlib;
static Value g_m1_load_use;
static Value g_m1_logical_lines;
static Value g_m1_lookup_name;
static Value g_m1_lookup_scopes;
static Value g_m1_main;
static Value g_m1_make_builtin;
static Value g_m1_make_duration;
static Value g_m1_make_filled;
static Value g_m1_make_function;
static Value g_m1_make_interp;
static Value g_m1_make_line;
static Value g_m1_make_module;
static Value g_m1_make_nap;
static Value g_m1_make_node;
static Value g_m1_make_parser;
static Value g_m1_make_part;
static Value g_m1_make_prog_state;
static Value g_m1_make_propagate;
static Value g_m1_make_slots;
static Value g_m1_make_tag;
static Value g_m1_make_tailcall;
static Value g_m1_make_tok;
static Value g_m1_mark_name;
static Value g_m1_match_cons;
static Value g_m1_match_dict;
static Value g_m1_match_dict_loop;
static Value g_m1_match_list;
static Value g_m1_match_list_loop;
static Value g_m1_match_params;
static Value g_m1_match_pattern;
static Value g_m1_match_range;
static Value g_m1_match_strhead;
static Value g_m1_match_tag;
static Value g_m1_match_var;
static Value g_m1_member_node;
static Value g_m1_member_or_var;
static Value g_m1_member_value;
static Value g_m1_min_int;
static Value g_m1_missing_arg;
static Value g_m1_mutate_dict;
static Value g_m1_mutate_list;
static Value g_m1_mutate_statement;
static Value g_m1_nap_value;
static Value g_m1_neg_literal;
static Value g_m1_neg_pattern;
static Value g_m1_next_tok;
static Value g_m1_num_pattern;
static Value g_m1_oneline_def;
static Value g_m1_param_default;
static Value g_m1_params_fail;
static Value g_m1_params_loop;
static Value g_m1_params_more;
static Value g_m1_paren_node;
static Value g_m1_paren_pattern;
static Value g_m1_parse_add;
static Value g_m1_parse_and;
static Value g_m1_parse_argument;
static Value g_m1_parse_binary;
static Value g_m1_parse_block;
static Value g_m1_parse_call;
static Value g_m1_parse_cmp;
static Value g_m1_parse_concat;
static Value g_m1_parse_expr_text;
static Value g_m1_parse_expr_toks;
static Value g_m1_parse_literal_expr;
static Value g_m1_parse_mul;
static Value g_m1_parse_or;
static Value g_m1_parse_params;
static Value g_m1_parse_params_from;
static Value g_m1_parse_pattern;
static Value g_m1_parse_pattern_primary;
static Value g_m1_parse_pipe;
static Value g_m1_parse_postfix;
static Value g_m1_parse_primary;
static Value g_m1_parse_program;
static Value g_m1_parse_rule;
static Value g_m1_parse_rules;
static Value g_m1_parse_statement;
static Value g_m1_parse_unary;
static Value g_m1_peek_at;
static Value g_m1_peek_tok;
static Value g_m1_pending_annotation;
static Value g_m1_pipe_loop;
static Value g_m1_pipe_step;
static Value g_m1_place_kwarg;
static Value g_m1_place_kwargs;
static Value g_m1_place_kwargs_loop;
static Value g_m1_place_one;
static Value g_m1_place_positional;
static Value g_m1_postfix_index;
static Value g_m1_postfix_loop;
static Value g_m1_postfix_propagate;
static Value g_m1_postfix_range;
static Value g_m1_preset_item;
static Value g_m1_process_const_test;
static Value g_m1_process_consts_tests;
static Value g_m1_process_def;
static Value g_m1_process_defs;
static Value g_m1_process_items;
static Value g_m1_process_lines;
static Value g_m1_process_one_line;
static Value g_m1_process_preset_use;
static Value g_m1_process_presets_uses;
static Value g_m1_prog_error;
static Value g_m1_program_dispatch;
static Value g_m1_program_indent_error;
static Value g_m1_program_loop;
static Value g_m1_program_step;
static Value g_m1_push_and_return;
static Value g_m1_push_fill;
static Value g_m1_push_line;
static Value g_m1_range_pattern;
static Value g_m1_read_default;
static Value g_m1_register_def;
static Value g_m1_report_error;
static Value g_m1_rule_body;
static Value g_m1_rules_loop;
static Value g_m1_rules_more;
static Value g_m1_run_one_test;
static Value g_m1_run_program;
static Value g_m1_run_test_list;
static Value g_m1_run_tests;
static Value g_m1_scan_brace_escape;
static Value g_m1_scan_depth;
static Value g_m1_scan_depth_bracket;
static Value g_m1_scan_depth_char;
static Value g_m1_scan_digits;
static Value g_m1_scan_escape;
static Value g_m1_scan_ident;
static Value g_m1_scan_interp;
static Value g_m1_scan_interp_expr;
static Value g_m1_scan_lambda_more;
static Value g_m1_scan_lambda_params;
static Value g_m1_scan_plain_char;
static Value g_m1_scan_spaces;
static Value g_m1_scan_spaces_back;
static Value g_m1_scan_string;
static Value g_m1_scan_string_char;
static Value g_m1_set_error;
static Value g_m1_show_dict;
static Value g_m1_show_quoted;
static Value g_m1_show_value;
static Value g_m1_skip_comment;
static Value g_m1_sort_pair_more;
static Value g_m1_sort_pairs;
static Value g_m1_split_at_newline;
static Value g_m1_split_physical;
static Value g_m1_split_physical_loop;
static Value g_m1_start_logical;
static Value g_m1_starts_argument;
static Value g_m1_starts_at;
static Value g_m1_stdlib_globals;
static Value g_m1_stdlib_source;
static Value g_m1_store_consts;
static Value g_m1_store_def;
static Value g_m1_store_default;
static Value g_m1_store_default_value;
static Value g_m1_store_dict;
static Value g_m1_store_global;
static Value g_m1_store_kwarg;
static Value g_m1_store_local;
static Value g_m1_store_locals;
static Value g_m1_store_preset;
static Value g_m1_store_simple;
static Value g_m1_strhead_pattern;
static Value g_m1_strict_eq;
static Value g_m1_string_node;
static Value g_m1_strip_text;
static Value g_m1_tag_of;
static Value g_m1_tagged_value;
static Value g_m1_take_pending;
static Value g_m1_test_failed;
static Value g_m1_test_item;
static Value g_m1_test_passed;
static Value g_m1_tokenize_line;
static Value g_m1_toplevel_error;
static Value g_m1_trim_left;
static Value g_m1_trim_right;
static Value g_m1_try_guard;
static Value g_m1_try_rule;
static Value g_m1_try_rules;
static Value g_m1_unary_neg;
static Value g_m1_unary_node;
static Value g_m1_unary_not;
static Value g_m1_unique_names;
static Value g_m1_unwrap;
static Value g_m1_unwrap_fail;
static Value g_m1_usage;
static Value g_m1_use_item;
static Value g_m1_wrap_tagged;
static Value g_m1_zip_pairs;
static Value g_b_m1_ask;
static Value g_b_m1_bytes;
static Value g_b_m1_chars;
static Value g_b_m1_contains;
static Value g_b_m1_err;
static Value g_b_m1_has;
static Value g_b_m1_join;
static Value g_b_m1_kana;
static Value g_b_m1_keys;
static Value g_b_m1_kind;
static Value g_b_m1_len;
static Value g_b_m1_now;
static Value g_b_m1_num;
static Value g_b_m1_ok;
static Value g_b_m1_push;
static Value g_b_m1_rand;
static Value g_b_m1_read;
static Value g_b_m1_sleep;
static Value g_b_m1_slice;
static Value g_b_m1_split;
static Value g_b_m1_text;
static Value g_b_m1_trim;
static Value g_b_m1_write;

static Value fn_m0_map(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_f_0 = k_nap();
        Value _t2 = args[0];
        v_f_0 = _t2;
        Value _t3 = args[1];
        if (_t3.kind != K_LIST || ((KList *)_t3.ptr)->len != 0) { goto _next1; }
        return ({ Value _t4[] = {k_nap()}; k_list_from(_t4, 0); });
    }
    _next1: ;
    {
        Value v_f_4 = k_nap();
        Value v_x_5 = k_nap();
        Value v_xs_6 = k_nap();
        Value _t8 = args[0];
        v_f_4 = _t8;
        Value _t9 = args[1];
        if (_t9.kind != K_LIST || ((KList *)_t9.ptr)->len == 0) { goto _next2; }
        Value _t10 = ((KList *)_t9.ptr)->items[0];
        v_x_5 = _t10;
        Value _t11 = k_list_slice_copy((KList *)_t9.ptr, 1, (long)((KList *)_t9.ptr)->len);
        v_xs_6 = _t11;
        return ({ Value _t12 = ({ Value _t14 = ({ Value _t15 = v_f_4; Value _t16 = v_x_5; Value _t17[] = {_t16}; k_apply(_t15, _t17, 1, NULL, NULL, 0, 5); }); Value _t18[] = {_t14}; k_list_from(_t18, 1); }); Value _t13 = ({ Value _t19 = k_bound(g_m0_map, "map", 5); Value _t20 = v_f_4; Value _t21 = v_xs_6; Value _t22[] = {_t20, _t21}; k_apply(_t19, _t22, 2, NULL, NULL, 0, 5); }); k_binary(KOP_CONCAT, _t12, _t13, 5); });
    }
    _next2: ;
    k_no_match("map", args, 2, 3);
    return k_nap();
}

static Value fn_m0_filter(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_f_22 = k_nap();
        Value _t24 = args[0];
        v_f_22 = _t24;
        Value _t25 = args[1];
        if (_t25.kind != K_LIST || ((KList *)_t25.ptr)->len != 0) { goto _next3; }
        return ({ Value _t26[] = {k_nap()}; k_list_from(_t26, 0); });
    }
    _next3: ;
    {
        Value v_f_26 = k_nap();
        Value v_x_27 = k_nap();
        Value v_xs_28 = k_nap();
        Value _t30 = args[0];
        v_f_26 = _t30;
        Value _t31 = args[1];
        if (_t31.kind != K_LIST || ((KList *)_t31.ptr)->len == 0) { goto _next4; }
        Value _t32 = ((KList *)_t31.ptr)->items[0];
        v_x_27 = _t32;
        Value _t33 = k_list_slice_copy((KList *)_t31.ptr, 1, (long)((KList *)_t31.ptr)->len);
        v_xs_28 = _t33;
        return ({ Value _t34 = ({ Value _t35 = v_f_26; Value _t36 = v_x_27; Value _t37[] = {_t36}; k_apply(_t35, _t37, 1, NULL, NULL, 0, 9); }); if (_t34.kind != K_BOOL) k_error(9, "if condition must be true or false"); (_t34.i ? ({ Value _t38 = ({ Value _t40 = v_x_27; Value _t41[] = {_t40}; k_list_from(_t41, 1); }); Value _t39 = ({ Value _t42 = k_bound(g_m0_filter, "filter", 9); Value _t43 = v_f_26; Value _t44 = v_xs_28; Value _t45[] = {_t43, _t44}; k_apply(_t42, _t45, 2, NULL, NULL, 0, 9); }); k_binary(KOP_CONCAT, _t38, _t39, 9); }) : ({ Value _t46 = k_bound(g_m0_filter, "filter", 9); Value _t47 = v_f_26; Value _t48 = v_xs_28; Value _t49[] = {_t47, _t48}; k_tailcall(_t46, _t49, 2, NULL, NULL, 0, 9); })); });
    }
    _next4: ;
    k_no_match("filter", args, 2, 7);
    return k_nap();
}

static Value fn_m0_fold(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_f_49 = k_nap();
        Value v_acc_50 = k_nap();
        Value _t52 = args[0];
        v_f_49 = _t52;
        Value _t53 = args[1];
        v_acc_50 = _t53;
        Value _t54 = args[2];
        if (_t54.kind != K_LIST || ((KList *)_t54.ptr)->len != 0) { goto _next5; }
        return v_acc_50;
    }
    _next5: ;
    {
        Value v_f_54 = k_nap();
        Value v_acc_55 = k_nap();
        Value v_x_56 = k_nap();
        Value v_xs_57 = k_nap();
        Value _t59 = args[0];
        v_f_54 = _t59;
        Value _t60 = args[1];
        v_acc_55 = _t60;
        Value _t61 = args[2];
        if (_t61.kind != K_LIST || ((KList *)_t61.ptr)->len == 0) { goto _next6; }
        Value _t62 = ((KList *)_t61.ptr)->items[0];
        v_x_56 = _t62;
        Value _t63 = k_list_slice_copy((KList *)_t61.ptr, 1, (long)((KList *)_t61.ptr)->len);
        v_xs_57 = _t63;
        return ({ Value _t64 = k_bound(g_m0_fold, "fold", 13); Value _t65 = v_f_54; Value _t66 = ({ Value _t67 = v_f_54; Value _t68 = v_acc_55; Value _t69 = v_x_56; Value _t70[] = {_t68, _t69}; k_apply(_t67, _t70, 2, NULL, NULL, 0, 13); }); Value _t71 = v_xs_57; Value _t72[] = {_t65, _t66, _t71}; k_tailcall(_t64, _t72, 3, NULL, NULL, 0, 13); });
    }
    _next6: ;
    k_no_match("fold", args, 3, 11);
    return k_nap();
}

static Value fn_m0_sum(Value *captured, Value *args) {
    (void)captured;
    {
        Value _t73 = args[0];
        if (_t73.kind != K_LIST || ((KList *)_t73.ptr)->len != 0) { goto _next7; }
        return k_int(0LL);
    }
    _next7: ;
    {
        Value v_x_73 = k_nap();
        Value v_xs_74 = k_nap();
        Value _t76 = args[0];
        if (_t76.kind != K_LIST || ((KList *)_t76.ptr)->len == 0) { goto _next8; }
        Value _t77 = ((KList *)_t76.ptr)->items[0];
        v_x_73 = _t77;
        Value _t78 = k_list_slice_copy((KList *)_t76.ptr, 1, (long)((KList *)_t76.ptr)->len);
        v_xs_74 = _t78;
        return ({ Value _t79 = v_x_73; Value _t80 = ({ Value _t81 = k_bound(g_m0_sum, "sum", 17); Value _t82 = v_xs_74; Value _t83[] = {_t82}; k_apply(_t81, _t83, 1, NULL, NULL, 0, 17); }); k_binary(KOP_ADD, _t79, _t80, 17); });
    }
    _next8: ;
    k_no_match("sum", args, 1, 15);
    return k_nap();
}

static Value fn_m0_product(Value *captured, Value *args) {
    (void)captured;
    {
        Value _t84 = args[0];
        if (_t84.kind != K_LIST || ((KList *)_t84.ptr)->len != 0) { goto _next9; }
        return k_int(1LL);
    }
    _next9: ;
    {
        Value v_x_84 = k_nap();
        Value v_xs_85 = k_nap();
        Value _t87 = args[0];
        if (_t87.kind != K_LIST || ((KList *)_t87.ptr)->len == 0) { goto _next10; }
        Value _t88 = ((KList *)_t87.ptr)->items[0];
        v_x_84 = _t88;
        Value _t89 = k_list_slice_copy((KList *)_t87.ptr, 1, (long)((KList *)_t87.ptr)->len);
        v_xs_85 = _t89;
        return ({ Value _t90 = v_x_84; Value _t91 = ({ Value _t92 = k_bound(g_m0_product, "product", 21); Value _t93 = v_xs_85; Value _t94[] = {_t93}; k_apply(_t92, _t94, 1, NULL, NULL, 0, 21); }); k_binary(KOP_MUL, _t90, _t91, 21); });
    }
    _next10: ;
    k_no_match("product", args, 1, 19);
    return k_nap();
}

static Value fn_m0__reverse_acc(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_acc_94 = k_nap();
        Value _t96 = args[0];
        v_acc_94 = _t96;
        Value _t97 = args[1];
        if (_t97.kind != K_LIST || ((KList *)_t97.ptr)->len != 0) { goto _next11; }
        return v_acc_94;
    }
    _next11: ;
    {
        Value v_acc_97 = k_nap();
        Value v_x_98 = k_nap();
        Value v_xs_99 = k_nap();
        Value _t101 = args[0];
        v_acc_97 = _t101;
        Value _t102 = args[1];
        if (_t102.kind != K_LIST || ((KList *)_t102.ptr)->len == 0) { goto _next12; }
        Value _t103 = ((KList *)_t102.ptr)->items[0];
        v_x_98 = _t103;
        Value _t104 = k_list_slice_copy((KList *)_t102.ptr, 1, (long)((KList *)_t102.ptr)->len);
        v_xs_99 = _t104;
        return ({ Value _t105 = k_bound(g_m0__reverse_acc, "_reverse_acc", 25); Value _t106 = ({ Value _t107 = ({ Value _t109 = v_x_98; Value _t110[] = {_t109}; k_list_from(_t110, 1); }); Value _t108 = v_acc_97; k_binary(KOP_CONCAT, _t107, _t108, 25); }); Value _t111 = v_xs_99; Value _t112[] = {_t106, _t111}; k_tailcall(_t105, _t112, 2, NULL, NULL, 0, 25); });
    }
    _next12: ;
    k_no_match("_reverse_acc", args, 2, 23);
    return k_nap();
}

static Value fn_m0_reverse(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_xs_112 = k_nap();
        Value _t114 = args[0];
        v_xs_112 = _t114;
        return ({ Value _t115 = k_bound(g_m0__reverse_acc, "_reverse_acc", 27); Value _t116 = ({ Value _t117[] = {k_nap()}; k_list_from(_t117, 0); }); Value _t118 = v_xs_112; Value _t119[] = {_t116, _t118}; k_tailcall(_t115, _t119, 2, NULL, NULL, 0, 27); });
    }
    _next13: ;
    k_no_match("reverse", args, 1, 27);
    return k_nap();
}

static Value fn_m0_any(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_f_119 = k_nap();
        Value _t121 = args[0];
        v_f_119 = _t121;
        Value _t122 = args[1];
        if (_t122.kind != K_LIST || ((KList *)_t122.ptr)->len != 0) { goto _next14; }
        return k_bool(0);
    }
    _next14: ;
    {
        Value v_f_122 = k_nap();
        Value v_x_123 = k_nap();
        Value v_xs_124 = k_nap();
        Value _t126 = args[0];
        v_f_122 = _t126;
        Value _t127 = args[1];
        if (_t127.kind != K_LIST || ((KList *)_t127.ptr)->len == 0) { goto _next15; }
        Value _t128 = ((KList *)_t127.ptr)->items[0];
        v_x_123 = _t128;
        Value _t129 = k_list_slice_copy((KList *)_t127.ptr, 1, (long)((KList *)_t127.ptr)->len);
        v_xs_124 = _t129;
        return ({ Value _t130 = ({ Value _t132 = v_f_122; Value _t133 = v_x_123; Value _t134[] = {_t133}; k_apply(_t132, _t134, 1, NULL, NULL, 0, 31); }); int _t131 = k_need_bool(_t130, "or", 31); (_t131 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t135 = k_bound(g_m0_any, "any", 31); Value _t136 = v_f_122; Value _t137 = v_xs_124; Value _t138[] = {_t136, _t137}; k_apply(_t135, _t138, 2, NULL, NULL, 0, 31); }), "or", 31))); });
    }
    _next15: ;
    k_no_match("any", args, 2, 29);
    return k_nap();
}

static Value fn_m0_all(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_f_138 = k_nap();
        Value _t140 = args[0];
        v_f_138 = _t140;
        Value _t141 = args[1];
        if (_t141.kind != K_LIST || ((KList *)_t141.ptr)->len != 0) { goto _next16; }
        return k_bool(1);
    }
    _next16: ;
    {
        Value v_f_141 = k_nap();
        Value v_x_142 = k_nap();
        Value v_xs_143 = k_nap();
        Value _t145 = args[0];
        v_f_141 = _t145;
        Value _t146 = args[1];
        if (_t146.kind != K_LIST || ((KList *)_t146.ptr)->len == 0) { goto _next17; }
        Value _t147 = ((KList *)_t146.ptr)->items[0];
        v_x_142 = _t147;
        Value _t148 = k_list_slice_copy((KList *)_t146.ptr, 1, (long)((KList *)_t146.ptr)->len);
        v_xs_143 = _t148;
        return ({ Value _t149 = ({ Value _t151 = v_f_141; Value _t152 = v_x_142; Value _t153[] = {_t152}; k_apply(_t151, _t153, 1, NULL, NULL, 0, 35); }); int _t150 = k_need_bool(_t149, "and", 35); (_t150 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t154 = k_bound(g_m0_all, "all", 35); Value _t155 = v_f_141; Value _t156 = v_xs_143; Value _t157[] = {_t155, _t156}; k_apply(_t154, _t157, 2, NULL, NULL, 0, 35); }), "and", 35))); });
    }
    _next17: ;
    k_no_match("all", args, 2, 33);
    return k_nap();
}

static Value fn_m1_make_nap(Value *captured, Value *args) {
    (void)captured;
    {
        Value _t158 = args[0];
        return ({ Value _t159 = ({ Value _t160[] = {k_nap()}; Value _t161[] = {k_nap()}; k_dict_from(_t160, _t161, 0, 8); }); Value v_d_161 = k_nap(); Value _t163 = _t159; v_d_161 = _t163; Value _t164 = v_d_161; Value _t165 = k_string_n("__kalang", 8); Value _t166 = k_string_n("nap", 3); k_mutate(_t164, _t165, _t166, 9); v_d_161; });
    }
    _next18: ;
    k_no_match("make_nap", args, 1, 7);
    return k_nap();
}

static Value fn_m1_make_tag(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_tag_166 = k_nap();
        Value v_value_167 = k_nap();
        Value _t169 = args[0];
        v_tag_166 = _t169;
        Value _t170 = args[1];
        v_value_167 = _t170;
        return ({ Value _t171 = ({ Value _t172 = v_tag_166; Value _t173 = k_string_n("ok", 2); k_binary(KOP_EQ, _t172, _t173, 15); }); if (_t171.kind != K_BOOL) k_error(15, "if condition must be true or false"); (_t171.i ? ({ Value _t174 = g_b_m1_ok; Value _t175 = v_value_167; Value _t176[] = {_t175}; k_tailcall(_t174, _t176, 1, NULL, NULL, 0, 15); }) : ({ Value _t177 = g_b_m1_err; Value _t178 = v_value_167; Value _t179[] = {_t178}; k_tailcall(_t177, _t179, 1, NULL, NULL, 0, 15); })); });
    }
    _next19: ;
    k_no_match("make_tag", args, 2, 15);
    return k_nap();
}

static Value fn_m1_tag_of(Value *captured, Value *args) {
    (void)captured;
    {
        Value _t180 = args[0];
        if (_t180.kind != K_TAGGED || ((KTagged *)_t180.ptr)->tag != 0) { goto _next20; }
        Value _t181 = ((KTagged *)_t180.ptr)->val;
        return k_string_n("ok", 2);
    }
    _next20: ;
    {
        Value _t182 = args[0];
        if (_t182.kind != K_TAGGED || ((KTagged *)_t182.ptr)->tag != 1) { goto _next21; }
        Value _t183 = ((KTagged *)_t182.ptr)->val;
        return k_string_n("err", 3);
    }
    _next21: ;
    {
        Value _t184 = args[0];
        return k_string_n("", 0);
    }
    _next22: ;
    k_no_match("tag_of", args, 1, 17);
    return k_nap();
}

static Value fn_m1_tagged_value(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_value_184 = k_nap();
        Value _t186 = args[0];
        if (_t186.kind != K_TAGGED || ((KTagged *)_t186.ptr)->tag != 0) { goto _next23; }
        Value _t187 = ((KTagged *)_t186.ptr)->val;
        v_value_184 = _t187;
        return v_value_184;
    }
    _next23: ;
    {
        Value v_msg_187 = k_nap();
        Value _t189 = args[0];
        if (_t189.kind != K_TAGGED || ((KTagged *)_t189.ptr)->tag != 1) { goto _next24; }
        Value _t190 = ((KTagged *)_t189.ptr)->val;
        v_msg_187 = _t190;
        return v_msg_187;
    }
    _next24: ;
    {
        Value _t191 = args[0];
        return k_bound(g_m1_nap_value, "nap_value", 25);
    }
    _next25: ;
    k_no_match("tagged_value", args, 1, 22);
    return k_nap();
}

static Value fn_m1_make_tok(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_kind_191 = k_nap();
        Value v_value_192 = k_nap();
        Value v_line_193 = k_nap();
        Value v_start_194 = k_nap();
        Value v_end_195 = k_nap();
        Value _t197 = args[0];
        v_kind_191 = _t197;
        Value _t198 = args[1];
        v_value_192 = _t198;
        Value _t199 = args[2];
        v_line_193 = _t199;
        Value _t200 = args[3];
        v_start_194 = _t200;
        Value _t201 = args[4];
        v_end_195 = _t201;
        return ({ Value _t202 = ({ Value _t203[] = {k_nap()}; Value _t204[] = {k_nap()}; k_dict_from(_t203, _t204, 0, 28); }); Value v_d_204 = k_nap(); Value _t206 = _t202; v_d_204 = _t206; Value _t207 = v_d_204; Value _t208 = k_string_n("kind", 4); Value _t209 = v_kind_191; k_mutate(_t207, _t208, _t209, 29); Value _t210 = v_d_204; Value _t211 = k_string_n("value", 5); Value _t212 = v_value_192; k_mutate(_t210, _t211, _t212, 30); Value _t213 = v_d_204; Value _t214 = k_string_n("line", 4); Value _t215 = v_line_193; k_mutate(_t213, _t214, _t215, 31); Value _t216 = v_d_204; Value _t217 = k_string_n("start", 5); Value _t218 = v_start_194; k_mutate(_t216, _t217, _t218, 32); Value _t219 = v_d_204; Value _t220 = k_string_n("end", 3); Value _t221 = v_end_195; k_mutate(_t219, _t220, _t221, 33); v_d_204; });
    }
    _next26: ;
    k_no_match("make_tok", args, 5, 27);
    return k_nap();
}

static Value fn_m1_make_node(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_kind_221 = k_nap();
        Value v_a_222 = k_nap();
        Value v_b_223 = k_nap();
        Value v_c_224 = k_nap();
        Value v_d_225 = k_nap();
        Value v_line_226 = k_nap();
        Value _t228 = args[0];
        v_kind_221 = _t228;
        Value _t229 = args[1];
        v_a_222 = _t229;
        Value _t230 = args[2];
        v_b_223 = _t230;
        Value _t231 = args[3];
        v_c_224 = _t231;
        Value _t232 = args[4];
        v_d_225 = _t232;
        Value _t233 = args[5];
        v_line_226 = _t233;
        return ({ Value _t234 = ({ Value _t235[] = {k_nap()}; Value _t236[] = {k_nap()}; k_dict_from(_t235, _t236, 0, 37); }); Value v_n_236 = k_nap(); Value _t238 = _t234; v_n_236 = _t238; Value _t239 = v_n_236; Value _t240 = k_string_n("kind", 4); Value _t241 = v_kind_221; k_mutate(_t239, _t240, _t241, 38); Value _t242 = v_n_236; Value _t243 = k_string_n("a", 1); Value _t244 = v_a_222; k_mutate(_t242, _t243, _t244, 39); Value _t245 = v_n_236; Value _t246 = k_string_n("b", 1); Value _t247 = v_b_223; k_mutate(_t245, _t246, _t247, 40); Value _t248 = v_n_236; Value _t249 = k_string_n("c", 1); Value _t250 = v_c_224; k_mutate(_t248, _t249, _t250, 41); Value _t251 = v_n_236; Value _t252 = k_string_n("d", 1); Value _t253 = v_d_225; k_mutate(_t251, _t252, _t253, 42); Value _t254 = v_n_236; Value _t255 = k_string_n("line", 4); Value _t256 = v_line_226; k_mutate(_t254, _t255, _t256, 43); v_n_236; });
    }
    _next27: ;
    k_no_match("make_node", args, 6, 36);
    return k_nap();
}

static Value fn_m1_make_part(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_kind_256 = k_nap();
        Value v_value_257 = k_nap();
        Value _t259 = args[0];
        v_kind_256 = _t259;
        Value _t260 = args[1];
        v_value_257 = _t260;
        return ({ Value _t261 = ({ Value _t262[] = {k_nap()}; Value _t263[] = {k_nap()}; k_dict_from(_t262, _t263, 0, 47); }); Value v_d_263 = k_nap(); Value _t265 = _t261; v_d_263 = _t265; Value _t266 = v_d_263; Value _t267 = k_string_n("kind", 4); Value _t268 = v_kind_256; k_mutate(_t266, _t267, _t268, 48); Value _t269 = v_d_263; Value _t270 = k_string_n("value", 5); Value _t271 = v_value_257; k_mutate(_t269, _t270, _t271, 49); v_d_263; });
    }
    _next28: ;
    k_no_match("make_part", args, 2, 46);
    return k_nap();
}

static Value fn_m1_is_tagged(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_v_271 = k_nap();
        Value v_tag_272 = k_nap();
        Value _t274 = args[0];
        v_v_271 = _t274;
        Value _t275 = args[1];
        v_tag_272 = _t275;
        return ({ Value _t276 = ({ Value _t278 = k_bound(g_m1_kind_of, "kind_of", 52); Value _t279 = v_v_271; Value _t280[] = {_t279}; k_apply(_t278, _t280, 1, NULL, NULL, 0, 52); }); Value _t277 = v_tag_272; k_binary(KOP_EQ, _t276, _t277, 52); });
    }
    _next29: ;
    k_no_match("is_tagged", args, 2, 52);
    return k_nap();
}

static Value fn_m1_kind_of(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_v_280 = k_nap();
        Value _t282 = args[0];
        v_v_280 = _t282;
        return ({ Value _t283 = ({ Value _t284 = ({ Value _t286 = ({ Value _t288 = g_b_m1_kind; Value _t289 = v_v_280; Value _t290[] = {_t289}; k_apply(_t288, _t290, 1, NULL, NULL, 0, 54); }); Value _t287 = k_string_n("dict", 4); k_binary(KOP_EQ, _t286, _t287, 54); }); int _t285 = k_need_bool(_t284, "and", 54); (_t285 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t291 = g_b_m1_has; Value _t292 = v_v_280; Value _t293 = k_string_n("__kalang", 8); Value _t294[] = {_t292, _t293}; k_apply(_t291, _t294, 2, NULL, NULL, 0, 54); }), "and", 54))); }); if (_t283.kind != K_BOOL) k_error(54, "if condition must be true or false"); (_t283.i ? ({ Value _t295 = v_v_280; Value _t296 = k_string_n("__kalang", 8); k_index(_t295, _t296, 0, 54); }) : ({ Value _t297 = g_b_m1_kind; Value _t298 = v_v_280; Value _t299[] = {_t298}; k_tailcall(_t297, _t299, 1, NULL, NULL, 0, 54); })); });
    }
    _next30: ;
    k_no_match("kind_of", args, 1, 54);
    return k_nap();
}

static Value fn_m1_is_nap(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_v_299 = k_nap();
        Value _t301 = args[0];
        v_v_299 = _t301;
        return ({ Value _t302 = k_bound(g_m1_is_tagged, "is_tagged", 56); Value _t303 = v_v_299; Value _t304 = k_string_n("nap", 3); Value _t305[] = {_t303, _t304}; k_tailcall(_t302, _t305, 2, NULL, NULL, 0, 56); });
    }
    _next31: ;
    k_no_match("is_nap", args, 1, 56);
    return k_nap();
}

static Value fn_m1_show_value(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_v_305 = k_nap();
        Value _t307 = args[0];
        v_v_305 = _t307;
        return ({ Value _t308 = ({ Value _t309 = k_bound(g_m1_kind_of, "kind_of", 59); Value _t310 = v_v_305; Value _t311[] = {_t310}; k_apply(_t309, _t311, 1, NULL, NULL, 0, 59); }); Value v_k_311 = k_nap(); Value _t313 = _t308; v_k_311 = _t313; ({ Value _t314 = ({ Value _t315 = v_k_311; Value _t316 = k_string_n("nap", 3); k_binary(KOP_EQ, _t315, _t316, 60); }); if (_t314.kind != K_BOOL) k_error(60, "if condition must be true or false"); (_t314.i ? k_string_n("nap", 3) : ({ Value _t317 = ({ Value _t318 = v_k_311; Value _t319 = k_string_n("string", 6); k_binary(KOP_EQ, _t318, _t319, 60); }); if (_t317.kind != K_BOOL) k_error(60, "if condition must be true or false"); (_t317.i ? v_v_305 : ({ Value _t320 = ({ Value _t321 = v_k_311; Value _t322 = k_string_n("list", 4); k_binary(KOP_EQ, _t321, _t322, 60); }); if (_t320.kind != K_BOOL) k_error(60, "if condition must be true or false"); (_t320.i ? ({ Value _t323 = ({ Value _t325 = k_string_n("[", 1); Value _t326 = ({ Value _t327 = g_b_m1_join; Value _t328 = k_string_n(" ", 1); Value _t329 = ({ Value _t330 = k_bound(g_m0_map, "map", 60); Value _t331 = k_bound(g_m1_show_quoted, "show_quoted", 60); Value _t332 = v_v_305; Value _t333[] = {_t331, _t332}; k_apply(_t330, _t333, 2, NULL, NULL, 0, 60); }); Value _t334[] = {_t328, _t329}; k_apply(_t327, _t334, 2, NULL, NULL, 0, 60); }); k_binary(KOP_CONCAT, _t325, _t326, 60); }); Value _t324 = k_string_n("]", 1); k_binary(KOP_CONCAT, _t323, _t324, 60); }) : ({ Value _t335 = ({ Value _t336 = v_k_311; Value _t337 = k_string_n("dict", 4); k_binary(KOP_EQ, _t336, _t337, 60); }); if (_t335.kind != K_BOOL) k_error(60, "if condition must be true or false"); (_t335.i ? ({ Value _t338 = k_bound(g_m1_show_dict, "show_dict", 60); Value _t339 = v_v_305; Value _t340[] = {_t339}; k_tailcall(_t338, _t340, 1, NULL, NULL, 0, 60); }) : ({ Value _t341 = ({ Value _t342 = ({ Value _t344 = v_k_311; Value _t345 = k_string_n("ok", 2); k_binary(KOP_EQ, _t344, _t345, 60); }); int _t343 = k_need_bool(_t342, "or", 60); (_t343 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t346 = v_k_311; Value _t347 = k_string_n("err", 3); k_binary(KOP_EQ, _t346, _t347, 60); }), "or", 60))); }); if (_t341.kind != K_BOOL) k_error(60, "if condition must be true or false"); (_t341.i ? ({ Value _t348 = ({ Value _t350 = v_k_311; Value _t351 = k_string_n(" ", 1); k_binary(KOP_CONCAT, _t350, _t351, 60); }); Value _t349 = ({ Value _t352 = k_bound(g_m1_show_quoted, "show_quoted", 60); Value _t353 = ({ Value _t354 = k_bound(g_m1_tagged_value, "tagged_value", 60); Value _t355 = v_v_305; Value _t356[] = {_t355}; k_apply(_t354, _t356, 1, NULL, NULL, 0, 60); }); Value _t357[] = {_t353}; k_apply(_t352, _t357, 1, NULL, NULL, 0, 60); }); k_binary(KOP_CONCAT, _t348, _t349, 60); }) : ({ Value _t358 = ({ Value _t359 = ({ Value _t361 = v_k_311; Value _t362 = k_string_n("function", 8); k_binary(KOP_EQ, _t361, _t362, 60); }); int _t360 = k_need_bool(_t359, "or", 60); (_t360 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t363 = v_k_311; Value _t364 = k_string_n("builtin", 7); k_binary(KOP_EQ, _t363, _t364, 60); }), "or", 60))); }); if (_t358.kind != K_BOOL) k_error(60, "if condition must be true or false"); (_t358.i ? ({ Value _t365 = ({ Value _t367 = k_string_n("<function ", 10); Value _t368 = ({ Value _t369 = v_v_305; Value _t370 = k_string_n("name", 4); k_index(_t369, _t370, 0, 60); }); k_binary(KOP_CONCAT, _t367, _t368, 60); }); Value _t366 = k_string_n(">", 1); k_binary(KOP_CONCAT, _t365, _t366, 60); }) : ({ Value _t371 = ({ Value _t372 = v_k_311; Value _t373 = k_string_n("duration", 8); k_binary(KOP_EQ, _t372, _t373, 60); }); if (_t371.kind != K_BOOL) k_error(60, "if condition must be true or false"); (_t371.i ? ({ Value _t374 = ({ Value _t376 = g_b_m1_text; Value _t377 = ({ Value _t378 = v_v_305; Value _t379 = k_string_n("seconds", 7); k_index(_t378, _t379, 0, 60); }); Value _t380[] = {_t377}; k_apply(_t376, _t380, 1, NULL, NULL, 0, 60); }); Value _t375 = k_string_n("s", 1); k_binary(KOP_CONCAT, _t374, _t375, 60); }) : ({ Value _t381 = g_b_m1_text; Value _t382 = v_v_305; Value _t383[] = {_t382}; k_tailcall(_t381, _t383, 1, NULL, NULL, 0, 60); })); })); })); })); })); })); })); }); });
    }
    _next32: ;
    k_no_match("show_value", args, 1, 58);
    return k_nap();
}

static Value fn_m1_show_quoted(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_v_383 = k_nap();
        Value _t385 = args[0];
        v_v_383 = _t385;
        return ({ Value _t386 = ({ Value _t387 = ({ Value _t389 = k_bound(g_m1_kind_of, "kind_of", 62); Value _t390 = v_v_383; Value _t391[] = {_t390}; k_apply(_t389, _t391, 1, NULL, NULL, 0, 62); }); Value _t388 = k_string_n("string", 6); k_binary(KOP_EQ, _t387, _t388, 62); }); if (_t386.kind != K_BOOL) k_error(62, "if condition must be true or false"); (_t386.i ? ({ Value _t392 = ({ Value _t394 = k_string_n("\"", 1); Value _t395 = v_v_383; k_binary(KOP_CONCAT, _t394, _t395, 62); }); Value _t393 = k_string_n("\"", 1); k_binary(KOP_CONCAT, _t392, _t393, 62); }) : ({ Value _t396 = k_bound(g_m1_show_value, "show_value", 62); Value _t397 = v_v_383; Value _t398[] = {_t397}; k_tailcall(_t396, _t398, 1, NULL, NULL, 0, 62); })); });
    }
    _next33: ;
    k_no_match("show_quoted", args, 1, 62);
    return k_nap();
}

static Value fn_lambda_1(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_k_403 = k_nap();
        Value _t405 = args[0];
        v_k_403 = _t405;
        return ({ Value _t406 = ({ Value _t408 = ({ Value _t410 = k_string_n("\"", 1); Value _t411 = v_k_403; k_binary(KOP_CONCAT, _t410, _t411, 65); }); Value _t409 = k_string_n("\" ", 2); k_binary(KOP_CONCAT, _t408, _t409, 65); }); Value _t407 = ({ Value _t412 = k_bound(g_m1_show_quoted, "show_quoted", 65); Value _t413 = ({ Value _t414 = captured[0]; Value _t415 = v_k_403; k_index(_t414, _t415, 0, 65); }); Value _t416[] = {_t413}; k_apply(_t412, _t416, 1, NULL, NULL, 0, 65); }); k_binary(KOP_CONCAT, _t406, _t407, 65); });
    }
    _next35: ;
    k_no_match("<lambda>", args, 1, 65);
    return k_nap();
}

static Value fn_m1_show_dict(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_d_398 = k_nap();
        Value _t400 = args[0];
        v_d_398 = _t400;
        return ({ Value _t401 = ({ Value _t402 = k_bound(g_m0_map, "map", 65); Value _t403 = k_make_func(fn_lambda_1, k_capture(1, v_d_398), 1, "<lambda>", 1, fn_lambda_1_params, NULL, NULL, NULL, 0, NULL, 0); Value _t417 = ({ Value _t418 = g_b_m1_keys; Value _t419 = v_d_398; Value _t420[] = {_t419}; k_apply(_t418, _t420, 1, NULL, NULL, 0, 65); }); Value _t421[] = {_t403, _t417}; k_apply(_t402, _t421, 2, NULL, NULL, 0, 65); }); Value v_parts_421 = k_nap(); Value _t423 = _t401; v_parts_421 = _t423; ({ Value _t424 = ({ Value _t426 = k_string_n("{", 1); Value _t427 = ({ Value _t428 = g_b_m1_join; Value _t429 = k_string_n(" ", 1); Value _t430 = v_parts_421; Value _t431[] = {_t429, _t430}; k_apply(_t428, _t431, 2, NULL, NULL, 0, 66); }); k_binary(KOP_CONCAT, _t426, _t427, 66); }); Value _t425 = k_string_n("}", 1); k_binary(KOP_CONCAT, _t424, _t425, 66); }); });
    }
    _next34: ;
    k_no_match("show_dict", args, 1, 64);
    return k_nap();
}

static Value fn_m1_strict_eq(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_a_431 = k_nap();
        Value v_b_432 = k_nap();
        Value _t434 = args[0];
        v_a_431 = _t434;
        Value _t435 = args[1];
        v_b_432 = _t435;
        return ({ Value _t436 = ({ Value _t437 = k_bound(g_m1_kind_of, "kind_of", 69); Value _t438 = v_a_431; Value _t439[] = {_t438}; k_apply(_t437, _t439, 1, NULL, NULL, 0, 69); }); Value v_ka_439 = k_nap(); Value _t441 = _t436; v_ka_439 = _t441; Value _t442 = ({ Value _t443 = k_bound(g_m1_kind_of, "kind_of", 70); Value _t444 = v_b_432; Value _t445[] = {_t444}; k_apply(_t443, _t445, 1, NULL, NULL, 0, 70); }); Value v_kb_445 = k_nap(); Value _t447 = _t442; v_kb_445 = _t447; ({ Value _t448 = ({ Value _t449 = ({ Value _t450 = v_ka_439; Value _t451 = v_kb_445; k_binary(KOP_EQ, _t450, _t451, 71); }); k_bool(!k_need_bool(_t449, "not", 71)); }); if (_t448.kind != K_BOOL) k_error(71, "if condition must be true or false"); (_t448.i ? k_bool(0) : ({ Value _t452 = ({ Value _t453 = v_ka_439; Value _t454 = k_string_n("list", 4); k_binary(KOP_EQ, _t453, _t454, 71); }); if (_t452.kind != K_BOOL) k_error(71, "if condition must be true or false"); (_t452.i ? ({ Value _t455 = k_bound(g_m1_list_eq, "list_eq", 71); Value _t456 = v_a_431; Value _t457 = v_b_432; Value _t458[] = {_t456, _t457}; k_tailcall(_t455, _t458, 2, NULL, NULL, 0, 71); }) : ({ Value _t459 = ({ Value _t460 = v_ka_439; Value _t461 = k_string_n("dict", 4); k_binary(KOP_EQ, _t460, _t461, 71); }); if (_t459.kind != K_BOOL) k_error(71, "if condition must be true or false"); (_t459.i ? ({ Value _t462 = k_bound(g_m1_dict_eq, "dict_eq", 71); Value _t463 = v_a_431; Value _t464 = v_b_432; Value _t465[] = {_t463, _t464}; k_tailcall(_t462, _t465, 2, NULL, NULL, 0, 71); }) : ({ Value _t466 = ({ Value _t467 = ({ Value _t469 = v_ka_439; Value _t470 = k_string_n("ok", 2); k_binary(KOP_EQ, _t469, _t470, 71); }); int _t468 = k_need_bool(_t467, "or", 71); (_t468 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t471 = v_ka_439; Value _t472 = k_string_n("err", 3); k_binary(KOP_EQ, _t471, _t472, 71); }), "or", 71))); }); if (_t466.kind != K_BOOL) k_error(71, "if condition must be true or false"); (_t466.i ? ({ Value _t473 = k_bound(g_m1_strict_eq, "strict_eq", 71); Value _t474 = ({ Value _t475 = k_bound(g_m1_tagged_value, "tagged_value", 71); Value _t476 = v_a_431; Value _t477[] = {_t476}; k_apply(_t475, _t477, 1, NULL, NULL, 0, 71); }); Value _t478 = ({ Value _t479 = k_bound(g_m1_tagged_value, "tagged_value", 71); Value _t480 = v_b_432; Value _t481[] = {_t480}; k_apply(_t479, _t481, 1, NULL, NULL, 0, 71); }); Value _t482[] = {_t474, _t478}; k_tailcall(_t473, _t482, 2, NULL, NULL, 0, 71); }) : ({ Value _t483 = ({ Value _t484 = v_ka_439; Value _t485 = k_string_n("nap", 3); k_binary(KOP_EQ, _t484, _t485, 71); }); if (_t483.kind != K_BOOL) k_error(71, "if condition must be true or false"); (_t483.i ? k_bool(1) : ({ Value _t486 = v_a_431; Value _t487 = v_b_432; k_binary(KOP_EQ, _t486, _t487, 71); })); })); })); })); })); }); });
    }
    _next36: ;
    k_no_match("strict_eq", args, 2, 68);
    return k_nap();
}

static Value fn_lambda_2(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pair_503 = k_nap();
        Value _t505 = args[0];
        v_pair_503 = _t505;
        return ({ Value _t506 = k_bound(g_m1_strict_eq, "strict_eq", 73); Value _t507 = ({ Value _t508 = v_pair_503; Value _t509 = k_int(0LL); k_index(_t508, _t509, 0, 73); }); Value _t510 = ({ Value _t511 = v_pair_503; Value _t512 = k_int(1LL); k_index(_t511, _t512, 0, 73); }); Value _t513[] = {_t507, _t510}; k_tailcall(_t506, _t513, 2, NULL, NULL, 0, 73); });
    }
    _next38: ;
    k_no_match("<lambda>", args, 1, 73);
    return k_nap();
}

static Value fn_m1_list_eq(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_a_487 = k_nap();
        Value v_b_488 = k_nap();
        Value _t490 = args[0];
        v_a_487 = _t490;
        Value _t491 = args[1];
        v_b_488 = _t491;
        return ({ Value _t492 = ({ Value _t494 = ({ Value _t496 = g_b_m1_len; Value _t497 = v_a_487; Value _t498[] = {_t497}; k_apply(_t496, _t498, 1, NULL, NULL, 0, 73); }); Value _t495 = ({ Value _t499 = g_b_m1_len; Value _t500 = v_b_488; Value _t501[] = {_t500}; k_apply(_t499, _t501, 1, NULL, NULL, 0, 73); }); k_binary(KOP_EQ, _t494, _t495, 73); }); int _t493 = k_need_bool(_t492, "and", 73); (_t493 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t502 = k_bound(g_m0_all, "all", 73); Value _t503 = k_make_func(fn_lambda_2, k_capture(0), 0, "<lambda>", 1, fn_lambda_2_params, NULL, NULL, NULL, 0, NULL, 0); Value _t514 = ({ Value _t515 = k_bound(g_m1_zip_pairs, "zip_pairs", 73); Value _t516 = v_a_487; Value _t517 = v_b_488; Value _t518[] = {_t516, _t517}; k_apply(_t515, _t518, 2, NULL, NULL, 0, 73); }); Value _t519[] = {_t503, _t514}; k_apply(_t502, _t519, 2, NULL, NULL, 0, 73); }), "and", 73))); });
    }
    _next37: ;
    k_no_match("list_eq", args, 2, 73);
    return k_nap();
}

static Value fn_m1_zip_pairs(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_a_519 = k_nap();
        Value v_b_520 = k_nap();
        Value _t522 = args[0];
        v_a_519 = _t522;
        Value _t523 = args[1];
        v_b_520 = _t523;
        return ({  ({ Value _t524 = ({ Value _t525 = ({ Value _t527 = v_a_519; Value _t528 = ({ Value _t529[] = {k_nap()}; k_list_from(_t529, 0); }); k_binary(KOP_EQ, _t527, _t528, 76); }); int _t526 = k_need_bool(_t525, "or", 76); (_t526 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t530 = v_b_520; Value _t531 = ({ Value _t532[] = {k_nap()}; k_list_from(_t532, 0); }); k_binary(KOP_EQ, _t530, _t531, 76); }), "or", 76))); }); if (_t524.kind != K_BOOL) k_error(76, "if condition must be true or false"); (_t524.i ? ({ Value _t533[] = {k_nap()}; k_list_from(_t533, 0); }) : ({ Value _t534 = ({ Value _t536 = ({ Value _t537 = ({ Value _t539 = ({ Value _t540 = v_a_519; Value _t541 = k_int(0LL); k_index(_t540, _t541, 0, 76); }); Value _t542[] = {_t539}; k_list_from(_t542, 1); }); Value _t538 = ({ Value _t543 = ({ Value _t544 = v_b_520; Value _t545 = k_int(0LL); k_index(_t544, _t545, 0, 76); }); Value _t546[] = {_t543}; k_list_from(_t546, 1); }); k_binary(KOP_CONCAT, _t537, _t538, 76); }); Value _t547[] = {_t536}; k_list_from(_t547, 1); }); Value _t535 = ({ Value _t548 = k_bound(g_m1_zip_pairs, "zip_pairs", 76); Value _t549 = ({ Value _t550 = g_b_m1_slice; Value _t551 = v_a_519; Value _t552 = k_int(1LL); Value _t553 = ({ Value _t554 = g_b_m1_len; Value _t555 = v_a_519; Value _t556[] = {_t555}; k_apply(_t554, _t556, 1, NULL, NULL, 0, 76); }); Value _t557[] = {_t551, _t552, _t553}; k_apply(_t550, _t557, 3, NULL, NULL, 0, 76); }); Value _t558 = ({ Value _t559 = g_b_m1_slice; Value _t560 = v_b_520; Value _t561 = k_int(1LL); Value _t562 = ({ Value _t563 = g_b_m1_len; Value _t564 = v_b_520; Value _t565[] = {_t564}; k_apply(_t563, _t565, 1, NULL, NULL, 0, 76); }); Value _t566[] = {_t560, _t561, _t562}; k_apply(_t559, _t566, 3, NULL, NULL, 0, 76); }); Value _t567[] = {_t549, _t558}; k_apply(_t548, _t567, 2, NULL, NULL, 0, 76); }); k_binary(KOP_CONCAT, _t534, _t535, 76); })); }); });
    }
    _next39: ;
    k_no_match("zip_pairs", args, 2, 75);
    return k_nap();
}

static Value fn_lambda_3(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_k_589 = k_nap();
        Value _t591 = args[0];
        v_k_589 = _t591;
        return ({ Value _t592 = ({ Value _t594 = g_b_m1_has; Value _t595 = captured[0]; Value _t596 = v_k_589; Value _t597[] = {_t595, _t596}; k_apply(_t594, _t597, 2, NULL, NULL, 0, 78); }); int _t593 = k_need_bool(_t592, "and", 78); (_t593 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t598 = k_bound(g_m1_strict_eq, "strict_eq", 78); Value _t599 = ({ Value _t600 = captured[1]; Value _t601 = v_k_589; k_index(_t600, _t601, 0, 78); }); Value _t602 = ({ Value _t603 = captured[0]; Value _t604 = v_k_589; k_index(_t603, _t604, 0, 78); }); Value _t605[] = {_t599, _t602}; k_apply(_t598, _t605, 2, NULL, NULL, 0, 78); }), "and", 78))); });
    }
    _next41: ;
    k_no_match("<lambda>", args, 1, 78);
    return k_nap();
}

static Value fn_m1_dict_eq(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_a_567 = k_nap();
        Value v_b_568 = k_nap();
        Value _t570 = args[0];
        v_a_567 = _t570;
        Value _t571 = args[1];
        v_b_568 = _t571;
        return ({ Value _t572 = ({ Value _t574 = ({ Value _t576 = g_b_m1_len; Value _t577 = ({ Value _t578 = g_b_m1_keys; Value _t579 = v_a_567; Value _t580[] = {_t579}; k_apply(_t578, _t580, 1, NULL, NULL, 0, 78); }); Value _t581[] = {_t577}; k_apply(_t576, _t581, 1, NULL, NULL, 0, 78); }); Value _t575 = ({ Value _t582 = g_b_m1_len; Value _t583 = ({ Value _t584 = g_b_m1_keys; Value _t585 = v_b_568; Value _t586[] = {_t585}; k_apply(_t584, _t586, 1, NULL, NULL, 0, 78); }); Value _t587[] = {_t583}; k_apply(_t582, _t587, 1, NULL, NULL, 0, 78); }); k_binary(KOP_EQ, _t574, _t575, 78); }); int _t573 = k_need_bool(_t572, "and", 78); (_t573 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t588 = k_bound(g_m0_all, "all", 78); Value _t589 = k_make_func(fn_lambda_3, k_capture(2, v_b_568, v_a_567), 2, "<lambda>", 1, fn_lambda_3_params, NULL, NULL, NULL, 0, NULL, 0); Value _t606 = ({ Value _t607 = g_b_m1_keys; Value _t608 = v_a_567; Value _t609[] = {_t608}; k_apply(_t607, _t609, 1, NULL, NULL, 0, 78); }); Value _t610[] = {_t589, _t606}; k_apply(_t588, _t610, 2, NULL, NULL, 0, 78); }), "and", 78))); });
    }
    _next40: ;
    k_no_match("dict_eq", args, 2, 78);
    return k_nap();
}

static Value fn_m1_is_digit(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_c_610 = k_nap();
        Value _t612 = args[0];
        v_c_610 = _t612;
        return ({ Value _t613 = ({ Value _t615 = v_c_610; Value _t616 = k_string_n("0", 1); k_binary(KOP_GE, _t615, _t616, 81); }); int _t614 = k_need_bool(_t613, "and", 81); (_t614 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t617 = v_c_610; Value _t618 = k_string_n("9", 1); k_binary(KOP_LE, _t617, _t618, 81); }), "and", 81))); });
    }
    _next42: ;
    k_no_match("is_digit", args, 1, 81);
    return k_nap();
}

static Value fn_m1_is_alpha(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_c_618 = k_nap();
        Value _t620 = args[0];
        v_c_618 = _t620;
        return ({ Value _t621 = ({ Value _t623 = ({ Value _t625 = ({ Value _t627 = v_c_618; Value _t628 = k_string_n("a", 1); k_binary(KOP_GE, _t627, _t628, 83); }); int _t626 = k_need_bool(_t625, "and", 83); (_t626 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t629 = v_c_618; Value _t630 = k_string_n("z", 1); k_binary(KOP_LE, _t629, _t630, 83); }), "and", 83))); }); int _t624 = k_need_bool(_t623, "or", 83); (_t624 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t631 = ({ Value _t633 = v_c_618; Value _t634 = k_string_n("A", 1); k_binary(KOP_GE, _t633, _t634, 83); }); int _t632 = k_need_bool(_t631, "and", 83); (_t632 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t635 = v_c_618; Value _t636 = k_string_n("Z", 1); k_binary(KOP_LE, _t635, _t636, 83); }), "and", 83))); }), "or", 83))); }); int _t622 = k_need_bool(_t621, "or", 83); (_t622 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t637 = v_c_618; Value _t638 = k_string_n("_", 1); k_binary(KOP_EQ, _t637, _t638, 83); }), "or", 83))); });
    }
    _next43: ;
    k_no_match("is_alpha", args, 1, 83);
    return k_nap();
}

static Value fn_m1_is_ident_char(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_c_638 = k_nap();
        Value _t640 = args[0];
        v_c_638 = _t640;
        return ({ Value _t641 = ({ Value _t643 = k_bound(g_m1_is_alpha, "is_alpha", 85); Value _t644 = v_c_638; Value _t645[] = {_t644}; k_apply(_t643, _t645, 1, NULL, NULL, 0, 85); }); int _t642 = k_need_bool(_t641, "or", 85); (_t642 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t646 = k_bound(g_m1_is_digit, "is_digit", 85); Value _t647 = v_c_638; Value _t648[] = {_t647}; k_apply(_t646, _t648, 1, NULL, NULL, 0, 85); }), "or", 85))); });
    }
    _next44: ;
    k_no_match("is_ident_char", args, 1, 85);
    return k_nap();
}

static Value fn_m1_is_space(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_c_648 = k_nap();
        Value _t650 = args[0];
        v_c_648 = _t650;
        return ({ Value _t651 = ({ Value _t653 = ({ Value _t655 = v_c_648; Value _t656 = k_string_n(" ", 1); k_binary(KOP_EQ, _t655, _t656, 87); }); int _t654 = k_need_bool(_t653, "or", 87); (_t654 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t657 = v_c_648; Value _t658 = k_string_n("\t", 1); k_binary(KOP_EQ, _t657, _t658, 87); }), "or", 87))); }); int _t652 = k_need_bool(_t651, "or", 87); (_t652 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t659 = v_c_648; Value _t660 = k_string_n("\r", 1); k_binary(KOP_EQ, _t659, _t660, 87); }), "or", 87))); });
    }
    _next45: ;
    k_no_match("is_space", args, 1, 87);
    return k_nap();
}

static Value fn_m1_starts_at(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_660 = k_nap();
        Value v_i_661 = k_nap();
        Value v_text_662 = k_nap();
        Value _t664 = args[0];
        v_src_660 = _t664;
        Value _t665 = args[1];
        v_i_661 = _t665;
        Value _t666 = args[2];
        v_text_662 = _t666;
        return ({ Value _t667 = ({ Value _t669 = g_b_m1_slice; Value _t670 = v_src_660; Value _t671 = v_i_661; Value _t672 = ({ Value _t673 = v_i_661; Value _t674 = ({ Value _t675 = g_b_m1_len; Value _t676 = v_text_662; Value _t677[] = {_t676}; k_apply(_t675, _t677, 1, NULL, NULL, 0, 89); }); k_binary(KOP_ADD, _t673, _t674, 89); }); Value _t678[] = {_t670, _t671, _t672}; k_apply(_t669, _t678, 3, NULL, NULL, 0, 89); }); Value _t668 = v_text_662; k_binary(KOP_EQ, _t667, _t668, 89); });
    }
    _next46: ;
    k_no_match("starts_at", args, 3, 89);
    return k_nap();
}

static Value fn_m1_char_in(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_c_678 = k_nap();
        Value v_s_679 = k_nap();
        Value _t681 = args[0];
        v_c_678 = _t681;
        Value _t682 = args[1];
        v_s_679 = _t682;
        return ({ Value _t683 = g_b_m1_contains; Value _t684 = v_s_679; Value _t685 = v_c_678; Value _t686[] = {_t684, _t685}; k_tailcall(_t683, _t686, 2, NULL, NULL, 0, 91); });
    }
    _next47: ;
    k_no_match("char_in", args, 2, 91);
    return k_nap();
}

static Value fn_m1_lex_all(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_686 = k_nap();
        Value _t688 = args[0];
        v_src_686 = _t688;
        return ({ Value _t689 = k_bound(g_m1_lex_loop, "lex_loop", 93); Value _t690 = v_src_686; Value _t691 = k_int(0LL); Value _t692 = k_int(1LL); Value _t693 = ({ Value _t694[] = {k_nap()}; k_list_from(_t694, 0); }); Value _t695[] = {_t690, _t691, _t692, _t693}; k_tailcall(_t689, _t695, 4, NULL, NULL, 0, 93); });
    }
    _next48: ;
    k_no_match("lex_all", args, 1, 93);
    return k_nap();
}

static Value fn_m1_lex_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_695 = k_nap();
        Value v_i_696 = k_nap();
        Value v_line_697 = k_nap();
        Value v_acc_698 = k_nap();
        Value _t700 = args[0];
        v_src_695 = _t700;
        Value _t701 = args[1];
        v_i_696 = _t701;
        Value _t702 = args[2];
        v_line_697 = _t702;
        Value _t703 = args[3];
        v_acc_698 = _t703;
        return ({  ({ Value _t704 = ({ Value _t705 = v_i_696; Value _t706 = ({ Value _t707 = g_b_m1_len; Value _t708 = v_src_695; Value _t709[] = {_t708}; k_apply(_t707, _t709, 1, NULL, NULL, 0, 96); }); k_binary(KOP_GE, _t705, _t706, 96); }); if (_t704.kind != K_BOOL) k_error(96, "if condition must be true or false"); (_t704.i ? ({ Value _t710 = k_bound(g_m1_finish_lex, "finish_lex", 96); Value _t711 = v_src_695; Value _t712 = v_i_696; Value _t713 = v_line_697; Value _t714 = v_acc_698; Value _t715[] = {_t711, _t712, _t713, _t714}; k_tailcall(_t710, _t715, 4, NULL, NULL, 0, 96); }) : ({ Value _t716 = k_bound(g_m1_lex_more, "lex_more", 96); Value _t717 = v_src_695; Value _t718 = v_i_696; Value _t719 = v_line_697; Value _t720 = v_acc_698; Value _t721[] = {_t717, _t718, _t719, _t720}; k_tailcall(_t716, _t721, 4, NULL, NULL, 0, 96); })); }); });
    }
    _next49: ;
    k_no_match("lex_loop", args, 4, 95);
    return k_nap();
}

static Value fn_m1_finish_lex(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_721 = k_nap();
        Value v_i_722 = k_nap();
        Value v_line_723 = k_nap();
        Value v_acc_724 = k_nap();
        Value _t726 = args[0];
        v_src_721 = _t726;
        Value _t727 = args[1];
        v_i_722 = _t727;
        Value _t728 = args[2];
        v_line_723 = _t728;
        Value _t729 = args[3];
        v_acc_724 = _t729;
        return ({ (void)(({ Value _t730 = g_b_m1_push; Value _t731 = v_acc_724; Value _t732 = ({ Value _t733 = k_bound(g_m1_make_tok, "make_tok", 99); Value _t734 = k_string_n("eof", 3); Value _t735 = k_bound(g_m1_nap_value, "nap_value", 99); Value _t736 = v_line_723; Value _t737 = v_i_722; Value _t738 = v_i_722; Value _t739[] = {_t734, _t735, _t736, _t737, _t738}; k_apply(_t733, _t739, 5, NULL, NULL, 0, 99); }); Value _t740[] = {_t731, _t732}; k_apply(_t730, _t740, 2, NULL, NULL, 0, 99); })); v_acc_724; });
    }
    _next50: ;
    k_no_match("finish_lex", args, 4, 98);
    return k_nap();
}

static Value fn_m1_lex_more(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_740 = k_nap();
        Value v_i_741 = k_nap();
        Value v_line_742 = k_nap();
        Value v_acc_743 = k_nap();
        Value _t745 = args[0];
        v_src_740 = _t745;
        Value _t746 = args[1];
        v_i_741 = _t746;
        Value _t747 = args[2];
        v_line_742 = _t747;
        Value _t748 = args[3];
        v_acc_743 = _t748;
        return ({ Value _t749 = ({ Value _t750 = k_bound(g_m1_lex_step, "lex_step", 103); Value _t751 = v_src_740; Value _t752 = v_i_741; Value _t753 = v_line_742; Value _t754 = v_acc_743; Value _t755[] = {_t751, _t752, _t753, _t754}; k_apply(_t750, _t755, 4, NULL, NULL, 0, 103); }); Value v_state_755 = k_nap(); Value _t757 = _t749; v_state_755 = _t757; ({ Value _t758 = k_bound(g_m1_lex_loop, "lex_loop", 104); Value _t759 = v_src_740; Value _t760 = ({ Value _t761 = v_state_755; Value _t762 = k_int(0LL); k_index(_t761, _t762, 0, 104); }); Value _t763 = ({ Value _t764 = v_state_755; Value _t765 = k_int(1LL); k_index(_t764, _t765, 0, 104); }); Value _t766 = v_acc_743; Value _t767[] = {_t759, _t760, _t763, _t766}; k_tailcall(_t758, _t767, 4, NULL, NULL, 0, 104); }); });
    }
    _next51: ;
    k_no_match("lex_more", args, 4, 102);
    return k_nap();
}

static Value fn_m1_lex_step(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_767 = k_nap();
        Value v_i_768 = k_nap();
        Value v_line_769 = k_nap();
        Value v_acc_770 = k_nap();
        Value _t772 = args[0];
        v_src_767 = _t772;
        Value _t773 = args[1];
        v_i_768 = _t773;
        Value _t774 = args[2];
        v_line_769 = _t774;
        Value _t775 = args[3];
        v_acc_770 = _t775;
        return ({  ({ Value _t776 = ({ Value _t777 = v_i_768; Value _t778 = ({ Value _t779 = g_b_m1_len; Value _t780 = v_src_767; Value _t781[] = {_t780}; k_apply(_t779, _t781, 1, NULL, NULL, 0, 107); }); k_binary(KOP_GE, _t777, _t778, 107); }); if (_t776.kind != K_BOOL) k_error(107, "if condition must be true or false"); (_t776.i ? ({ Value _t782 = k_bound(g_m1_lex_eof, "lex_eof", 107); Value _t783 = v_src_767; Value _t784 = v_i_768; Value _t785 = v_line_769; Value _t786 = v_acc_770; Value _t787[] = {_t783, _t784, _t785, _t786}; k_tailcall(_t782, _t787, 4, NULL, NULL, 0, 107); }) : ({ Value _t788 = k_bound(g_m1_lex_dispatch, "lex_dispatch", 107); Value _t789 = v_src_767; Value _t790 = v_i_768; Value _t791 = v_line_769; Value _t792 = v_acc_770; Value _t793 = ({ Value _t794 = v_src_767; Value _t795 = v_i_768; k_index(_t794, _t795, 0, 107); }); Value _t796[] = {_t789, _t790, _t791, _t792, _t793}; k_tailcall(_t788, _t796, 5, NULL, NULL, 0, 107); })); }); });
    }
    _next52: ;
    k_no_match("lex_step", args, 4, 106);
    return k_nap();
}

static Value fn_m1_lex_eof(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_796 = k_nap();
        Value v_i_797 = k_nap();
        Value v_line_798 = k_nap();
        Value v_acc_799 = k_nap();
        Value _t801 = args[0];
        v_src_796 = _t801;
        Value _t802 = args[1];
        v_i_797 = _t802;
        Value _t803 = args[2];
        v_line_798 = _t803;
        Value _t804 = args[3];
        v_acc_799 = _t804;
        return ({ (void)(({ Value _t805 = g_b_m1_push; Value _t806 = v_acc_799; Value _t807 = ({ Value _t808 = k_bound(g_m1_make_tok, "make_tok", 110); Value _t809 = k_string_n("eof", 3); Value _t810 = k_bound(g_m1_nap_value, "nap_value", 110); Value _t811 = v_line_798; Value _t812 = v_i_797; Value _t813 = v_i_797; Value _t814[] = {_t809, _t810, _t811, _t812, _t813}; k_apply(_t808, _t814, 5, NULL, NULL, 0, 110); }); Value _t815[] = {_t806, _t807}; k_apply(_t805, _t815, 2, NULL, NULL, 0, 110); })); ({ Value _t816 = ({ Value _t818 = v_i_797; Value _t819[] = {_t818}; k_list_from(_t819, 1); }); Value _t817 = ({ Value _t820 = v_line_798; Value _t821[] = {_t820}; k_list_from(_t821, 1); }); k_binary(KOP_CONCAT, _t816, _t817, 111); }); });
    }
    _next53: ;
    k_no_match("lex_eof", args, 4, 109);
    return k_nap();
}

static Value fn_m1_lex_dispatch(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_821 = k_nap();
        Value v_i_822 = k_nap();
        Value v_line_823 = k_nap();
        Value v_acc_824 = k_nap();
        Value v_c_825 = k_nap();
        Value _t827 = args[0];
        v_src_821 = _t827;
        Value _t828 = args[1];
        v_i_822 = _t828;
        Value _t829 = args[2];
        v_line_823 = _t829;
        Value _t830 = args[3];
        v_acc_824 = _t830;
        Value _t831 = args[4];
        v_c_825 = _t831;
        return ({  ({ Value _t832 = ({ Value _t833 = v_c_825; Value _t834 = k_string_n("\n", 1); k_binary(KOP_EQ, _t833, _t834, 114); }); if (_t832.kind != K_BOOL) k_error(114, "if condition must be true or false"); (_t832.i ? ({ Value _t835 = ({ Value _t837 = ({ Value _t838 = v_i_822; Value _t839 = k_int(1LL); k_binary(KOP_ADD, _t838, _t839, 114); }); Value _t840[] = {_t837}; k_list_from(_t840, 1); }); Value _t836 = ({ Value _t841 = ({ Value _t842 = v_line_823; Value _t843 = k_int(1LL); k_binary(KOP_ADD, _t842, _t843, 114); }); Value _t844[] = {_t841}; k_list_from(_t844, 1); }); k_binary(KOP_CONCAT, _t835, _t836, 114); }) : ({ Value _t845 = ({ Value _t846 = k_bound(g_m1_is_space, "is_space", 114); Value _t847 = v_c_825; Value _t848[] = {_t847}; k_apply(_t846, _t848, 1, NULL, NULL, 0, 114); }); if (_t845.kind != K_BOOL) k_error(114, "if condition must be true or false"); (_t845.i ? ({ Value _t849 = ({ Value _t851 = ({ Value _t852 = v_i_822; Value _t853 = k_int(1LL); k_binary(KOP_ADD, _t852, _t853, 114); }); Value _t854[] = {_t851}; k_list_from(_t854, 1); }); Value _t850 = ({ Value _t855 = v_line_823; Value _t856[] = {_t855}; k_list_from(_t856, 1); }); k_binary(KOP_CONCAT, _t849, _t850, 114); }) : ({ Value _t857 = ({ Value _t858 = v_c_825; Value _t859 = k_string_n("#", 1); k_binary(KOP_EQ, _t858, _t859, 114); }); if (_t857.kind != K_BOOL) k_error(114, "if condition must be true or false"); (_t857.i ? ({ Value _t860 = k_bound(g_m1_skip_comment, "skip_comment", 114); Value _t861 = v_src_821; Value _t862 = v_i_822; Value _t863 = v_line_823; Value _t864[] = {_t861, _t862, _t863}; k_tailcall(_t860, _t864, 3, NULL, NULL, 0, 114); }) : ({ Value _t865 = ({ Value _t866 = v_c_825; Value _t867 = k_string_n("\"", 1); k_binary(KOP_EQ, _t866, _t867, 114); }); if (_t865.kind != K_BOOL) k_error(114, "if condition must be true or false"); (_t865.i ? ({ Value _t868 = k_bound(g_m1_lex_string, "lex_string", 114); Value _t869 = v_src_821; Value _t870 = v_i_822; Value _t871 = v_line_823; Value _t872 = v_acc_824; Value _t873[] = {_t869, _t870, _t871, _t872}; k_tailcall(_t868, _t873, 4, NULL, NULL, 0, 114); }) : ({ Value _t874 = ({ Value _t875 = k_bound(g_m1_is_digit, "is_digit", 114); Value _t876 = v_c_825; Value _t877[] = {_t876}; k_apply(_t875, _t877, 1, NULL, NULL, 0, 114); }); if (_t874.kind != K_BOOL) k_error(114, "if condition must be true or false"); (_t874.i ? ({ Value _t878 = k_bound(g_m1_lex_number, "lex_number", 114); Value _t879 = v_src_821; Value _t880 = v_i_822; Value _t881 = v_line_823; Value _t882 = v_acc_824; Value _t883[] = {_t879, _t880, _t881, _t882}; k_tailcall(_t878, _t883, 4, NULL, NULL, 0, 114); }) : ({ Value _t884 = ({ Value _t885 = k_bound(g_m1_is_alpha, "is_alpha", 114); Value _t886 = v_c_825; Value _t887[] = {_t886}; k_apply(_t885, _t887, 1, NULL, NULL, 0, 114); }); if (_t884.kind != K_BOOL) k_error(114, "if condition must be true or false"); (_t884.i ? ({ Value _t888 = k_bound(g_m1_lex_ident, "lex_ident", 114); Value _t889 = v_src_821; Value _t890 = v_i_822; Value _t891 = v_line_823; Value _t892 = v_acc_824; Value _t893[] = {_t889, _t890, _t891, _t892}; k_tailcall(_t888, _t893, 4, NULL, NULL, 0, 114); }) : ({ Value _t894 = k_bound(g_m1_lex_symbol, "lex_symbol", 114); Value _t895 = v_src_821; Value _t896 = v_i_822; Value _t897 = v_line_823; Value _t898 = v_acc_824; Value _t899[] = {_t895, _t896, _t897, _t898}; k_tailcall(_t894, _t899, 4, NULL, NULL, 0, 114); })); })); })); })); })); })); }); });
    }
    _next54: ;
    k_no_match("lex_dispatch", args, 5, 113);
    return k_nap();
}

static Value fn_m1_skip_comment(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_899 = k_nap();
        Value v_i_900 = k_nap();
        Value v_line_901 = k_nap();
        Value _t903 = args[0];
        v_src_899 = _t903;
        Value _t904 = args[1];
        v_i_900 = _t904;
        Value _t905 = args[2];
        v_line_901 = _t905;
        return ({  ({ Value _t906 = ({ Value _t907 = ({ Value _t909 = v_i_900; Value _t910 = ({ Value _t911 = g_b_m1_len; Value _t912 = v_src_899; Value _t913[] = {_t912}; k_apply(_t911, _t913, 1, NULL, NULL, 0, 117); }); k_binary(KOP_GE, _t909, _t910, 117); }); int _t908 = k_need_bool(_t907, "or", 117); (_t908 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t914 = ({ Value _t916 = v_src_899; Value _t917 = v_i_900; k_index(_t916, _t917, 0, 117); }); Value _t915 = k_string_n("\n", 1); k_binary(KOP_EQ, _t914, _t915, 117); }), "or", 117))); }); if (_t906.kind != K_BOOL) k_error(117, "if condition must be true or false"); (_t906.i ? ({ Value _t918 = ({ Value _t920 = v_i_900; Value _t921[] = {_t920}; k_list_from(_t921, 1); }); Value _t919 = ({ Value _t922 = v_line_901; Value _t923[] = {_t922}; k_list_from(_t923, 1); }); k_binary(KOP_CONCAT, _t918, _t919, 117); }) : ({ Value _t924 = k_bound(g_m1_skip_comment, "skip_comment", 117); Value _t925 = v_src_899; Value _t926 = ({ Value _t927 = v_i_900; Value _t928 = k_int(1LL); k_binary(KOP_ADD, _t927, _t928, 117); }); Value _t929 = v_line_901; Value _t930[] = {_t925, _t926, _t929}; k_tailcall(_t924, _t930, 3, NULL, NULL, 0, 117); })); }); });
    }
    _next55: ;
    k_no_match("skip_comment", args, 3, 116);
    return k_nap();
}

static Value fn_m1_scan_ident(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_930 = k_nap();
        Value v_i_931 = k_nap();
        Value _t933 = args[0];
        v_src_930 = _t933;
        Value _t934 = args[1];
        v_i_931 = _t934;
        return ({ Value _t935 = ({ Value _t936 = ({ Value _t938 = v_i_931; Value _t939 = ({ Value _t940 = g_b_m1_len; Value _t941 = v_src_930; Value _t942[] = {_t941}; k_apply(_t940, _t942, 1, NULL, NULL, 0, 119); }); k_binary(KOP_LT, _t938, _t939, 119); }); int _t937 = k_need_bool(_t936, "and", 119); (_t937 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t943 = k_bound(g_m1_is_ident_char, "is_ident_char", 119); Value _t944 = ({ Value _t945 = v_src_930; Value _t946 = v_i_931; k_index(_t945, _t946, 0, 119); }); Value _t947[] = {_t944}; k_apply(_t943, _t947, 1, NULL, NULL, 0, 119); }), "and", 119))); }); if (_t935.kind != K_BOOL) k_error(119, "if condition must be true or false"); (_t935.i ? ({ Value _t948 = k_bound(g_m1_scan_ident, "scan_ident", 119); Value _t949 = v_src_930; Value _t950 = ({ Value _t951 = v_i_931; Value _t952 = k_int(1LL); k_binary(KOP_ADD, _t951, _t952, 119); }); Value _t953[] = {_t949, _t950}; k_tailcall(_t948, _t953, 2, NULL, NULL, 0, 119); }) : v_i_931); });
    }
    _next56: ;
    k_no_match("scan_ident", args, 2, 119);
    return k_nap();
}

static Value fn_m1_lex_ident(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_953 = k_nap();
        Value v_i_954 = k_nap();
        Value v_line_955 = k_nap();
        Value v_acc_956 = k_nap();
        Value _t958 = args[0];
        v_src_953 = _t958;
        Value _t959 = args[1];
        v_i_954 = _t959;
        Value _t960 = args[2];
        v_line_955 = _t960;
        Value _t961 = args[3];
        v_acc_956 = _t961;
        return ({ Value _t962 = ({ Value _t963 = k_bound(g_m1_scan_ident, "scan_ident", 122); Value _t964 = v_src_953; Value _t965 = v_i_954; Value _t966[] = {_t964, _t965}; k_apply(_t963, _t966, 2, NULL, NULL, 0, 122); }); Value v_j_966 = k_nap(); Value _t968 = _t962; v_j_966 = _t968; (void)(({ Value _t969 = g_b_m1_push; Value _t970 = v_acc_956; Value _t971 = ({ Value _t972 = k_bound(g_m1_make_tok, "make_tok", 123); Value _t973 = k_string_n("ident", 5); Value _t974 = ({ Value _t975 = g_b_m1_slice; Value _t976 = v_src_953; Value _t977 = v_i_954; Value _t978 = v_j_966; Value _t979[] = {_t976, _t977, _t978}; k_apply(_t975, _t979, 3, NULL, NULL, 0, 123); }); Value _t980 = v_line_955; Value _t981 = v_i_954; Value _t982 = v_j_966; Value _t983[] = {_t973, _t974, _t980, _t981, _t982}; k_apply(_t972, _t983, 5, NULL, NULL, 0, 123); }); Value _t984[] = {_t970, _t971}; k_apply(_t969, _t984, 2, NULL, NULL, 0, 123); })); ({ Value _t985 = ({ Value _t987 = v_j_966; Value _t988[] = {_t987}; k_list_from(_t988, 1); }); Value _t986 = ({ Value _t989 = v_line_955; Value _t990[] = {_t989}; k_list_from(_t990, 1); }); k_binary(KOP_CONCAT, _t985, _t986, 124); }); });
    }
    _next57: ;
    k_no_match("lex_ident", args, 4, 121);
    return k_nap();
}

static Value fn_m1_scan_digits(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_990 = k_nap();
        Value v_i_991 = k_nap();
        Value _t993 = args[0];
        v_src_990 = _t993;
        Value _t994 = args[1];
        v_i_991 = _t994;
        return ({ Value _t995 = ({ Value _t996 = ({ Value _t998 = v_i_991; Value _t999 = ({ Value _t1000 = g_b_m1_len; Value _t1001 = v_src_990; Value _t1002[] = {_t1001}; k_apply(_t1000, _t1002, 1, NULL, NULL, 0, 126); }); k_binary(KOP_LT, _t998, _t999, 126); }); int _t997 = k_need_bool(_t996, "and", 126); (_t997 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t1003 = k_bound(g_m1_is_digit, "is_digit", 126); Value _t1004 = ({ Value _t1005 = v_src_990; Value _t1006 = v_i_991; k_index(_t1005, _t1006, 0, 126); }); Value _t1007[] = {_t1004}; k_apply(_t1003, _t1007, 1, NULL, NULL, 0, 126); }), "and", 126))); }); if (_t995.kind != K_BOOL) k_error(126, "if condition must be true or false"); (_t995.i ? ({ Value _t1008 = k_bound(g_m1_scan_digits, "scan_digits", 126); Value _t1009 = v_src_990; Value _t1010 = ({ Value _t1011 = v_i_991; Value _t1012 = k_int(1LL); k_binary(KOP_ADD, _t1011, _t1012, 126); }); Value _t1013[] = {_t1009, _t1010}; k_tailcall(_t1008, _t1013, 2, NULL, NULL, 0, 126); }) : v_i_991); });
    }
    _next58: ;
    k_no_match("scan_digits", args, 2, 126);
    return k_nap();
}

static Value fn_m1_lex_number(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1013 = k_nap();
        Value v_i_1014 = k_nap();
        Value v_line_1015 = k_nap();
        Value v_acc_1016 = k_nap();
        Value _t1018 = args[0];
        v_src_1013 = _t1018;
        Value _t1019 = args[1];
        v_i_1014 = _t1019;
        Value _t1020 = args[2];
        v_line_1015 = _t1020;
        Value _t1021 = args[3];
        v_acc_1016 = _t1021;
        return ({ Value _t1022 = ({ Value _t1023 = k_bound(g_m1_scan_digits, "scan_digits", 129); Value _t1024 = v_src_1013; Value _t1025 = v_i_1014; Value _t1026[] = {_t1024, _t1025}; k_apply(_t1023, _t1026, 2, NULL, NULL, 0, 129); }); Value v_j_1026 = k_nap(); Value _t1028 = _t1022; v_j_1026 = _t1028; Value _t1029 = ({ Value _t1030 = ({ Value _t1031 = ({ Value _t1033 = ({ Value _t1035 = ({ Value _t1037 = v_j_1026; Value _t1038 = k_int(1LL); k_binary(KOP_ADD, _t1037, _t1038, 130); }); Value _t1036 = ({ Value _t1039 = g_b_m1_len; Value _t1040 = v_src_1013; Value _t1041[] = {_t1040}; k_apply(_t1039, _t1041, 1, NULL, NULL, 0, 130); }); k_binary(KOP_LT, _t1035, _t1036, 130); }); int _t1034 = k_need_bool(_t1033, "and", 130); (_t1034 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t1042 = ({ Value _t1044 = v_src_1013; Value _t1045 = v_j_1026; k_index(_t1044, _t1045, 0, 130); }); Value _t1043 = k_string_n(".", 1); k_binary(KOP_EQ, _t1042, _t1043, 130); }), "and", 130))); }); int _t1032 = k_need_bool(_t1031, "and", 130); (_t1032 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t1046 = k_bound(g_m1_is_digit, "is_digit", 130); Value _t1047 = ({ Value _t1048 = v_src_1013; Value _t1049 = ({ Value _t1050 = v_j_1026; Value _t1051 = k_int(1LL); k_binary(KOP_ADD, _t1050, _t1051, 130); }); k_index(_t1048, _t1049, 0, 130); }); Value _t1052[] = {_t1047}; k_apply(_t1046, _t1052, 1, NULL, NULL, 0, 130); }), "and", 130))); }); if (_t1030.kind != K_BOOL) k_error(130, "if condition must be true or false"); (_t1030.i ? ({ Value _t1053 = k_bound(g_m1_scan_digits, "scan_digits", 130); Value _t1054 = v_src_1013; Value _t1055 = ({ Value _t1056 = v_j_1026; Value _t1057 = k_int(1LL); k_binary(KOP_ADD, _t1056, _t1057, 130); }); Value _t1058[] = {_t1054, _t1055}; k_apply(_t1053, _t1058, 2, NULL, NULL, 0, 130); }) : v_j_1026); }); Value v_k_1058 = k_nap(); Value _t1060 = _t1029; v_k_1058 = _t1060; Value _t1061 = ({ Value _t1062 = k_bound(g_m1_duration_unit, "duration_unit", 131); Value _t1063 = v_src_1013; Value _t1064 = v_k_1058; Value _t1065[] = {_t1063, _t1064}; k_apply(_t1062, _t1065, 2, NULL, NULL, 0, 131); }); Value v_unit_1065 = k_nap(); Value _t1067 = _t1061; v_unit_1065 = _t1067; ({ Value _t1068 = ({ Value _t1069 = ({ Value _t1071 = v_unit_1065; Value _t1072 = k_int(0LL); k_index(_t1071, _t1072, 0, 132); }); Value _t1070 = k_int(0LL); k_binary(KOP_GT, _t1069, _t1070, 132); }); if (_t1068.kind != K_BOOL) k_error(132, "if condition must be true or false"); (_t1068.i ? ({ Value _t1073 = k_bound(g_m1_lex_duration, "lex_duration", 132); Value _t1074 = v_src_1013; Value _t1075 = v_i_1014; Value _t1076 = v_line_1015; Value _t1077 = v_acc_1016; Value _t1078 = v_k_1058; Value _t1079 = v_unit_1065; Value _t1080[] = {_t1074, _t1075, _t1076, _t1077, _t1078, _t1079}; k_tailcall(_t1073, _t1080, 6, NULL, NULL, 0, 132); }) : ({ Value _t1081 = k_bound(g_m1_lex_plain_number, "lex_plain_number", 132); Value _t1082 = v_src_1013; Value _t1083 = v_i_1014; Value _t1084 = v_line_1015; Value _t1085 = v_acc_1016; Value _t1086 = v_k_1058; Value _t1087[] = {_t1082, _t1083, _t1084, _t1085, _t1086}; k_tailcall(_t1081, _t1087, 5, NULL, NULL, 0, 132); })); }); });
    }
    _next59: ;
    k_no_match("lex_number", args, 4, 128);
    return k_nap();
}

static Value fn_m1_duration_unit(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1087 = k_nap();
        Value v_k_1088 = k_nap();
        Value _t1090 = args[0];
        v_src_1087 = _t1090;
        Value _t1091 = args[1];
        v_k_1088 = _t1091;
        return ({  ({ Value _t1092 = ({ Value _t1093 = ({ Value _t1095 = k_bound(g_m1_starts_at, "starts_at", 135); Value _t1096 = v_src_1087; Value _t1097 = v_k_1088; Value _t1098 = k_string_n("ms", 2); Value _t1099[] = {_t1096, _t1097, _t1098}; k_apply(_t1095, _t1099, 3, NULL, NULL, 0, 135); }); int _t1094 = k_need_bool(_t1093, "and", 135); (_t1094 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t1100 = ({ Value _t1101 = k_bound(g_m1_ident_at, "ident_at", 135); Value _t1102 = v_src_1087; Value _t1103 = ({ Value _t1104 = v_k_1088; Value _t1105 = k_int(2LL); k_binary(KOP_ADD, _t1104, _t1105, 135); }); Value _t1106[] = {_t1102, _t1103}; k_apply(_t1101, _t1106, 2, NULL, NULL, 0, 135); }); k_bool(!k_need_bool(_t1100, "not", 135)); }), "and", 135))); }); if (_t1092.kind != K_BOOL) k_error(135, "if condition must be true or false"); (_t1092.i ? ({ Value _t1107 = ({ Value _t1109 = k_int(2LL); Value _t1110[] = {_t1109}; k_list_from(_t1110, 1); }); Value _t1108 = ({ Value _t1111 = k_float(0.001); Value _t1112[] = {_t1111}; k_list_from(_t1112, 1); }); k_binary(KOP_CONCAT, _t1107, _t1108, 135); }) : ({ Value _t1113 = ({ Value _t1114 = ({ Value _t1116 = k_bound(g_m1_starts_at, "starts_at", 135); Value _t1117 = v_src_1087; Value _t1118 = v_k_1088; Value _t1119 = k_string_n("s", 1); Value _t1120[] = {_t1117, _t1118, _t1119}; k_apply(_t1116, _t1120, 3, NULL, NULL, 0, 135); }); int _t1115 = k_need_bool(_t1114, "and", 135); (_t1115 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t1121 = ({ Value _t1122 = k_bound(g_m1_ident_at, "ident_at", 135); Value _t1123 = v_src_1087; Value _t1124 = ({ Value _t1125 = v_k_1088; Value _t1126 = k_int(1LL); k_binary(KOP_ADD, _t1125, _t1126, 135); }); Value _t1127[] = {_t1123, _t1124}; k_apply(_t1122, _t1127, 2, NULL, NULL, 0, 135); }); k_bool(!k_need_bool(_t1121, "not", 135)); }), "and", 135))); }); if (_t1113.kind != K_BOOL) k_error(135, "if condition must be true or false"); (_t1113.i ? ({ Value _t1128 = ({ Value _t1130 = k_int(1LL); Value _t1131[] = {_t1130}; k_list_from(_t1131, 1); }); Value _t1129 = ({ Value _t1132 = k_float(1.0); Value _t1133[] = {_t1132}; k_list_from(_t1133, 1); }); k_binary(KOP_CONCAT, _t1128, _t1129, 135); }) : ({ Value _t1134 = ({ Value _t1135 = ({ Value _t1137 = k_bound(g_m1_starts_at, "starts_at", 135); Value _t1138 = v_src_1087; Value _t1139 = v_k_1088; Value _t1140 = k_string_n("m", 1); Value _t1141[] = {_t1138, _t1139, _t1140}; k_apply(_t1137, _t1141, 3, NULL, NULL, 0, 135); }); int _t1136 = k_need_bool(_t1135, "and", 135); (_t1136 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t1142 = ({ Value _t1143 = k_bound(g_m1_ident_at, "ident_at", 135); Value _t1144 = v_src_1087; Value _t1145 = ({ Value _t1146 = v_k_1088; Value _t1147 = k_int(1LL); k_binary(KOP_ADD, _t1146, _t1147, 135); }); Value _t1148[] = {_t1144, _t1145}; k_apply(_t1143, _t1148, 2, NULL, NULL, 0, 135); }); k_bool(!k_need_bool(_t1142, "not", 135)); }), "and", 135))); }); if (_t1134.kind != K_BOOL) k_error(135, "if condition must be true or false"); (_t1134.i ? ({ Value _t1149 = ({ Value _t1151 = k_int(1LL); Value _t1152[] = {_t1151}; k_list_from(_t1152, 1); }); Value _t1150 = ({ Value _t1153 = k_float(60.0); Value _t1154[] = {_t1153}; k_list_from(_t1154, 1); }); k_binary(KOP_CONCAT, _t1149, _t1150, 135); }) : ({ Value _t1155 = ({ Value _t1156 = ({ Value _t1158 = k_bound(g_m1_starts_at, "starts_at", 135); Value _t1159 = v_src_1087; Value _t1160 = v_k_1088; Value _t1161 = k_string_n("h", 1); Value _t1162[] = {_t1159, _t1160, _t1161}; k_apply(_t1158, _t1162, 3, NULL, NULL, 0, 135); }); int _t1157 = k_need_bool(_t1156, "and", 135); (_t1157 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t1163 = ({ Value _t1164 = k_bound(g_m1_ident_at, "ident_at", 135); Value _t1165 = v_src_1087; Value _t1166 = ({ Value _t1167 = v_k_1088; Value _t1168 = k_int(1LL); k_binary(KOP_ADD, _t1167, _t1168, 135); }); Value _t1169[] = {_t1165, _t1166}; k_apply(_t1164, _t1169, 2, NULL, NULL, 0, 135); }); k_bool(!k_need_bool(_t1163, "not", 135)); }), "and", 135))); }); if (_t1155.kind != K_BOOL) k_error(135, "if condition must be true or false"); (_t1155.i ? ({ Value _t1170 = ({ Value _t1172 = k_int(1LL); Value _t1173[] = {_t1172}; k_list_from(_t1173, 1); }); Value _t1171 = ({ Value _t1174 = k_float(3600.0); Value _t1175[] = {_t1174}; k_list_from(_t1175, 1); }); k_binary(KOP_CONCAT, _t1170, _t1171, 135); }) : ({ Value _t1176 = ({ Value _t1178 = k_int(0LL); Value _t1179[] = {_t1178}; k_list_from(_t1179, 1); }); Value _t1177 = ({ Value _t1180 = k_float(0.0); Value _t1181[] = {_t1180}; k_list_from(_t1181, 1); }); k_binary(KOP_CONCAT, _t1176, _t1177, 135); })); })); })); })); }); });
    }
    _next60: ;
    k_no_match("duration_unit", args, 2, 134);
    return k_nap();
}

static Value fn_m1_ident_at(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1181 = k_nap();
        Value v_i_1182 = k_nap();
        Value _t1184 = args[0];
        v_src_1181 = _t1184;
        Value _t1185 = args[1];
        v_i_1182 = _t1185;
        return ({ Value _t1186 = ({ Value _t1188 = v_i_1182; Value _t1189 = ({ Value _t1190 = g_b_m1_len; Value _t1191 = v_src_1181; Value _t1192[] = {_t1191}; k_apply(_t1190, _t1192, 1, NULL, NULL, 0, 137); }); k_binary(KOP_LT, _t1188, _t1189, 137); }); int _t1187 = k_need_bool(_t1186, "and", 137); (_t1187 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t1193 = k_bound(g_m1_is_ident_char, "is_ident_char", 137); Value _t1194 = ({ Value _t1195 = v_src_1181; Value _t1196 = v_i_1182; k_index(_t1195, _t1196, 0, 137); }); Value _t1197[] = {_t1194}; k_apply(_t1193, _t1197, 1, NULL, NULL, 0, 137); }), "and", 137))); });
    }
    _next61: ;
    k_no_match("ident_at", args, 2, 137);
    return k_nap();
}

static Value fn_m1_lex_duration(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1197 = k_nap();
        Value v_i_1198 = k_nap();
        Value v_line_1199 = k_nap();
        Value v_acc_1200 = k_nap();
        Value v_k_1201 = k_nap();
        Value v_unit_1202 = k_nap();
        Value _t1204 = args[0];
        v_src_1197 = _t1204;
        Value _t1205 = args[1];
        v_i_1198 = _t1205;
        Value _t1206 = args[2];
        v_line_1199 = _t1206;
        Value _t1207 = args[3];
        v_acc_1200 = _t1207;
        Value _t1208 = args[4];
        v_k_1201 = _t1208;
        Value _t1209 = args[5];
        v_unit_1202 = _t1209;
        return ({ Value _t1210 = ({ Value _t1211 = ({ Value _t1212 = g_b_m1_num; Value _t1213 = ({ Value _t1214 = g_b_m1_slice; Value _t1215 = v_src_1197; Value _t1216 = v_i_1198; Value _t1217 = v_k_1201; Value _t1218[] = {_t1215, _t1216, _t1217}; k_apply(_t1214, _t1218, 3, NULL, NULL, 0, 140); }); Value _t1219[] = {_t1213}; k_apply(_t1212, _t1219, 1, NULL, NULL, 0, 140); }); k_propagate(_t1211, 140); }); Value v_value_1219 = k_nap(); Value _t1221 = _t1210; v_value_1219 = _t1221; (void)(({ Value _t1222 = g_b_m1_push; Value _t1223 = v_acc_1200; Value _t1224 = ({ Value _t1225 = k_bound(g_m1_make_tok, "make_tok", 141); Value _t1226 = k_string_n("duration", 8); Value _t1227 = ({ Value _t1228 = v_value_1219; Value _t1229 = ({ Value _t1230 = v_unit_1202; Value _t1231 = k_int(1LL); k_index(_t1230, _t1231, 0, 141); }); k_binary(KOP_MUL, _t1228, _t1229, 141); }); Value _t1232 = v_line_1199; Value _t1233 = v_i_1198; Value _t1234 = ({ Value _t1235 = v_k_1201; Value _t1236 = ({ Value _t1237 = v_unit_1202; Value _t1238 = k_int(0LL); k_index(_t1237, _t1238, 0, 141); }); k_binary(KOP_ADD, _t1235, _t1236, 141); }); Value _t1239[] = {_t1226, _t1227, _t1232, _t1233, _t1234}; k_apply(_t1225, _t1239, 5, NULL, NULL, 0, 141); }); Value _t1240[] = {_t1223, _t1224}; k_apply(_t1222, _t1240, 2, NULL, NULL, 0, 141); })); ({ Value _t1241 = ({ Value _t1243 = ({ Value _t1244 = v_k_1201; Value _t1245 = ({ Value _t1246 = v_unit_1202; Value _t1247 = k_int(0LL); k_index(_t1246, _t1247, 0, 142); }); k_binary(KOP_ADD, _t1244, _t1245, 142); }); Value _t1248[] = {_t1243}; k_list_from(_t1248, 1); }); Value _t1242 = ({ Value _t1249 = v_line_1199; Value _t1250[] = {_t1249}; k_list_from(_t1250, 1); }); k_binary(KOP_CONCAT, _t1241, _t1242, 142); }); });
    }
    _next62: ;
    k_no_match("lex_duration", args, 6, 139);
    return k_nap();
}

static Value fn_m1_lex_plain_number(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1250 = k_nap();
        Value v_i_1251 = k_nap();
        Value v_line_1252 = k_nap();
        Value v_acc_1253 = k_nap();
        Value v_k_1254 = k_nap();
        Value _t1256 = args[0];
        v_src_1250 = _t1256;
        Value _t1257 = args[1];
        v_i_1251 = _t1257;
        Value _t1258 = args[2];
        v_line_1252 = _t1258;
        Value _t1259 = args[3];
        v_acc_1253 = _t1259;
        Value _t1260 = args[4];
        v_k_1254 = _t1260;
        return ({ Value _t1261 = ({ Value _t1262 = ({ Value _t1263 = g_b_m1_num; Value _t1264 = ({ Value _t1265 = g_b_m1_slice; Value _t1266 = v_src_1250; Value _t1267 = v_i_1251; Value _t1268 = v_k_1254; Value _t1269[] = {_t1266, _t1267, _t1268}; k_apply(_t1265, _t1269, 3, NULL, NULL, 0, 145); }); Value _t1270[] = {_t1264}; k_apply(_t1263, _t1270, 1, NULL, NULL, 0, 145); }); k_propagate(_t1262, 145); }); Value v_value_1270 = k_nap(); Value _t1272 = _t1261; v_value_1270 = _t1272; (void)(({ Value _t1273 = g_b_m1_push; Value _t1274 = v_acc_1253; Value _t1275 = ({ Value _t1276 = k_bound(g_m1_make_tok, "make_tok", 146); Value _t1277 = k_string_n("num", 3); Value _t1278 = v_value_1270; Value _t1279 = v_line_1252; Value _t1280 = v_i_1251; Value _t1281 = v_k_1254; Value _t1282[] = {_t1277, _t1278, _t1279, _t1280, _t1281}; k_apply(_t1276, _t1282, 5, NULL, NULL, 0, 146); }); Value _t1283[] = {_t1274, _t1275}; k_apply(_t1273, _t1283, 2, NULL, NULL, 0, 146); })); ({ Value _t1284 = ({ Value _t1286 = v_k_1254; Value _t1287[] = {_t1286}; k_list_from(_t1287, 1); }); Value _t1285 = ({ Value _t1288 = v_line_1252; Value _t1289[] = {_t1288}; k_list_from(_t1289, 1); }); k_binary(KOP_CONCAT, _t1284, _t1285, 147); }); });
    }
    _next63: ;
    k_no_match("lex_plain_number", args, 5, 144);
    return k_nap();
}

static Value fn_m1_lex_symbol(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1289 = k_nap();
        Value v_i_1290 = k_nap();
        Value v_line_1291 = k_nap();
        Value v_acc_1292 = k_nap();
        Value _t1294 = args[0];
        v_src_1289 = _t1294;
        Value _t1295 = args[1];
        v_i_1290 = _t1295;
        Value _t1296 = args[2];
        v_line_1291 = _t1296;
        Value _t1297 = args[3];
        v_acc_1292 = _t1297;
        return ({ Value _t1298 = ({ Value _t1299 = g_b_m1_slice; Value _t1300 = v_src_1289; Value _t1301 = v_i_1290; Value _t1302 = ({ Value _t1303 = v_i_1290; Value _t1304 = k_int(2LL); k_binary(KOP_ADD, _t1303, _t1304, 150); }); Value _t1305[] = {_t1300, _t1301, _t1302}; k_apply(_t1299, _t1305, 3, NULL, NULL, 0, 150); }); Value v_two_1305 = k_nap(); Value _t1307 = _t1298; v_two_1305 = _t1307; ({ Value _t1308 = ({ Value _t1309 = ({ Value _t1311 = ({ Value _t1313 = ({ Value _t1315 = ({ Value _t1317 = ({ Value _t1319 = v_two_1305; Value _t1320 = k_string_n("~>", 2); k_binary(KOP_EQ, _t1319, _t1320, 151); }); int _t1318 = k_need_bool(_t1317, "or", 151); (_t1318 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t1321 = v_two_1305; Value _t1322 = k_string_n("++", 2); k_binary(KOP_EQ, _t1321, _t1322, 151); }), "or", 151))); }); int _t1316 = k_need_bool(_t1315, "or", 151); (_t1316 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t1323 = v_two_1305; Value _t1324 = k_string_n("//", 2); k_binary(KOP_EQ, _t1323, _t1324, 151); }), "or", 151))); }); int _t1314 = k_need_bool(_t1313, "or", 151); (_t1314 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t1325 = v_two_1305; Value _t1326 = k_string_n("..", 2); k_binary(KOP_EQ, _t1325, _t1326, 151); }), "or", 151))); }); int _t1312 = k_need_bool(_t1311, "or", 151); (_t1312 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t1327 = v_two_1305; Value _t1328 = k_string_n("<=", 2); k_binary(KOP_EQ, _t1327, _t1328, 151); }), "or", 151))); }); int _t1310 = k_need_bool(_t1309, "or", 151); (_t1310 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t1329 = v_two_1305; Value _t1330 = k_string_n(">=", 2); k_binary(KOP_EQ, _t1329, _t1330, 151); }), "or", 151))); }); if (_t1308.kind != K_BOOL) k_error(151, "if condition must be true or false"); (_t1308.i ? ({ Value _t1331 = k_bound(g_m1_lex_two_symbol, "lex_two_symbol", 151); Value _t1332 = v_src_1289; Value _t1333 = v_i_1290; Value _t1334 = v_line_1291; Value _t1335 = v_acc_1292; Value _t1336 = v_two_1305; Value _t1337[] = {_t1332, _t1333, _t1334, _t1335, _t1336}; k_tailcall(_t1331, _t1337, 5, NULL, NULL, 0, 151); }) : ({ Value _t1338 = k_bound(g_m1_lex_one_symbol, "lex_one_symbol", 151); Value _t1339 = v_src_1289; Value _t1340 = v_i_1290; Value _t1341 = v_line_1291; Value _t1342 = v_acc_1292; Value _t1343[] = {_t1339, _t1340, _t1341, _t1342}; k_tailcall(_t1338, _t1343, 4, NULL, NULL, 0, 151); })); }); });
    }
    _next64: ;
    k_no_match("lex_symbol", args, 4, 149);
    return k_nap();
}

static Value fn_m1_lex_two_symbol(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1343 = k_nap();
        Value v_i_1344 = k_nap();
        Value v_line_1345 = k_nap();
        Value v_acc_1346 = k_nap();
        Value v_two_1347 = k_nap();
        Value _t1349 = args[0];
        v_src_1343 = _t1349;
        Value _t1350 = args[1];
        v_i_1344 = _t1350;
        Value _t1351 = args[2];
        v_line_1345 = _t1351;
        Value _t1352 = args[3];
        v_acc_1346 = _t1352;
        Value _t1353 = args[4];
        v_two_1347 = _t1353;
        return ({ (void)(({ Value _t1354 = g_b_m1_push; Value _t1355 = v_acc_1346; Value _t1356 = ({ Value _t1357 = k_bound(g_m1_make_tok, "make_tok", 154); Value _t1358 = k_string_n("sym", 3); Value _t1359 = v_two_1347; Value _t1360 = v_line_1345; Value _t1361 = v_i_1344; Value _t1362 = ({ Value _t1363 = v_i_1344; Value _t1364 = k_int(2LL); k_binary(KOP_ADD, _t1363, _t1364, 154); }); Value _t1365[] = {_t1358, _t1359, _t1360, _t1361, _t1362}; k_apply(_t1357, _t1365, 5, NULL, NULL, 0, 154); }); Value _t1366[] = {_t1355, _t1356}; k_apply(_t1354, _t1366, 2, NULL, NULL, 0, 154); })); ({ Value _t1367 = ({ Value _t1369 = ({ Value _t1370 = v_i_1344; Value _t1371 = k_int(2LL); k_binary(KOP_ADD, _t1370, _t1371, 155); }); Value _t1372[] = {_t1369}; k_list_from(_t1372, 1); }); Value _t1368 = ({ Value _t1373 = v_line_1345; Value _t1374[] = {_t1373}; k_list_from(_t1374, 1); }); k_binary(KOP_CONCAT, _t1367, _t1368, 155); }); });
    }
    _next65: ;
    k_no_match("lex_two_symbol", args, 5, 153);
    return k_nap();
}

static Value fn_m1_lex_one_symbol(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1374 = k_nap();
        Value v_i_1375 = k_nap();
        Value v_line_1376 = k_nap();
        Value v_acc_1377 = k_nap();
        Value _t1379 = args[0];
        v_src_1374 = _t1379;
        Value _t1380 = args[1];
        v_i_1375 = _t1380;
        Value _t1381 = args[2];
        v_line_1376 = _t1381;
        Value _t1382 = args[3];
        v_acc_1377 = _t1382;
        return ({ Value _t1383 = ({ Value _t1384 = v_src_1374; Value _t1385 = v_i_1375; k_index(_t1384, _t1385, 0, 158); }); Value v_c_1385 = k_nap(); Value _t1387 = _t1383; v_c_1385 = _t1387; ({ Value _t1388 = ({ Value _t1389 = k_bound(g_m1_char_in, "char_in", 159); Value _t1390 = v_c_1385; Value _t1391 = k_string_n("=<>+-*/%|:[]{}().?", 18); Value _t1392[] = {_t1390, _t1391}; k_apply(_t1389, _t1392, 2, NULL, NULL, 0, 159); }); if (_t1388.kind != K_BOOL) k_error(159, "if condition must be true or false"); (_t1388.i ? ({ Value _t1393 = k_bound(g_m1_lex_push_symbol, "lex_push_symbol", 159); Value _t1394 = v_src_1374; Value _t1395 = v_i_1375; Value _t1396 = v_line_1376; Value _t1397 = v_acc_1377; Value _t1398 = v_c_1385; Value _t1399[] = {_t1394, _t1395, _t1396, _t1397, _t1398}; k_tailcall(_t1393, _t1399, 5, NULL, NULL, 0, 159); }) : ({ Value _t1400 = k_bound(g_m1_lex_bad_char, "lex_bad_char", 159); Value _t1401 = v_src_1374; Value _t1402 = v_i_1375; Value _t1403 = v_line_1376; Value _t1404 = v_acc_1377; Value _t1405 = v_c_1385; Value _t1406[] = {_t1401, _t1402, _t1403, _t1404, _t1405}; k_tailcall(_t1400, _t1406, 5, NULL, NULL, 0, 159); })); }); });
    }
    _next66: ;
    k_no_match("lex_one_symbol", args, 4, 157);
    return k_nap();
}

static Value fn_m1_lex_push_symbol(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1406 = k_nap();
        Value v_i_1407 = k_nap();
        Value v_line_1408 = k_nap();
        Value v_acc_1409 = k_nap();
        Value v_c_1410 = k_nap();
        Value _t1412 = args[0];
        v_src_1406 = _t1412;
        Value _t1413 = args[1];
        v_i_1407 = _t1413;
        Value _t1414 = args[2];
        v_line_1408 = _t1414;
        Value _t1415 = args[3];
        v_acc_1409 = _t1415;
        Value _t1416 = args[4];
        v_c_1410 = _t1416;
        return ({ (void)(({ Value _t1417 = g_b_m1_push; Value _t1418 = v_acc_1409; Value _t1419 = ({ Value _t1420 = k_bound(g_m1_make_tok, "make_tok", 162); Value _t1421 = k_string_n("sym", 3); Value _t1422 = v_c_1410; Value _t1423 = v_line_1408; Value _t1424 = v_i_1407; Value _t1425 = ({ Value _t1426 = v_i_1407; Value _t1427 = k_int(1LL); k_binary(KOP_ADD, _t1426, _t1427, 162); }); Value _t1428[] = {_t1421, _t1422, _t1423, _t1424, _t1425}; k_apply(_t1420, _t1428, 5, NULL, NULL, 0, 162); }); Value _t1429[] = {_t1418, _t1419}; k_apply(_t1417, _t1429, 2, NULL, NULL, 0, 162); })); ({ Value _t1430 = ({ Value _t1432 = ({ Value _t1433 = v_i_1407; Value _t1434 = k_int(1LL); k_binary(KOP_ADD, _t1433, _t1434, 163); }); Value _t1435[] = {_t1432}; k_list_from(_t1435, 1); }); Value _t1431 = ({ Value _t1436 = v_line_1408; Value _t1437[] = {_t1436}; k_list_from(_t1437, 1); }); k_binary(KOP_CONCAT, _t1430, _t1431, 163); }); });
    }
    _next67: ;
    k_no_match("lex_push_symbol", args, 5, 161);
    return k_nap();
}

static Value fn_m1_lex_bad_char(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1437 = k_nap();
        Value v_i_1438 = k_nap();
        Value v_line_1439 = k_nap();
        Value v_acc_1440 = k_nap();
        Value v_c_1441 = k_nap();
        Value _t1443 = args[0];
        v_src_1437 = _t1443;
        Value _t1444 = args[1];
        v_i_1438 = _t1444;
        Value _t1445 = args[2];
        v_line_1439 = _t1445;
        Value _t1446 = args[3];
        v_acc_1440 = _t1446;
        Value _t1447 = args[4];
        v_c_1441 = _t1447;
        return ({ (void)(({ Value _t1448 = g_b_m1_push; Value _t1449 = v_acc_1440; Value _t1450 = ({ Value _t1451 = k_bound(g_m1_make_tok, "make_tok", 166); Value _t1452 = k_string_n("error", 5); Value _t1453 = ({ Value _t1454 = k_string_n("unexpected character: ", 22); Value _t1455 = v_c_1441; k_binary(KOP_CONCAT, _t1454, _t1455, 166); }); Value _t1456 = v_line_1439; Value _t1457 = v_i_1438; Value _t1458 = ({ Value _t1459 = v_i_1438; Value _t1460 = k_int(1LL); k_binary(KOP_ADD, _t1459, _t1460, 166); }); Value _t1461[] = {_t1452, _t1453, _t1456, _t1457, _t1458}; k_apply(_t1451, _t1461, 5, NULL, NULL, 0, 166); }); Value _t1462[] = {_t1449, _t1450}; k_apply(_t1448, _t1462, 2, NULL, NULL, 0, 166); })); ({ Value _t1463 = ({ Value _t1465 = ({ Value _t1466 = v_i_1438; Value _t1467 = k_int(1LL); k_binary(KOP_ADD, _t1466, _t1467, 167); }); Value _t1468[] = {_t1465}; k_list_from(_t1468, 1); }); Value _t1464 = ({ Value _t1469 = v_line_1439; Value _t1470[] = {_t1469}; k_list_from(_t1470, 1); }); k_binary(KOP_CONCAT, _t1463, _t1464, 167); }); });
    }
    _next68: ;
    k_no_match("lex_bad_char", args, 5, 165);
    return k_nap();
}

static Value fn_m1_lex_string(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1470 = k_nap();
        Value v_i_1471 = k_nap();
        Value v_line_1472 = k_nap();
        Value v_acc_1473 = k_nap();
        Value _t1475 = args[0];
        v_src_1470 = _t1475;
        Value _t1476 = args[1];
        v_i_1471 = _t1476;
        Value _t1477 = args[2];
        v_line_1472 = _t1477;
        Value _t1478 = args[3];
        v_acc_1473 = _t1478;
        return ({ Value _t1479 = ({ Value _t1480 = k_bound(g_m1_starts_at, "starts_at", 170); Value _t1481 = v_src_1470; Value _t1482 = v_i_1471; Value _t1483 = k_string_n("\"\"\"", 3); Value _t1484[] = {_t1481, _t1482, _t1483}; k_apply(_t1480, _t1484, 3, NULL, NULL, 0, 170); }); Value v_triple_1484 = k_nap(); Value _t1486 = _t1479; v_triple_1484 = _t1486; Value _t1487 = ({ Value _t1488 = v_triple_1484; if (_t1488.kind != K_BOOL) k_error(171, "if condition must be true or false"); (_t1488.i ? ({ Value _t1489 = v_i_1471; Value _t1490 = k_int(3LL); k_binary(KOP_ADD, _t1489, _t1490, 171); }) : ({ Value _t1491 = v_i_1471; Value _t1492 = k_int(1LL); k_binary(KOP_ADD, _t1491, _t1492, 171); })); }); Value v_start_1492 = k_nap(); Value _t1494 = _t1487; v_start_1492 = _t1494; Value _t1495 = ({ Value _t1496 = k_bound(g_m1_scan_string, "scan_string", 172); Value _t1497 = v_src_1470; Value _t1498 = v_start_1492; Value _t1499 = v_line_1472; Value _t1500 = v_triple_1484; Value _t1501 = ({ Value _t1502[] = {k_nap()}; k_list_from(_t1502, 0); }); Value _t1503 = ({ Value _t1504[] = {k_nap()}; k_list_from(_t1504, 0); }); Value _t1505[] = {_t1497, _t1498, _t1499, _t1500, _t1501, _t1503}; k_apply(_t1496, _t1505, 6, NULL, NULL, 0, 172); }); Value v_state_1505 = k_nap(); Value _t1507 = _t1495; v_state_1505 = _t1507; (void)(({ Value _t1508 = g_b_m1_push; Value _t1509 = v_acc_1473; Value _t1510 = ({ Value _t1511 = k_bound(g_m1_make_tok, "make_tok", 173); Value _t1512 = k_string_n("str", 3); Value _t1513 = ({ Value _t1514 = v_state_1505; Value _t1515 = k_int(2LL); k_index(_t1514, _t1515, 0, 173); }); Value _t1516 = v_line_1472; Value _t1517 = v_i_1471; Value _t1518 = ({ Value _t1519 = v_state_1505; Value _t1520 = k_int(0LL); k_index(_t1519, _t1520, 0, 173); }); Value _t1521[] = {_t1512, _t1513, _t1516, _t1517, _t1518}; k_apply(_t1511, _t1521, 5, NULL, NULL, 0, 173); }); Value _t1522[] = {_t1509, _t1510}; k_apply(_t1508, _t1522, 2, NULL, NULL, 0, 173); })); ({ Value _t1523 = ({ Value _t1525 = ({ Value _t1526 = v_state_1505; Value _t1527 = k_int(0LL); k_index(_t1526, _t1527, 0, 174); }); Value _t1528[] = {_t1525}; k_list_from(_t1528, 1); }); Value _t1524 = ({ Value _t1529 = ({ Value _t1530 = v_state_1505; Value _t1531 = k_int(1LL); k_index(_t1530, _t1531, 0, 174); }); Value _t1532[] = {_t1529}; k_list_from(_t1532, 1); }); k_binary(KOP_CONCAT, _t1523, _t1524, 174); }); });
    }
    _next69: ;
    k_no_match("lex_string", args, 4, 169);
    return k_nap();
}

static Value fn_m1_scan_string(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1532 = k_nap();
        Value v_i_1533 = k_nap();
        Value v_line_1534 = k_nap();
        Value v_triple_1535 = k_nap();
        Value v_parts_1536 = k_nap();
        Value v_buf_1537 = k_nap();
        Value _t1539 = args[0];
        v_src_1532 = _t1539;
        Value _t1540 = args[1];
        v_i_1533 = _t1540;
        Value _t1541 = args[2];
        v_line_1534 = _t1541;
        Value _t1542 = args[3];
        v_triple_1535 = _t1542;
        Value _t1543 = args[4];
        v_parts_1536 = _t1543;
        Value _t1544 = args[5];
        v_buf_1537 = _t1544;
        return ({  ({ Value _t1545 = ({ Value _t1546 = v_i_1533; Value _t1547 = ({ Value _t1548 = g_b_m1_len; Value _t1549 = v_src_1532; Value _t1550[] = {_t1549}; k_apply(_t1548, _t1550, 1, NULL, NULL, 0, 177); }); k_binary(KOP_GE, _t1546, _t1547, 177); }); if (_t1545.kind != K_BOOL) k_error(177, "if condition must be true or false"); (_t1545.i ? ({ Value _t1551 = k_bound(g_m1_finish_string, "finish_string", 177); Value _t1552 = v_i_1533; Value _t1553 = v_line_1534; Value _t1554 = v_parts_1536; Value _t1555 = v_buf_1537; Value _t1556[] = {_t1552, _t1553, _t1554, _t1555}; k_tailcall(_t1551, _t1556, 4, NULL, NULL, 0, 177); }) : ({ Value _t1557 = k_bound(g_m1_scan_string_char, "scan_string_char", 177); Value _t1558 = v_src_1532; Value _t1559 = v_i_1533; Value _t1560 = v_line_1534; Value _t1561 = v_triple_1535; Value _t1562 = v_parts_1536; Value _t1563 = v_buf_1537; Value _t1564 = ({ Value _t1565 = v_src_1532; Value _t1566 = v_i_1533; k_index(_t1565, _t1566, 0, 177); }); Value _t1567[] = {_t1558, _t1559, _t1560, _t1561, _t1562, _t1563, _t1564}; k_tailcall(_t1557, _t1567, 7, NULL, NULL, 0, 177); })); }); });
    }
    _next70: ;
    k_no_match("scan_string", args, 6, 176);
    return k_nap();
}

static Value fn_m1_finish_string(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_i_1567 = k_nap();
        Value v_line_1568 = k_nap();
        Value v_parts_1569 = k_nap();
        Value v_buf_1570 = k_nap();
        Value _t1572 = args[0];
        v_i_1567 = _t1572;
        Value _t1573 = args[1];
        v_line_1568 = _t1573;
        Value _t1574 = args[2];
        v_parts_1569 = _t1574;
        Value _t1575 = args[3];
        v_buf_1570 = _t1575;
        return ({ (void)(({ Value _t1576 = k_bound(g_m1_flush_buf, "flush_buf", 180); Value _t1577 = v_parts_1569; Value _t1578 = v_buf_1570; Value _t1579[] = {_t1577, _t1578}; k_apply(_t1576, _t1579, 2, NULL, NULL, 0, 180); })); ({ Value _t1580 = ({ Value _t1582 = ({ Value _t1584 = v_i_1567; Value _t1585[] = {_t1584}; k_list_from(_t1585, 1); }); Value _t1583 = ({ Value _t1586 = v_line_1568; Value _t1587[] = {_t1586}; k_list_from(_t1587, 1); }); k_binary(KOP_CONCAT, _t1582, _t1583, 181); }); Value _t1581 = ({ Value _t1588 = v_parts_1569; Value _t1589[] = {_t1588}; k_list_from(_t1589, 1); }); k_binary(KOP_CONCAT, _t1580, _t1581, 181); }); });
    }
    _next71: ;
    k_no_match("finish_string", args, 4, 179);
    return k_nap();
}

static Value fn_m1_flush_buf(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_parts_1589 = k_nap();
        Value v_buf_1590 = k_nap();
        Value _t1592 = args[0];
        v_parts_1589 = _t1592;
        Value _t1593 = args[1];
        v_buf_1590 = _t1593;
        return ({  ({ Value _t1594 = ({ Value _t1595 = v_buf_1590; Value _t1596 = ({ Value _t1597[] = {k_nap()}; k_list_from(_t1597, 0); }); k_binary(KOP_EQ, _t1595, _t1596, 184); }); if (_t1594.kind != K_BOOL) k_error(184, "if condition must be true or false"); (_t1594.i ? k_bound(g_m1_nap_value, "nap_value", 184) : ({ Value _t1598 = g_b_m1_push; Value _t1599 = v_parts_1589; Value _t1600 = ({ Value _t1601 = k_bound(g_m1_make_part, "make_part", 184); Value _t1602 = k_string_n("text", 4); Value _t1603 = ({ Value _t1604 = g_b_m1_join; Value _t1605 = k_string_n("", 0); Value _t1606 = v_buf_1590; Value _t1607[] = {_t1605, _t1606}; k_apply(_t1604, _t1607, 2, NULL, NULL, 0, 184); }); Value _t1608[] = {_t1602, _t1603}; k_apply(_t1601, _t1608, 2, NULL, NULL, 0, 184); }); Value _t1609[] = {_t1599, _t1600}; k_tailcall(_t1598, _t1609, 2, NULL, NULL, 0, 184); })); }); });
    }
    _next72: ;
    k_no_match("flush_buf", args, 2, 183);
    return k_nap();
}

static Value fn_m1_scan_string_char(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1609 = k_nap();
        Value v_i_1610 = k_nap();
        Value v_line_1611 = k_nap();
        Value v_triple_1612 = k_nap();
        Value v_parts_1613 = k_nap();
        Value v_buf_1614 = k_nap();
        Value v_c_1615 = k_nap();
        Value _t1617 = args[0];
        v_src_1609 = _t1617;
        Value _t1618 = args[1];
        v_i_1610 = _t1618;
        Value _t1619 = args[2];
        v_line_1611 = _t1619;
        Value _t1620 = args[3];
        v_triple_1612 = _t1620;
        Value _t1621 = args[4];
        v_parts_1613 = _t1621;
        Value _t1622 = args[5];
        v_buf_1614 = _t1622;
        Value _t1623 = args[6];
        v_c_1615 = _t1623;
        return ({  ({ Value _t1624 = ({ Value _t1625 = v_triple_1612; int _t1626 = k_need_bool(_t1625, "and", 187); (_t1626 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t1627 = k_bound(g_m1_starts_at, "starts_at", 187); Value _t1628 = v_src_1609; Value _t1629 = v_i_1610; Value _t1630 = k_string_n("\"\"\"", 3); Value _t1631[] = {_t1628, _t1629, _t1630}; k_apply(_t1627, _t1631, 3, NULL, NULL, 0, 187); }), "and", 187))); }); if (_t1624.kind != K_BOOL) k_error(187, "if condition must be true or false"); (_t1624.i ? ({ Value _t1632 = k_bound(g_m1_finish_string, "finish_string", 187); Value _t1633 = ({ Value _t1634 = v_i_1610; Value _t1635 = k_int(3LL); k_binary(KOP_ADD, _t1634, _t1635, 187); }); Value _t1636 = v_line_1611; Value _t1637 = v_parts_1613; Value _t1638 = v_buf_1614; Value _t1639[] = {_t1633, _t1636, _t1637, _t1638}; k_tailcall(_t1632, _t1639, 4, NULL, NULL, 0, 187); }) : ({ Value _t1640 = ({ Value _t1641 = ({ Value _t1643 = v_triple_1612; k_bool(!k_need_bool(_t1643, "not", 187)); }); int _t1642 = k_need_bool(_t1641, "and", 187); (_t1642 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t1644 = v_c_1615; Value _t1645 = k_string_n("\"", 1); k_binary(KOP_EQ, _t1644, _t1645, 187); }), "and", 187))); }); if (_t1640.kind != K_BOOL) k_error(187, "if condition must be true or false"); (_t1640.i ? ({ Value _t1646 = k_bound(g_m1_finish_string, "finish_string", 187); Value _t1647 = ({ Value _t1648 = v_i_1610; Value _t1649 = k_int(1LL); k_binary(KOP_ADD, _t1648, _t1649, 187); }); Value _t1650 = v_line_1611; Value _t1651 = v_parts_1613; Value _t1652 = v_buf_1614; Value _t1653[] = {_t1647, _t1650, _t1651, _t1652}; k_tailcall(_t1646, _t1653, 4, NULL, NULL, 0, 187); }) : ({ Value _t1654 = ({ Value _t1655 = ({ Value _t1657 = v_c_1615; Value _t1658 = k_string_n("\\", 1); k_binary(KOP_EQ, _t1657, _t1658, 187); }); int _t1656 = k_need_bool(_t1655, "and", 187); (_t1656 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t1659 = ({ Value _t1661 = v_i_1610; Value _t1662 = k_int(1LL); k_binary(KOP_ADD, _t1661, _t1662, 187); }); Value _t1660 = ({ Value _t1663 = g_b_m1_len; Value _t1664 = v_src_1609; Value _t1665[] = {_t1664}; k_apply(_t1663, _t1665, 1, NULL, NULL, 0, 187); }); k_binary(KOP_LT, _t1659, _t1660, 187); }), "and", 187))); }); if (_t1654.kind != K_BOOL) k_error(187, "if condition must be true or false"); (_t1654.i ? ({ Value _t1666 = k_bound(g_m1_scan_escape, "scan_escape", 187); Value _t1667 = v_src_1609; Value _t1668 = v_i_1610; Value _t1669 = v_line_1611; Value _t1670 = v_triple_1612; Value _t1671 = v_parts_1613; Value _t1672 = v_buf_1614; Value _t1673[] = {_t1667, _t1668, _t1669, _t1670, _t1671, _t1672}; k_tailcall(_t1666, _t1673, 6, NULL, NULL, 0, 187); }) : ({ Value _t1674 = ({ Value _t1675 = v_c_1615; Value _t1676 = k_string_n("{", 1); k_binary(KOP_EQ, _t1675, _t1676, 187); }); if (_t1674.kind != K_BOOL) k_error(187, "if condition must be true or false"); (_t1674.i ? ({ Value _t1677 = k_bound(g_m1_scan_interp, "scan_interp", 187); Value _t1678 = v_src_1609; Value _t1679 = v_i_1610; Value _t1680 = v_line_1611; Value _t1681 = v_triple_1612; Value _t1682 = v_parts_1613; Value _t1683 = v_buf_1614; Value _t1684[] = {_t1678, _t1679, _t1680, _t1681, _t1682, _t1683}; k_tailcall(_t1677, _t1684, 6, NULL, NULL, 0, 187); }) : ({ Value _t1685 = ({ Value _t1686 = ({ Value _t1688 = v_c_1615; Value _t1689 = k_string_n("}", 1); k_binary(KOP_EQ, _t1688, _t1689, 187); }); int _t1687 = k_need_bool(_t1686, "and", 187); (_t1687 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t1690 = k_bound(g_m1_starts_at, "starts_at", 187); Value _t1691 = v_src_1609; Value _t1692 = v_i_1610; Value _t1693 = k_string_n("}}", 2); Value _t1694[] = {_t1691, _t1692, _t1693}; k_apply(_t1690, _t1694, 3, NULL, NULL, 0, 187); }), "and", 187))); }); if (_t1685.kind != K_BOOL) k_error(187, "if condition must be true or false"); (_t1685.i ? ({ Value _t1695 = k_bound(g_m1_scan_brace_escape, "scan_brace_escape", 187); Value _t1696 = v_src_1609; Value _t1697 = v_i_1610; Value _t1698 = v_line_1611; Value _t1699 = v_triple_1612; Value _t1700 = v_parts_1613; Value _t1701 = v_buf_1614; Value _t1702 = k_string_n("}", 1); Value _t1703[] = {_t1696, _t1697, _t1698, _t1699, _t1700, _t1701, _t1702}; k_tailcall(_t1695, _t1703, 7, NULL, NULL, 0, 187); }) : ({ Value _t1704 = k_bound(g_m1_scan_plain_char, "scan_plain_char", 187); Value _t1705 = v_src_1609; Value _t1706 = v_i_1610; Value _t1707 = v_line_1611; Value _t1708 = v_triple_1612; Value _t1709 = v_parts_1613; Value _t1710 = v_buf_1614; Value _t1711 = v_c_1615; Value _t1712[] = {_t1705, _t1706, _t1707, _t1708, _t1709, _t1710, _t1711}; k_tailcall(_t1704, _t1712, 7, NULL, NULL, 0, 187); })); })); })); })); })); }); });
    }
    _next73: ;
    k_no_match("scan_string_char", args, 7, 186);
    return k_nap();
}

static Value fn_m1_scan_escape(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1712 = k_nap();
        Value v_i_1713 = k_nap();
        Value v_line_1714 = k_nap();
        Value v_triple_1715 = k_nap();
        Value v_parts_1716 = k_nap();
        Value v_buf_1717 = k_nap();
        Value _t1719 = args[0];
        v_src_1712 = _t1719;
        Value _t1720 = args[1];
        v_i_1713 = _t1720;
        Value _t1721 = args[2];
        v_line_1714 = _t1721;
        Value _t1722 = args[3];
        v_triple_1715 = _t1722;
        Value _t1723 = args[4];
        v_parts_1716 = _t1723;
        Value _t1724 = args[5];
        v_buf_1717 = _t1724;
        return ({ Value _t1725 = ({ Value _t1726 = v_src_1712; Value _t1727 = ({ Value _t1728 = v_i_1713; Value _t1729 = k_int(1LL); k_binary(KOP_ADD, _t1728, _t1729, 190); }); k_index(_t1726, _t1727, 0, 190); }); Value v_e_1729 = k_nap(); Value _t1731 = _t1725; v_e_1729 = _t1731; Value _t1732 = ({ Value _t1733 = ({ Value _t1734 = v_e_1729; Value _t1735 = k_string_n("n", 1); k_binary(KOP_EQ, _t1734, _t1735, 191); }); if (_t1733.kind != K_BOOL) k_error(191, "if condition must be true or false"); (_t1733.i ? k_string_n("\n", 1) : ({ Value _t1736 = ({ Value _t1737 = v_e_1729; Value _t1738 = k_string_n("t", 1); k_binary(KOP_EQ, _t1737, _t1738, 191); }); if (_t1736.kind != K_BOOL) k_error(191, "if condition must be true or false"); (_t1736.i ? k_string_n("\t", 1) : ({ Value _t1739 = ({ Value _t1740 = v_e_1729; Value _t1741 = k_string_n("r", 1); k_binary(KOP_EQ, _t1740, _t1741, 191); }); if (_t1739.kind != K_BOOL) k_error(191, "if condition must be true or false"); (_t1739.i ? k_string_n("\r", 1) : v_e_1729); })); })); }); Value v_decoded_1741 = k_nap(); Value _t1743 = _t1732; v_decoded_1741 = _t1743; (void)(({ Value _t1744 = g_b_m1_push; Value _t1745 = v_buf_1717; Value _t1746 = v_decoded_1741; Value _t1747[] = {_t1745, _t1746}; k_apply(_t1744, _t1747, 2, NULL, NULL, 0, 192); })); ({ Value _t1748 = k_bound(g_m1_scan_string, "scan_string", 193); Value _t1749 = v_src_1712; Value _t1750 = ({ Value _t1751 = v_i_1713; Value _t1752 = k_int(2LL); k_binary(KOP_ADD, _t1751, _t1752, 193); }); Value _t1753 = v_line_1714; Value _t1754 = v_triple_1715; Value _t1755 = v_parts_1716; Value _t1756 = v_buf_1717; Value _t1757[] = {_t1749, _t1750, _t1753, _t1754, _t1755, _t1756}; k_tailcall(_t1748, _t1757, 6, NULL, NULL, 0, 193); }); });
    }
    _next74: ;
    k_no_match("scan_escape", args, 6, 189);
    return k_nap();
}

static Value fn_m1_scan_interp(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1757 = k_nap();
        Value v_i_1758 = k_nap();
        Value v_line_1759 = k_nap();
        Value v_triple_1760 = k_nap();
        Value v_parts_1761 = k_nap();
        Value v_buf_1762 = k_nap();
        Value _t1764 = args[0];
        v_src_1757 = _t1764;
        Value _t1765 = args[1];
        v_i_1758 = _t1765;
        Value _t1766 = args[2];
        v_line_1759 = _t1766;
        Value _t1767 = args[3];
        v_triple_1760 = _t1767;
        Value _t1768 = args[4];
        v_parts_1761 = _t1768;
        Value _t1769 = args[5];
        v_buf_1762 = _t1769;
        return ({  ({ Value _t1770 = ({ Value _t1771 = k_bound(g_m1_starts_at, "starts_at", 196); Value _t1772 = v_src_1757; Value _t1773 = v_i_1758; Value _t1774 = k_string_n("{{", 2); Value _t1775[] = {_t1772, _t1773, _t1774}; k_apply(_t1771, _t1775, 3, NULL, NULL, 0, 196); }); if (_t1770.kind != K_BOOL) k_error(196, "if condition must be true or false"); (_t1770.i ? ({ Value _t1776 = k_bound(g_m1_scan_brace_escape, "scan_brace_escape", 196); Value _t1777 = v_src_1757; Value _t1778 = v_i_1758; Value _t1779 = v_line_1759; Value _t1780 = v_triple_1760; Value _t1781 = v_parts_1761; Value _t1782 = v_buf_1762; Value _t1783 = k_string_n("{", 1); Value _t1784[] = {_t1777, _t1778, _t1779, _t1780, _t1781, _t1782, _t1783}; k_tailcall(_t1776, _t1784, 7, NULL, NULL, 0, 196); }) : ({ Value _t1785 = k_bound(g_m1_scan_interp_expr, "scan_interp_expr", 196); Value _t1786 = v_src_1757; Value _t1787 = v_i_1758; Value _t1788 = v_line_1759; Value _t1789 = v_triple_1760; Value _t1790 = v_parts_1761; Value _t1791 = v_buf_1762; Value _t1792[] = {_t1786, _t1787, _t1788, _t1789, _t1790, _t1791}; k_tailcall(_t1785, _t1792, 6, NULL, NULL, 0, 196); })); }); });
    }
    _next75: ;
    k_no_match("scan_interp", args, 6, 195);
    return k_nap();
}

static Value fn_m1_scan_brace_escape(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1792 = k_nap();
        Value v_i_1793 = k_nap();
        Value v_line_1794 = k_nap();
        Value v_triple_1795 = k_nap();
        Value v_parts_1796 = k_nap();
        Value v_buf_1797 = k_nap();
        Value v_ch_1798 = k_nap();
        Value _t1800 = args[0];
        v_src_1792 = _t1800;
        Value _t1801 = args[1];
        v_i_1793 = _t1801;
        Value _t1802 = args[2];
        v_line_1794 = _t1802;
        Value _t1803 = args[3];
        v_triple_1795 = _t1803;
        Value _t1804 = args[4];
        v_parts_1796 = _t1804;
        Value _t1805 = args[5];
        v_buf_1797 = _t1805;
        Value _t1806 = args[6];
        v_ch_1798 = _t1806;
        return ({ (void)(({ Value _t1807 = g_b_m1_push; Value _t1808 = v_buf_1797; Value _t1809 = v_ch_1798; Value _t1810[] = {_t1808, _t1809}; k_apply(_t1807, _t1810, 2, NULL, NULL, 0, 199); })); ({ Value _t1811 = k_bound(g_m1_scan_string, "scan_string", 200); Value _t1812 = v_src_1792; Value _t1813 = ({ Value _t1814 = v_i_1793; Value _t1815 = k_int(2LL); k_binary(KOP_ADD, _t1814, _t1815, 200); }); Value _t1816 = v_line_1794; Value _t1817 = v_triple_1795; Value _t1818 = v_parts_1796; Value _t1819 = v_buf_1797; Value _t1820[] = {_t1812, _t1813, _t1816, _t1817, _t1818, _t1819}; k_tailcall(_t1811, _t1820, 6, NULL, NULL, 0, 200); }); });
    }
    _next76: ;
    k_no_match("scan_brace_escape", args, 7, 198);
    return k_nap();
}

static Value fn_m1_scan_interp_expr(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1820 = k_nap();
        Value v_i_1821 = k_nap();
        Value v_line_1822 = k_nap();
        Value v_triple_1823 = k_nap();
        Value v_parts_1824 = k_nap();
        Value v_buf_1825 = k_nap();
        Value _t1827 = args[0];
        v_src_1820 = _t1827;
        Value _t1828 = args[1];
        v_i_1821 = _t1828;
        Value _t1829 = args[2];
        v_line_1822 = _t1829;
        Value _t1830 = args[3];
        v_triple_1823 = _t1830;
        Value _t1831 = args[4];
        v_parts_1824 = _t1831;
        Value _t1832 = args[5];
        v_buf_1825 = _t1832;
        return ({ Value _t1833 = ({ Value _t1834 = k_bound(g_m1_find_close_brace, "find_close_brace", 203); Value _t1835 = v_src_1820; Value _t1836 = ({ Value _t1837 = v_i_1821; Value _t1838 = k_int(1LL); k_binary(KOP_ADD, _t1837, _t1838, 203); }); Value _t1839[] = {_t1835, _t1836}; k_apply(_t1834, _t1839, 2, NULL, NULL, 0, 203); }); Value v_j_1839 = k_nap(); Value _t1841 = _t1833; v_j_1839 = _t1841; (void)(({ Value _t1842 = k_bound(g_m1_flush_buf, "flush_buf", 204); Value _t1843 = v_parts_1824; Value _t1844 = v_buf_1825; Value _t1845[] = {_t1843, _t1844}; k_apply(_t1842, _t1845, 2, NULL, NULL, 0, 204); })); (void)(({ Value _t1846 = g_b_m1_push; Value _t1847 = v_parts_1824; Value _t1848 = ({ Value _t1849 = k_bound(g_m1_make_part, "make_part", 205); Value _t1850 = k_string_n("expr", 4); Value _t1851 = ({ Value _t1852 = g_b_m1_slice; Value _t1853 = v_src_1820; Value _t1854 = ({ Value _t1855 = v_i_1821; Value _t1856 = k_int(1LL); k_binary(KOP_ADD, _t1855, _t1856, 205); }); Value _t1857 = v_j_1839; Value _t1858[] = {_t1853, _t1854, _t1857}; k_apply(_t1852, _t1858, 3, NULL, NULL, 0, 205); }); Value _t1859[] = {_t1850, _t1851}; k_apply(_t1849, _t1859, 2, NULL, NULL, 0, 205); }); Value _t1860[] = {_t1847, _t1848}; k_apply(_t1846, _t1860, 2, NULL, NULL, 0, 205); })); ({ Value _t1861 = k_bound(g_m1_scan_string, "scan_string", 206); Value _t1862 = v_src_1820; Value _t1863 = ({ Value _t1864 = v_j_1839; Value _t1865 = k_int(1LL); k_binary(KOP_ADD, _t1864, _t1865, 206); }); Value _t1866 = v_line_1822; Value _t1867 = v_triple_1823; Value _t1868 = v_parts_1824; Value _t1869 = ({ Value _t1870[] = {k_nap()}; k_list_from(_t1870, 0); }); Value _t1871[] = {_t1862, _t1863, _t1866, _t1867, _t1868, _t1869}; k_tailcall(_t1861, _t1871, 6, NULL, NULL, 0, 206); }); });
    }
    _next77: ;
    k_no_match("scan_interp_expr", args, 6, 202);
    return k_nap();
}

static Value fn_m1_find_close_brace(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1871 = k_nap();
        Value v_i_1872 = k_nap();
        Value _t1874 = args[0];
        v_src_1871 = _t1874;
        Value _t1875 = args[1];
        v_i_1872 = _t1875;
        return ({ Value _t1876 = ({ Value _t1877 = ({ Value _t1879 = v_i_1872; Value _t1880 = ({ Value _t1881 = g_b_m1_len; Value _t1882 = v_src_1871; Value _t1883[] = {_t1882}; k_apply(_t1881, _t1883, 1, NULL, NULL, 0, 208); }); k_binary(KOP_GE, _t1879, _t1880, 208); }); int _t1878 = k_need_bool(_t1877, "or", 208); (_t1878 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t1884 = ({ Value _t1886 = v_src_1871; Value _t1887 = v_i_1872; k_index(_t1886, _t1887, 0, 208); }); Value _t1885 = k_string_n("}", 1); k_binary(KOP_EQ, _t1884, _t1885, 208); }), "or", 208))); }); if (_t1876.kind != K_BOOL) k_error(208, "if condition must be true or false"); (_t1876.i ? v_i_1872 : ({ Value _t1888 = k_bound(g_m1_find_close_brace, "find_close_brace", 208); Value _t1889 = v_src_1871; Value _t1890 = ({ Value _t1891 = v_i_1872; Value _t1892 = k_int(1LL); k_binary(KOP_ADD, _t1891, _t1892, 208); }); Value _t1893[] = {_t1889, _t1890}; k_tailcall(_t1888, _t1893, 2, NULL, NULL, 0, 208); })); });
    }
    _next78: ;
    k_no_match("find_close_brace", args, 2, 208);
    return k_nap();
}

static Value fn_m1_scan_plain_char(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_1893 = k_nap();
        Value v_i_1894 = k_nap();
        Value v_line_1895 = k_nap();
        Value v_triple_1896 = k_nap();
        Value v_parts_1897 = k_nap();
        Value v_buf_1898 = k_nap();
        Value v_c_1899 = k_nap();
        Value _t1901 = args[0];
        v_src_1893 = _t1901;
        Value _t1902 = args[1];
        v_i_1894 = _t1902;
        Value _t1903 = args[2];
        v_line_1895 = _t1903;
        Value _t1904 = args[3];
        v_triple_1896 = _t1904;
        Value _t1905 = args[4];
        v_parts_1897 = _t1905;
        Value _t1906 = args[5];
        v_buf_1898 = _t1906;
        Value _t1907 = args[6];
        v_c_1899 = _t1907;
        return ({ (void)(({ Value _t1908 = g_b_m1_push; Value _t1909 = v_buf_1898; Value _t1910 = v_c_1899; Value _t1911[] = {_t1909, _t1910}; k_apply(_t1908, _t1911, 2, NULL, NULL, 0, 211); })); ({ Value _t1912 = k_bound(g_m1_scan_string, "scan_string", 212); Value _t1913 = v_src_1893; Value _t1914 = ({ Value _t1915 = v_i_1894; Value _t1916 = k_int(1LL); k_binary(KOP_ADD, _t1915, _t1916, 212); }); Value _t1917 = ({ Value _t1918 = ({ Value _t1919 = v_c_1899; Value _t1920 = k_string_n("\n", 1); k_binary(KOP_EQ, _t1919, _t1920, 212); }); if (_t1918.kind != K_BOOL) k_error(212, "if condition must be true or false"); (_t1918.i ? ({ Value _t1921 = v_line_1895; Value _t1922 = k_int(1LL); k_binary(KOP_ADD, _t1921, _t1922, 212); }) : v_line_1895); }); Value _t1923 = v_triple_1896; Value _t1924 = v_parts_1897; Value _t1925 = v_buf_1898; Value _t1926[] = {_t1913, _t1914, _t1917, _t1923, _t1924, _t1925}; k_tailcall(_t1912, _t1926, 6, NULL, NULL, 0, 212); }); });
    }
    _next79: ;
    k_no_match("scan_plain_char", args, 7, 210);
    return k_nap();
}

static Value fn_m1_make_line(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_indent_1926 = k_nap();
        Value v_text_1927 = k_nap();
        Value v_no_1928 = k_nap();
        Value _t1930 = args[0];
        v_indent_1926 = _t1930;
        Value _t1931 = args[1];
        v_text_1927 = _t1931;
        Value _t1932 = args[2];
        v_no_1928 = _t1932;
        return ({ Value _t1933 = ({ Value _t1934[] = {k_nap()}; Value _t1935[] = {k_nap()}; k_dict_from(_t1934, _t1935, 0, 216); }); Value v_d_1935 = k_nap(); Value _t1937 = _t1933; v_d_1935 = _t1937; Value _t1938 = v_d_1935; Value _t1939 = k_string_n("indent", 6); Value _t1940 = v_indent_1926; k_mutate(_t1938, _t1939, _t1940, 217); Value _t1941 = v_d_1935; Value _t1942 = k_string_n("text", 4); Value _t1943 = v_text_1927; k_mutate(_t1941, _t1942, _t1943, 218); Value _t1944 = v_d_1935; Value _t1945 = k_string_n("no", 2); Value _t1946 = v_no_1928; k_mutate(_t1944, _t1945, _t1946, 219); v_d_1935; });
    }
    _next80: ;
    k_no_match("make_line", args, 3, 215);
    return k_nap();
}

static Value fn_m1_trim_left(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_1946 = k_nap();
        Value _t1948 = args[0];
        v_s_1946 = _t1948;
        return ({ Value _t1949 = ({ Value _t1950 = k_bound(g_m1_scan_spaces, "scan_spaces", 223); Value _t1951 = v_s_1946; Value _t1952 = k_int(0LL); Value _t1953[] = {_t1951, _t1952}; k_apply(_t1950, _t1953, 2, NULL, NULL, 0, 223); }); Value v_i_1953 = k_nap(); Value _t1955 = _t1949; v_i_1953 = _t1955; ({ Value _t1956 = g_b_m1_slice; Value _t1957 = v_s_1946; Value _t1958 = v_i_1953; Value _t1959 = ({ Value _t1960 = g_b_m1_len; Value _t1961 = v_s_1946; Value _t1962[] = {_t1961}; k_apply(_t1960, _t1962, 1, NULL, NULL, 0, 224); }); Value _t1963[] = {_t1957, _t1958, _t1959}; k_tailcall(_t1956, _t1963, 3, NULL, NULL, 0, 224); }); });
    }
    _next81: ;
    k_no_match("trim_left", args, 1, 222);
    return k_nap();
}

static Value fn_m1_scan_spaces(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_1963 = k_nap();
        Value v_i_1964 = k_nap();
        Value _t1966 = args[0];
        v_s_1963 = _t1966;
        Value _t1967 = args[1];
        v_i_1964 = _t1967;
        return ({ Value _t1968 = ({ Value _t1969 = ({ Value _t1971 = v_i_1964; Value _t1972 = ({ Value _t1973 = g_b_m1_len; Value _t1974 = v_s_1963; Value _t1975[] = {_t1974}; k_apply(_t1973, _t1975, 1, NULL, NULL, 0, 226); }); k_binary(KOP_LT, _t1971, _t1972, 226); }); int _t1970 = k_need_bool(_t1969, "and", 226); (_t1970 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t1976 = k_bound(g_m1_is_space, "is_space", 226); Value _t1977 = ({ Value _t1978 = v_s_1963; Value _t1979 = v_i_1964; k_index(_t1978, _t1979, 0, 226); }); Value _t1980[] = {_t1977}; k_apply(_t1976, _t1980, 1, NULL, NULL, 0, 226); }), "and", 226))); }); if (_t1968.kind != K_BOOL) k_error(226, "if condition must be true or false"); (_t1968.i ? ({ Value _t1981 = k_bound(g_m1_scan_spaces, "scan_spaces", 226); Value _t1982 = v_s_1963; Value _t1983 = ({ Value _t1984 = v_i_1964; Value _t1985 = k_int(1LL); k_binary(KOP_ADD, _t1984, _t1985, 226); }); Value _t1986[] = {_t1982, _t1983}; k_tailcall(_t1981, _t1986, 2, NULL, NULL, 0, 226); }) : v_i_1964); });
    }
    _next82: ;
    k_no_match("scan_spaces", args, 2, 226);
    return k_nap();
}

static Value fn_m1_trim_right(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_1986 = k_nap();
        Value _t1988 = args[0];
        v_s_1986 = _t1988;
        return ({ Value _t1989 = ({ Value _t1990 = k_bound(g_m1_scan_spaces_back, "scan_spaces_back", 229); Value _t1991 = v_s_1986; Value _t1992 = ({ Value _t1993 = g_b_m1_len; Value _t1994 = v_s_1986; Value _t1995[] = {_t1994}; k_apply(_t1993, _t1995, 1, NULL, NULL, 0, 229); }); Value _t1996[] = {_t1991, _t1992}; k_apply(_t1990, _t1996, 2, NULL, NULL, 0, 229); }); Value v_j_1996 = k_nap(); Value _t1998 = _t1989; v_j_1996 = _t1998; ({ Value _t1999 = g_b_m1_slice; Value _t2000 = v_s_1986; Value _t2001 = k_int(0LL); Value _t2002 = v_j_1996; Value _t2003[] = {_t2000, _t2001, _t2002}; k_tailcall(_t1999, _t2003, 3, NULL, NULL, 0, 230); }); });
    }
    _next83: ;
    k_no_match("trim_right", args, 1, 228);
    return k_nap();
}

static Value fn_m1_scan_spaces_back(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_2003 = k_nap();
        Value v_j_2004 = k_nap();
        Value _t2006 = args[0];
        v_s_2003 = _t2006;
        Value _t2007 = args[1];
        v_j_2004 = _t2007;
        return ({ Value _t2008 = ({ Value _t2009 = ({ Value _t2011 = v_j_2004; Value _t2012 = k_int(0LL); k_binary(KOP_GT, _t2011, _t2012, 232); }); int _t2010 = k_need_bool(_t2009, "and", 232); (_t2010 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t2013 = k_bound(g_m1_is_space, "is_space", 232); Value _t2014 = ({ Value _t2015 = v_s_2003; Value _t2016 = ({ Value _t2017 = v_j_2004; Value _t2018 = k_int(1LL); k_binary(KOP_SUB, _t2017, _t2018, 232); }); k_index(_t2015, _t2016, 0, 232); }); Value _t2019[] = {_t2014}; k_apply(_t2013, _t2019, 1, NULL, NULL, 0, 232); }), "and", 232))); }); if (_t2008.kind != K_BOOL) k_error(232, "if condition must be true or false"); (_t2008.i ? ({ Value _t2020 = k_bound(g_m1_scan_spaces_back, "scan_spaces_back", 232); Value _t2021 = v_s_2003; Value _t2022 = ({ Value _t2023 = v_j_2004; Value _t2024 = k_int(1LL); k_binary(KOP_SUB, _t2023, _t2024, 232); }); Value _t2025[] = {_t2021, _t2022}; k_tailcall(_t2020, _t2025, 2, NULL, NULL, 0, 232); }) : v_j_2004); });
    }
    _next84: ;
    k_no_match("scan_spaces_back", args, 2, 232);
    return k_nap();
}

static Value fn_m1_strip_text(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_2025 = k_nap();
        Value _t2027 = args[0];
        v_s_2025 = _t2027;
        return ({ Value _t2028 = g_b_m1_trim; Value _t2029 = v_s_2025; Value _t2030[] = {_t2029}; k_tailcall(_t2028, _t2030, 1, NULL, NULL, 0, 234); });
    }
    _next85: ;
    k_no_match("strip_text", args, 1, 234);
    return k_nap();
}

static Value fn_lambda_4(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_c_2037 = k_nap();
        Value _t2039 = args[0];
        v_c_2037 = _t2039;
        return ({ Value _t2040 = ({ Value _t2041 = v_c_2037; Value _t2042 = k_string_n("\t", 1); k_binary(KOP_EQ, _t2041, _t2042, 236); }); if (_t2040.kind != K_BOOL) k_error(236, "if condition must be true or false"); (_t2040.i ? k_string_n("  ", 2) : v_c_2037); });
    }
    _next87: ;
    k_no_match("<lambda>", args, 1, 236);
    return k_nap();
}

static Value fn_m1_expand_tabs(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_2030 = k_nap();
        Value _t2032 = args[0];
        v_s_2030 = _t2032;
        return ({ Value _t2033 = g_b_m1_join; Value _t2034 = k_string_n("", 0); Value _t2035 = ({ Value _t2036 = k_bound(g_m0_map, "map", 236); Value _t2037 = k_make_func(fn_lambda_4, k_capture(0), 0, "<lambda>", 1, fn_lambda_4_params, NULL, NULL, NULL, 0, NULL, 0); Value _t2043 = ({ Value _t2044 = g_b_m1_chars; Value _t2045 = v_s_2030; Value _t2046[] = {_t2045}; k_apply(_t2044, _t2046, 1, NULL, NULL, 0, 236); }); Value _t2047[] = {_t2037, _t2043}; k_apply(_t2036, _t2047, 2, NULL, NULL, 0, 236); }); Value _t2048[] = {_t2034, _t2035}; k_tailcall(_t2033, _t2048, 2, NULL, NULL, 0, 236); });
    }
    _next86: ;
    k_no_match("expand_tabs", args, 1, 236);
    return k_nap();
}

static Value fn_m1_count_indent(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_2048 = k_nap();
        Value _t2050 = args[0];
        v_s_2048 = _t2050;
        return ({ Value _t2051 = k_bound(g_m1_scan_spaces, "scan_spaces", 238); Value _t2052 = v_s_2048; Value _t2053 = k_int(0LL); Value _t2054[] = {_t2052, _t2053}; k_tailcall(_t2051, _t2054, 2, NULL, NULL, 0, 238); });
    }
    _next88: ;
    k_no_match("count_indent", args, 1, 238);
    return k_nap();
}

static Value fn_m1_split_physical(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_2054 = k_nap();
        Value _t2056 = args[0];
        v_src_2054 = _t2056;
        return ({ Value _t2057 = g_b_m1_split; Value _t2058 = v_src_2054; Value _t2059 = k_string_n("\n", 1); Value _t2060[] = {_t2058, _t2059}; k_tailcall(_t2057, _t2060, 2, NULL, NULL, 0, 240); });
    }
    _next89: ;
    k_no_match("split_physical", args, 1, 240);
    return k_nap();
}

static Value fn_m1_split_physical_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_2060 = k_nap();
        Value v_start_2061 = k_nap();
        Value v_i_2062 = k_nap();
        Value v_acc_2063 = k_nap();
        Value _t2065 = args[0];
        v_src_2060 = _t2065;
        Value _t2066 = args[1];
        v_start_2061 = _t2066;
        Value _t2067 = args[2];
        v_i_2062 = _t2067;
        Value _t2068 = args[3];
        v_acc_2063 = _t2068;
        return ({  ({ Value _t2069 = ({ Value _t2070 = v_i_2062; Value _t2071 = ({ Value _t2072 = g_b_m1_len; Value _t2073 = v_src_2060; Value _t2074[] = {_t2073}; k_apply(_t2072, _t2074, 1, NULL, NULL, 0, 243); }); k_binary(KOP_GE, _t2070, _t2071, 243); }); if (_t2069.kind != K_BOOL) k_error(243, "if condition must be true or false"); (_t2069.i ? ({ Value _t2075 = k_bound(g_m1_finish_physical, "finish_physical", 243); Value _t2076 = v_src_2060; Value _t2077 = v_start_2061; Value _t2078 = v_acc_2063; Value _t2079[] = {_t2076, _t2077, _t2078}; k_tailcall(_t2075, _t2079, 3, NULL, NULL, 0, 243); }) : ({ Value _t2080 = ({ Value _t2081 = ({ Value _t2083 = v_src_2060; Value _t2084 = v_i_2062; k_index(_t2083, _t2084, 0, 243); }); Value _t2082 = k_string_n("\n", 1); k_binary(KOP_EQ, _t2081, _t2082, 243); }); if (_t2080.kind != K_BOOL) k_error(243, "if condition must be true or false"); (_t2080.i ? ({ Value _t2085 = k_bound(g_m1_split_at_newline, "split_at_newline", 243); Value _t2086 = v_src_2060; Value _t2087 = v_start_2061; Value _t2088 = v_i_2062; Value _t2089 = v_acc_2063; Value _t2090[] = {_t2086, _t2087, _t2088, _t2089}; k_tailcall(_t2085, _t2090, 4, NULL, NULL, 0, 243); }) : ({ Value _t2091 = k_bound(g_m1_split_physical_loop, "split_physical_loop", 243); Value _t2092 = v_src_2060; Value _t2093 = v_start_2061; Value _t2094 = ({ Value _t2095 = v_i_2062; Value _t2096 = k_int(1LL); k_binary(KOP_ADD, _t2095, _t2096, 243); }); Value _t2097 = v_acc_2063; Value _t2098[] = {_t2092, _t2093, _t2094, _t2097}; k_tailcall(_t2091, _t2098, 4, NULL, NULL, 0, 243); })); })); }); });
    }
    _next90: ;
    k_no_match("split_physical_loop", args, 4, 242);
    return k_nap();
}

static Value fn_m1_finish_physical(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_2098 = k_nap();
        Value v_start_2099 = k_nap();
        Value v_acc_2100 = k_nap();
        Value _t2102 = args[0];
        v_src_2098 = _t2102;
        Value _t2103 = args[1];
        v_start_2099 = _t2103;
        Value _t2104 = args[2];
        v_acc_2100 = _t2104;
        return ({ (void)(({ Value _t2105 = g_b_m1_push; Value _t2106 = v_acc_2100; Value _t2107 = ({ Value _t2108 = g_b_m1_slice; Value _t2109 = v_src_2098; Value _t2110 = v_start_2099; Value _t2111 = ({ Value _t2112 = g_b_m1_len; Value _t2113 = v_src_2098; Value _t2114[] = {_t2113}; k_apply(_t2112, _t2114, 1, NULL, NULL, 0, 246); }); Value _t2115[] = {_t2109, _t2110, _t2111}; k_apply(_t2108, _t2115, 3, NULL, NULL, 0, 246); }); Value _t2116[] = {_t2106, _t2107}; k_apply(_t2105, _t2116, 2, NULL, NULL, 0, 246); })); v_acc_2100; });
    }
    _next91: ;
    k_no_match("finish_physical", args, 3, 245);
    return k_nap();
}

static Value fn_m1_split_at_newline(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_2116 = k_nap();
        Value v_start_2117 = k_nap();
        Value v_i_2118 = k_nap();
        Value v_acc_2119 = k_nap();
        Value _t2121 = args[0];
        v_src_2116 = _t2121;
        Value _t2122 = args[1];
        v_start_2117 = _t2122;
        Value _t2123 = args[2];
        v_i_2118 = _t2123;
        Value _t2124 = args[3];
        v_acc_2119 = _t2124;
        return ({ (void)(({ Value _t2125 = g_b_m1_push; Value _t2126 = v_acc_2119; Value _t2127 = ({ Value _t2128 = g_b_m1_slice; Value _t2129 = v_src_2116; Value _t2130 = v_start_2117; Value _t2131 = v_i_2118; Value _t2132[] = {_t2129, _t2130, _t2131}; k_apply(_t2128, _t2132, 3, NULL, NULL, 0, 250); }); Value _t2133[] = {_t2126, _t2127}; k_apply(_t2125, _t2133, 2, NULL, NULL, 0, 250); })); ({ Value _t2134 = k_bound(g_m1_split_physical_loop, "split_physical_loop", 251); Value _t2135 = v_src_2116; Value _t2136 = ({ Value _t2137 = v_i_2118; Value _t2138 = k_int(1LL); k_binary(KOP_ADD, _t2137, _t2138, 251); }); Value _t2139 = ({ Value _t2140 = v_i_2118; Value _t2141 = k_int(1LL); k_binary(KOP_ADD, _t2140, _t2141, 251); }); Value _t2142 = v_acc_2119; Value _t2143[] = {_t2135, _t2136, _t2139, _t2142}; k_tailcall(_t2134, _t2143, 4, NULL, NULL, 0, 251); }); });
    }
    _next92: ;
    k_no_match("split_at_newline", args, 4, 249);
    return k_nap();
}

static Value fn_m1_count_triple(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_2143 = k_nap();
        Value v_i_2144 = k_nap();
        Value v_acc_2145 = k_nap();
        Value _t2147 = args[0];
        v_s_2143 = _t2147;
        Value _t2148 = args[1];
        v_i_2144 = _t2148;
        Value _t2149 = args[2];
        v_acc_2145 = _t2149;
        return ({  ({ Value _t2150 = ({ Value _t2151 = v_i_2144; Value _t2152 = ({ Value _t2153 = g_b_m1_len; Value _t2154 = v_s_2143; Value _t2155[] = {_t2154}; k_apply(_t2153, _t2155, 1, NULL, NULL, 0, 254); }); k_binary(KOP_GE, _t2151, _t2152, 254); }); if (_t2150.kind != K_BOOL) k_error(254, "if condition must be true or false"); (_t2150.i ? v_acc_2145 : ({ Value _t2156 = ({ Value _t2157 = k_bound(g_m1_starts_at, "starts_at", 254); Value _t2158 = v_s_2143; Value _t2159 = v_i_2144; Value _t2160 = k_string_n("\"\"\"", 3); Value _t2161[] = {_t2158, _t2159, _t2160}; k_apply(_t2157, _t2161, 3, NULL, NULL, 0, 254); }); if (_t2156.kind != K_BOOL) k_error(254, "if condition must be true or false"); (_t2156.i ? ({ Value _t2162 = k_bound(g_m1_count_triple, "count_triple", 254); Value _t2163 = v_s_2143; Value _t2164 = ({ Value _t2165 = v_i_2144; Value _t2166 = k_int(3LL); k_binary(KOP_ADD, _t2165, _t2166, 254); }); Value _t2167 = ({ Value _t2168 = v_acc_2145; Value _t2169 = k_int(1LL); k_binary(KOP_ADD, _t2168, _t2169, 254); }); Value _t2170[] = {_t2163, _t2164, _t2167}; k_tailcall(_t2162, _t2170, 3, NULL, NULL, 0, 254); }) : ({ Value _t2171 = k_bound(g_m1_count_triple, "count_triple", 254); Value _t2172 = v_s_2143; Value _t2173 = ({ Value _t2174 = v_i_2144; Value _t2175 = k_int(1LL); k_binary(KOP_ADD, _t2174, _t2175, 254); }); Value _t2176 = v_acc_2145; Value _t2177[] = {_t2172, _t2173, _t2176}; k_tailcall(_t2171, _t2177, 3, NULL, NULL, 0, 254); })); })); }); });
    }
    _next93: ;
    k_no_match("count_triple", args, 3, 253);
    return k_nap();
}

static Value fn_m1_bracket_depth(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_2177 = k_nap();
        Value _t2179 = args[0];
        v_s_2177 = _t2179;
        return ({ Value _t2180 = k_bound(g_m1_scan_depth, "scan_depth", 256); Value _t2181 = v_s_2177; Value _t2182 = k_int(0LL); Value _t2183 = k_int(0LL); Value _t2184 = k_bool(0); Value _t2185 = k_bool(0); Value _t2186[] = {_t2181, _t2182, _t2183, _t2184, _t2185}; k_tailcall(_t2180, _t2186, 5, NULL, NULL, 0, 256); });
    }
    _next94: ;
    k_no_match("bracket_depth", args, 1, 256);
    return k_nap();
}

static Value fn_m1_scan_depth(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_2186 = k_nap();
        Value v_i_2187 = k_nap();
        Value v_depth_2188 = k_nap();
        Value v_in_str_2189 = k_nap();
        Value v_escape_2190 = k_nap();
        Value _t2192 = args[0];
        v_s_2186 = _t2192;
        Value _t2193 = args[1];
        v_i_2187 = _t2193;
        Value _t2194 = args[2];
        v_depth_2188 = _t2194;
        Value _t2195 = args[3];
        v_in_str_2189 = _t2195;
        Value _t2196 = args[4];
        v_escape_2190 = _t2196;
        return ({  ({ Value _t2197 = ({ Value _t2198 = v_i_2187; Value _t2199 = ({ Value _t2200 = g_b_m1_len; Value _t2201 = v_s_2186; Value _t2202[] = {_t2201}; k_apply(_t2200, _t2202, 1, NULL, NULL, 0, 259); }); k_binary(KOP_GE, _t2198, _t2199, 259); }); if (_t2197.kind != K_BOOL) k_error(259, "if condition must be true or false"); (_t2197.i ? v_depth_2188 : ({ Value _t2203 = k_bound(g_m1_scan_depth_char, "scan_depth_char", 259); Value _t2204 = v_s_2186; Value _t2205 = v_i_2187; Value _t2206 = v_depth_2188; Value _t2207 = v_in_str_2189; Value _t2208 = v_escape_2190; Value _t2209 = ({ Value _t2210 = v_s_2186; Value _t2211 = v_i_2187; k_index(_t2210, _t2211, 0, 259); }); Value _t2212[] = {_t2204, _t2205, _t2206, _t2207, _t2208, _t2209}; k_tailcall(_t2203, _t2212, 6, NULL, NULL, 0, 259); })); }); });
    }
    _next95: ;
    k_no_match("scan_depth", args, 5, 258);
    return k_nap();
}

static Value fn_m1_scan_depth_char(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_2212 = k_nap();
        Value v_i_2213 = k_nap();
        Value v_depth_2214 = k_nap();
        Value v_in_str_2215 = k_nap();
        Value v_escape_2216 = k_nap();
        Value v_c_2217 = k_nap();
        Value _t2219 = args[0];
        v_s_2212 = _t2219;
        Value _t2220 = args[1];
        v_i_2213 = _t2220;
        Value _t2221 = args[2];
        v_depth_2214 = _t2221;
        Value _t2222 = args[3];
        v_in_str_2215 = _t2222;
        Value _t2223 = args[4];
        v_escape_2216 = _t2223;
        Value _t2224 = args[5];
        v_c_2217 = _t2224;
        return ({  ({ Value _t2225 = v_escape_2216; if (_t2225.kind != K_BOOL) k_error(262, "if condition must be true or false"); (_t2225.i ? ({ Value _t2226 = k_bound(g_m1_scan_depth, "scan_depth", 262); Value _t2227 = v_s_2212; Value _t2228 = ({ Value _t2229 = v_i_2213; Value _t2230 = k_int(1LL); k_binary(KOP_ADD, _t2229, _t2230, 262); }); Value _t2231 = v_depth_2214; Value _t2232 = v_in_str_2215; Value _t2233 = k_bool(0); Value _t2234[] = {_t2227, _t2228, _t2231, _t2232, _t2233}; k_tailcall(_t2226, _t2234, 5, NULL, NULL, 0, 262); }) : ({ Value _t2235 = ({ Value _t2236 = v_in_str_2215; int _t2237 = k_need_bool(_t2236, "and", 262); (_t2237 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t2238 = v_c_2217; Value _t2239 = k_string_n("\\", 1); k_binary(KOP_EQ, _t2238, _t2239, 262); }), "and", 262))); }); if (_t2235.kind != K_BOOL) k_error(262, "if condition must be true or false"); (_t2235.i ? ({ Value _t2240 = k_bound(g_m1_scan_depth, "scan_depth", 262); Value _t2241 = v_s_2212; Value _t2242 = ({ Value _t2243 = v_i_2213; Value _t2244 = k_int(1LL); k_binary(KOP_ADD, _t2243, _t2244, 262); }); Value _t2245 = v_depth_2214; Value _t2246 = v_in_str_2215; Value _t2247 = k_bool(1); Value _t2248[] = {_t2241, _t2242, _t2245, _t2246, _t2247}; k_tailcall(_t2240, _t2248, 5, NULL, NULL, 0, 262); }) : ({ Value _t2249 = ({ Value _t2250 = v_c_2217; Value _t2251 = k_string_n("\"", 1); k_binary(KOP_EQ, _t2250, _t2251, 262); }); if (_t2249.kind != K_BOOL) k_error(262, "if condition must be true or false"); (_t2249.i ? ({ Value _t2252 = k_bound(g_m1_scan_depth, "scan_depth", 262); Value _t2253 = v_s_2212; Value _t2254 = ({ Value _t2255 = v_i_2213; Value _t2256 = k_int(1LL); k_binary(KOP_ADD, _t2255, _t2256, 262); }); Value _t2257 = v_depth_2214; Value _t2258 = ({ Value _t2259 = v_in_str_2215; k_bool(!k_need_bool(_t2259, "not", 262)); }); Value _t2260 = k_bool(0); Value _t2261[] = {_t2253, _t2254, _t2257, _t2258, _t2260}; k_tailcall(_t2252, _t2261, 5, NULL, NULL, 0, 262); }) : ({ Value _t2262 = v_in_str_2215; if (_t2262.kind != K_BOOL) k_error(262, "if condition must be true or false"); (_t2262.i ? ({ Value _t2263 = k_bound(g_m1_scan_depth, "scan_depth", 262); Value _t2264 = v_s_2212; Value _t2265 = ({ Value _t2266 = v_i_2213; Value _t2267 = k_int(1LL); k_binary(KOP_ADD, _t2266, _t2267, 262); }); Value _t2268 = v_depth_2214; Value _t2269 = v_in_str_2215; Value _t2270 = k_bool(0); Value _t2271[] = {_t2264, _t2265, _t2268, _t2269, _t2270}; k_tailcall(_t2263, _t2271, 5, NULL, NULL, 0, 262); }) : ({ Value _t2272 = ({ Value _t2273 = v_c_2217; Value _t2274 = k_string_n("#", 1); k_binary(KOP_EQ, _t2273, _t2274, 262); }); if (_t2272.kind != K_BOOL) k_error(262, "if condition must be true or false"); (_t2272.i ? v_depth_2214 : ({ Value _t2275 = k_bound(g_m1_scan_depth_bracket, "scan_depth_bracket", 262); Value _t2276 = v_s_2212; Value _t2277 = v_i_2213; Value _t2278 = v_depth_2214; Value _t2279 = v_c_2217; Value _t2280[] = {_t2276, _t2277, _t2278, _t2279}; k_tailcall(_t2275, _t2280, 4, NULL, NULL, 0, 262); })); })); })); })); })); }); });
    }
    _next96: ;
    k_no_match("scan_depth_char", args, 6, 261);
    return k_nap();
}

static Value fn_m1_scan_depth_bracket(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_2280 = k_nap();
        Value v_i_2281 = k_nap();
        Value v_depth_2282 = k_nap();
        Value v_c_2283 = k_nap();
        Value _t2285 = args[0];
        v_s_2280 = _t2285;
        Value _t2286 = args[1];
        v_i_2281 = _t2286;
        Value _t2287 = args[2];
        v_depth_2282 = _t2287;
        Value _t2288 = args[3];
        v_c_2283 = _t2288;
        return ({ Value _t2289 = ({ Value _t2290 = ({ Value _t2291 = ({ Value _t2293 = ({ Value _t2295 = v_c_2283; Value _t2296 = k_string_n("(", 1); k_binary(KOP_EQ, _t2295, _t2296, 265); }); int _t2294 = k_need_bool(_t2293, "or", 265); (_t2294 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t2297 = v_c_2283; Value _t2298 = k_string_n("[", 1); k_binary(KOP_EQ, _t2297, _t2298, 265); }), "or", 265))); }); int _t2292 = k_need_bool(_t2291, "or", 265); (_t2292 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t2299 = v_c_2283; Value _t2300 = k_string_n("{", 1); k_binary(KOP_EQ, _t2299, _t2300, 265); }), "or", 265))); }); if (_t2290.kind != K_BOOL) k_error(265, "if condition must be true or false"); (_t2290.i ? ({ Value _t2301 = v_depth_2282; Value _t2302 = k_int(1LL); k_binary(KOP_ADD, _t2301, _t2302, 265); }) : ({ Value _t2303 = ({ Value _t2304 = ({ Value _t2306 = ({ Value _t2308 = v_c_2283; Value _t2309 = k_string_n(")", 1); k_binary(KOP_EQ, _t2308, _t2309, 265); }); int _t2307 = k_need_bool(_t2306, "or", 265); (_t2307 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t2310 = v_c_2283; Value _t2311 = k_string_n("]", 1); k_binary(KOP_EQ, _t2310, _t2311, 265); }), "or", 265))); }); int _t2305 = k_need_bool(_t2304, "or", 265); (_t2305 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t2312 = v_c_2283; Value _t2313 = k_string_n("}", 1); k_binary(KOP_EQ, _t2312, _t2313, 265); }), "or", 265))); }); if (_t2303.kind != K_BOOL) k_error(265, "if condition must be true or false"); (_t2303.i ? ({ Value _t2314 = v_depth_2282; Value _t2315 = k_int(1LL); k_binary(KOP_SUB, _t2314, _t2315, 265); }) : v_depth_2282); })); }); Value v_next_depth_2315 = k_nap(); Value _t2317 = _t2289; v_next_depth_2315 = _t2317; ({ Value _t2318 = k_bound(g_m1_scan_depth, "scan_depth", 266); Value _t2319 = v_s_2280; Value _t2320 = ({ Value _t2321 = v_i_2281; Value _t2322 = k_int(1LL); k_binary(KOP_ADD, _t2321, _t2322, 266); }); Value _t2323 = v_next_depth_2315; Value _t2324 = k_bool(0); Value _t2325 = k_bool(0); Value _t2326[] = {_t2319, _t2320, _t2323, _t2324, _t2325}; k_tailcall(_t2318, _t2326, 5, NULL, NULL, 0, 266); }); });
    }
    _next97: ;
    k_no_match("scan_depth_bracket", args, 4, 264);
    return k_nap();
}

static Value fn_m1_has_brackets(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_text_2326 = k_nap();
        Value _t2328 = args[0];
        v_text_2326 = _t2328;
        return ({ Value _t2329 = ({ Value _t2331 = ({ Value _t2333 = ({ Value _t2335 = ({ Value _t2337 = ({ Value _t2339 = g_b_m1_contains; Value _t2340 = v_text_2326; Value _t2341 = k_string_n("[", 1); Value _t2342[] = {_t2340, _t2341}; k_apply(_t2339, _t2342, 2, NULL, NULL, 0, 268); }); int _t2338 = k_need_bool(_t2337, "or", 268); (_t2338 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t2343 = g_b_m1_contains; Value _t2344 = v_text_2326; Value _t2345 = k_string_n("{", 1); Value _t2346[] = {_t2344, _t2345}; k_apply(_t2343, _t2346, 2, NULL, NULL, 0, 268); }), "or", 268))); }); int _t2336 = k_need_bool(_t2335, "or", 268); (_t2336 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t2347 = g_b_m1_contains; Value _t2348 = v_text_2326; Value _t2349 = k_string_n("(", 1); Value _t2350[] = {_t2348, _t2349}; k_apply(_t2347, _t2350, 2, NULL, NULL, 0, 268); }), "or", 268))); }); int _t2334 = k_need_bool(_t2333, "or", 268); (_t2334 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t2351 = g_b_m1_contains; Value _t2352 = v_text_2326; Value _t2353 = k_string_n("]", 1); Value _t2354[] = {_t2352, _t2353}; k_apply(_t2351, _t2354, 2, NULL, NULL, 0, 268); }), "or", 268))); }); int _t2332 = k_need_bool(_t2331, "or", 268); (_t2332 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t2355 = g_b_m1_contains; Value _t2356 = v_text_2326; Value _t2357 = k_string_n("}", 1); Value _t2358[] = {_t2356, _t2357}; k_apply(_t2355, _t2358, 2, NULL, NULL, 0, 268); }), "or", 268))); }); int _t2330 = k_need_bool(_t2329, "or", 268); (_t2330 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t2359 = g_b_m1_contains; Value _t2360 = v_text_2326; Value _t2361 = k_string_n(")", 1); Value _t2362[] = {_t2360, _t2361}; k_apply(_t2359, _t2362, 2, NULL, NULL, 0, 268); }), "or", 268))); });
    }
    _next98: ;
    k_no_match("has_brackets", args, 1, 268);
    return k_nap();
}

static Value fn_m1_logical_lines(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_2362 = k_nap();
        Value _t2364 = args[0];
        v_src_2362 = _t2364;
        return ({ Value _t2365 = k_bound(g_m1_process_lines, "process_lines", 270); Value _t2366 = ({ Value _t2367 = k_bound(g_m1_split_physical, "split_physical", 270); Value _t2368 = v_src_2362; Value _t2369[] = {_t2368}; k_apply(_t2367, _t2369, 1, NULL, NULL, 0, 270); }); Value _t2370 = k_int(0LL); Value _t2371 = ({ Value _t2372[] = {k_nap()}; k_list_from(_t2372, 0); }); Value _t2373 = k_bound(g_m1_nap_value, "nap_value", 270); Value _t2374 = k_int(0LL); Value _t2375 = k_int(0LL); Value _t2376 = k_bool(0); Value _t2377[] = {_t2366, _t2370, _t2371, _t2373, _t2374, _t2375, _t2376}; k_tailcall(_t2365, _t2377, 7, NULL, NULL, 0, 270); });
    }
    _next99: ;
    k_no_match("logical_lines", args, 1, 270);
    return k_nap();
}

static Value fn_m1_process_lines(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_phys_2377 = k_nap();
        Value v_i_2378 = k_nap();
        Value v_acc_2379 = k_nap();
        Value v_current_2380 = k_nap();
        Value v_start_no_2381 = k_nap();
        Value v_indent_2382 = k_nap();
        Value v_triple_2383 = k_nap();
        Value _t2385 = args[0];
        v_phys_2377 = _t2385;
        Value _t2386 = args[1];
        v_i_2378 = _t2386;
        Value _t2387 = args[2];
        v_acc_2379 = _t2387;
        Value _t2388 = args[3];
        v_current_2380 = _t2388;
        Value _t2389 = args[4];
        v_start_no_2381 = _t2389;
        Value _t2390 = args[5];
        v_indent_2382 = _t2390;
        Value _t2391 = args[6];
        v_triple_2383 = _t2391;
        return ({  ({ Value _t2392 = ({ Value _t2393 = v_i_2378; Value _t2394 = ({ Value _t2395 = g_b_m1_len; Value _t2396 = v_phys_2377; Value _t2397[] = {_t2396}; k_apply(_t2395, _t2397, 1, NULL, NULL, 0, 273); }); k_binary(KOP_GE, _t2393, _t2394, 273); }); if (_t2392.kind != K_BOOL) k_error(273, "if condition must be true or false"); (_t2392.i ? ({ Value _t2398 = k_bound(g_m1_finish_lines, "finish_lines", 273); Value _t2399 = v_acc_2379; Value _t2400 = v_current_2380; Value _t2401 = v_start_no_2381; Value _t2402 = v_indent_2382; Value _t2403[] = {_t2399, _t2400, _t2401, _t2402}; k_tailcall(_t2398, _t2403, 4, NULL, NULL, 0, 273); }) : ({ Value _t2404 = k_bound(g_m1_process_one_line, "process_one_line", 273); Value _t2405 = v_phys_2377; Value _t2406 = v_i_2378; Value _t2407 = v_acc_2379; Value _t2408 = v_current_2380; Value _t2409 = v_start_no_2381; Value _t2410 = v_indent_2382; Value _t2411 = v_triple_2383; Value _t2412[] = {_t2405, _t2406, _t2407, _t2408, _t2409, _t2410, _t2411}; k_tailcall(_t2404, _t2412, 7, NULL, NULL, 0, 273); })); }); });
    }
    _next100: ;
    k_no_match("process_lines", args, 7, 272);
    return k_nap();
}

static Value fn_m1_finish_lines(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_acc_2412 = k_nap();
        Value v_current_2413 = k_nap();
        Value v_start_no_2414 = k_nap();
        Value v_indent_2415 = k_nap();
        Value _t2417 = args[0];
        v_acc_2412 = _t2417;
        Value _t2418 = args[1];
        v_current_2413 = _t2418;
        Value _t2419 = args[2];
        v_start_no_2414 = _t2419;
        Value _t2420 = args[3];
        v_indent_2415 = _t2420;
        return ({  ({ Value _t2421 = ({ Value _t2422 = k_bound(g_m1_is_nap, "is_nap", 276); Value _t2423 = v_current_2413; Value _t2424[] = {_t2423}; k_apply(_t2422, _t2424, 1, NULL, NULL, 0, 276); }); if (_t2421.kind != K_BOOL) k_error(276, "if condition must be true or false"); (_t2421.i ? v_acc_2412 : ({ Value _t2425 = k_bound(g_m1_push_line, "push_line", 276); Value _t2426 = v_acc_2412; Value _t2427 = v_current_2413; Value _t2428 = v_start_no_2414; Value _t2429 = v_indent_2415; Value _t2430[] = {_t2426, _t2427, _t2428, _t2429}; k_tailcall(_t2425, _t2430, 4, NULL, NULL, 0, 276); })); }); });
    }
    _next101: ;
    k_no_match("finish_lines", args, 4, 275);
    return k_nap();
}

static Value fn_m1_push_line(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_acc_2430 = k_nap();
        Value v_text_2431 = k_nap();
        Value v_start_no_2432 = k_nap();
        Value v_indent_2433 = k_nap();
        Value _t2435 = args[0];
        v_acc_2430 = _t2435;
        Value _t2436 = args[1];
        v_text_2431 = _t2436;
        Value _t2437 = args[2];
        v_start_no_2432 = _t2437;
        Value _t2438 = args[3];
        v_indent_2433 = _t2438;
        return ({ (void)(({ Value _t2439 = g_b_m1_push; Value _t2440 = v_acc_2430; Value _t2441 = ({ Value _t2442 = k_bound(g_m1_make_line, "make_line", 279); Value _t2443 = v_indent_2433; Value _t2444 = v_text_2431; Value _t2445 = v_start_no_2432; Value _t2446[] = {_t2443, _t2444, _t2445}; k_apply(_t2442, _t2446, 3, NULL, NULL, 0, 279); }); Value _t2447[] = {_t2440, _t2441}; k_apply(_t2439, _t2447, 2, NULL, NULL, 0, 279); })); v_acc_2430; });
    }
    _next102: ;
    k_no_match("push_line", args, 4, 278);
    return k_nap();
}

static Value fn_m1_process_one_line(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_phys_2447 = k_nap();
        Value v_i_2448 = k_nap();
        Value v_acc_2449 = k_nap();
        Value v_current_2450 = k_nap();
        Value v_start_no_2451 = k_nap();
        Value v_indent_2452 = k_nap();
        Value v_triple_2453 = k_nap();
        Value _t2455 = args[0];
        v_phys_2447 = _t2455;
        Value _t2456 = args[1];
        v_i_2448 = _t2456;
        Value _t2457 = args[2];
        v_acc_2449 = _t2457;
        Value _t2458 = args[3];
        v_current_2450 = _t2458;
        Value _t2459 = args[4];
        v_start_no_2451 = _t2459;
        Value _t2460 = args[5];
        v_indent_2452 = _t2460;
        Value _t2461 = args[6];
        v_triple_2453 = _t2461;
        return ({ Value _t2462 = ({ Value _t2463 = k_bound(g_m1_expand_tabs, "expand_tabs", 283); Value _t2464 = ({ Value _t2465 = v_phys_2447; Value _t2466 = v_i_2448; k_index(_t2465, _t2466, 0, 283); }); Value _t2467[] = {_t2464}; k_apply(_t2463, _t2467, 1, NULL, NULL, 0, 283); }); Value v_raw_2467 = k_nap(); Value _t2469 = _t2462; v_raw_2467 = _t2469; ({ Value _t2470 = ({ Value _t2471 = k_bound(g_m1_is_nap, "is_nap", 284); Value _t2472 = v_current_2450; Value _t2473[] = {_t2472}; k_apply(_t2471, _t2473, 1, NULL, NULL, 0, 284); }); if (_t2470.kind != K_BOOL) k_error(284, "if condition must be true or false"); (_t2470.i ? ({ Value _t2474 = k_bound(g_m1_start_logical, "start_logical", 284); Value _t2475 = v_phys_2447; Value _t2476 = v_i_2448; Value _t2477 = v_acc_2449; Value _t2478 = v_raw_2467; Value _t2479[] = {_t2475, _t2476, _t2477, _t2478}; k_tailcall(_t2474, _t2479, 4, NULL, NULL, 0, 284); }) : ({ Value _t2480 = k_bound(g_m1_continue_logical, "continue_logical", 284); Value _t2481 = v_phys_2447; Value _t2482 = v_i_2448; Value _t2483 = v_acc_2449; Value _t2484 = v_current_2450; Value _t2485 = v_start_no_2451; Value _t2486 = v_indent_2452; Value _t2487 = v_triple_2453; Value _t2488 = v_raw_2467; Value _t2489[] = {_t2481, _t2482, _t2483, _t2484, _t2485, _t2486, _t2487, _t2488}; k_tailcall(_t2480, _t2489, 8, NULL, NULL, 0, 284); })); }); });
    }
    _next103: ;
    k_no_match("process_one_line", args, 7, 282);
    return k_nap();
}

static Value fn_m1_start_logical(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_phys_2489 = k_nap();
        Value v_i_2490 = k_nap();
        Value v_acc_2491 = k_nap();
        Value v_raw_2492 = k_nap();
        Value _t2494 = args[0];
        v_phys_2489 = _t2494;
        Value _t2495 = args[1];
        v_i_2490 = _t2495;
        Value _t2496 = args[2];
        v_acc_2491 = _t2496;
        Value _t2497 = args[3];
        v_raw_2492 = _t2497;
        return ({ Value _t2498 = ({ Value _t2499 = k_bound(g_m1_strip_text, "strip_text", 287); Value _t2500 = v_raw_2492; Value _t2501[] = {_t2500}; k_apply(_t2499, _t2501, 1, NULL, NULL, 0, 287); }); Value v_text_2501 = k_nap(); Value _t2503 = _t2498; v_text_2501 = _t2503; Value _t2504 = ({ Value _t2505 = ({ Value _t2507 = g_b_m1_contains; Value _t2508 = v_text_2501; Value _t2509 = k_string_n("\"\"\"", 3); Value _t2510[] = {_t2508, _t2509}; k_apply(_t2507, _t2510, 2, NULL, NULL, 0, 288); }); int _t2506 = k_need_bool(_t2505, "and", 288); (_t2506 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t2511 = ({ Value _t2513 = ({ Value _t2515 = k_bound(g_m1_count_triple, "count_triple", 288); Value _t2516 = v_text_2501; Value _t2517 = k_int(0LL); Value _t2518 = k_int(0LL); Value _t2519[] = {_t2516, _t2517, _t2518}; k_apply(_t2515, _t2519, 3, NULL, NULL, 0, 288); }); Value _t2514 = k_int(2LL); k_binary(KOP_MOD, _t2513, _t2514, 288); }); Value _t2512 = k_int(1LL); k_binary(KOP_EQ, _t2511, _t2512, 288); }), "and", 288))); }); Value v_triple_2519 = k_nap(); Value _t2521 = _t2504; v_triple_2519 = _t2521; ({ Value _t2522 = ({ Value _t2523 = ({ Value _t2525 = v_text_2501; Value _t2526 = k_string_n("", 0); k_binary(KOP_EQ, _t2525, _t2526, 289); }); int _t2524 = k_need_bool(_t2523, "or", 289); (_t2524 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t2527 = k_bound(g_m1_starts_at, "starts_at", 289); Value _t2528 = v_text_2501; Value _t2529 = k_int(0LL); Value _t2530 = k_string_n("#", 1); Value _t2531[] = {_t2528, _t2529, _t2530}; k_apply(_t2527, _t2531, 3, NULL, NULL, 0, 289); }), "or", 289))); }); if (_t2522.kind != K_BOOL) k_error(289, "if condition must be true or false"); (_t2522.i ? ({ Value _t2532 = k_bound(g_m1_process_lines, "process_lines", 289); Value _t2533 = v_phys_2489; Value _t2534 = ({ Value _t2535 = v_i_2490; Value _t2536 = k_int(1LL); k_binary(KOP_ADD, _t2535, _t2536, 289); }); Value _t2537 = v_acc_2491; Value _t2538 = k_bound(g_m1_nap_value, "nap_value", 289); Value _t2539 = k_int(0LL); Value _t2540 = k_int(0LL); Value _t2541 = k_bool(0); Value _t2542[] = {_t2533, _t2534, _t2537, _t2538, _t2539, _t2540, _t2541}; k_tailcall(_t2532, _t2542, 7, NULL, NULL, 0, 289); }) : ({ Value _t2543 = ({ Value _t2544 = v_triple_2519; int _t2545 = k_need_bool(_t2544, "or", 289); (_t2545 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t2546 = ({ Value _t2548 = k_bound(g_m1_has_brackets, "has_brackets", 289); Value _t2549 = v_text_2501; Value _t2550[] = {_t2549}; k_apply(_t2548, _t2550, 1, NULL, NULL, 0, 289); }); int _t2547 = k_need_bool(_t2546, "and", 289); (_t2547 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t2551 = ({ Value _t2553 = k_bound(g_m1_bracket_depth, "bracket_depth", 289); Value _t2554 = v_text_2501; Value _t2555[] = {_t2554}; k_apply(_t2553, _t2555, 1, NULL, NULL, 0, 289); }); Value _t2552 = k_int(0LL); k_binary(KOP_GT, _t2551, _t2552, 289); }), "and", 289))); }), "or", 289))); }); if (_t2543.kind != K_BOOL) k_error(289, "if condition must be true or false"); (_t2543.i ? ({ Value _t2556 = k_bound(g_m1_process_lines, "process_lines", 289); Value _t2557 = v_phys_2489; Value _t2558 = ({ Value _t2559 = v_i_2490; Value _t2560 = k_int(1LL); k_binary(KOP_ADD, _t2559, _t2560, 289); }); Value _t2561 = v_acc_2491; Value _t2562 = v_text_2501; Value _t2563 = ({ Value _t2564 = v_i_2490; Value _t2565 = k_int(1LL); k_binary(KOP_ADD, _t2564, _t2565, 289); }); Value _t2566 = ({ Value _t2567 = k_bound(g_m1_count_indent, "count_indent", 289); Value _t2568 = v_raw_2492; Value _t2569[] = {_t2568}; k_apply(_t2567, _t2569, 1, NULL, NULL, 0, 289); }); Value _t2570 = v_triple_2519; Value _t2571[] = {_t2557, _t2558, _t2561, _t2562, _t2563, _t2566, _t2570}; k_tailcall(_t2556, _t2571, 7, NULL, NULL, 0, 289); }) : ({ Value _t2572 = k_bound(g_m1_emit_start, "emit_start", 289); Value _t2573 = v_phys_2489; Value _t2574 = v_i_2490; Value _t2575 = v_acc_2491; Value _t2576 = v_raw_2492; Value _t2577 = v_text_2501; Value _t2578[] = {_t2573, _t2574, _t2575, _t2576, _t2577}; k_tailcall(_t2572, _t2578, 5, NULL, NULL, 0, 289); })); })); }); });
    }
    _next104: ;
    k_no_match("start_logical", args, 4, 286);
    return k_nap();
}

static Value fn_m1_emit_start(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_phys_2578 = k_nap();
        Value v_i_2579 = k_nap();
        Value v_acc_2580 = k_nap();
        Value v_raw_2581 = k_nap();
        Value v_text_2582 = k_nap();
        Value _t2584 = args[0];
        v_phys_2578 = _t2584;
        Value _t2585 = args[1];
        v_i_2579 = _t2585;
        Value _t2586 = args[2];
        v_acc_2580 = _t2586;
        Value _t2587 = args[3];
        v_raw_2581 = _t2587;
        Value _t2588 = args[4];
        v_text_2582 = _t2588;
        return ({ (void)(({ Value _t2589 = g_b_m1_push; Value _t2590 = v_acc_2580; Value _t2591 = ({ Value _t2592 = k_bound(g_m1_make_line, "make_line", 292); Value _t2593 = ({ Value _t2594 = k_bound(g_m1_count_indent, "count_indent", 292); Value _t2595 = v_raw_2581; Value _t2596[] = {_t2595}; k_apply(_t2594, _t2596, 1, NULL, NULL, 0, 292); }); Value _t2597 = v_text_2582; Value _t2598 = ({ Value _t2599 = v_i_2579; Value _t2600 = k_int(1LL); k_binary(KOP_ADD, _t2599, _t2600, 292); }); Value _t2601[] = {_t2593, _t2597, _t2598}; k_apply(_t2592, _t2601, 3, NULL, NULL, 0, 292); }); Value _t2602[] = {_t2590, _t2591}; k_apply(_t2589, _t2602, 2, NULL, NULL, 0, 292); })); ({ Value _t2603 = k_bound(g_m1_process_lines, "process_lines", 293); Value _t2604 = v_phys_2578; Value _t2605 = ({ Value _t2606 = v_i_2579; Value _t2607 = k_int(1LL); k_binary(KOP_ADD, _t2606, _t2607, 293); }); Value _t2608 = v_acc_2580; Value _t2609 = k_bound(g_m1_nap_value, "nap_value", 293); Value _t2610 = k_int(0LL); Value _t2611 = k_int(0LL); Value _t2612 = k_bool(0); Value _t2613[] = {_t2604, _t2605, _t2608, _t2609, _t2610, _t2611, _t2612}; k_tailcall(_t2603, _t2613, 7, NULL, NULL, 0, 293); }); });
    }
    _next105: ;
    k_no_match("emit_start", args, 5, 291);
    return k_nap();
}

static Value fn_m1_continue_logical(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_phys_2613 = k_nap();
        Value v_i_2614 = k_nap();
        Value v_acc_2615 = k_nap();
        Value v_current_2616 = k_nap();
        Value v_start_no_2617 = k_nap();
        Value v_indent_2618 = k_nap();
        Value v_triple_2619 = k_nap();
        Value v_raw_2620 = k_nap();
        Value _t2622 = args[0];
        v_phys_2613 = _t2622;
        Value _t2623 = args[1];
        v_i_2614 = _t2623;
        Value _t2624 = args[2];
        v_acc_2615 = _t2624;
        Value _t2625 = args[3];
        v_current_2616 = _t2625;
        Value _t2626 = args[4];
        v_start_no_2617 = _t2626;
        Value _t2627 = args[5];
        v_indent_2618 = _t2627;
        Value _t2628 = args[6];
        v_triple_2619 = _t2628;
        Value _t2629 = args[7];
        v_raw_2620 = _t2629;
        return ({ Value _t2630 = ({ Value _t2631 = v_triple_2619; if (_t2631.kind != K_BOOL) k_error(296, "if condition must be true or false"); (_t2631.i ? ({ Value _t2632 = ({ Value _t2634 = v_current_2616; Value _t2635 = k_string_n("\n", 1); k_binary(KOP_CONCAT, _t2634, _t2635, 296); }); Value _t2633 = v_raw_2620; k_binary(KOP_CONCAT, _t2632, _t2633, 296); }) : ({ Value _t2636 = ({ Value _t2638 = v_current_2616; Value _t2639 = k_string_n(" ", 1); k_binary(KOP_CONCAT, _t2638, _t2639, 296); }); Value _t2637 = ({ Value _t2640 = k_bound(g_m1_strip_text, "strip_text", 296); Value _t2641 = v_raw_2620; Value _t2642[] = {_t2641}; k_apply(_t2640, _t2642, 1, NULL, NULL, 0, 296); }); k_binary(KOP_CONCAT, _t2636, _t2637, 296); })); }); Value v_joined_2642 = k_nap(); Value _t2644 = _t2630; v_joined_2642 = _t2644; Value _t2645 = ({ Value _t2646 = ({ Value _t2647 = ({ Value _t2649 = g_b_m1_contains; Value _t2650 = v_raw_2620; Value _t2651 = k_string_n("\"\"\"", 3); Value _t2652[] = {_t2650, _t2651}; k_apply(_t2649, _t2652, 2, NULL, NULL, 0, 297); }); int _t2648 = k_need_bool(_t2647, "and", 297); (_t2648 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t2653 = ({ Value _t2655 = ({ Value _t2657 = k_bound(g_m1_count_triple, "count_triple", 297); Value _t2658 = v_raw_2620; Value _t2659 = k_int(0LL); Value _t2660 = k_int(0LL); Value _t2661[] = {_t2658, _t2659, _t2660}; k_apply(_t2657, _t2661, 3, NULL, NULL, 0, 297); }); Value _t2656 = k_int(2LL); k_binary(KOP_MOD, _t2655, _t2656, 297); }); Value _t2654 = k_int(1LL); k_binary(KOP_EQ, _t2653, _t2654, 297); }), "and", 297))); }); if (_t2646.kind != K_BOOL) k_error(297, "if condition must be true or false"); (_t2646.i ? ({ Value _t2662 = v_triple_2619; k_bool(!k_need_bool(_t2662, "not", 297)); }) : v_triple_2619); }); Value v_now_triple_2662 = k_nap(); Value _t2664 = _t2645; v_now_triple_2662 = _t2664; ({ Value _t2665 = ({ Value _t2666 = v_now_triple_2662; int _t2667 = k_need_bool(_t2666, "or", 298); (_t2667 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t2668 = ({ Value _t2670 = k_bound(g_m1_bracket_depth, "bracket_depth", 298); Value _t2671 = v_joined_2642; Value _t2672[] = {_t2671}; k_apply(_t2670, _t2672, 1, NULL, NULL, 0, 298); }); Value _t2669 = k_int(0LL); k_binary(KOP_GT, _t2668, _t2669, 298); }), "or", 298))); }); if (_t2665.kind != K_BOOL) k_error(298, "if condition must be true or false"); (_t2665.i ? ({ Value _t2673 = k_bound(g_m1_process_lines, "process_lines", 298); Value _t2674 = v_phys_2613; Value _t2675 = ({ Value _t2676 = v_i_2614; Value _t2677 = k_int(1LL); k_binary(KOP_ADD, _t2676, _t2677, 298); }); Value _t2678 = v_acc_2615; Value _t2679 = v_joined_2642; Value _t2680 = v_start_no_2617; Value _t2681 = v_indent_2618; Value _t2682 = v_now_triple_2662; Value _t2683[] = {_t2674, _t2675, _t2678, _t2679, _t2680, _t2681, _t2682}; k_tailcall(_t2673, _t2683, 7, NULL, NULL, 0, 298); }) : ({ Value _t2684 = k_bound(g_m1_emit_logical, "emit_logical", 298); Value _t2685 = v_phys_2613; Value _t2686 = v_i_2614; Value _t2687 = v_acc_2615; Value _t2688 = v_joined_2642; Value _t2689 = v_start_no_2617; Value _t2690 = v_indent_2618; Value _t2691[] = {_t2685, _t2686, _t2687, _t2688, _t2689, _t2690}; k_tailcall(_t2684, _t2691, 6, NULL, NULL, 0, 298); })); }); });
    }
    _next106: ;
    k_no_match("continue_logical", args, 8, 295);
    return k_nap();
}

static Value fn_m1_emit_logical(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_phys_2691 = k_nap();
        Value v_i_2692 = k_nap();
        Value v_acc_2693 = k_nap();
        Value v_text_2694 = k_nap();
        Value v_start_no_2695 = k_nap();
        Value v_indent_2696 = k_nap();
        Value _t2698 = args[0];
        v_phys_2691 = _t2698;
        Value _t2699 = args[1];
        v_i_2692 = _t2699;
        Value _t2700 = args[2];
        v_acc_2693 = _t2700;
        Value _t2701 = args[3];
        v_text_2694 = _t2701;
        Value _t2702 = args[4];
        v_start_no_2695 = _t2702;
        Value _t2703 = args[5];
        v_indent_2696 = _t2703;
        return ({ (void)(({ Value _t2704 = g_b_m1_push; Value _t2705 = v_acc_2693; Value _t2706 = ({ Value _t2707 = k_bound(g_m1_make_line, "make_line", 301); Value _t2708 = v_indent_2696; Value _t2709 = v_text_2694; Value _t2710 = v_start_no_2695; Value _t2711[] = {_t2708, _t2709, _t2710}; k_apply(_t2707, _t2711, 3, NULL, NULL, 0, 301); }); Value _t2712[] = {_t2705, _t2706}; k_apply(_t2704, _t2712, 2, NULL, NULL, 0, 301); })); ({ Value _t2713 = k_bound(g_m1_process_lines, "process_lines", 302); Value _t2714 = v_phys_2691; Value _t2715 = ({ Value _t2716 = v_i_2692; Value _t2717 = k_int(1LL); k_binary(KOP_ADD, _t2716, _t2717, 302); }); Value _t2718 = v_acc_2693; Value _t2719 = k_bound(g_m1_nap_value, "nap_value", 302); Value _t2720 = k_int(0LL); Value _t2721 = k_int(0LL); Value _t2722 = k_bool(0); Value _t2723[] = {_t2714, _t2715, _t2718, _t2719, _t2720, _t2721, _t2722}; k_tailcall(_t2713, _t2723, 7, NULL, NULL, 0, 302); }); });
    }
    _next107: ;
    k_no_match("emit_logical", args, 6, 300);
    return k_nap();
}

static Value fn_m1_make_parser(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_toks_2723 = k_nap();
        Value v_line_2724 = k_nap();
        Value _t2726 = args[0];
        v_toks_2723 = _t2726;
        Value _t2727 = args[1];
        v_line_2724 = _t2727;
        return ({ Value _t2728 = ({ Value _t2729[] = {k_nap()}; Value _t2730[] = {k_nap()}; k_dict_from(_t2729, _t2730, 0, 306); }); Value v_d_2730 = k_nap(); Value _t2732 = _t2728; v_d_2730 = _t2732; Value _t2733 = v_d_2730; Value _t2734 = k_string_n("toks", 4); Value _t2735 = v_toks_2723; k_mutate(_t2733, _t2734, _t2735, 307); Value _t2736 = v_d_2730; Value _t2737 = k_string_n("pos", 3); Value _t2738 = k_int(0LL); k_mutate(_t2736, _t2737, _t2738, 308); Value _t2739 = v_d_2730; Value _t2740 = k_string_n("line", 4); Value _t2741 = v_line_2724; k_mutate(_t2739, _t2740, _t2741, 309); Value _t2742 = v_d_2730; Value _t2743 = k_string_n("error", 5); Value _t2744 = k_bound(g_m1_nap_value, "nap_value", 310); k_mutate(_t2742, _t2743, _t2744, 310); v_d_2730; });
    }
    _next108: ;
    k_no_match("make_parser", args, 2, 305);
    return k_nap();
}

static Value fn_m1_min_int(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_a_2744 = k_nap();
        Value v_b_2745 = k_nap();
        Value _t2747 = args[0];
        v_a_2744 = _t2747;
        Value _t2748 = args[1];
        v_b_2745 = _t2748;
        return ({ Value _t2749 = ({ Value _t2750 = v_a_2744; Value _t2751 = v_b_2745; k_binary(KOP_LT, _t2750, _t2751, 313); }); if (_t2749.kind != K_BOOL) k_error(313, "if condition must be true or false"); (_t2749.i ? v_a_2744 : v_b_2745); });
    }
    _next109: ;
    k_no_match("min_int", args, 2, 313);
    return k_nap();
}

static Value fn_m1_peek_at(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_2751 = k_nap();
        Value v_offset_2752 = k_nap();
        Value _t2754 = args[0];
        v_p_2751 = _t2754;
        Value _t2755 = args[1];
        v_offset_2752 = _t2755;
        return ({ Value _t2756 = ({ Value _t2757 = ({ Value _t2759 = ({ Value _t2761 = v_p_2751; Value _t2762 = k_string_n("pos", 3); k_index(_t2761, _t2762, 0, 315); }); Value _t2760 = v_offset_2752; k_binary(KOP_ADD, _t2759, _t2760, 315); }); Value _t2758 = ({ Value _t2763 = g_b_m1_len; Value _t2764 = ({ Value _t2765 = v_p_2751; Value _t2766 = k_string_n("toks", 4); k_index(_t2765, _t2766, 0, 315); }); Value _t2767[] = {_t2764}; k_apply(_t2763, _t2767, 1, NULL, NULL, 0, 315); }); k_binary(KOP_LT, _t2757, _t2758, 315); }); if (_t2756.kind != K_BOOL) k_error(315, "if condition must be true or false"); (_t2756.i ? ({ Value _t2768 = ({ Value _t2770 = v_p_2751; Value _t2771 = k_string_n("toks", 4); k_index(_t2770, _t2771, 0, 315); }); Value _t2769 = ({ Value _t2772 = ({ Value _t2774 = v_p_2751; Value _t2775 = k_string_n("pos", 3); k_index(_t2774, _t2775, 0, 315); }); Value _t2773 = v_offset_2752; k_binary(KOP_ADD, _t2772, _t2773, 315); }); k_index(_t2768, _t2769, 0, 315); }) : ({ Value _t2776 = ({ Value _t2778 = v_p_2751; Value _t2779 = k_string_n("toks", 4); k_index(_t2778, _t2779, 0, 315); }); Value _t2777 = ({ Value _t2780 = ({ Value _t2782 = g_b_m1_len; Value _t2783 = ({ Value _t2784 = v_p_2751; Value _t2785 = k_string_n("toks", 4); k_index(_t2784, _t2785, 0, 315); }); Value _t2786[] = {_t2783}; k_apply(_t2782, _t2786, 1, NULL, NULL, 0, 315); }); Value _t2781 = k_int(1LL); k_binary(KOP_SUB, _t2780, _t2781, 315); }); k_index(_t2776, _t2777, 0, 315); })); });
    }
    _next110: ;
    k_no_match("peek_at", args, 2, 315);
    return k_nap();
}

static Value fn_m1_peek_tok(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_2786 = k_nap();
        Value _t2788 = args[0];
        v_p_2786 = _t2788;
        return ({ Value _t2789 = k_bound(g_m1_peek_at, "peek_at", 317); Value _t2790 = v_p_2786; Value _t2791 = k_int(0LL); Value _t2792[] = {_t2790, _t2791}; k_tailcall(_t2789, _t2792, 2, NULL, NULL, 0, 317); });
    }
    _next111: ;
    k_no_match("peek_tok", args, 1, 317);
    return k_nap();
}

static Value fn_m1_next_tok(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_2792 = k_nap();
        Value _t2794 = args[0];
        v_p_2792 = _t2794;
        return ({ Value _t2795 = ({ Value _t2796 = k_bound(g_m1_peek_tok, "peek_tok", 320); Value _t2797 = v_p_2792; Value _t2798[] = {_t2797}; k_apply(_t2796, _t2798, 1, NULL, NULL, 0, 320); }); Value v_t_2798 = k_nap(); Value _t2800 = _t2795; v_t_2798 = _t2800; Value _t2801 = v_p_2792; Value _t2802 = k_string_n("pos", 3); Value _t2803 = ({ Value _t2804 = ({ Value _t2806 = v_p_2792; Value _t2807 = k_string_n("pos", 3); k_index(_t2806, _t2807, 0, 321); }); Value _t2805 = k_int(1LL); k_binary(KOP_ADD, _t2804, _t2805, 321); }); k_mutate(_t2801, _t2802, _t2803, 321); v_t_2798; });
    }
    _next112: ;
    k_no_match("next_tok", args, 1, 319);
    return k_nap();
}

static Value fn_m1_at_sym(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_2807 = k_nap();
        Value v_sym_2808 = k_nap();
        Value _t2810 = args[0];
        v_p_2807 = _t2810;
        Value _t2811 = args[1];
        v_sym_2808 = _t2811;
        return ({ Value _t2812 = ({ Value _t2813 = k_bound(g_m1_peek_tok, "peek_tok", 325); Value _t2814 = v_p_2807; Value _t2815[] = {_t2814}; k_apply(_t2813, _t2815, 1, NULL, NULL, 0, 325); }); Value v_t_2815 = k_nap(); Value _t2817 = _t2812; v_t_2815 = _t2817; ({ Value _t2818 = ({ Value _t2820 = ({ Value _t2822 = v_t_2815; Value _t2823 = k_string_n("kind", 4); k_index(_t2822, _t2823, 0, 326); }); Value _t2821 = k_string_n("sym", 3); k_binary(KOP_EQ, _t2820, _t2821, 326); }); int _t2819 = k_need_bool(_t2818, "and", 326); (_t2819 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t2824 = ({ Value _t2826 = v_t_2815; Value _t2827 = k_string_n("value", 5); k_index(_t2826, _t2827, 0, 326); }); Value _t2825 = v_sym_2808; k_binary(KOP_EQ, _t2824, _t2825, 326); }), "and", 326))); }); });
    }
    _next113: ;
    k_no_match("at_sym", args, 2, 324);
    return k_nap();
}

static Value fn_m1_at_kw(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_2827 = k_nap();
        Value v_kw_2828 = k_nap();
        Value _t2830 = args[0];
        v_p_2827 = _t2830;
        Value _t2831 = args[1];
        v_kw_2828 = _t2831;
        return ({ Value _t2832 = ({ Value _t2833 = k_bound(g_m1_peek_tok, "peek_tok", 329); Value _t2834 = v_p_2827; Value _t2835[] = {_t2834}; k_apply(_t2833, _t2835, 1, NULL, NULL, 0, 329); }); Value v_t_2835 = k_nap(); Value _t2837 = _t2832; v_t_2835 = _t2837; ({ Value _t2838 = ({ Value _t2840 = ({ Value _t2842 = v_t_2835; Value _t2843 = k_string_n("kind", 4); k_index(_t2842, _t2843, 0, 330); }); Value _t2841 = k_string_n("ident", 5); k_binary(KOP_EQ, _t2840, _t2841, 330); }); int _t2839 = k_need_bool(_t2838, "and", 330); (_t2839 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t2844 = ({ Value _t2846 = v_t_2835; Value _t2847 = k_string_n("value", 5); k_index(_t2846, _t2847, 0, 330); }); Value _t2845 = v_kw_2828; k_binary(KOP_EQ, _t2844, _t2845, 330); }), "and", 330))); }); });
    }
    _next114: ;
    k_no_match("at_kw", args, 2, 328);
    return k_nap();
}

static Value fn_m1_set_error(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_2847 = k_nap();
        Value v_msg_2848 = k_nap();
        Value _t2850 = args[0];
        v_p_2847 = _t2850;
        Value _t2851 = args[1];
        v_msg_2848 = _t2851;
        return ({  ({ Value _t2852 = ({ Value _t2853 = k_bound(g_m1_is_nap, "is_nap", 333); Value _t2854 = ({ Value _t2855 = v_p_2847; Value _t2856 = k_string_n("error", 5); k_index(_t2855, _t2856, 0, 333); }); Value _t2857[] = {_t2854}; k_apply(_t2853, _t2857, 1, NULL, NULL, 0, 333); }); if (_t2852.kind != K_BOOL) k_error(333, "if condition must be true or false"); (_t2852.i ? ({ Value _t2858 = k_bound(g_m1_assign_error, "assign_error", 333); Value _t2859 = v_p_2847; Value _t2860 = v_msg_2848; Value _t2861[] = {_t2859, _t2860}; k_tailcall(_t2858, _t2861, 2, NULL, NULL, 0, 333); }) : k_bound(g_m1_nap_value, "nap_value", 333)); }); });
    }
    _next115: ;
    k_no_match("set_error", args, 2, 332);
    return k_nap();
}

static Value fn_m1_assign_error(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_2861 = k_nap();
        Value v_msg_2862 = k_nap();
        Value _t2864 = args[0];
        v_p_2861 = _t2864;
        Value _t2865 = args[1];
        v_msg_2862 = _t2865;
        return ({ Value _t2866 = v_p_2861; Value _t2867 = k_string_n("error", 5); Value _t2868 = ({ Value _t2869 = ({ Value _t2871 = v_msg_2862; Value _t2872 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t2871, _t2872, 336); }); Value _t2870 = ({ Value _t2873 = g_b_m1_text; Value _t2874 = ({ Value _t2875 = v_p_2861; Value _t2876 = k_string_n("line", 4); k_index(_t2875, _t2876, 0, 336); }); Value _t2877[] = {_t2874}; k_apply(_t2873, _t2877, 1, NULL, NULL, 0, 336); }); k_binary(KOP_CONCAT, _t2869, _t2870, 336); }); k_mutate(_t2866, _t2867, _t2868, 336); k_bound(g_m1_nap_value, "nap_value", 337); });
    }
    _next116: ;
    k_no_match("assign_error", args, 2, 335);
    return k_nap();
}

static Value fn_m1_expect_sym(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_2877 = k_nap();
        Value v_sym_2878 = k_nap();
        Value _t2880 = args[0];
        v_p_2877 = _t2880;
        Value _t2881 = args[1];
        v_sym_2878 = _t2881;
        return ({  ({ Value _t2882 = ({ Value _t2883 = k_bound(g_m1_at_sym, "at_sym", 340); Value _t2884 = v_p_2877; Value _t2885 = v_sym_2878; Value _t2886[] = {_t2884, _t2885}; k_apply(_t2883, _t2886, 2, NULL, NULL, 0, 340); }); if (_t2882.kind != K_BOOL) k_error(340, "if condition must be true or false"); (_t2882.i ? ({ Value _t2887 = k_bound(g_m1_next_tok, "next_tok", 340); Value _t2888 = v_p_2877; Value _t2889[] = {_t2888}; k_tailcall(_t2887, _t2889, 1, NULL, NULL, 0, 340); }) : ({ Value _t2890 = k_bound(g_m1_expect_fail, "expect_fail", 340); Value _t2891 = v_p_2877; Value _t2892 = ({ Value _t2893 = k_string_n("expected ", 9); Value _t2894 = v_sym_2878; k_binary(KOP_CONCAT, _t2893, _t2894, 340); }); Value _t2895[] = {_t2891, _t2892}; k_tailcall(_t2890, _t2895, 2, NULL, NULL, 0, 340); })); }); });
    }
    _next117: ;
    k_no_match("expect_sym", args, 2, 339);
    return k_nap();
}

static Value fn_m1_expect_kw(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_2895 = k_nap();
        Value v_kw_2896 = k_nap();
        Value _t2898 = args[0];
        v_p_2895 = _t2898;
        Value _t2899 = args[1];
        v_kw_2896 = _t2899;
        return ({  ({ Value _t2900 = ({ Value _t2901 = k_bound(g_m1_at_kw, "at_kw", 343); Value _t2902 = v_p_2895; Value _t2903 = v_kw_2896; Value _t2904[] = {_t2902, _t2903}; k_apply(_t2901, _t2904, 2, NULL, NULL, 0, 343); }); if (_t2900.kind != K_BOOL) k_error(343, "if condition must be true or false"); (_t2900.i ? ({ Value _t2905 = k_bound(g_m1_next_tok, "next_tok", 343); Value _t2906 = v_p_2895; Value _t2907[] = {_t2906}; k_tailcall(_t2905, _t2907, 1, NULL, NULL, 0, 343); }) : ({ Value _t2908 = k_bound(g_m1_expect_fail, "expect_fail", 343); Value _t2909 = v_p_2895; Value _t2910 = ({ Value _t2911 = k_string_n("expected ", 9); Value _t2912 = v_kw_2896; k_binary(KOP_CONCAT, _t2911, _t2912, 343); }); Value _t2913[] = {_t2909, _t2910}; k_tailcall(_t2908, _t2913, 2, NULL, NULL, 0, 343); })); }); });
    }
    _next118: ;
    k_no_match("expect_kw", args, 2, 342);
    return k_nap();
}

static Value fn_m1_expect_fail(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_2913 = k_nap();
        Value v_msg_2914 = k_nap();
        Value _t2916 = args[0];
        v_p_2913 = _t2916;
        Value _t2917 = args[1];
        v_msg_2914 = _t2917;
        return ({ (void)(({ Value _t2918 = k_bound(g_m1_set_error, "set_error", 346); Value _t2919 = v_p_2913; Value _t2920 = v_msg_2914; Value _t2921[] = {_t2919, _t2920}; k_apply(_t2918, _t2921, 2, NULL, NULL, 0, 346); })); ({ Value _t2922 = k_bound(g_m1_peek_tok, "peek_tok", 347); Value _t2923 = v_p_2913; Value _t2924[] = {_t2923}; k_tailcall(_t2922, _t2924, 1, NULL, NULL, 0, 347); }); });
    }
    _next119: ;
    k_no_match("expect_fail", args, 2, 345);
    return k_nap();
}

static Value fn_m1_lex_all_at(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_2924 = k_nap();
        Value v_line_2925 = k_nap();
        Value _t2927 = args[0];
        v_src_2924 = _t2927;
        Value _t2928 = args[1];
        v_line_2925 = _t2928;
        return ({ Value _t2929 = k_bound(g_m1_lex_loop, "lex_loop", 349); Value _t2930 = v_src_2924; Value _t2931 = k_int(0LL); Value _t2932 = v_line_2925; Value _t2933 = ({ Value _t2934[] = {k_nap()}; k_list_from(_t2934, 0); }); Value _t2935[] = {_t2930, _t2931, _t2932, _t2933}; k_tailcall(_t2929, _t2935, 4, NULL, NULL, 0, 349); });
    }
    _next120: ;
    k_no_match("lex_all_at", args, 2, 349);
    return k_nap();
}

static Value fn_m1_parse_expr_text(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_text_2935 = k_nap();
        Value v_line_2936 = k_nap();
        Value _t2938 = args[0];
        v_text_2935 = _t2938;
        Value _t2939 = args[1];
        v_line_2936 = _t2939;
        return ({ Value _t2940 = ({ Value _t2941 = k_bound(g_m1_make_parser, "make_parser", 352); Value _t2942 = ({ Value _t2943 = k_bound(g_m1_lex_all_at, "lex_all_at", 352); Value _t2944 = v_text_2935; Value _t2945 = v_line_2936; Value _t2946[] = {_t2944, _t2945}; k_apply(_t2943, _t2946, 2, NULL, NULL, 0, 352); }); Value _t2947 = v_line_2936; Value _t2948[] = {_t2942, _t2947}; k_apply(_t2941, _t2948, 2, NULL, NULL, 0, 352); }); Value v_p_2948 = k_nap(); Value _t2950 = _t2940; v_p_2948 = _t2950; Value _t2951 = ({ Value _t2952 = k_bound(g_m1_parse_pipe, "parse_pipe", 353); Value _t2953 = v_p_2948; Value _t2954[] = {_t2953}; k_apply(_t2952, _t2954, 1, NULL, NULL, 0, 353); }); Value v_node_2954 = k_nap(); Value _t2956 = _t2951; v_node_2954 = _t2956; ({ Value _t2957 = ({ Value _t2958 = ({ Value _t2959 = k_bound(g_m1_is_nap, "is_nap", 354); Value _t2960 = ({ Value _t2961 = v_p_2948; Value _t2962 = k_string_n("error", 5); k_index(_t2961, _t2962, 0, 354); }); Value _t2963[] = {_t2960}; k_apply(_t2959, _t2963, 1, NULL, NULL, 0, 354); }); k_bool(!k_need_bool(_t2958, "not", 354)); }); if (_t2957.kind != K_BOOL) k_error(354, "if condition must be true or false"); (_t2957.i ? ({ Value _t2964 = k_bound(g_m1_make_tag, "make_tag", 354); Value _t2965 = k_string_n("err", 3); Value _t2966 = ({ Value _t2967 = v_p_2948; Value _t2968 = k_string_n("error", 5); k_index(_t2967, _t2968, 0, 354); }); Value _t2969[] = {_t2965, _t2966}; k_tailcall(_t2964, _t2969, 2, NULL, NULL, 0, 354); }) : ({ Value _t2970 = ({ Value _t2971 = ({ Value _t2973 = ({ Value _t2975 = k_bound(g_m1_peek_tok, "peek_tok", 354); Value _t2976 = v_p_2948; Value _t2977[] = {_t2976}; k_apply(_t2975, _t2977, 1, NULL, NULL, 0, 354); }); Value _t2974 = k_string_n("kind", 4); k_index(_t2973, _t2974, 0, 354); }); Value _t2972 = k_string_n("eof", 3); k_binary(KOP_EQ, _t2971, _t2972, 354); }); if (_t2970.kind != K_BOOL) k_error(354, "if condition must be true or false"); (_t2970.i ? ({ Value _t2978 = k_bound(g_m1_make_tag, "make_tag", 354); Value _t2979 = k_string_n("ok", 2); Value _t2980 = v_node_2954; Value _t2981[] = {_t2979, _t2980}; k_tailcall(_t2978, _t2981, 2, NULL, NULL, 0, 354); }) : ({ Value _t2982 = k_bound(g_m1_make_tag, "make_tag", 354); Value _t2983 = k_string_n("err", 3); Value _t2984 = ({ Value _t2985 = ({ Value _t2987 = ({ Value _t2989 = k_string_n("unexpected ", 11); Value _t2990 = ({ Value _t2991 = v_text_2935; Value _t2992 = ({ Value _t2993 = ({ Value _t2995 = k_bound(g_m1_peek_tok, "peek_tok", 354); Value _t2996 = v_p_2948; Value _t2997[] = {_t2996}; k_apply(_t2995, _t2997, 1, NULL, NULL, 0, 354); }); Value _t2994 = k_string_n("value", 5); k_index(_t2993, _t2994, 0, 354); }); Value _t2998[] = {_t2992}; k_apply(_t2991, _t2998, 1, NULL, NULL, 0, 354); }); k_binary(KOP_CONCAT, _t2989, _t2990, 354); }); Value _t2988 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t2987, _t2988, 354); }); Value _t2986 = ({ Value _t2999 = v_text_2935; Value _t3000 = v_line_2936; Value _t3001[] = {_t3000}; k_apply(_t2999, _t3001, 1, NULL, NULL, 0, 354); }); k_binary(KOP_CONCAT, _t2985, _t2986, 354); }); Value _t3002[] = {_t2983, _t2984}; k_tailcall(_t2982, _t3002, 2, NULL, NULL, 0, 354); })); })); }); });
    }
    _next121: ;
    k_no_match("parse_expr_text", args, 2, 351);
    return k_nap();
}

static Value fn_m1_parse_expr_toks(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_toks_3002 = k_nap();
        Value v_line_3003 = k_nap();
        Value _t3005 = args[0];
        v_toks_3002 = _t3005;
        Value _t3006 = args[1];
        v_line_3003 = _t3006;
        return ({ Value _t3007 = ({ Value _t3008 = ({ Value _t3009 = ({ Value _t3011 = ({ Value _t3013 = v_toks_3002; Value _t3014 = ({ Value _t3015 = ({ Value _t3017 = g_b_m1_len; Value _t3018 = v_toks_3002; Value _t3019[] = {_t3018}; k_apply(_t3017, _t3019, 1, NULL, NULL, 0, 357); }); Value _t3016 = k_int(1LL); k_binary(KOP_SUB, _t3015, _t3016, 357); }); k_index(_t3013, _t3014, 0, 357); }); Value _t3012 = k_string_n("kind", 4); k_index(_t3011, _t3012, 0, 357); }); Value _t3010 = k_string_n("eof", 3); k_binary(KOP_EQ, _t3009, _t3010, 357); }); if (_t3008.kind != K_BOOL) k_error(357, "if condition must be true or false"); (_t3008.i ? v_toks_3002 : ({ Value _t3020 = v_toks_3002; Value _t3021 = ({ Value _t3022 = ({ Value _t3023 = k_bound(g_m1_make_tok, "make_tok", 357); Value _t3024 = k_string_n("eof", 3); Value _t3025 = k_bound(g_m1_nap_value, "nap_value", 357); Value _t3026 = v_line_3003; Value _t3027 = k_int(0LL); Value _t3028 = k_int(0LL); Value _t3029[] = {_t3024, _t3025, _t3026, _t3027, _t3028}; k_apply(_t3023, _t3029, 5, NULL, NULL, 0, 357); }); Value _t3030[] = {_t3022}; k_list_from(_t3030, 1); }); k_binary(KOP_CONCAT, _t3020, _t3021, 357); })); }); Value v_full_3030 = k_nap(); Value _t3032 = _t3007; v_full_3030 = _t3032; Value _t3033 = ({ Value _t3034 = k_bound(g_m1_make_parser, "make_parser", 358); Value _t3035 = v_full_3030; Value _t3036 = v_line_3003; Value _t3037[] = {_t3035, _t3036}; k_apply(_t3034, _t3037, 2, NULL, NULL, 0, 358); }); Value v_p_3037 = k_nap(); Value _t3039 = _t3033; v_p_3037 = _t3039; Value _t3040 = ({ Value _t3041 = k_bound(g_m1_parse_pipe, "parse_pipe", 359); Value _t3042 = v_p_3037; Value _t3043[] = {_t3042}; k_apply(_t3041, _t3043, 1, NULL, NULL, 0, 359); }); Value v_node_3043 = k_nap(); Value _t3045 = _t3040; v_node_3043 = _t3045; ({ Value _t3046 = ({ Value _t3047 = ({ Value _t3048 = k_bound(g_m1_is_nap, "is_nap", 360); Value _t3049 = ({ Value _t3050 = v_p_3037; Value _t3051 = k_string_n("error", 5); k_index(_t3050, _t3051, 0, 360); }); Value _t3052[] = {_t3049}; k_apply(_t3048, _t3052, 1, NULL, NULL, 0, 360); }); k_bool(!k_need_bool(_t3047, "not", 360)); }); if (_t3046.kind != K_BOOL) k_error(360, "if condition must be true or false"); (_t3046.i ? ({ Value _t3053 = k_bound(g_m1_make_tag, "make_tag", 360); Value _t3054 = k_string_n("err", 3); Value _t3055 = ({ Value _t3056 = v_p_3037; Value _t3057 = k_string_n("error", 5); k_index(_t3056, _t3057, 0, 360); }); Value _t3058[] = {_t3054, _t3055}; k_tailcall(_t3053, _t3058, 2, NULL, NULL, 0, 360); }) : ({ Value _t3059 = ({ Value _t3060 = ({ Value _t3062 = ({ Value _t3064 = k_bound(g_m1_peek_tok, "peek_tok", 360); Value _t3065 = v_p_3037; Value _t3066[] = {_t3065}; k_apply(_t3064, _t3066, 1, NULL, NULL, 0, 360); }); Value _t3063 = k_string_n("kind", 4); k_index(_t3062, _t3063, 0, 360); }); Value _t3061 = k_string_n("eof", 3); k_binary(KOP_EQ, _t3060, _t3061, 360); }); if (_t3059.kind != K_BOOL) k_error(360, "if condition must be true or false"); (_t3059.i ? ({ Value _t3067 = k_bound(g_m1_make_tag, "make_tag", 360); Value _t3068 = k_string_n("ok", 2); Value _t3069 = v_node_3043; Value _t3070[] = {_t3068, _t3069}; k_tailcall(_t3067, _t3070, 2, NULL, NULL, 0, 360); }) : ({ Value _t3071 = k_bound(g_m1_make_tag, "make_tag", 360); Value _t3072 = k_string_n("err", 3); Value _t3073 = ({ Value _t3074 = ({ Value _t3076 = ({ Value _t3078 = k_string_n("unexpected ", 11); Value _t3079 = ({ Value _t3080 = g_b_m1_text; Value _t3081 = ({ Value _t3082 = ({ Value _t3084 = k_bound(g_m1_peek_tok, "peek_tok", 360); Value _t3085 = v_p_3037; Value _t3086[] = {_t3085}; k_apply(_t3084, _t3086, 1, NULL, NULL, 0, 360); }); Value _t3083 = k_string_n("value", 5); k_index(_t3082, _t3083, 0, 360); }); Value _t3087[] = {_t3081}; k_apply(_t3080, _t3087, 1, NULL, NULL, 0, 360); }); k_binary(KOP_CONCAT, _t3078, _t3079, 360); }); Value _t3077 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t3076, _t3077, 360); }); Value _t3075 = ({ Value _t3088 = g_b_m1_text; Value _t3089 = v_line_3003; Value _t3090[] = {_t3089}; k_apply(_t3088, _t3090, 1, NULL, NULL, 0, 360); }); k_binary(KOP_CONCAT, _t3074, _t3075, 360); }); Value _t3091[] = {_t3072, _t3073}; k_tailcall(_t3071, _t3091, 2, NULL, NULL, 0, 360); })); })); }); });
    }
    _next122: ;
    k_no_match("parse_expr_toks", args, 2, 356);
    return k_nap();
}

static Value fn_m1_parse_pipe(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3091 = k_nap();
        Value _t3093 = args[0];
        v_p_3091 = _t3093;
        return ({ Value _t3094 = ({ Value _t3095 = k_bound(g_m1_parse_or, "parse_or", 364); Value _t3096 = v_p_3091; Value _t3097[] = {_t3096}; k_apply(_t3095, _t3097, 1, NULL, NULL, 0, 364); }); Value v_node_3097 = k_nap(); Value _t3099 = _t3094; v_node_3097 = _t3099; ({ Value _t3100 = k_bound(g_m1_pipe_loop, "pipe_loop", 365); Value _t3101 = v_p_3091; Value _t3102 = v_node_3097; Value _t3103[] = {_t3101, _t3102}; k_tailcall(_t3100, _t3103, 2, NULL, NULL, 0, 365); }); });
    }
    _next123: ;
    k_no_match("parse_pipe", args, 1, 363);
    return k_nap();
}

static Value fn_m1_pipe_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3103 = k_nap();
        Value v_node_3104 = k_nap();
        Value _t3106 = args[0];
        v_p_3103 = _t3106;
        Value _t3107 = args[1];
        v_node_3104 = _t3107;
        return ({  ({ Value _t3108 = ({ Value _t3109 = k_bound(g_m1_at_sym, "at_sym", 368); Value _t3110 = v_p_3103; Value _t3111 = k_string_n("~>", 2); Value _t3112[] = {_t3110, _t3111}; k_apply(_t3109, _t3112, 2, NULL, NULL, 0, 368); }); if (_t3108.kind != K_BOOL) k_error(368, "if condition must be true or false"); (_t3108.i ? ({ Value _t3113 = k_bound(g_m1_pipe_step, "pipe_step", 368); Value _t3114 = v_p_3103; Value _t3115 = v_node_3104; Value _t3116[] = {_t3114, _t3115}; k_tailcall(_t3113, _t3116, 2, NULL, NULL, 0, 368); }) : v_node_3104); }); });
    }
    _next124: ;
    k_no_match("pipe_loop", args, 2, 367);
    return k_nap();
}

static Value fn_m1_pipe_step(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3116 = k_nap();
        Value v_node_3117 = k_nap();
        Value _t3119 = args[0];
        v_p_3116 = _t3119;
        Value _t3120 = args[1];
        v_node_3117 = _t3120;
        return ({ (void)(({ Value _t3121 = k_bound(g_m1_next_tok, "next_tok", 371); Value _t3122 = v_p_3116; Value _t3123[] = {_t3122}; k_apply(_t3121, _t3123, 1, NULL, NULL, 0, 371); })); Value _t3124 = ({ Value _t3125 = k_bound(g_m1_parse_or, "parse_or", 372); Value _t3126 = v_p_3116; Value _t3127[] = {_t3126}; k_apply(_t3125, _t3127, 1, NULL, NULL, 0, 372); }); Value v_rhs_3127 = k_nap(); Value _t3129 = _t3124; v_rhs_3127 = _t3129; ({ Value _t3130 = k_bound(g_m1_pipe_loop, "pipe_loop", 373); Value _t3131 = v_p_3116; Value _t3132 = ({ Value _t3133 = k_bound(g_m1_make_node, "make_node", 373); Value _t3134 = k_string_n("pipe", 4); Value _t3135 = v_node_3117; Value _t3136 = v_rhs_3127; Value _t3137 = k_bound(g_m1_nap_value, "nap_value", 373); Value _t3138 = k_bound(g_m1_nap_value, "nap_value", 373); Value _t3139 = ({ Value _t3140 = v_p_3116; Value _t3141 = k_string_n("line", 4); k_index(_t3140, _t3141, 0, 373); }); Value _t3142[] = {_t3134, _t3135, _t3136, _t3137, _t3138, _t3139}; k_apply(_t3133, _t3142, 6, NULL, NULL, 0, 373); }); Value _t3143[] = {_t3131, _t3132}; k_tailcall(_t3130, _t3143, 2, NULL, NULL, 0, 373); }); });
    }
    _next125: ;
    k_no_match("pipe_step", args, 2, 370);
    return k_nap();
}

static Value fn_m1_parse_binary(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3143 = k_nap();
        Value v_sub_3144 = k_nap();
        Value v_ops_3145 = k_nap();
        Value _t3147 = args[0];
        v_p_3143 = _t3147;
        Value _t3148 = args[1];
        v_sub_3144 = _t3148;
        Value _t3149 = args[2];
        v_ops_3145 = _t3149;
        return ({ Value _t3150 = ({ Value _t3151 = v_sub_3144; Value _t3152 = v_p_3143; Value _t3153[] = {_t3152}; k_apply(_t3151, _t3153, 1, NULL, NULL, 0, 376); }); Value v_node_3153 = k_nap(); Value _t3155 = _t3150; v_node_3153 = _t3155; ({ Value _t3156 = k_bound(g_m1_binary_loop, "binary_loop", 377); Value _t3157 = v_p_3143; Value _t3158 = v_sub_3144; Value _t3159 = v_ops_3145; Value _t3160 = v_node_3153; Value _t3161[] = {_t3157, _t3158, _t3159, _t3160}; k_tailcall(_t3156, _t3161, 4, NULL, NULL, 0, 377); }); });
    }
    _next126: ;
    k_no_match("parse_binary", args, 3, 375);
    return k_nap();
}

static Value fn_lambda_5(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_op_3190 = k_nap();
        Value _t3192 = args[0];
        v_op_3190 = _t3192;
        return ({ Value _t3193 = v_op_3190; Value _t3194 = ({ Value _t3195 = captured[0]; Value _t3196 = k_string_n("value", 5); k_index(_t3195, _t3196, 0, 381); }); k_binary(KOP_EQ, _t3193, _t3194, 381); });
    }
    _next128: ;
    k_no_match("<lambda>", args, 1, 381);
    return k_nap();
}

static Value fn_m1_binary_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3161 = k_nap();
        Value v_sub_3162 = k_nap();
        Value v_ops_3163 = k_nap();
        Value v_node_3164 = k_nap();
        Value _t3166 = args[0];
        v_p_3161 = _t3166;
        Value _t3167 = args[1];
        v_sub_3162 = _t3167;
        Value _t3168 = args[2];
        v_ops_3163 = _t3168;
        Value _t3169 = args[3];
        v_node_3164 = _t3169;
        return ({ Value _t3170 = ({ Value _t3171 = k_bound(g_m1_peek_tok, "peek_tok", 380); Value _t3172 = v_p_3161; Value _t3173[] = {_t3172}; k_apply(_t3171, _t3173, 1, NULL, NULL, 0, 380); }); Value v_t_3173 = k_nap(); Value _t3175 = _t3170; v_t_3173 = _t3175; ({ Value _t3176 = ({ Value _t3177 = ({ Value _t3179 = ({ Value _t3181 = ({ Value _t3183 = v_t_3173; Value _t3184 = k_string_n("kind", 4); k_index(_t3183, _t3184, 0, 381); }); Value _t3182 = k_string_n("sym", 3); k_binary(KOP_EQ, _t3181, _t3182, 381); }); int _t3180 = k_need_bool(_t3179, "or", 381); (_t3180 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3185 = ({ Value _t3187 = v_t_3173; Value _t3188 = k_string_n("kind", 4); k_index(_t3187, _t3188, 0, 381); }); Value _t3186 = k_string_n("ident", 5); k_binary(KOP_EQ, _t3185, _t3186, 381); }), "or", 381))); }); int _t3178 = k_need_bool(_t3177, "and", 381); (_t3178 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3189 = k_bound(g_m0_any, "any", 381); Value _t3190 = k_make_func(fn_lambda_5, k_capture(1, v_t_3173), 1, "<lambda>", 1, fn_lambda_5_params, NULL, NULL, NULL, 0, NULL, 0); Value _t3197 = v_ops_3163; Value _t3198[] = {_t3190, _t3197}; k_apply(_t3189, _t3198, 2, NULL, NULL, 0, 381); }), "and", 381))); }); if (_t3176.kind != K_BOOL) k_error(381, "if condition must be true or false"); (_t3176.i ? ({ Value _t3199 = k_bound(g_m1_binary_step, "binary_step", 381); Value _t3200 = v_p_3161; Value _t3201 = v_sub_3162; Value _t3202 = v_ops_3163; Value _t3203 = v_node_3164; Value _t3204 = v_t_3173; Value _t3205[] = {_t3200, _t3201, _t3202, _t3203, _t3204}; k_tailcall(_t3199, _t3205, 5, NULL, NULL, 0, 381); }) : v_node_3164); }); });
    }
    _next127: ;
    k_no_match("binary_loop", args, 4, 379);
    return k_nap();
}

static Value fn_m1_binary_step(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3205 = k_nap();
        Value v_sub_3206 = k_nap();
        Value v_ops_3207 = k_nap();
        Value v_node_3208 = k_nap();
        Value v_t_3209 = k_nap();
        Value _t3211 = args[0];
        v_p_3205 = _t3211;
        Value _t3212 = args[1];
        v_sub_3206 = _t3212;
        Value _t3213 = args[2];
        v_ops_3207 = _t3213;
        Value _t3214 = args[3];
        v_node_3208 = _t3214;
        Value _t3215 = args[4];
        v_t_3209 = _t3215;
        return ({ (void)(({ Value _t3216 = k_bound(g_m1_next_tok, "next_tok", 384); Value _t3217 = v_p_3205; Value _t3218[] = {_t3217}; k_apply(_t3216, _t3218, 1, NULL, NULL, 0, 384); })); Value _t3219 = ({ Value _t3220 = v_sub_3206; Value _t3221 = v_p_3205; Value _t3222[] = {_t3221}; k_apply(_t3220, _t3222, 1, NULL, NULL, 0, 385); }); Value v_rhs_3222 = k_nap(); Value _t3224 = _t3219; v_rhs_3222 = _t3224; ({ Value _t3225 = k_bound(g_m1_binary_loop, "binary_loop", 386); Value _t3226 = v_p_3205; Value _t3227 = v_sub_3206; Value _t3228 = v_ops_3207; Value _t3229 = ({ Value _t3230 = k_bound(g_m1_make_node, "make_node", 386); Value _t3231 = k_string_n("bin", 3); Value _t3232 = ({ Value _t3233 = v_t_3209; Value _t3234 = k_string_n("value", 5); k_index(_t3233, _t3234, 0, 386); }); Value _t3235 = v_node_3208; Value _t3236 = v_rhs_3222; Value _t3237 = k_bound(g_m1_nap_value, "nap_value", 386); Value _t3238 = ({ Value _t3239 = v_p_3205; Value _t3240 = k_string_n("line", 4); k_index(_t3239, _t3240, 0, 386); }); Value _t3241[] = {_t3231, _t3232, _t3235, _t3236, _t3237, _t3238}; k_apply(_t3230, _t3241, 6, NULL, NULL, 0, 386); }); Value _t3242[] = {_t3226, _t3227, _t3228, _t3229}; k_tailcall(_t3225, _t3242, 4, NULL, NULL, 0, 386); }); });
    }
    _next129: ;
    k_no_match("binary_step", args, 5, 383);
    return k_nap();
}

static Value fn_m1_parse_or(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3242 = k_nap();
        Value _t3244 = args[0];
        v_p_3242 = _t3244;
        return ({ Value _t3245 = k_bound(g_m1_parse_binary, "parse_binary", 388); Value _t3246 = v_p_3242; Value _t3247 = k_bound(g_m1_parse_and, "parse_and", 388); Value _t3248 = ({ Value _t3249 = k_string_n("or", 2); Value _t3250[] = {_t3249}; k_list_from(_t3250, 1); }); Value _t3251[] = {_t3246, _t3247, _t3248}; k_tailcall(_t3245, _t3251, 3, NULL, NULL, 0, 388); });
    }
    _next130: ;
    k_no_match("parse_or", args, 1, 388);
    return k_nap();
}

static Value fn_m1_parse_and(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3251 = k_nap();
        Value _t3253 = args[0];
        v_p_3251 = _t3253;
        return ({ Value _t3254 = k_bound(g_m1_parse_binary, "parse_binary", 390); Value _t3255 = v_p_3251; Value _t3256 = k_bound(g_m1_parse_cmp, "parse_cmp", 390); Value _t3257 = ({ Value _t3258 = k_string_n("and", 3); Value _t3259[] = {_t3258}; k_list_from(_t3259, 1); }); Value _t3260[] = {_t3255, _t3256, _t3257}; k_tailcall(_t3254, _t3260, 3, NULL, NULL, 0, 390); });
    }
    _next131: ;
    k_no_match("parse_and", args, 1, 390);
    return k_nap();
}

static Value fn_m1_parse_cmp(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3260 = k_nap();
        Value _t3262 = args[0];
        v_p_3260 = _t3262;
        return ({ Value _t3263 = k_bound(g_m1_parse_binary, "parse_binary", 392); Value _t3264 = v_p_3260; Value _t3265 = k_bound(g_m1_parse_concat, "parse_concat", 392); Value _t3266 = ({ Value _t3267 = k_string_n("=", 1); Value _t3268 = k_string_n("<", 1); Value _t3269 = k_string_n(">", 1); Value _t3270 = k_string_n("<=", 2); Value _t3271 = k_string_n(">=", 2); Value _t3272[] = {_t3267, _t3268, _t3269, _t3270, _t3271}; k_list_from(_t3272, 5); }); Value _t3273[] = {_t3264, _t3265, _t3266}; k_tailcall(_t3263, _t3273, 3, NULL, NULL, 0, 392); });
    }
    _next132: ;
    k_no_match("parse_cmp", args, 1, 392);
    return k_nap();
}

static Value fn_m1_parse_concat(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3273 = k_nap();
        Value _t3275 = args[0];
        v_p_3273 = _t3275;
        return ({ Value _t3276 = k_bound(g_m1_parse_binary, "parse_binary", 394); Value _t3277 = v_p_3273; Value _t3278 = k_bound(g_m1_parse_add, "parse_add", 394); Value _t3279 = ({ Value _t3280 = k_string_n("++", 2); Value _t3281[] = {_t3280}; k_list_from(_t3281, 1); }); Value _t3282[] = {_t3277, _t3278, _t3279}; k_tailcall(_t3276, _t3282, 3, NULL, NULL, 0, 394); });
    }
    _next133: ;
    k_no_match("parse_concat", args, 1, 394);
    return k_nap();
}

static Value fn_m1_parse_add(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3282 = k_nap();
        Value _t3284 = args[0];
        v_p_3282 = _t3284;
        return ({ Value _t3285 = k_bound(g_m1_parse_binary, "parse_binary", 396); Value _t3286 = v_p_3282; Value _t3287 = k_bound(g_m1_parse_mul, "parse_mul", 396); Value _t3288 = ({ Value _t3289 = k_string_n("+", 1); Value _t3290 = k_string_n("-", 1); Value _t3291[] = {_t3289, _t3290}; k_list_from(_t3291, 2); }); Value _t3292[] = {_t3286, _t3287, _t3288}; k_tailcall(_t3285, _t3292, 3, NULL, NULL, 0, 396); });
    }
    _next134: ;
    k_no_match("parse_add", args, 1, 396);
    return k_nap();
}

static Value fn_m1_parse_mul(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3292 = k_nap();
        Value _t3294 = args[0];
        v_p_3292 = _t3294;
        return ({ Value _t3295 = k_bound(g_m1_parse_binary, "parse_binary", 398); Value _t3296 = v_p_3292; Value _t3297 = k_bound(g_m1_parse_unary, "parse_unary", 398); Value _t3298 = ({ Value _t3299 = k_string_n("*", 1); Value _t3300 = k_string_n("/", 1); Value _t3301 = k_string_n("//", 2); Value _t3302 = k_string_n("%", 1); Value _t3303[] = {_t3299, _t3300, _t3301, _t3302}; k_list_from(_t3303, 4); }); Value _t3304[] = {_t3296, _t3297, _t3298}; k_tailcall(_t3295, _t3304, 3, NULL, NULL, 0, 398); });
    }
    _next135: ;
    k_no_match("parse_mul", args, 1, 398);
    return k_nap();
}

static Value fn_m1_parse_unary(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3304 = k_nap();
        Value _t3306 = args[0];
        v_p_3304 = _t3306;
        return ({  ({ Value _t3307 = ({ Value _t3308 = k_bound(g_m1_at_kw, "at_kw", 401); Value _t3309 = v_p_3304; Value _t3310 = k_string_n("not", 3); Value _t3311[] = {_t3309, _t3310}; k_apply(_t3308, _t3311, 2, NULL, NULL, 0, 401); }); if (_t3307.kind != K_BOOL) k_error(401, "if condition must be true or false"); (_t3307.i ? ({ Value _t3312 = k_bound(g_m1_unary_node, "unary_node", 401); Value _t3313 = v_p_3304; Value _t3314 = k_string_n("not", 3); Value _t3315[] = {_t3313, _t3314}; k_tailcall(_t3312, _t3315, 2, NULL, NULL, 0, 401); }) : ({ Value _t3316 = ({ Value _t3317 = k_bound(g_m1_at_sym, "at_sym", 401); Value _t3318 = v_p_3304; Value _t3319 = k_string_n("-", 1); Value _t3320[] = {_t3318, _t3319}; k_apply(_t3317, _t3320, 2, NULL, NULL, 0, 401); }); if (_t3316.kind != K_BOOL) k_error(401, "if condition must be true or false"); (_t3316.i ? ({ Value _t3321 = k_bound(g_m1_unary_node, "unary_node", 401); Value _t3322 = v_p_3304; Value _t3323 = k_string_n("-", 1); Value _t3324[] = {_t3322, _t3323}; k_tailcall(_t3321, _t3324, 2, NULL, NULL, 0, 401); }) : ({ Value _t3325 = k_bound(g_m1_parse_postfix, "parse_postfix", 401); Value _t3326 = v_p_3304; Value _t3327[] = {_t3326}; k_tailcall(_t3325, _t3327, 1, NULL, NULL, 0, 401); })); })); }); });
    }
    _next136: ;
    k_no_match("parse_unary", args, 1, 400);
    return k_nap();
}

static Value fn_m1_unary_node(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3327 = k_nap();
        Value v_op_3328 = k_nap();
        Value _t3330 = args[0];
        v_p_3327 = _t3330;
        Value _t3331 = args[1];
        v_op_3328 = _t3331;
        return ({ (void)(({ Value _t3332 = k_bound(g_m1_next_tok, "next_tok", 404); Value _t3333 = v_p_3327; Value _t3334[] = {_t3333}; k_apply(_t3332, _t3334, 1, NULL, NULL, 0, 404); })); ({ Value _t3335 = k_bound(g_m1_make_node, "make_node", 405); Value _t3336 = k_string_n("un", 2); Value _t3337 = v_op_3328; Value _t3338 = ({ Value _t3339 = k_bound(g_m1_parse_unary, "parse_unary", 405); Value _t3340 = v_p_3327; Value _t3341[] = {_t3340}; k_apply(_t3339, _t3341, 1, NULL, NULL, 0, 405); }); Value _t3342 = k_bound(g_m1_nap_value, "nap_value", 405); Value _t3343 = k_bound(g_m1_nap_value, "nap_value", 405); Value _t3344 = ({ Value _t3345 = v_p_3327; Value _t3346 = k_string_n("line", 4); k_index(_t3345, _t3346, 0, 405); }); Value _t3347[] = {_t3336, _t3337, _t3338, _t3342, _t3343, _t3344}; k_tailcall(_t3335, _t3347, 6, NULL, NULL, 0, 405); }); });
    }
    _next137: ;
    k_no_match("unary_node", args, 2, 403);
    return k_nap();
}

static Value fn_m1_parse_postfix(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3347 = k_nap();
        Value _t3349 = args[0];
        v_p_3347 = _t3349;
        return ({ Value _t3350 = ({ Value _t3351 = k_bound(g_m1_parse_call, "parse_call", 408); Value _t3352 = v_p_3347; Value _t3353[] = {_t3352}; k_apply(_t3351, _t3353, 1, NULL, NULL, 0, 408); }); Value v_node_3353 = k_nap(); Value _t3355 = _t3350; v_node_3353 = _t3355; ({ Value _t3356 = k_bound(g_m1_postfix_loop, "postfix_loop", 409); Value _t3357 = v_p_3347; Value _t3358 = v_node_3353; Value _t3359[] = {_t3357, _t3358}; k_tailcall(_t3356, _t3359, 2, NULL, NULL, 0, 409); }); });
    }
    _next138: ;
    k_no_match("parse_postfix", args, 1, 407);
    return k_nap();
}

static Value fn_m1_postfix_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3359 = k_nap();
        Value v_node_3360 = k_nap();
        Value _t3362 = args[0];
        v_p_3359 = _t3362;
        Value _t3363 = args[1];
        v_node_3360 = _t3363;
        return ({ Value _t3364 = ({ Value _t3365 = k_bound(g_m1_peek_tok, "peek_tok", 412); Value _t3366 = v_p_3359; Value _t3367[] = {_t3366}; k_apply(_t3365, _t3367, 1, NULL, NULL, 0, 412); }); Value v_t_3367 = k_nap(); Value _t3369 = _t3364; v_t_3367 = _t3369; Value _t3370 = ({ Value _t3371 = ({ Value _t3373 = v_p_3359; Value _t3374 = k_string_n("toks", 4); k_index(_t3373, _t3374, 0, 413); }); Value _t3372 = ({ Value _t3375 = ({ Value _t3377 = v_p_3359; Value _t3378 = k_string_n("pos", 3); k_index(_t3377, _t3378, 0, 413); }); Value _t3376 = k_int(1LL); k_binary(KOP_SUB, _t3375, _t3376, 413); }); k_index(_t3371, _t3372, 0, 413); }); Value v_prev_3378 = k_nap(); Value _t3380 = _t3370; v_prev_3378 = _t3380; ({ Value _t3381 = ({ Value _t3382 = ({ Value _t3384 = ({ Value _t3386 = ({ Value _t3388 = v_t_3367; Value _t3389 = k_string_n("kind", 4); k_index(_t3388, _t3389, 0, 414); }); Value _t3387 = k_string_n("sym", 3); k_binary(KOP_EQ, _t3386, _t3387, 414); }); int _t3385 = k_need_bool(_t3384, "and", 414); (_t3385 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3390 = ({ Value _t3392 = v_t_3367; Value _t3393 = k_string_n("value", 5); k_index(_t3392, _t3393, 0, 414); }); Value _t3391 = k_string_n("[", 1); k_binary(KOP_EQ, _t3390, _t3391, 414); }), "and", 414))); }); int _t3383 = k_need_bool(_t3382, "and", 414); (_t3383 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3394 = ({ Value _t3396 = v_t_3367; Value _t3397 = k_string_n("start", 5); k_index(_t3396, _t3397, 0, 414); }); Value _t3395 = ({ Value _t3398 = v_prev_3378; Value _t3399 = k_string_n("end", 3); k_index(_t3398, _t3399, 0, 414); }); k_binary(KOP_EQ, _t3394, _t3395, 414); }), "and", 414))); }); if (_t3381.kind != K_BOOL) k_error(414, "if condition must be true or false"); (_t3381.i ? ({ Value _t3400 = k_bound(g_m1_postfix_index, "postfix_index", 414); Value _t3401 = v_p_3359; Value _t3402 = v_node_3360; Value _t3403[] = {_t3401, _t3402}; k_tailcall(_t3400, _t3403, 2, NULL, NULL, 0, 414); }) : ({ Value _t3404 = ({ Value _t3405 = ({ Value _t3407 = ({ Value _t3409 = ({ Value _t3411 = v_t_3367; Value _t3412 = k_string_n("kind", 4); k_index(_t3411, _t3412, 0, 414); }); Value _t3410 = k_string_n("sym", 3); k_binary(KOP_EQ, _t3409, _t3410, 414); }); int _t3408 = k_need_bool(_t3407, "and", 414); (_t3408 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3413 = ({ Value _t3415 = v_t_3367; Value _t3416 = k_string_n("value", 5); k_index(_t3415, _t3416, 0, 414); }); Value _t3414 = k_string_n("?", 1); k_binary(KOP_EQ, _t3413, _t3414, 414); }), "and", 414))); }); int _t3406 = k_need_bool(_t3405, "and", 414); (_t3406 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3417 = ({ Value _t3419 = v_t_3367; Value _t3420 = k_string_n("start", 5); k_index(_t3419, _t3420, 0, 414); }); Value _t3418 = ({ Value _t3421 = v_prev_3378; Value _t3422 = k_string_n("end", 3); k_index(_t3421, _t3422, 0, 414); }); k_binary(KOP_EQ, _t3417, _t3418, 414); }), "and", 414))); }); if (_t3404.kind != K_BOOL) k_error(414, "if condition must be true or false"); (_t3404.i ? ({ Value _t3423 = k_bound(g_m1_postfix_propagate, "postfix_propagate", 414); Value _t3424 = v_p_3359; Value _t3425 = v_node_3360; Value _t3426[] = {_t3424, _t3425}; k_tailcall(_t3423, _t3426, 2, NULL, NULL, 0, 414); }) : ({ Value _t3427 = ({ Value _t3428 = ({ Value _t3430 = ({ Value _t3432 = v_t_3367; Value _t3433 = k_string_n("kind", 4); k_index(_t3432, _t3433, 0, 414); }); Value _t3431 = k_string_n("sym", 3); k_binary(KOP_EQ, _t3430, _t3431, 414); }); int _t3429 = k_need_bool(_t3428, "and", 414); (_t3429 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3434 = ({ Value _t3436 = v_t_3367; Value _t3437 = k_string_n("value", 5); k_index(_t3436, _t3437, 0, 414); }); Value _t3435 = k_string_n("..", 2); k_binary(KOP_EQ, _t3434, _t3435, 414); }), "and", 414))); }); if (_t3427.kind != K_BOOL) k_error(414, "if condition must be true or false"); (_t3427.i ? ({ Value _t3438 = k_bound(g_m1_postfix_range, "postfix_range", 414); Value _t3439 = v_p_3359; Value _t3440 = v_node_3360; Value _t3441[] = {_t3439, _t3440}; k_tailcall(_t3438, _t3441, 2, NULL, NULL, 0, 414); }) : v_node_3360); })); })); }); });
    }
    _next139: ;
    k_no_match("postfix_loop", args, 2, 411);
    return k_nap();
}

static Value fn_m1_postfix_index(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3441 = k_nap();
        Value v_node_3442 = k_nap();
        Value _t3444 = args[0];
        v_p_3441 = _t3444;
        Value _t3445 = args[1];
        v_node_3442 = _t3445;
        return ({ (void)(({ Value _t3446 = k_bound(g_m1_next_tok, "next_tok", 417); Value _t3447 = v_p_3441; Value _t3448[] = {_t3447}; k_apply(_t3446, _t3448, 1, NULL, NULL, 0, 417); })); Value _t3449 = ({ Value _t3450 = k_bound(g_m1_parse_pipe, "parse_pipe", 418); Value _t3451 = v_p_3441; Value _t3452[] = {_t3451}; k_apply(_t3450, _t3452, 1, NULL, NULL, 0, 418); }); Value v_idx_3452 = k_nap(); Value _t3454 = _t3449; v_idx_3452 = _t3454; (void)(({ Value _t3455 = k_bound(g_m1_expect_sym, "expect_sym", 419); Value _t3456 = v_p_3441; Value _t3457 = k_string_n("]", 1); Value _t3458[] = {_t3456, _t3457}; k_apply(_t3455, _t3458, 2, NULL, NULL, 0, 419); })); ({ Value _t3459 = k_bound(g_m1_postfix_loop, "postfix_loop", 420); Value _t3460 = v_p_3441; Value _t3461 = ({ Value _t3462 = k_bound(g_m1_make_node, "make_node", 420); Value _t3463 = k_string_n("index", 5); Value _t3464 = v_node_3442; Value _t3465 = v_idx_3452; Value _t3466 = k_bound(g_m1_nap_value, "nap_value", 420); Value _t3467 = k_bound(g_m1_nap_value, "nap_value", 420); Value _t3468 = ({ Value _t3469 = v_p_3441; Value _t3470 = k_string_n("line", 4); k_index(_t3469, _t3470, 0, 420); }); Value _t3471[] = {_t3463, _t3464, _t3465, _t3466, _t3467, _t3468}; k_apply(_t3462, _t3471, 6, NULL, NULL, 0, 420); }); Value _t3472[] = {_t3460, _t3461}; k_tailcall(_t3459, _t3472, 2, NULL, NULL, 0, 420); }); });
    }
    _next140: ;
    k_no_match("postfix_index", args, 2, 416);
    return k_nap();
}

static Value fn_m1_postfix_propagate(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3472 = k_nap();
        Value v_node_3473 = k_nap();
        Value _t3475 = args[0];
        v_p_3472 = _t3475;
        Value _t3476 = args[1];
        v_node_3473 = _t3476;
        return ({ (void)(({ Value _t3477 = k_bound(g_m1_next_tok, "next_tok", 423); Value _t3478 = v_p_3472; Value _t3479[] = {_t3478}; k_apply(_t3477, _t3479, 1, NULL, NULL, 0, 423); })); ({ Value _t3480 = k_bound(g_m1_postfix_loop, "postfix_loop", 424); Value _t3481 = v_p_3472; Value _t3482 = ({ Value _t3483 = k_bound(g_m1_make_node, "make_node", 424); Value _t3484 = k_string_n("propagate", 9); Value _t3485 = v_node_3473; Value _t3486 = k_bound(g_m1_nap_value, "nap_value", 424); Value _t3487 = k_bound(g_m1_nap_value, "nap_value", 424); Value _t3488 = k_bound(g_m1_nap_value, "nap_value", 424); Value _t3489 = ({ Value _t3490 = v_p_3472; Value _t3491 = k_string_n("line", 4); k_index(_t3490, _t3491, 0, 424); }); Value _t3492[] = {_t3484, _t3485, _t3486, _t3487, _t3488, _t3489}; k_apply(_t3483, _t3492, 6, NULL, NULL, 0, 424); }); Value _t3493[] = {_t3481, _t3482}; k_tailcall(_t3480, _t3493, 2, NULL, NULL, 0, 424); }); });
    }
    _next141: ;
    k_no_match("postfix_propagate", args, 2, 422);
    return k_nap();
}

static Value fn_m1_postfix_range(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3493 = k_nap();
        Value v_node_3494 = k_nap();
        Value _t3496 = args[0];
        v_p_3493 = _t3496;
        Value _t3497 = args[1];
        v_node_3494 = _t3497;
        return ({ (void)(({ Value _t3498 = k_bound(g_m1_next_tok, "next_tok", 427); Value _t3499 = v_p_3493; Value _t3500[] = {_t3499}; k_apply(_t3498, _t3500, 1, NULL, NULL, 0, 427); })); Value _t3501 = ({ Value _t3502 = k_bound(g_m1_parse_unary, "parse_unary", 428); Value _t3503 = v_p_3493; Value _t3504[] = {_t3503}; k_apply(_t3502, _t3504, 1, NULL, NULL, 0, 428); }); Value v_hi_3504 = k_nap(); Value _t3506 = _t3501; v_hi_3504 = _t3506; ({ Value _t3507 = k_bound(g_m1_postfix_loop, "postfix_loop", 429); Value _t3508 = v_p_3493; Value _t3509 = ({ Value _t3510 = k_bound(g_m1_make_node, "make_node", 429); Value _t3511 = k_string_n("range", 5); Value _t3512 = v_node_3494; Value _t3513 = v_hi_3504; Value _t3514 = k_bound(g_m1_nap_value, "nap_value", 429); Value _t3515 = k_bound(g_m1_nap_value, "nap_value", 429); Value _t3516 = ({ Value _t3517 = v_p_3493; Value _t3518 = k_string_n("line", 4); k_index(_t3517, _t3518, 0, 429); }); Value _t3519[] = {_t3511, _t3512, _t3513, _t3514, _t3515, _t3516}; k_apply(_t3510, _t3519, 6, NULL, NULL, 0, 429); }); Value _t3520[] = {_t3508, _t3509}; k_tailcall(_t3507, _t3520, 2, NULL, NULL, 0, 429); }); });
    }
    _next142: ;
    k_no_match("postfix_range", args, 2, 426);
    return k_nap();
}

static Value fn_m1_starts_argument(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_t_3520 = k_nap();
        Value _t3522 = args[0];
        v_t_3520 = _t3522;
        return ({  ({ Value _t3523 = ({ Value _t3524 = ({ Value _t3526 = ({ Value _t3528 = ({ Value _t3530 = v_t_3520; Value _t3531 = k_string_n("kind", 4); k_index(_t3530, _t3531, 0, 432); }); Value _t3529 = k_string_n("num", 3); k_binary(KOP_EQ, _t3528, _t3529, 432); }); int _t3527 = k_need_bool(_t3526, "or", 432); (_t3527 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3532 = ({ Value _t3534 = v_t_3520; Value _t3535 = k_string_n("kind", 4); k_index(_t3534, _t3535, 0, 432); }); Value _t3533 = k_string_n("str", 3); k_binary(KOP_EQ, _t3532, _t3533, 432); }), "or", 432))); }); int _t3525 = k_need_bool(_t3524, "or", 432); (_t3525 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3536 = ({ Value _t3538 = v_t_3520; Value _t3539 = k_string_n("kind", 4); k_index(_t3538, _t3539, 0, 432); }); Value _t3537 = k_string_n("duration", 8); k_binary(KOP_EQ, _t3536, _t3537, 432); }), "or", 432))); }); if (_t3523.kind != K_BOOL) k_error(432, "if condition must be true or false"); (_t3523.i ? k_bool(1) : ({ Value _t3540 = ({ Value _t3541 = ({ Value _t3543 = ({ Value _t3545 = v_t_3520; Value _t3546 = k_string_n("kind", 4); k_index(_t3545, _t3546, 0, 432); }); Value _t3544 = k_string_n("ident", 5); k_binary(KOP_EQ, _t3543, _t3544, 432); }); int _t3542 = k_need_bool(_t3541, "and", 432); (_t3542 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3547 = ({ Value _t3548 = ({ Value _t3550 = ({ Value _t3552 = ({ Value _t3554 = ({ Value _t3556 = v_t_3520; Value _t3557 = k_string_n("value", 5); k_index(_t3556, _t3557, 0, 432); }); Value _t3555 = k_string_n("then", 4); k_binary(KOP_EQ, _t3554, _t3555, 432); }); int _t3553 = k_need_bool(_t3552, "or", 432); (_t3553 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3558 = ({ Value _t3560 = v_t_3520; Value _t3561 = k_string_n("value", 5); k_index(_t3560, _t3561, 0, 432); }); Value _t3559 = k_string_n("else", 4); k_binary(KOP_EQ, _t3558, _t3559, 432); }), "or", 432))); }); int _t3551 = k_need_bool(_t3550, "or", 432); (_t3551 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3562 = ({ Value _t3564 = v_t_3520; Value _t3565 = k_string_n("value", 5); k_index(_t3564, _t3565, 0, 432); }); Value _t3563 = k_string_n("and", 3); k_binary(KOP_EQ, _t3562, _t3563, 432); }), "or", 432))); }); int _t3549 = k_need_bool(_t3548, "or", 432); (_t3549 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3566 = ({ Value _t3568 = v_t_3520; Value _t3569 = k_string_n("value", 5); k_index(_t3568, _t3569, 0, 432); }); Value _t3567 = k_string_n("or", 2); k_binary(KOP_EQ, _t3566, _t3567, 432); }), "or", 432))); }); k_bool(!k_need_bool(_t3547, "not", 432)); }), "and", 432))); }); if (_t3540.kind != K_BOOL) k_error(432, "if condition must be true or false"); (_t3540.i ? k_bool(1) : ({ Value _t3570 = ({ Value _t3572 = ({ Value _t3574 = v_t_3520; Value _t3575 = k_string_n("kind", 4); k_index(_t3574, _t3575, 0, 432); }); Value _t3573 = k_string_n("sym", 3); k_binary(KOP_EQ, _t3572, _t3573, 432); }); int _t3571 = k_need_bool(_t3570, "and", 432); (_t3571 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3576 = ({ Value _t3578 = ({ Value _t3580 = ({ Value _t3582 = v_t_3520; Value _t3583 = k_string_n("value", 5); k_index(_t3582, _t3583, 0, 432); }); Value _t3581 = k_string_n("[", 1); k_binary(KOP_EQ, _t3580, _t3581, 432); }); int _t3579 = k_need_bool(_t3578, "or", 432); (_t3579 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3584 = ({ Value _t3586 = v_t_3520; Value _t3587 = k_string_n("value", 5); k_index(_t3586, _t3587, 0, 432); }); Value _t3585 = k_string_n("{", 1); k_binary(KOP_EQ, _t3584, _t3585, 432); }), "or", 432))); }); int _t3577 = k_need_bool(_t3576, "or", 432); (_t3577 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3588 = ({ Value _t3590 = v_t_3520; Value _t3591 = k_string_n("value", 5); k_index(_t3590, _t3591, 0, 432); }); Value _t3589 = k_string_n("(", 1); k_binary(KOP_EQ, _t3588, _t3589, 432); }), "or", 432))); }), "and", 432))); })); })); }); });
    }
    _next143: ;
    k_no_match("starts_argument", args, 1, 431);
    return k_nap();
}

static Value fn_m1_parse_call(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3591 = k_nap();
        Value _t3593 = args[0];
        v_p_3591 = _t3593;
        return ({ Value _t3594 = ({ Value _t3595 = k_bound(g_m1_parse_primary, "parse_primary", 435); Value _t3596 = v_p_3591; Value _t3597[] = {_t3596}; k_apply(_t3595, _t3597, 1, NULL, NULL, 0, 435); }); Value v_node_3597 = k_nap(); Value _t3599 = _t3594; v_node_3597 = _t3599; ({ Value _t3600 = ({ Value _t3601 = ({ Value _t3603 = ({ Value _t3605 = ({ Value _t3607 = ({ Value _t3609 = ({ Value _t3611 = v_node_3597; Value _t3612 = k_string_n("kind", 4); k_index(_t3611, _t3612, 0, 436); }); Value _t3610 = k_string_n("lit", 3); k_binary(KOP_EQ, _t3609, _t3610, 436); }); int _t3608 = k_need_bool(_t3607, "or", 436); (_t3608 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3613 = ({ Value _t3615 = v_node_3597; Value _t3616 = k_string_n("kind", 4); k_index(_t3615, _t3616, 0, 436); }); Value _t3614 = k_string_n("list", 4); k_binary(KOP_EQ, _t3613, _t3614, 436); }), "or", 436))); }); int _t3606 = k_need_bool(_t3605, "or", 436); (_t3606 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3617 = ({ Value _t3619 = v_node_3597; Value _t3620 = k_string_n("kind", 4); k_index(_t3619, _t3620, 0, 436); }); Value _t3618 = k_string_n("dict", 4); k_binary(KOP_EQ, _t3617, _t3618, 436); }), "or", 436))); }); int _t3604 = k_need_bool(_t3603, "or", 436); (_t3604 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3621 = ({ Value _t3623 = v_node_3597; Value _t3624 = k_string_n("kind", 4); k_index(_t3623, _t3624, 0, 436); }); Value _t3622 = k_string_n("interp", 6); k_binary(KOP_EQ, _t3621, _t3622, 436); }), "or", 436))); }); int _t3602 = k_need_bool(_t3601, "or", 436); (_t3602 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3625 = ({ Value _t3627 = v_node_3597; Value _t3628 = k_string_n("kind", 4); k_index(_t3627, _t3628, 0, 436); }); Value _t3626 = k_string_n("range", 5); k_binary(KOP_EQ, _t3625, _t3626, 436); }), "or", 436))); }); if (_t3600.kind != K_BOOL) k_error(436, "if condition must be true or false"); (_t3600.i ? v_node_3597 : ({ Value _t3629 = k_bound(g_m1_call_loop, "call_loop", 436); Value _t3630 = v_p_3591; Value _t3631 = v_node_3597; Value _t3632 = ({ Value _t3633[] = {k_nap()}; k_list_from(_t3633, 0); }); Value _t3634 = ({ Value _t3635[] = {k_nap()}; Value _t3636[] = {k_nap()}; k_dict_from(_t3635, _t3636, 0, 436); }); Value _t3637[] = {_t3630, _t3631, _t3632, _t3634}; k_tailcall(_t3629, _t3637, 4, NULL, NULL, 0, 436); })); }); });
    }
    _next144: ;
    k_no_match("parse_call", args, 1, 434);
    return k_nap();
}

static Value fn_m1_call_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3637 = k_nap();
        Value v_node_3638 = k_nap();
        Value v_args_3639 = k_nap();
        Value v_kwargs_3640 = k_nap();
        Value _t3642 = args[0];
        v_p_3637 = _t3642;
        Value _t3643 = args[1];
        v_node_3638 = _t3643;
        Value _t3644 = args[2];
        v_args_3639 = _t3644;
        Value _t3645 = args[3];
        v_kwargs_3640 = _t3645;
        return ({ Value _t3646 = ({ Value _t3647 = k_bound(g_m1_peek_tok, "peek_tok", 439); Value _t3648 = v_p_3637; Value _t3649[] = {_t3648}; k_apply(_t3647, _t3649, 1, NULL, NULL, 0, 439); }); Value v_t_3649 = k_nap(); Value _t3651 = _t3646; v_t_3649 = _t3651; ({ Value _t3652 = ({ Value _t3653 = k_bound(g_m1_is_named_arg, "is_named_arg", 440); Value _t3654 = v_p_3637; Value _t3655 = v_t_3649; Value _t3656[] = {_t3654, _t3655}; k_apply(_t3653, _t3656, 2, NULL, NULL, 0, 440); }); if (_t3652.kind != K_BOOL) k_error(440, "if condition must be true or false"); (_t3652.i ? ({ Value _t3657 = k_bound(g_m1_call_named, "call_named", 440); Value _t3658 = v_p_3637; Value _t3659 = v_node_3638; Value _t3660 = v_args_3639; Value _t3661 = v_kwargs_3640; Value _t3662 = v_t_3649; Value _t3663[] = {_t3658, _t3659, _t3660, _t3661, _t3662}; k_tailcall(_t3657, _t3663, 5, NULL, NULL, 0, 440); }) : ({ Value _t3664 = ({ Value _t3665 = ({ Value _t3667 = k_bound(g_m1_starts_argument, "starts_argument", 440); Value _t3668 = v_t_3649; Value _t3669[] = {_t3668}; k_apply(_t3667, _t3669, 1, NULL, NULL, 0, 440); }); int _t3666 = k_need_bool(_t3665, "and", 440); (_t3666 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3670 = ({ Value _t3671 = k_bound(g_m1_glued_bracket, "glued_bracket", 440); Value _t3672 = v_p_3637; Value _t3673 = v_t_3649; Value _t3674[] = {_t3672, _t3673}; k_apply(_t3671, _t3674, 2, NULL, NULL, 0, 440); }); k_bool(!k_need_bool(_t3670, "not", 440)); }), "and", 440))); }); if (_t3664.kind != K_BOOL) k_error(440, "if condition must be true or false"); (_t3664.i ? ({ Value _t3675 = k_bound(g_m1_call_arg, "call_arg", 440); Value _t3676 = v_p_3637; Value _t3677 = v_node_3638; Value _t3678 = v_args_3639; Value _t3679 = v_kwargs_3640; Value _t3680[] = {_t3676, _t3677, _t3678, _t3679}; k_tailcall(_t3675, _t3680, 4, NULL, NULL, 0, 440); }) : ({ Value _t3681 = k_bound(g_m1_finish_call, "finish_call", 440); Value _t3682 = v_p_3637; Value _t3683 = v_node_3638; Value _t3684 = v_args_3639; Value _t3685 = v_kwargs_3640; Value _t3686[] = {_t3682, _t3683, _t3684, _t3685}; k_tailcall(_t3681, _t3686, 4, NULL, NULL, 0, 440); })); })); }); });
    }
    _next145: ;
    k_no_match("call_loop", args, 4, 438);
    return k_nap();
}

static Value fn_m1_glued_bracket(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3686 = k_nap();
        Value v_t_3687 = k_nap();
        Value _t3689 = args[0];
        v_p_3686 = _t3689;
        Value _t3690 = args[1];
        v_t_3687 = _t3690;
        return ({ Value _t3691 = ({ Value _t3692 = ({ Value _t3694 = v_p_3686; Value _t3695 = k_string_n("toks", 4); k_index(_t3694, _t3695, 0, 443); }); Value _t3693 = ({ Value _t3696 = ({ Value _t3698 = v_p_3686; Value _t3699 = k_string_n("pos", 3); k_index(_t3698, _t3699, 0, 443); }); Value _t3697 = k_int(1LL); k_binary(KOP_SUB, _t3696, _t3697, 443); }); k_index(_t3692, _t3693, 0, 443); }); Value v_prev_3699 = k_nap(); Value _t3701 = _t3691; v_prev_3699 = _t3701; ({ Value _t3702 = ({ Value _t3704 = ({ Value _t3706 = ({ Value _t3708 = v_t_3687; Value _t3709 = k_string_n("kind", 4); k_index(_t3708, _t3709, 0, 444); }); Value _t3707 = k_string_n("sym", 3); k_binary(KOP_EQ, _t3706, _t3707, 444); }); int _t3705 = k_need_bool(_t3704, "and", 444); (_t3705 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3710 = ({ Value _t3712 = ({ Value _t3714 = ({ Value _t3716 = v_t_3687; Value _t3717 = k_string_n("value", 5); k_index(_t3716, _t3717, 0, 444); }); Value _t3715 = k_string_n("[", 1); k_binary(KOP_EQ, _t3714, _t3715, 444); }); int _t3713 = k_need_bool(_t3712, "or", 444); (_t3713 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3718 = ({ Value _t3720 = v_t_3687; Value _t3721 = k_string_n("value", 5); k_index(_t3720, _t3721, 0, 444); }); Value _t3719 = k_string_n("{", 1); k_binary(KOP_EQ, _t3718, _t3719, 444); }), "or", 444))); }); int _t3711 = k_need_bool(_t3710, "or", 444); (_t3711 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t3722 = ({ Value _t3724 = v_t_3687; Value _t3725 = k_string_n("value", 5); k_index(_t3724, _t3725, 0, 444); }); Value _t3723 = k_string_n("(", 1); k_binary(KOP_EQ, _t3722, _t3723, 444); }), "or", 444))); }), "and", 444))); }); int _t3703 = k_need_bool(_t3702, "and", 444); (_t3703 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3726 = ({ Value _t3728 = v_t_3687; Value _t3729 = k_string_n("start", 5); k_index(_t3728, _t3729, 0, 444); }); Value _t3727 = ({ Value _t3730 = v_prev_3699; Value _t3731 = k_string_n("end", 3); k_index(_t3730, _t3731, 0, 444); }); k_binary(KOP_EQ, _t3726, _t3727, 444); }), "and", 444))); }); });
    }
    _next146: ;
    k_no_match("glued_bracket", args, 2, 442);
    return k_nap();
}

static Value fn_m1_is_named_arg(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3731 = k_nap();
        Value v_t_3732 = k_nap();
        Value _t3734 = args[0];
        v_p_3731 = _t3734;
        Value _t3735 = args[1];
        v_t_3732 = _t3735;
        return ({ Value _t3736 = ({ Value _t3737 = k_bound(g_m1_peek_at, "peek_at", 447); Value _t3738 = v_p_3731; Value _t3739 = k_int(1LL); Value _t3740[] = {_t3738, _t3739}; k_apply(_t3737, _t3740, 2, NULL, NULL, 0, 447); }); Value v_eq_3740 = k_nap(); Value _t3742 = _t3736; v_eq_3740 = _t3742; Value _t3743 = ({ Value _t3744 = k_bound(g_m1_peek_at, "peek_at", 448); Value _t3745 = v_p_3731; Value _t3746 = k_int(2LL); Value _t3747[] = {_t3745, _t3746}; k_apply(_t3744, _t3747, 2, NULL, NULL, 0, 448); }); Value v_val_3747 = k_nap(); Value _t3749 = _t3743; v_val_3747 = _t3749; ({ Value _t3750 = ({ Value _t3752 = ({ Value _t3754 = ({ Value _t3756 = ({ Value _t3758 = ({ Value _t3760 = v_t_3732; Value _t3761 = k_string_n("kind", 4); k_index(_t3760, _t3761, 0, 449); }); Value _t3759 = k_string_n("ident", 5); k_binary(KOP_EQ, _t3758, _t3759, 449); }); int _t3757 = k_need_bool(_t3756, "and", 449); (_t3757 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3762 = ({ Value _t3764 = v_eq_3740; Value _t3765 = k_string_n("kind", 4); k_index(_t3764, _t3765, 0, 449); }); Value _t3763 = k_string_n("sym", 3); k_binary(KOP_EQ, _t3762, _t3763, 449); }), "and", 449))); }); int _t3755 = k_need_bool(_t3754, "and", 449); (_t3755 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3766 = ({ Value _t3768 = v_eq_3740; Value _t3769 = k_string_n("value", 5); k_index(_t3768, _t3769, 0, 449); }); Value _t3767 = k_string_n("=", 1); k_binary(KOP_EQ, _t3766, _t3767, 449); }), "and", 449))); }); int _t3753 = k_need_bool(_t3752, "and", 449); (_t3753 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3770 = ({ Value _t3772 = v_eq_3740; Value _t3773 = k_string_n("start", 5); k_index(_t3772, _t3773, 0, 449); }); Value _t3771 = ({ Value _t3774 = v_t_3732; Value _t3775 = k_string_n("end", 3); k_index(_t3774, _t3775, 0, 449); }); k_binary(KOP_EQ, _t3770, _t3771, 449); }), "and", 449))); }); int _t3751 = k_need_bool(_t3750, "and", 449); (_t3751 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3776 = ({ Value _t3778 = v_val_3747; Value _t3779 = k_string_n("start", 5); k_index(_t3778, _t3779, 0, 449); }); Value _t3777 = ({ Value _t3780 = v_eq_3740; Value _t3781 = k_string_n("end", 3); k_index(_t3780, _t3781, 0, 449); }); k_binary(KOP_EQ, _t3776, _t3777, 449); }), "and", 449))); }); });
    }
    _next147: ;
    k_no_match("is_named_arg", args, 2, 446);
    return k_nap();
}

static Value fn_m1_call_named(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3781 = k_nap();
        Value v_node_3782 = k_nap();
        Value v_args_3783 = k_nap();
        Value v_kwargs_3784 = k_nap();
        Value v_t_3785 = k_nap();
        Value _t3787 = args[0];
        v_p_3781 = _t3787;
        Value _t3788 = args[1];
        v_node_3782 = _t3788;
        Value _t3789 = args[2];
        v_args_3783 = _t3789;
        Value _t3790 = args[3];
        v_kwargs_3784 = _t3790;
        Value _t3791 = args[4];
        v_t_3785 = _t3791;
        return ({ (void)(({ Value _t3792 = k_bound(g_m1_next_tok, "next_tok", 452); Value _t3793 = v_p_3781; Value _t3794[] = {_t3793}; k_apply(_t3792, _t3794, 1, NULL, NULL, 0, 452); })); (void)(({ Value _t3795 = k_bound(g_m1_next_tok, "next_tok", 453); Value _t3796 = v_p_3781; Value _t3797[] = {_t3796}; k_apply(_t3795, _t3797, 1, NULL, NULL, 0, 453); })); Value _t3798 = v_kwargs_3784; Value _t3799 = ({ Value _t3801 = v_t_3785; Value _t3802 = k_string_n("value", 5); k_index(_t3801, _t3802, 0, 454); }); Value _t3800 = ({ Value _t3803 = k_bound(g_m1_parse_argument, "parse_argument", 454); Value _t3804 = v_p_3781; Value _t3805[] = {_t3804}; k_apply(_t3803, _t3805, 1, NULL, NULL, 0, 454); }); k_mutate(_t3798, _t3799, _t3800, 454); ({ Value _t3806 = k_bound(g_m1_call_loop, "call_loop", 455); Value _t3807 = v_p_3781; Value _t3808 = v_node_3782; Value _t3809 = v_args_3783; Value _t3810 = v_kwargs_3784; Value _t3811[] = {_t3807, _t3808, _t3809, _t3810}; k_tailcall(_t3806, _t3811, 4, NULL, NULL, 0, 455); }); });
    }
    _next148: ;
    k_no_match("call_named", args, 5, 451);
    return k_nap();
}

static Value fn_m1_call_arg(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3811 = k_nap();
        Value v_node_3812 = k_nap();
        Value v_args_3813 = k_nap();
        Value v_kwargs_3814 = k_nap();
        Value _t3816 = args[0];
        v_p_3811 = _t3816;
        Value _t3817 = args[1];
        v_node_3812 = _t3817;
        Value _t3818 = args[2];
        v_args_3813 = _t3818;
        Value _t3819 = args[3];
        v_kwargs_3814 = _t3819;
        return ({ (void)(({ Value _t3820 = g_b_m1_push; Value _t3821 = v_args_3813; Value _t3822 = ({ Value _t3823 = k_bound(g_m1_parse_argument, "parse_argument", 458); Value _t3824 = v_p_3811; Value _t3825[] = {_t3824}; k_apply(_t3823, _t3825, 1, NULL, NULL, 0, 458); }); Value _t3826[] = {_t3821, _t3822}; k_apply(_t3820, _t3826, 2, NULL, NULL, 0, 458); })); ({ Value _t3827 = k_bound(g_m1_call_loop, "call_loop", 459); Value _t3828 = v_p_3811; Value _t3829 = v_node_3812; Value _t3830 = v_args_3813; Value _t3831 = v_kwargs_3814; Value _t3832[] = {_t3828, _t3829, _t3830, _t3831}; k_tailcall(_t3827, _t3832, 4, NULL, NULL, 0, 459); }); });
    }
    _next149: ;
    k_no_match("call_arg", args, 4, 457);
    return k_nap();
}

static Value fn_m1_finish_call(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3832 = k_nap();
        Value v_node_3833 = k_nap();
        Value v_args_3834 = k_nap();
        Value v_kwargs_3835 = k_nap();
        Value _t3837 = args[0];
        v_p_3832 = _t3837;
        Value _t3838 = args[1];
        v_node_3833 = _t3838;
        Value _t3839 = args[2];
        v_args_3834 = _t3839;
        Value _t3840 = args[3];
        v_kwargs_3835 = _t3840;
        return ({  ({ Value _t3841 = ({ Value _t3842 = ({ Value _t3844 = v_args_3834; Value _t3845 = ({ Value _t3846[] = {k_nap()}; k_list_from(_t3846, 0); }); k_binary(KOP_EQ, _t3844, _t3845, 462); }); int _t3843 = k_need_bool(_t3842, "and", 462); (_t3843 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3847 = ({ Value _t3849 = g_b_m1_keys; Value _t3850 = v_kwargs_3835; Value _t3851[] = {_t3850}; k_apply(_t3849, _t3851, 1, NULL, NULL, 0, 462); }); Value _t3848 = ({ Value _t3852[] = {k_nap()}; k_list_from(_t3852, 0); }); k_binary(KOP_EQ, _t3847, _t3848, 462); }), "and", 462))); }); if (_t3841.kind != K_BOOL) k_error(462, "if condition must be true or false"); (_t3841.i ? v_node_3833 : ({ Value _t3853 = k_bound(g_m1_make_node, "make_node", 462); Value _t3854 = k_string_n("call", 4); Value _t3855 = v_node_3833; Value _t3856 = v_args_3834; Value _t3857 = v_kwargs_3835; Value _t3858 = k_bound(g_m1_nap_value, "nap_value", 462); Value _t3859 = ({ Value _t3860 = v_p_3832; Value _t3861 = k_string_n("line", 4); k_index(_t3860, _t3861, 0, 462); }); Value _t3862[] = {_t3854, _t3855, _t3856, _t3857, _t3858, _t3859}; k_tailcall(_t3853, _t3862, 6, NULL, NULL, 0, 462); })); }); });
    }
    _next150: ;
    k_no_match("finish_call", args, 4, 461);
    return k_nap();
}

static Value fn_m1_parse_argument(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3862 = k_nap();
        Value _t3864 = args[0];
        v_p_3862 = _t3864;
        return ({ Value _t3865 = ({ Value _t3866 = k_bound(g_m1_parse_primary, "parse_primary", 465); Value _t3867 = v_p_3862; Value _t3868[] = {_t3867}; k_apply(_t3866, _t3868, 1, NULL, NULL, 0, 465); }); Value v_node_3868 = k_nap(); Value _t3870 = _t3865; v_node_3868 = _t3870; ({ Value _t3871 = k_bound(g_m1_argument_loop, "argument_loop", 466); Value _t3872 = v_p_3862; Value _t3873 = v_node_3868; Value _t3874[] = {_t3872, _t3873}; k_tailcall(_t3871, _t3874, 2, NULL, NULL, 0, 466); }); });
    }
    _next151: ;
    k_no_match("parse_argument", args, 1, 464);
    return k_nap();
}

static Value fn_m1_argument_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3874 = k_nap();
        Value v_node_3875 = k_nap();
        Value _t3877 = args[0];
        v_p_3874 = _t3877;
        Value _t3878 = args[1];
        v_node_3875 = _t3878;
        return ({ Value _t3879 = ({ Value _t3880 = k_bound(g_m1_peek_tok, "peek_tok", 469); Value _t3881 = v_p_3874; Value _t3882[] = {_t3881}; k_apply(_t3880, _t3882, 1, NULL, NULL, 0, 469); }); Value v_t_3882 = k_nap(); Value _t3884 = _t3879; v_t_3882 = _t3884; Value _t3885 = ({ Value _t3886 = ({ Value _t3888 = v_p_3874; Value _t3889 = k_string_n("toks", 4); k_index(_t3888, _t3889, 0, 470); }); Value _t3887 = ({ Value _t3890 = ({ Value _t3892 = v_p_3874; Value _t3893 = k_string_n("pos", 3); k_index(_t3892, _t3893, 0, 470); }); Value _t3891 = k_int(1LL); k_binary(KOP_SUB, _t3890, _t3891, 470); }); k_index(_t3886, _t3887, 0, 470); }); Value v_prev_3893 = k_nap(); Value _t3895 = _t3885; v_prev_3893 = _t3895; ({ Value _t3896 = ({ Value _t3897 = ({ Value _t3899 = ({ Value _t3901 = ({ Value _t3903 = v_t_3882; Value _t3904 = k_string_n("kind", 4); k_index(_t3903, _t3904, 0, 471); }); Value _t3902 = k_string_n("sym", 3); k_binary(KOP_EQ, _t3901, _t3902, 471); }); int _t3900 = k_need_bool(_t3899, "and", 471); (_t3900 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3905 = ({ Value _t3907 = v_t_3882; Value _t3908 = k_string_n("value", 5); k_index(_t3907, _t3908, 0, 471); }); Value _t3906 = k_string_n("[", 1); k_binary(KOP_EQ, _t3905, _t3906, 471); }), "and", 471))); }); int _t3898 = k_need_bool(_t3897, "and", 471); (_t3898 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3909 = ({ Value _t3911 = v_t_3882; Value _t3912 = k_string_n("start", 5); k_index(_t3911, _t3912, 0, 471); }); Value _t3910 = ({ Value _t3913 = v_prev_3893; Value _t3914 = k_string_n("end", 3); k_index(_t3913, _t3914, 0, 471); }); k_binary(KOP_EQ, _t3909, _t3910, 471); }), "and", 471))); }); if (_t3896.kind != K_BOOL) k_error(471, "if condition must be true or false"); (_t3896.i ? ({ Value _t3915 = k_bound(g_m1_argument_index, "argument_index", 471); Value _t3916 = v_p_3874; Value _t3917 = v_node_3875; Value _t3918[] = {_t3916, _t3917}; k_tailcall(_t3915, _t3918, 2, NULL, NULL, 0, 471); }) : ({ Value _t3919 = ({ Value _t3920 = ({ Value _t3922 = ({ Value _t3924 = v_t_3882; Value _t3925 = k_string_n("kind", 4); k_index(_t3924, _t3925, 0, 471); }); Value _t3923 = k_string_n("sym", 3); k_binary(KOP_EQ, _t3922, _t3923, 471); }); int _t3921 = k_need_bool(_t3920, "and", 471); (_t3921 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t3926 = ({ Value _t3928 = v_t_3882; Value _t3929 = k_string_n("value", 5); k_index(_t3928, _t3929, 0, 471); }); Value _t3927 = k_string_n("..", 2); k_binary(KOP_EQ, _t3926, _t3927, 471); }), "and", 471))); }); if (_t3919.kind != K_BOOL) k_error(471, "if condition must be true or false"); (_t3919.i ? ({ Value _t3930 = k_bound(g_m1_argument_range, "argument_range", 471); Value _t3931 = v_p_3874; Value _t3932 = v_node_3875; Value _t3933[] = {_t3931, _t3932}; k_tailcall(_t3930, _t3933, 2, NULL, NULL, 0, 471); }) : v_node_3875); })); }); });
    }
    _next152: ;
    k_no_match("argument_loop", args, 2, 468);
    return k_nap();
}

static Value fn_m1_argument_index(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3933 = k_nap();
        Value v_node_3934 = k_nap();
        Value _t3936 = args[0];
        v_p_3933 = _t3936;
        Value _t3937 = args[1];
        v_node_3934 = _t3937;
        return ({ (void)(({ Value _t3938 = k_bound(g_m1_next_tok, "next_tok", 474); Value _t3939 = v_p_3933; Value _t3940[] = {_t3939}; k_apply(_t3938, _t3940, 1, NULL, NULL, 0, 474); })); Value _t3941 = ({ Value _t3942 = k_bound(g_m1_parse_pipe, "parse_pipe", 475); Value _t3943 = v_p_3933; Value _t3944[] = {_t3943}; k_apply(_t3942, _t3944, 1, NULL, NULL, 0, 475); }); Value v_idx_3944 = k_nap(); Value _t3946 = _t3941; v_idx_3944 = _t3946; (void)(({ Value _t3947 = k_bound(g_m1_expect_sym, "expect_sym", 476); Value _t3948 = v_p_3933; Value _t3949 = k_string_n("]", 1); Value _t3950[] = {_t3948, _t3949}; k_apply(_t3947, _t3950, 2, NULL, NULL, 0, 476); })); ({ Value _t3951 = k_bound(g_m1_argument_loop, "argument_loop", 477); Value _t3952 = v_p_3933; Value _t3953 = ({ Value _t3954 = k_bound(g_m1_make_node, "make_node", 477); Value _t3955 = k_string_n("index", 5); Value _t3956 = v_node_3934; Value _t3957 = v_idx_3944; Value _t3958 = k_bound(g_m1_nap_value, "nap_value", 477); Value _t3959 = k_bound(g_m1_nap_value, "nap_value", 477); Value _t3960 = ({ Value _t3961 = v_p_3933; Value _t3962 = k_string_n("line", 4); k_index(_t3961, _t3962, 0, 477); }); Value _t3963[] = {_t3955, _t3956, _t3957, _t3958, _t3959, _t3960}; k_apply(_t3954, _t3963, 6, NULL, NULL, 0, 477); }); Value _t3964[] = {_t3952, _t3953}; k_tailcall(_t3951, _t3964, 2, NULL, NULL, 0, 477); }); });
    }
    _next153: ;
    k_no_match("argument_index", args, 2, 473);
    return k_nap();
}

static Value fn_m1_argument_range(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_3964 = k_nap();
        Value v_node_3965 = k_nap();
        Value _t3967 = args[0];
        v_p_3964 = _t3967;
        Value _t3968 = args[1];
        v_node_3965 = _t3968;
        return ({ (void)(({ Value _t3969 = k_bound(g_m1_next_tok, "next_tok", 480); Value _t3970 = v_p_3964; Value _t3971[] = {_t3970}; k_apply(_t3969, _t3971, 1, NULL, NULL, 0, 480); })); Value _t3972 = ({ Value _t3973 = k_bound(g_m1_parse_primary, "parse_primary", 481); Value _t3974 = v_p_3964; Value _t3975[] = {_t3974}; k_apply(_t3973, _t3975, 1, NULL, NULL, 0, 481); }); Value v_hi_3975 = k_nap(); Value _t3977 = _t3972; v_hi_3975 = _t3977; ({ Value _t3978 = k_bound(g_m1_argument_loop, "argument_loop", 482); Value _t3979 = v_p_3964; Value _t3980 = ({ Value _t3981 = k_bound(g_m1_make_node, "make_node", 482); Value _t3982 = k_string_n("range", 5); Value _t3983 = v_node_3965; Value _t3984 = v_hi_3975; Value _t3985 = k_bound(g_m1_nap_value, "nap_value", 482); Value _t3986 = k_bound(g_m1_nap_value, "nap_value", 482); Value _t3987 = ({ Value _t3988 = v_p_3964; Value _t3989 = k_string_n("line", 4); k_index(_t3988, _t3989, 0, 482); }); Value _t3990[] = {_t3982, _t3983, _t3984, _t3985, _t3986, _t3987}; k_apply(_t3981, _t3990, 6, NULL, NULL, 0, 482); }); Value _t3991[] = {_t3979, _t3980}; k_tailcall(_t3978, _t3991, 2, NULL, NULL, 0, 482); }); });
    }
    _next154: ;
    k_no_match("argument_range", args, 2, 479);
    return k_nap();
}

static Value fn_m1_make_duration(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_seconds_3991 = k_nap();
        Value _t3993 = args[0];
        v_seconds_3991 = _t3993;
        return ({ Value _t3994 = ({ Value _t3995[] = {k_nap()}; Value _t3996[] = {k_nap()}; k_dict_from(_t3995, _t3996, 0, 485); }); Value v_d_3996 = k_nap(); Value _t3998 = _t3994; v_d_3996 = _t3998; Value _t3999 = v_d_3996; Value _t4000 = k_string_n("__kalang", 8); Value _t4001 = k_string_n("duration", 8); k_mutate(_t3999, _t4000, _t4001, 486); Value _t4002 = v_d_3996; Value _t4003 = k_string_n("seconds", 7); Value _t4004 = v_seconds_3991; k_mutate(_t4002, _t4003, _t4004, 487); v_d_3996; });
    }
    _next155: ;
    k_no_match("make_duration", args, 1, 484);
    return k_nap();
}

static Value fn_m1_parse_primary(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4004 = k_nap();
        Value _t4006 = args[0];
        v_p_4004 = _t4006;
        return ({ Value _t4007 = ({ Value _t4008 = k_bound(g_m1_next_tok, "next_tok", 491); Value _t4009 = v_p_4004; Value _t4010[] = {_t4009}; k_apply(_t4008, _t4010, 1, NULL, NULL, 0, 491); }); Value v_t_4010 = k_nap(); Value _t4012 = _t4007; v_t_4010 = _t4012; ({ Value _t4013 = ({ Value _t4014 = ({ Value _t4016 = v_t_4010; Value _t4017 = k_string_n("kind", 4); k_index(_t4016, _t4017, 0, 492); }); Value _t4015 = k_string_n("num", 3); k_binary(KOP_EQ, _t4014, _t4015, 492); }); if (_t4013.kind != K_BOOL) k_error(492, "if condition must be true or false"); (_t4013.i ? ({ Value _t4018 = k_bound(g_m1_make_node, "make_node", 492); Value _t4019 = k_string_n("lit", 3); Value _t4020 = ({ Value _t4021 = v_t_4010; Value _t4022 = k_string_n("value", 5); k_index(_t4021, _t4022, 0, 492); }); Value _t4023 = k_bound(g_m1_nap_value, "nap_value", 492); Value _t4024 = k_bound(g_m1_nap_value, "nap_value", 492); Value _t4025 = k_bound(g_m1_nap_value, "nap_value", 492); Value _t4026 = ({ Value _t4027 = v_p_4004; Value _t4028 = k_string_n("line", 4); k_index(_t4027, _t4028, 0, 492); }); Value _t4029[] = {_t4019, _t4020, _t4023, _t4024, _t4025, _t4026}; k_tailcall(_t4018, _t4029, 6, NULL, NULL, 0, 492); }) : ({ Value _t4030 = ({ Value _t4031 = ({ Value _t4033 = v_t_4010; Value _t4034 = k_string_n("kind", 4); k_index(_t4033, _t4034, 0, 492); }); Value _t4032 = k_string_n("duration", 8); k_binary(KOP_EQ, _t4031, _t4032, 492); }); if (_t4030.kind != K_BOOL) k_error(492, "if condition must be true or false"); (_t4030.i ? ({ Value _t4035 = k_bound(g_m1_make_node, "make_node", 492); Value _t4036 = k_string_n("lit", 3); Value _t4037 = ({ Value _t4038 = k_bound(g_m1_make_duration, "make_duration", 492); Value _t4039 = ({ Value _t4040 = v_t_4010; Value _t4041 = k_string_n("value", 5); k_index(_t4040, _t4041, 0, 492); }); Value _t4042[] = {_t4039}; k_apply(_t4038, _t4042, 1, NULL, NULL, 0, 492); }); Value _t4043 = k_bound(g_m1_nap_value, "nap_value", 492); Value _t4044 = k_bound(g_m1_nap_value, "nap_value", 492); Value _t4045 = k_bound(g_m1_nap_value, "nap_value", 492); Value _t4046 = ({ Value _t4047 = v_p_4004; Value _t4048 = k_string_n("line", 4); k_index(_t4047, _t4048, 0, 492); }); Value _t4049[] = {_t4036, _t4037, _t4043, _t4044, _t4045, _t4046}; k_tailcall(_t4035, _t4049, 6, NULL, NULL, 0, 492); }) : ({ Value _t4050 = ({ Value _t4051 = ({ Value _t4053 = v_t_4010; Value _t4054 = k_string_n("kind", 4); k_index(_t4053, _t4054, 0, 492); }); Value _t4052 = k_string_n("str", 3); k_binary(KOP_EQ, _t4051, _t4052, 492); }); if (_t4050.kind != K_BOOL) k_error(492, "if condition must be true or false"); (_t4050.i ? ({ Value _t4055 = k_bound(g_m1_string_node, "string_node", 492); Value _t4056 = v_p_4004; Value _t4057 = v_t_4010; Value _t4058[] = {_t4056, _t4057}; k_tailcall(_t4055, _t4058, 2, NULL, NULL, 0, 492); }) : ({ Value _t4059 = ({ Value _t4060 = ({ Value _t4062 = v_t_4010; Value _t4063 = k_string_n("kind", 4); k_index(_t4062, _t4063, 0, 492); }); Value _t4061 = k_string_n("ident", 5); k_binary(KOP_EQ, _t4060, _t4061, 492); }); if (_t4059.kind != K_BOOL) k_error(492, "if condition must be true or false"); (_t4059.i ? ({ Value _t4064 = k_bound(g_m1_ident_node, "ident_node", 492); Value _t4065 = v_p_4004; Value _t4066 = v_t_4010; Value _t4067[] = {_t4065, _t4066}; k_tailcall(_t4064, _t4067, 2, NULL, NULL, 0, 492); }) : ({ Value _t4068 = ({ Value _t4069 = ({ Value _t4071 = ({ Value _t4073 = v_t_4010; Value _t4074 = k_string_n("kind", 4); k_index(_t4073, _t4074, 0, 492); }); Value _t4072 = k_string_n("sym", 3); k_binary(KOP_EQ, _t4071, _t4072, 492); }); int _t4070 = k_need_bool(_t4069, "and", 492); (_t4070 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t4075 = ({ Value _t4077 = v_t_4010; Value _t4078 = k_string_n("value", 5); k_index(_t4077, _t4078, 0, 492); }); Value _t4076 = k_string_n("(", 1); k_binary(KOP_EQ, _t4075, _t4076, 492); }), "and", 492))); }); if (_t4068.kind != K_BOOL) k_error(492, "if condition must be true or false"); (_t4068.i ? ({ Value _t4079 = k_bound(g_m1_paren_node, "paren_node", 492); Value _t4080 = v_p_4004; Value _t4081[] = {_t4080}; k_tailcall(_t4079, _t4081, 1, NULL, NULL, 0, 492); }) : ({ Value _t4082 = ({ Value _t4083 = ({ Value _t4085 = ({ Value _t4087 = v_t_4010; Value _t4088 = k_string_n("kind", 4); k_index(_t4087, _t4088, 0, 492); }); Value _t4086 = k_string_n("sym", 3); k_binary(KOP_EQ, _t4085, _t4086, 492); }); int _t4084 = k_need_bool(_t4083, "and", 492); (_t4084 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t4089 = ({ Value _t4091 = v_t_4010; Value _t4092 = k_string_n("value", 5); k_index(_t4091, _t4092, 0, 492); }); Value _t4090 = k_string_n("[", 1); k_binary(KOP_EQ, _t4089, _t4090, 492); }), "and", 492))); }); if (_t4082.kind != K_BOOL) k_error(492, "if condition must be true or false"); (_t4082.i ? ({ Value _t4093 = k_bound(g_m1_list_node, "list_node", 492); Value _t4094 = v_p_4004; Value _t4095[] = {_t4094}; k_tailcall(_t4093, _t4095, 1, NULL, NULL, 0, 492); }) : ({ Value _t4096 = ({ Value _t4097 = ({ Value _t4099 = ({ Value _t4101 = v_t_4010; Value _t4102 = k_string_n("kind", 4); k_index(_t4101, _t4102, 0, 492); }); Value _t4100 = k_string_n("sym", 3); k_binary(KOP_EQ, _t4099, _t4100, 492); }); int _t4098 = k_need_bool(_t4097, "and", 492); (_t4098 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t4103 = ({ Value _t4105 = v_t_4010; Value _t4106 = k_string_n("value", 5); k_index(_t4105, _t4106, 0, 492); }); Value _t4104 = k_string_n("{", 1); k_binary(KOP_EQ, _t4103, _t4104, 492); }), "and", 492))); }); if (_t4096.kind != K_BOOL) k_error(492, "if condition must be true or false"); (_t4096.i ? ({ Value _t4107 = k_bound(g_m1_dict_node, "dict_node", 492); Value _t4108 = v_p_4004; Value _t4109[] = {_t4108}; k_tailcall(_t4107, _t4109, 1, NULL, NULL, 0, 492); }) : ({ Value _t4110 = k_bound(g_m1_bad_primary, "bad_primary", 492); Value _t4111 = v_p_4004; Value _t4112 = v_t_4010; Value _t4113[] = {_t4111, _t4112}; k_tailcall(_t4110, _t4113, 2, NULL, NULL, 0, 492); })); })); })); })); })); })); })); }); });
    }
    _next156: ;
    k_no_match("parse_primary", args, 1, 490);
    return k_nap();
}

static Value fn_m1_bad_primary(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4113 = k_nap();
        Value v_t_4114 = k_nap();
        Value _t4116 = args[0];
        v_p_4113 = _t4116;
        Value _t4117 = args[1];
        v_t_4114 = _t4117;
        return ({ (void)(({ Value _t4118 = k_bound(g_m1_set_error, "set_error", 495); Value _t4119 = v_p_4113; Value _t4120 = ({ Value _t4121 = k_string_n("unexpected ", 11); Value _t4122 = ({ Value _t4123 = g_b_m1_text; Value _t4124 = ({ Value _t4125 = v_t_4114; Value _t4126 = k_string_n("value", 5); k_index(_t4125, _t4126, 0, 495); }); Value _t4127[] = {_t4124}; k_apply(_t4123, _t4127, 1, NULL, NULL, 0, 495); }); k_binary(KOP_CONCAT, _t4121, _t4122, 495); }); Value _t4128[] = {_t4119, _t4120}; k_apply(_t4118, _t4128, 2, NULL, NULL, 0, 495); })); ({ Value _t4129 = k_bound(g_m1_make_node, "make_node", 496); Value _t4130 = k_string_n("lit", 3); Value _t4131 = k_bound(g_m1_nap_value, "nap_value", 496); Value _t4132 = k_bound(g_m1_nap_value, "nap_value", 496); Value _t4133 = k_bound(g_m1_nap_value, "nap_value", 496); Value _t4134 = k_bound(g_m1_nap_value, "nap_value", 496); Value _t4135 = ({ Value _t4136 = v_p_4113; Value _t4137 = k_string_n("line", 4); k_index(_t4136, _t4137, 0, 496); }); Value _t4138[] = {_t4130, _t4131, _t4132, _t4133, _t4134, _t4135}; k_tailcall(_t4129, _t4138, 6, NULL, NULL, 0, 496); }); });
    }
    _next157: ;
    k_no_match("bad_primary", args, 2, 494);
    return k_nap();
}

static Value fn_lambda_6(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_4150 = k_nap();
        Value _t4152 = args[0];
        v_part_4150 = _t4152;
        return ({ Value _t4153 = ({ Value _t4155 = v_part_4150; Value _t4156 = k_string_n("kind", 4); k_index(_t4155, _t4156, 0, 500); }); Value _t4154 = k_string_n("text", 4); k_binary(KOP_EQ, _t4153, _t4154, 500); });
    }
    _next159: ;
    k_no_match("<lambda>", args, 1, 500);
    return k_nap();
}

static Value fn_lambda_7(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_4166 = k_nap();
        Value _t4168 = args[0];
        v_part_4166 = _t4168;
        return ({ Value _t4169 = v_part_4166; Value _t4170 = k_string_n("value", 5); k_index(_t4169, _t4170, 0, 500); });
    }
    _next160: ;
    k_no_match("<lambda>", args, 1, 500);
    return k_nap();
}

static Value fn_m1_string_node(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4138 = k_nap();
        Value v_t_4139 = k_nap();
        Value _t4141 = args[0];
        v_p_4138 = _t4141;
        Value _t4142 = args[1];
        v_t_4139 = _t4142;
        return ({ Value _t4143 = ({ Value _t4144 = v_t_4139; Value _t4145 = k_string_n("value", 5); k_index(_t4144, _t4145, 0, 499); }); Value v_parts_4145 = k_nap(); Value _t4147 = _t4143; v_parts_4145 = _t4147; ({ Value _t4148 = ({ Value _t4149 = k_bound(g_m0_all, "all", 500); Value _t4150 = k_make_func(fn_lambda_6, k_capture(0), 0, "<lambda>", 1, fn_lambda_6_params, NULL, NULL, NULL, 0, NULL, 0); Value _t4157 = v_parts_4145; Value _t4158[] = {_t4150, _t4157}; k_apply(_t4149, _t4158, 2, NULL, NULL, 0, 500); }); if (_t4148.kind != K_BOOL) k_error(500, "if condition must be true or false"); (_t4148.i ? ({ Value _t4159 = k_bound(g_m1_make_node, "make_node", 500); Value _t4160 = k_string_n("lit", 3); Value _t4161 = ({ Value _t4162 = g_b_m1_join; Value _t4163 = k_string_n("", 0); Value _t4164 = ({ Value _t4165 = k_bound(g_m0_map, "map", 500); Value _t4166 = k_make_func(fn_lambda_7, k_capture(0), 0, "<lambda>", 1, fn_lambda_7_params, NULL, NULL, NULL, 0, NULL, 0); Value _t4171 = v_parts_4145; Value _t4172[] = {_t4166, _t4171}; k_apply(_t4165, _t4172, 2, NULL, NULL, 0, 500); }); Value _t4173[] = {_t4163, _t4164}; k_apply(_t4162, _t4173, 2, NULL, NULL, 0, 500); }); Value _t4174 = k_bound(g_m1_nap_value, "nap_value", 500); Value _t4175 = k_bound(g_m1_nap_value, "nap_value", 500); Value _t4176 = k_bound(g_m1_nap_value, "nap_value", 500); Value _t4177 = ({ Value _t4178 = v_p_4138; Value _t4179 = k_string_n("line", 4); k_index(_t4178, _t4179, 0, 500); }); Value _t4180[] = {_t4160, _t4161, _t4174, _t4175, _t4176, _t4177}; k_tailcall(_t4159, _t4180, 6, NULL, NULL, 0, 500); }) : ({ Value _t4181 = k_bound(g_m1_make_node, "make_node", 500); Value _t4182 = k_string_n("interp", 6); Value _t4183 = ({ Value _t4184 = k_bound(g_m1_convert_parts, "convert_parts", 500); Value _t4185 = v_p_4138; Value _t4186 = v_parts_4145; Value _t4187[] = {_t4185, _t4186}; k_apply(_t4184, _t4187, 2, NULL, NULL, 0, 500); }); Value _t4188 = k_bound(g_m1_nap_value, "nap_value", 500); Value _t4189 = k_bound(g_m1_nap_value, "nap_value", 500); Value _t4190 = k_bound(g_m1_nap_value, "nap_value", 500); Value _t4191 = ({ Value _t4192 = v_p_4138; Value _t4193 = k_string_n("line", 4); k_index(_t4192, _t4193, 0, 500); }); Value _t4194[] = {_t4182, _t4183, _t4188, _t4189, _t4190, _t4191}; k_tailcall(_t4181, _t4194, 6, NULL, NULL, 0, 500); })); }); });
    }
    _next158: ;
    k_no_match("string_node", args, 2, 498);
    return k_nap();
}

static Value fn_lambda_8(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_4200 = k_nap();
        Value _t4202 = args[0];
        v_part_4200 = _t4202;
        return ({ Value _t4203 = k_bound(g_m1_convert_part, "convert_part", 502); Value _t4204 = captured[0]; Value _t4205 = v_part_4200; Value _t4206[] = {_t4204, _t4205}; k_tailcall(_t4203, _t4206, 2, NULL, NULL, 0, 502); });
    }
    _next162: ;
    k_no_match("<lambda>", args, 1, 502);
    return k_nap();
}

static Value fn_m1_convert_parts(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4194 = k_nap();
        Value v_parts_4195 = k_nap();
        Value _t4197 = args[0];
        v_p_4194 = _t4197;
        Value _t4198 = args[1];
        v_parts_4195 = _t4198;
        return ({ Value _t4199 = k_bound(g_m0_map, "map", 502); Value _t4200 = k_make_func(fn_lambda_8, k_capture(1, v_p_4194), 1, "<lambda>", 1, fn_lambda_8_params, NULL, NULL, NULL, 0, NULL, 0); Value _t4207 = v_parts_4195; Value _t4208[] = {_t4200, _t4207}; k_tailcall(_t4199, _t4208, 2, NULL, NULL, 0, 502); });
    }
    _next161: ;
    k_no_match("convert_parts", args, 2, 502);
    return k_nap();
}

static Value fn_m1_convert_part(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4208 = k_nap();
        Value v_part_4209 = k_nap();
        Value _t4211 = args[0];
        v_p_4208 = _t4211;
        Value _t4212 = args[1];
        v_part_4209 = _t4212;
        return ({  ({ Value _t4213 = ({ Value _t4214 = ({ Value _t4216 = v_part_4209; Value _t4217 = k_string_n("kind", 4); k_index(_t4216, _t4217, 0, 505); }); Value _t4215 = k_string_n("text", 4); k_binary(KOP_EQ, _t4214, _t4215, 505); }); if (_t4213.kind != K_BOOL) k_error(505, "if condition must be true or false"); (_t4213.i ? v_part_4209 : ({ Value _t4218 = k_bound(g_m1_convert_expr_part, "convert_expr_part", 505); Value _t4219 = v_p_4208; Value _t4220 = v_part_4209; Value _t4221[] = {_t4219, _t4220}; k_tailcall(_t4218, _t4221, 2, NULL, NULL, 0, 505); })); }); });
    }
    _next163: ;
    k_no_match("convert_part", args, 2, 504);
    return k_nap();
}

static Value fn_m1_convert_expr_part(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4221 = k_nap();
        Value v_part_4222 = k_nap();
        Value _t4224 = args[0];
        v_p_4221 = _t4224;
        Value _t4225 = args[1];
        v_part_4222 = _t4225;
        return ({ Value _t4226 = ({ Value _t4227 = k_bound(g_m1_parse_expr_text, "parse_expr_text", 508); Value _t4228 = ({ Value _t4229 = v_part_4222; Value _t4230 = k_string_n("value", 5); k_index(_t4229, _t4230, 0, 508); }); Value _t4231 = ({ Value _t4232 = v_p_4221; Value _t4233 = k_string_n("line", 4); k_index(_t4232, _t4233, 0, 508); }); Value _t4234[] = {_t4228, _t4231}; k_apply(_t4227, _t4234, 2, NULL, NULL, 0, 508); }); Value v_result_4234 = k_nap(); Value _t4236 = _t4226; v_result_4234 = _t4236; ({ Value _t4237 = ({ Value _t4238 = k_bound(g_m1_is_tagged, "is_tagged", 509); Value _t4239 = v_result_4234; Value _t4240 = k_string_n("ok", 2); Value _t4241[] = {_t4239, _t4240}; k_apply(_t4238, _t4241, 2, NULL, NULL, 0, 509); }); if (_t4237.kind != K_BOOL) k_error(509, "if condition must be true or false"); (_t4237.i ? ({ Value _t4242 = k_bound(g_m1_make_part, "make_part", 509); Value _t4243 = k_string_n("expr", 4); Value _t4244 = ({ Value _t4245 = k_bound(g_m1_tagged_value, "tagged_value", 509); Value _t4246 = v_result_4234; Value _t4247[] = {_t4246}; k_apply(_t4245, _t4247, 1, NULL, NULL, 0, 509); }); Value _t4248[] = {_t4243, _t4244}; k_tailcall(_t4242, _t4248, 2, NULL, NULL, 0, 509); }) : ({ Value _t4249 = k_bound(g_m1_convert_expr_fail, "convert_expr_fail", 509); Value _t4250 = v_p_4221; Value _t4251 = v_result_4234; Value _t4252[] = {_t4250, _t4251}; k_tailcall(_t4249, _t4252, 2, NULL, NULL, 0, 509); })); }); });
    }
    _next164: ;
    k_no_match("convert_expr_part", args, 2, 507);
    return k_nap();
}

static Value fn_m1_convert_expr_fail(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4252 = k_nap();
        Value v_result_4253 = k_nap();
        Value _t4255 = args[0];
        v_p_4252 = _t4255;
        Value _t4256 = args[1];
        v_result_4253 = _t4256;
        return ({ (void)(({ Value _t4257 = k_bound(g_m1_set_error, "set_error", 512); Value _t4258 = v_p_4252; Value _t4259 = ({ Value _t4260 = k_bound(g_m1_tagged_value, "tagged_value", 512); Value _t4261 = v_result_4253; Value _t4262[] = {_t4261}; k_apply(_t4260, _t4262, 1, NULL, NULL, 0, 512); }); Value _t4263[] = {_t4258, _t4259}; k_apply(_t4257, _t4263, 2, NULL, NULL, 0, 512); })); ({ Value _t4264 = k_bound(g_m1_make_part, "make_part", 513); Value _t4265 = k_string_n("text", 4); Value _t4266 = k_string_n("", 0); Value _t4267[] = {_t4265, _t4266}; k_tailcall(_t4264, _t4267, 2, NULL, NULL, 0, 513); }); });
    }
    _next165: ;
    k_no_match("convert_expr_fail", args, 2, 511);
    return k_nap();
}

static Value fn_m1_ident_node(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4267 = k_nap();
        Value v_t_4268 = k_nap();
        Value _t4270 = args[0];
        v_p_4267 = _t4270;
        Value _t4271 = args[1];
        v_t_4268 = _t4271;
        return ({  ({ Value _t4272 = ({ Value _t4273 = ({ Value _t4275 = v_t_4268; Value _t4276 = k_string_n("value", 5); k_index(_t4275, _t4276, 0, 516); }); Value _t4274 = k_string_n("true", 4); k_binary(KOP_EQ, _t4273, _t4274, 516); }); if (_t4272.kind != K_BOOL) k_error(516, "if condition must be true or false"); (_t4272.i ? ({ Value _t4277 = k_bound(g_m1_make_node, "make_node", 516); Value _t4278 = k_string_n("lit", 3); Value _t4279 = k_bool(1); Value _t4280 = k_bound(g_m1_nap_value, "nap_value", 516); Value _t4281 = k_bound(g_m1_nap_value, "nap_value", 516); Value _t4282 = k_bound(g_m1_nap_value, "nap_value", 516); Value _t4283 = ({ Value _t4284 = v_p_4267; Value _t4285 = k_string_n("line", 4); k_index(_t4284, _t4285, 0, 516); }); Value _t4286[] = {_t4278, _t4279, _t4280, _t4281, _t4282, _t4283}; k_tailcall(_t4277, _t4286, 6, NULL, NULL, 0, 516); }) : ({ Value _t4287 = ({ Value _t4288 = ({ Value _t4290 = v_t_4268; Value _t4291 = k_string_n("value", 5); k_index(_t4290, _t4291, 0, 516); }); Value _t4289 = k_string_n("false", 5); k_binary(KOP_EQ, _t4288, _t4289, 516); }); if (_t4287.kind != K_BOOL) k_error(516, "if condition must be true or false"); (_t4287.i ? ({ Value _t4292 = k_bound(g_m1_make_node, "make_node", 516); Value _t4293 = k_string_n("lit", 3); Value _t4294 = k_bool(0); Value _t4295 = k_bound(g_m1_nap_value, "nap_value", 516); Value _t4296 = k_bound(g_m1_nap_value, "nap_value", 516); Value _t4297 = k_bound(g_m1_nap_value, "nap_value", 516); Value _t4298 = ({ Value _t4299 = v_p_4267; Value _t4300 = k_string_n("line", 4); k_index(_t4299, _t4300, 0, 516); }); Value _t4301[] = {_t4293, _t4294, _t4295, _t4296, _t4297, _t4298}; k_tailcall(_t4292, _t4301, 6, NULL, NULL, 0, 516); }) : ({ Value _t4302 = ({ Value _t4303 = ({ Value _t4305 = v_t_4268; Value _t4306 = k_string_n("value", 5); k_index(_t4305, _t4306, 0, 516); }); Value _t4304 = k_string_n("nap", 3); k_binary(KOP_EQ, _t4303, _t4304, 516); }); if (_t4302.kind != K_BOOL) k_error(516, "if condition must be true or false"); (_t4302.i ? ({ Value _t4307 = k_bound(g_m1_make_node, "make_node", 516); Value _t4308 = k_string_n("lit", 3); Value _t4309 = k_bound(g_m1_nap_value, "nap_value", 516); Value _t4310 = k_bound(g_m1_nap_value, "nap_value", 516); Value _t4311 = k_bound(g_m1_nap_value, "nap_value", 516); Value _t4312 = k_bound(g_m1_nap_value, "nap_value", 516); Value _t4313 = ({ Value _t4314 = v_p_4267; Value _t4315 = k_string_n("line", 4); k_index(_t4314, _t4315, 0, 516); }); Value _t4316[] = {_t4308, _t4309, _t4310, _t4311, _t4312, _t4313}; k_tailcall(_t4307, _t4316, 6, NULL, NULL, 0, 516); }) : ({ Value _t4317 = ({ Value _t4318 = ({ Value _t4320 = v_t_4268; Value _t4321 = k_string_n("value", 5); k_index(_t4320, _t4321, 0, 516); }); Value _t4319 = k_string_n("if", 2); k_binary(KOP_EQ, _t4318, _t4319, 516); }); if (_t4317.kind != K_BOOL) k_error(516, "if condition must be true or false"); (_t4317.i ? ({ Value _t4322 = k_bound(g_m1_if_node, "if_node", 516); Value _t4323 = v_p_4267; Value _t4324[] = {_t4323}; k_tailcall(_t4322, _t4324, 1, NULL, NULL, 0, 516); }) : ({ Value _t4325 = ({ Value _t4326 = k_bound(g_m1_is_keyword, "is_keyword", 516); Value _t4327 = ({ Value _t4328 = v_t_4268; Value _t4329 = k_string_n("value", 5); k_index(_t4328, _t4329, 0, 516); }); Value _t4330[] = {_t4327}; k_apply(_t4326, _t4330, 1, NULL, NULL, 0, 516); }); if (_t4325.kind != K_BOOL) k_error(516, "if condition must be true or false"); (_t4325.i ? ({ Value _t4331 = k_bound(g_m1_bad_primary, "bad_primary", 516); Value _t4332 = v_p_4267; Value _t4333 = v_t_4268; Value _t4334[] = {_t4332, _t4333}; k_tailcall(_t4331, _t4334, 2, NULL, NULL, 0, 516); }) : ({ Value _t4335 = k_bound(g_m1_member_or_var, "member_or_var", 516); Value _t4336 = v_p_4267; Value _t4337 = v_t_4268; Value _t4338[] = {_t4336, _t4337}; k_tailcall(_t4335, _t4338, 2, NULL, NULL, 0, 516); })); })); })); })); })); }); });
    }
    _next166: ;
    k_no_match("ident_node", args, 2, 515);
    return k_nap();
}

static Value fn_lambda_9(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_k_4342 = k_nap();
        Value _t4344 = args[0];
        v_k_4342 = _t4344;
        return ({ Value _t4345 = v_k_4342; Value _t4346 = captured[0]; k_binary(KOP_EQ, _t4345, _t4346, 518); });
    }
    _next168: ;
    k_no_match("<lambda>", args, 1, 518);
    return k_nap();
}

static Value fn_m1_is_keyword(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_4338 = k_nap();
        Value _t4340 = args[0];
        v_s_4338 = _t4340;
        return ({ Value _t4341 = k_bound(g_m0_any, "any", 518); Value _t4342 = k_make_func(fn_lambda_9, k_capture(1, v_s_4338), 1, "<lambda>", 1, fn_lambda_9_params, NULL, NULL, NULL, 0, NULL, 0); Value _t4347 = ({ Value _t4348 = k_string_n("if", 2); Value _t4349 = k_string_n("then", 4); Value _t4350 = k_string_n("else", 4); Value _t4351 = k_string_n("and", 3); Value _t4352 = k_string_n("or", 2); Value _t4353 = k_string_n("not", 3); Value _t4354 = k_string_n("true", 4); Value _t4355 = k_string_n("false", 5); Value _t4356 = k_string_n("nap", 3); Value _t4357 = k_string_n("use", 3); Value _t4358 = k_string_n("preset", 6); Value _t4359 = k_string_n("test", 4); Value _t4360[] = {_t4348, _t4349, _t4350, _t4351, _t4352, _t4353, _t4354, _t4355, _t4356, _t4357, _t4358, _t4359}; k_list_from(_t4360, 12); }); Value _t4361[] = {_t4342, _t4347}; k_tailcall(_t4341, _t4361, 2, NULL, NULL, 0, 518); });
    }
    _next167: ;
    k_no_match("is_keyword", args, 1, 518);
    return k_nap();
}

static Value fn_m1_member_or_var(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4361 = k_nap();
        Value v_t_4362 = k_nap();
        Value _t4364 = args[0];
        v_p_4361 = _t4364;
        Value _t4365 = args[1];
        v_t_4362 = _t4365;
        return ({  ({ Value _t4366 = ({ Value _t4367 = ({ Value _t4369 = k_bound(g_m1_at_sym, "at_sym", 521); Value _t4370 = v_p_4361; Value _t4371 = k_string_n(".", 1); Value _t4372[] = {_t4370, _t4371}; k_apply(_t4369, _t4372, 2, NULL, NULL, 0, 521); }); int _t4368 = k_need_bool(_t4367, "and", 521); (_t4368 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t4373 = ({ Value _t4375 = ({ Value _t4377 = k_bound(g_m1_peek_at, "peek_at", 521); Value _t4378 = v_p_4361; Value _t4379 = k_int(1LL); Value _t4380[] = {_t4378, _t4379}; k_apply(_t4377, _t4380, 2, NULL, NULL, 0, 521); }); Value _t4376 = k_string_n("kind", 4); k_index(_t4375, _t4376, 0, 521); }); Value _t4374 = k_string_n("ident", 5); k_binary(KOP_EQ, _t4373, _t4374, 521); }), "and", 521))); }); if (_t4366.kind != K_BOOL) k_error(521, "if condition must be true or false"); (_t4366.i ? ({ Value _t4381 = k_bound(g_m1_member_node, "member_node", 521); Value _t4382 = v_p_4361; Value _t4383 = v_t_4362; Value _t4384[] = {_t4382, _t4383}; k_tailcall(_t4381, _t4384, 2, NULL, NULL, 0, 521); }) : ({ Value _t4385 = k_bound(g_m1_make_node, "make_node", 521); Value _t4386 = k_string_n("var", 3); Value _t4387 = ({ Value _t4388 = v_t_4362; Value _t4389 = k_string_n("value", 5); k_index(_t4388, _t4389, 0, 521); }); Value _t4390 = k_bound(g_m1_nap_value, "nap_value", 521); Value _t4391 = k_bound(g_m1_nap_value, "nap_value", 521); Value _t4392 = k_bound(g_m1_nap_value, "nap_value", 521); Value _t4393 = ({ Value _t4394 = v_p_4361; Value _t4395 = k_string_n("line", 4); k_index(_t4394, _t4395, 0, 521); }); Value _t4396[] = {_t4386, _t4387, _t4390, _t4391, _t4392, _t4393}; k_tailcall(_t4385, _t4396, 6, NULL, NULL, 0, 521); })); }); });
    }
    _next169: ;
    k_no_match("member_or_var", args, 2, 520);
    return k_nap();
}

static Value fn_m1_member_node(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4396 = k_nap();
        Value v_t_4397 = k_nap();
        Value _t4399 = args[0];
        v_p_4396 = _t4399;
        Value _t4400 = args[1];
        v_t_4397 = _t4400;
        return ({ (void)(({ Value _t4401 = k_bound(g_m1_next_tok, "next_tok", 524); Value _t4402 = v_p_4396; Value _t4403[] = {_t4402}; k_apply(_t4401, _t4403, 1, NULL, NULL, 0, 524); })); Value _t4404 = ({ Value _t4405 = k_bound(g_m1_next_tok, "next_tok", 525); Value _t4406 = v_p_4396; Value _t4407[] = {_t4406}; k_apply(_t4405, _t4407, 1, NULL, NULL, 0, 525); }); Value v_member_4407 = k_nap(); Value _t4409 = _t4404; v_member_4407 = _t4409; ({ Value _t4410 = k_bound(g_m1_make_node, "make_node", 526); Value _t4411 = k_string_n("member", 6); Value _t4412 = ({ Value _t4413 = v_t_4397; Value _t4414 = k_string_n("value", 5); k_index(_t4413, _t4414, 0, 526); }); Value _t4415 = ({ Value _t4416 = v_member_4407; Value _t4417 = k_string_n("value", 5); k_index(_t4416, _t4417, 0, 526); }); Value _t4418 = k_bound(g_m1_nap_value, "nap_value", 526); Value _t4419 = k_bound(g_m1_nap_value, "nap_value", 526); Value _t4420 = ({ Value _t4421 = v_p_4396; Value _t4422 = k_string_n("line", 4); k_index(_t4421, _t4422, 0, 526); }); Value _t4423[] = {_t4411, _t4412, _t4415, _t4418, _t4419, _t4420}; k_tailcall(_t4410, _t4423, 6, NULL, NULL, 0, 526); }); });
    }
    _next170: ;
    k_no_match("member_node", args, 2, 523);
    return k_nap();
}

static Value fn_m1_if_node(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4423 = k_nap();
        Value _t4425 = args[0];
        v_p_4423 = _t4425;
        return ({ Value _t4426 = ({ Value _t4427 = k_bound(g_m1_parse_pipe, "parse_pipe", 529); Value _t4428 = v_p_4423; Value _t4429[] = {_t4428}; k_apply(_t4427, _t4429, 1, NULL, NULL, 0, 529); }); Value v_cond_4429 = k_nap(); Value _t4431 = _t4426; v_cond_4429 = _t4431; (void)(({ Value _t4432 = k_bound(g_m1_expect_kw, "expect_kw", 530); Value _t4433 = v_p_4423; Value _t4434 = k_string_n("then", 4); Value _t4435[] = {_t4433, _t4434}; k_apply(_t4432, _t4435, 2, NULL, NULL, 0, 530); })); Value _t4436 = ({ Value _t4437 = k_bound(g_m1_parse_pipe, "parse_pipe", 531); Value _t4438 = v_p_4423; Value _t4439[] = {_t4438}; k_apply(_t4437, _t4439, 1, NULL, NULL, 0, 531); }); Value v_yes_4439 = k_nap(); Value _t4441 = _t4436; v_yes_4439 = _t4441; (void)(({ Value _t4442 = k_bound(g_m1_expect_kw, "expect_kw", 532); Value _t4443 = v_p_4423; Value _t4444 = k_string_n("else", 4); Value _t4445[] = {_t4443, _t4444}; k_apply(_t4442, _t4445, 2, NULL, NULL, 0, 532); })); Value _t4446 = ({ Value _t4447 = k_bound(g_m1_parse_pipe, "parse_pipe", 533); Value _t4448 = v_p_4423; Value _t4449[] = {_t4448}; k_apply(_t4447, _t4449, 1, NULL, NULL, 0, 533); }); Value v_no_4449 = k_nap(); Value _t4451 = _t4446; v_no_4449 = _t4451; ({ Value _t4452 = k_bound(g_m1_make_node, "make_node", 534); Value _t4453 = k_string_n("if", 2); Value _t4454 = v_cond_4429; Value _t4455 = v_yes_4439; Value _t4456 = v_no_4449; Value _t4457 = k_bound(g_m1_nap_value, "nap_value", 534); Value _t4458 = ({ Value _t4459 = v_p_4423; Value _t4460 = k_string_n("line", 4); k_index(_t4459, _t4460, 0, 534); }); Value _t4461[] = {_t4453, _t4454, _t4455, _t4456, _t4457, _t4458}; k_tailcall(_t4452, _t4461, 6, NULL, NULL, 0, 534); }); });
    }
    _next171: ;
    k_no_match("if_node", args, 1, 528);
    return k_nap();
}

static Value fn_m1_paren_node(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4461 = k_nap();
        Value _t4463 = args[0];
        v_p_4461 = _t4463;
        return ({ Value _t4464 = ({ Value _t4465 = v_p_4461; Value _t4466 = k_string_n("pos", 3); k_index(_t4465, _t4466, 0, 537); }); Value v_save_4466 = k_nap(); Value _t4468 = _t4464; v_save_4466 = _t4468; Value _t4469 = ({ Value _t4470 = k_bound(g_m1_scan_lambda_params, "scan_lambda_params", 538); Value _t4471 = v_p_4461; Value _t4472 = ({ Value _t4473[] = {k_nap()}; k_list_from(_t4473, 0); }); Value _t4474[] = {_t4471, _t4472}; k_apply(_t4470, _t4474, 2, NULL, NULL, 0, 538); }); Value v_params_4474 = k_nap(); Value _t4476 = _t4469; v_params_4474 = _t4476; ({ Value _t4477 = ({ Value _t4478 = ({ Value _t4480 = ({ Value _t4481 = v_params_4474; Value _t4482 = ({ Value _t4483[] = {k_nap()}; k_list_from(_t4483, 0); }); k_binary(KOP_EQ, _t4481, _t4482, 539); }); k_bool(!k_need_bool(_t4480, "not", 539)); }); int _t4479 = k_need_bool(_t4478, "and", 539); (_t4479 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t4484 = k_bound(g_m1_at_sym, "at_sym", 539); Value _t4485 = v_p_4461; Value _t4486 = k_string_n("~>", 2); Value _t4487[] = {_t4485, _t4486}; k_apply(_t4484, _t4487, 2, NULL, NULL, 0, 539); }), "and", 539))); }); if (_t4477.kind != K_BOOL) k_error(539, "if condition must be true or false"); (_t4477.i ? ({ Value _t4488 = k_bound(g_m1_lambda_node, "lambda_node", 539); Value _t4489 = v_p_4461; Value _t4490 = v_params_4474; Value _t4491[] = {_t4489, _t4490}; k_tailcall(_t4488, _t4491, 2, NULL, NULL, 0, 539); }) : ({ Value _t4492 = k_bound(g_m1_grouped_node, "grouped_node", 539); Value _t4493 = v_p_4461; Value _t4494 = v_save_4466; Value _t4495[] = {_t4493, _t4494}; k_tailcall(_t4492, _t4495, 2, NULL, NULL, 0, 539); })); }); });
    }
    _next172: ;
    k_no_match("paren_node", args, 1, 536);
    return k_nap();
}

static Value fn_m1_scan_lambda_params(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4495 = k_nap();
        Value v_acc_4496 = k_nap();
        Value _t4498 = args[0];
        v_p_4495 = _t4498;
        Value _t4499 = args[1];
        v_acc_4496 = _t4499;
        return ({ Value _t4500 = ({ Value _t4501 = k_bound(g_m1_peek_tok, "peek_tok", 542); Value _t4502 = v_p_4495; Value _t4503[] = {_t4502}; k_apply(_t4501, _t4503, 1, NULL, NULL, 0, 542); }); Value v_t_4503 = k_nap(); Value _t4505 = _t4500; v_t_4503 = _t4505; ({ Value _t4506 = ({ Value _t4507 = ({ Value _t4509 = ({ Value _t4511 = v_t_4503; Value _t4512 = k_string_n("kind", 4); k_index(_t4511, _t4512, 0, 543); }); Value _t4510 = k_string_n("ident", 5); k_binary(KOP_EQ, _t4509, _t4510, 543); }); int _t4508 = k_need_bool(_t4507, "and", 543); (_t4508 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t4513 = ({ Value _t4514 = k_bound(g_m1_is_keyword, "is_keyword", 543); Value _t4515 = ({ Value _t4516 = v_t_4503; Value _t4517 = k_string_n("value", 5); k_index(_t4516, _t4517, 0, 543); }); Value _t4518[] = {_t4515}; k_apply(_t4514, _t4518, 1, NULL, NULL, 0, 543); }); k_bool(!k_need_bool(_t4513, "not", 543)); }), "and", 543))); }); if (_t4506.kind != K_BOOL) k_error(543, "if condition must be true or false"); (_t4506.i ? ({ Value _t4519 = k_bound(g_m1_scan_lambda_more, "scan_lambda_more", 543); Value _t4520 = v_p_4495; Value _t4521 = v_acc_4496; Value _t4522 = v_t_4503; Value _t4523[] = {_t4520, _t4521, _t4522}; k_tailcall(_t4519, _t4523, 3, NULL, NULL, 0, 543); }) : v_acc_4496); }); });
    }
    _next173: ;
    k_no_match("scan_lambda_params", args, 2, 541);
    return k_nap();
}

static Value fn_m1_scan_lambda_more(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4523 = k_nap();
        Value v_acc_4524 = k_nap();
        Value v_t_4525 = k_nap();
        Value _t4527 = args[0];
        v_p_4523 = _t4527;
        Value _t4528 = args[1];
        v_acc_4524 = _t4528;
        Value _t4529 = args[2];
        v_t_4525 = _t4529;
        return ({ (void)(({ Value _t4530 = k_bound(g_m1_next_tok, "next_tok", 546); Value _t4531 = v_p_4523; Value _t4532[] = {_t4531}; k_apply(_t4530, _t4532, 1, NULL, NULL, 0, 546); })); (void)(({ Value _t4533 = g_b_m1_push; Value _t4534 = v_acc_4524; Value _t4535 = ({ Value _t4536 = v_t_4525; Value _t4537 = k_string_n("value", 5); k_index(_t4536, _t4537, 0, 547); }); Value _t4538[] = {_t4534, _t4535}; k_apply(_t4533, _t4538, 2, NULL, NULL, 0, 547); })); ({ Value _t4539 = k_bound(g_m1_scan_lambda_params, "scan_lambda_params", 548); Value _t4540 = v_p_4523; Value _t4541 = v_acc_4524; Value _t4542[] = {_t4540, _t4541}; k_tailcall(_t4539, _t4542, 2, NULL, NULL, 0, 548); }); });
    }
    _next174: ;
    k_no_match("scan_lambda_more", args, 3, 545);
    return k_nap();
}

static Value fn_lambda_10(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_name_4562 = k_nap();
        Value _t4564 = args[0];
        v_name_4562 = _t4564;
        return ({ Value _t4565 = ({ Value _t4567 = ({ Value _t4568 = k_bound(g_m1_make_node, "make_node", 554); Value _t4569 = k_string_n("pvar", 4); Value _t4570 = v_name_4562; Value _t4571 = k_bound(g_m1_nap_value, "nap_value", 554); Value _t4572 = k_bound(g_m1_nap_value, "nap_value", 554); Value _t4573 = k_bound(g_m1_nap_value, "nap_value", 554); Value _t4574 = ({ Value _t4575 = captured[0]; Value _t4576 = k_string_n("line", 4); k_index(_t4575, _t4576, 0, 554); }); Value _t4577[] = {_t4569, _t4570, _t4571, _t4572, _t4573, _t4574}; k_apply(_t4568, _t4577, 6, NULL, NULL, 0, 554); }); Value _t4578[] = {_t4567}; k_list_from(_t4578, 1); }); Value _t4566 = ({ Value _t4579 = k_bound(g_m1_nap_value, "nap_value", 554); Value _t4580[] = {_t4579}; k_list_from(_t4580, 1); }); k_binary(KOP_CONCAT, _t4565, _t4566, 554); });
    }
    _next176: ;
    k_no_match("<lambda>", args, 1, 554);
    return k_nap();
}

static Value fn_m1_lambda_node(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4542 = k_nap();
        Value v_params_4543 = k_nap();
        Value _t4545 = args[0];
        v_p_4542 = _t4545;
        Value _t4546 = args[1];
        v_params_4543 = _t4546;
        return ({ (void)(({ Value _t4547 = k_bound(g_m1_next_tok, "next_tok", 551); Value _t4548 = v_p_4542; Value _t4549[] = {_t4548}; k_apply(_t4547, _t4549, 1, NULL, NULL, 0, 551); })); Value _t4550 = ({ Value _t4551 = k_bound(g_m1_parse_pipe, "parse_pipe", 552); Value _t4552 = v_p_4542; Value _t4553[] = {_t4552}; k_apply(_t4551, _t4553, 1, NULL, NULL, 0, 552); }); Value v_body_4553 = k_nap(); Value _t4555 = _t4550; v_body_4553 = _t4555; (void)(({ Value _t4556 = k_bound(g_m1_expect_sym, "expect_sym", 553); Value _t4557 = v_p_4542; Value _t4558 = k_string_n(")", 1); Value _t4559[] = {_t4557, _t4558}; k_apply(_t4556, _t4559, 2, NULL, NULL, 0, 553); })); Value _t4560 = ({ Value _t4561 = k_bound(g_m0_map, "map", 554); Value _t4562 = k_make_func(fn_lambda_10, k_capture(1, v_p_4542), 1, "<lambda>", 1, fn_lambda_10_params, NULL, NULL, NULL, 0, NULL, 0); Value _t4581 = v_params_4543; Value _t4582[] = {_t4562, _t4581}; k_apply(_t4561, _t4582, 2, NULL, NULL, 0, 554); }); Value v_pats_4582 = k_nap(); Value _t4584 = _t4560; v_pats_4582 = _t4584; ({ Value _t4585 = k_bound(g_m1_make_node, "make_node", 555); Value _t4586 = k_string_n("lambda", 6); Value _t4587 = v_pats_4582; Value _t4588 = v_body_4553; Value _t4589 = k_bound(g_m1_nap_value, "nap_value", 555); Value _t4590 = k_bound(g_m1_nap_value, "nap_value", 555); Value _t4591 = ({ Value _t4592 = v_p_4542; Value _t4593 = k_string_n("line", 4); k_index(_t4592, _t4593, 0, 555); }); Value _t4594[] = {_t4586, _t4587, _t4588, _t4589, _t4590, _t4591}; k_tailcall(_t4585, _t4594, 6, NULL, NULL, 0, 555); }); });
    }
    _next175: ;
    k_no_match("lambda_node", args, 2, 550);
    return k_nap();
}

static Value fn_m1_grouped_node(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4594 = k_nap();
        Value v_save_4595 = k_nap();
        Value _t4597 = args[0];
        v_p_4594 = _t4597;
        Value _t4598 = args[1];
        v_save_4595 = _t4598;
        return ({ Value _t4599 = v_p_4594; Value _t4600 = k_string_n("pos", 3); Value _t4601 = v_save_4595; k_mutate(_t4599, _t4600, _t4601, 558); Value _t4602 = ({ Value _t4603 = k_bound(g_m1_parse_pipe, "parse_pipe", 559); Value _t4604 = v_p_4594; Value _t4605[] = {_t4604}; k_apply(_t4603, _t4605, 1, NULL, NULL, 0, 559); }); Value v_node_4605 = k_nap(); Value _t4607 = _t4602; v_node_4605 = _t4607; (void)(({ Value _t4608 = k_bound(g_m1_expect_sym, "expect_sym", 560); Value _t4609 = v_p_4594; Value _t4610 = k_string_n(")", 1); Value _t4611[] = {_t4609, _t4610}; k_apply(_t4608, _t4611, 2, NULL, NULL, 0, 560); })); v_node_4605; });
    }
    _next177: ;
    k_no_match("grouped_node", args, 2, 557);
    return k_nap();
}

static Value fn_m1_list_node(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4611 = k_nap();
        Value _t4613 = args[0];
        v_p_4611 = _t4613;
        return ({ Value _t4614 = ({ Value _t4615[] = {k_nap()}; k_list_from(_t4615, 0); }); Value v_elems_4615 = k_nap(); Value _t4617 = _t4614; v_elems_4615 = _t4617; (void)(({ Value _t4618 = k_bound(g_m1_list_loop, "list_loop", 565); Value _t4619 = v_p_4611; Value _t4620 = v_elems_4615; Value _t4621[] = {_t4619, _t4620}; k_apply(_t4618, _t4621, 2, NULL, NULL, 0, 565); })); ({ Value _t4622 = k_bound(g_m1_make_node, "make_node", 566); Value _t4623 = k_string_n("list", 4); Value _t4624 = v_elems_4615; Value _t4625 = k_bound(g_m1_nap_value, "nap_value", 566); Value _t4626 = k_bound(g_m1_nap_value, "nap_value", 566); Value _t4627 = k_bound(g_m1_nap_value, "nap_value", 566); Value _t4628 = ({ Value _t4629 = v_p_4611; Value _t4630 = k_string_n("line", 4); k_index(_t4629, _t4630, 0, 566); }); Value _t4631[] = {_t4623, _t4624, _t4625, _t4626, _t4627, _t4628}; k_tailcall(_t4622, _t4631, 6, NULL, NULL, 0, 566); }); });
    }
    _next178: ;
    k_no_match("list_node", args, 1, 563);
    return k_nap();
}

static Value fn_m1_list_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4631 = k_nap();
        Value v_elems_4632 = k_nap();
        Value _t4634 = args[0];
        v_p_4631 = _t4634;
        Value _t4635 = args[1];
        v_elems_4632 = _t4635;
        return ({  ({ Value _t4636 = ({ Value _t4637 = k_bound(g_m1_at_sym, "at_sym", 569); Value _t4638 = v_p_4631; Value _t4639 = k_string_n("]", 1); Value _t4640[] = {_t4638, _t4639}; k_apply(_t4637, _t4640, 2, NULL, NULL, 0, 569); }); if (_t4636.kind != K_BOOL) k_error(569, "if condition must be true or false"); (_t4636.i ? ({ Value _t4641 = k_bound(g_m1_next_tok, "next_tok", 569); Value _t4642 = v_p_4631; Value _t4643[] = {_t4642}; k_tailcall(_t4641, _t4643, 1, NULL, NULL, 0, 569); }) : ({ Value _t4644 = k_bound(g_m1_list_more, "list_more", 569); Value _t4645 = v_p_4631; Value _t4646 = v_elems_4632; Value _t4647[] = {_t4645, _t4646}; k_tailcall(_t4644, _t4647, 2, NULL, NULL, 0, 569); })); }); });
    }
    _next179: ;
    k_no_match("list_loop", args, 2, 568);
    return k_nap();
}

static Value fn_m1_list_more(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4647 = k_nap();
        Value v_elems_4648 = k_nap();
        Value _t4650 = args[0];
        v_p_4647 = _t4650;
        Value _t4651 = args[1];
        v_elems_4648 = _t4651;
        return ({ (void)(({ Value _t4652 = g_b_m1_push; Value _t4653 = v_elems_4648; Value _t4654 = ({ Value _t4655 = k_bound(g_m1_parse_pipe, "parse_pipe", 572); Value _t4656 = v_p_4647; Value _t4657[] = {_t4656}; k_apply(_t4655, _t4657, 1, NULL, NULL, 0, 572); }); Value _t4658[] = {_t4653, _t4654}; k_apply(_t4652, _t4658, 2, NULL, NULL, 0, 572); })); ({ Value _t4659 = ({ Value _t4660 = ({ Value _t4662 = ({ Value _t4664 = k_bound(g_m1_peek_tok, "peek_tok", 573); Value _t4665 = v_p_4647; Value _t4666[] = {_t4665}; k_apply(_t4664, _t4666, 1, NULL, NULL, 0, 573); }); Value _t4663 = k_string_n("kind", 4); k_index(_t4662, _t4663, 0, 573); }); Value _t4661 = k_string_n("eof", 3); k_binary(KOP_EQ, _t4660, _t4661, 573); }); if (_t4659.kind != K_BOOL) k_error(573, "if condition must be true or false"); (_t4659.i ? ({ Value _t4667 = k_bound(g_m1_set_error, "set_error", 573); Value _t4668 = v_p_4647; Value _t4669 = k_string_n("unterminated list", 17); Value _t4670[] = {_t4668, _t4669}; k_tailcall(_t4667, _t4670, 2, NULL, NULL, 0, 573); }) : ({ Value _t4671 = k_bound(g_m1_list_loop, "list_loop", 573); Value _t4672 = v_p_4647; Value _t4673 = v_elems_4648; Value _t4674[] = {_t4672, _t4673}; k_tailcall(_t4671, _t4674, 2, NULL, NULL, 0, 573); })); }); });
    }
    _next180: ;
    k_no_match("list_more", args, 2, 571);
    return k_nap();
}

static Value fn_m1_dict_node(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4674 = k_nap();
        Value _t4676 = args[0];
        v_p_4674 = _t4676;
        return ({ Value _t4677 = ({ Value _t4678[] = {k_nap()}; k_list_from(_t4678, 0); }); Value v_pairs_4678 = k_nap(); Value _t4680 = _t4677; v_pairs_4678 = _t4680; (void)(({ Value _t4681 = k_bound(g_m1_dict_loop, "dict_loop", 577); Value _t4682 = v_p_4674; Value _t4683 = v_pairs_4678; Value _t4684[] = {_t4682, _t4683}; k_apply(_t4681, _t4684, 2, NULL, NULL, 0, 577); })); ({ Value _t4685 = k_bound(g_m1_make_node, "make_node", 578); Value _t4686 = k_string_n("dict", 4); Value _t4687 = v_pairs_4678; Value _t4688 = k_bound(g_m1_nap_value, "nap_value", 578); Value _t4689 = k_bound(g_m1_nap_value, "nap_value", 578); Value _t4690 = k_bound(g_m1_nap_value, "nap_value", 578); Value _t4691 = ({ Value _t4692 = v_p_4674; Value _t4693 = k_string_n("line", 4); k_index(_t4692, _t4693, 0, 578); }); Value _t4694[] = {_t4686, _t4687, _t4688, _t4689, _t4690, _t4691}; k_tailcall(_t4685, _t4694, 6, NULL, NULL, 0, 578); }); });
    }
    _next181: ;
    k_no_match("dict_node", args, 1, 575);
    return k_nap();
}

static Value fn_m1_dict_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4694 = k_nap();
        Value v_pairs_4695 = k_nap();
        Value _t4697 = args[0];
        v_p_4694 = _t4697;
        Value _t4698 = args[1];
        v_pairs_4695 = _t4698;
        return ({  ({ Value _t4699 = ({ Value _t4700 = k_bound(g_m1_at_sym, "at_sym", 581); Value _t4701 = v_p_4694; Value _t4702 = k_string_n("}", 1); Value _t4703[] = {_t4701, _t4702}; k_apply(_t4700, _t4703, 2, NULL, NULL, 0, 581); }); if (_t4699.kind != K_BOOL) k_error(581, "if condition must be true or false"); (_t4699.i ? ({ Value _t4704 = k_bound(g_m1_next_tok, "next_tok", 581); Value _t4705 = v_p_4694; Value _t4706[] = {_t4705}; k_tailcall(_t4704, _t4706, 1, NULL, NULL, 0, 581); }) : ({ Value _t4707 = k_bound(g_m1_dict_more, "dict_more", 581); Value _t4708 = v_p_4694; Value _t4709 = v_pairs_4695; Value _t4710[] = {_t4708, _t4709}; k_tailcall(_t4707, _t4710, 2, NULL, NULL, 0, 581); })); }); });
    }
    _next182: ;
    k_no_match("dict_loop", args, 2, 580);
    return k_nap();
}

static Value fn_m1_dict_more(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4710 = k_nap();
        Value v_pairs_4711 = k_nap();
        Value _t4713 = args[0];
        v_p_4710 = _t4713;
        Value _t4714 = args[1];
        v_pairs_4711 = _t4714;
        return ({ Value _t4715 = ({ Value _t4716 = k_bound(g_m1_parse_argument, "parse_argument", 584); Value _t4717 = v_p_4710; Value _t4718[] = {_t4717}; k_apply(_t4716, _t4718, 1, NULL, NULL, 0, 584); }); Value v_key_4718 = k_nap(); Value _t4720 = _t4715; v_key_4718 = _t4720; Value _t4721 = ({ Value _t4722 = k_bound(g_m1_parse_pipe, "parse_pipe", 585); Value _t4723 = v_p_4710; Value _t4724[] = {_t4723}; k_apply(_t4722, _t4724, 1, NULL, NULL, 0, 585); }); Value v_val_4724 = k_nap(); Value _t4726 = _t4721; v_val_4724 = _t4726; (void)(({ Value _t4727 = g_b_m1_push; Value _t4728 = v_pairs_4711; Value _t4729 = ({ Value _t4730 = ({ Value _t4732 = v_key_4718; Value _t4733[] = {_t4732}; k_list_from(_t4733, 1); }); Value _t4731 = ({ Value _t4734 = v_val_4724; Value _t4735[] = {_t4734}; k_list_from(_t4735, 1); }); k_binary(KOP_CONCAT, _t4730, _t4731, 586); }); Value _t4736[] = {_t4728, _t4729}; k_apply(_t4727, _t4736, 2, NULL, NULL, 0, 586); })); ({ Value _t4737 = ({ Value _t4738 = ({ Value _t4740 = ({ Value _t4742 = k_bound(g_m1_peek_tok, "peek_tok", 587); Value _t4743 = v_p_4710; Value _t4744[] = {_t4743}; k_apply(_t4742, _t4744, 1, NULL, NULL, 0, 587); }); Value _t4741 = k_string_n("kind", 4); k_index(_t4740, _t4741, 0, 587); }); Value _t4739 = k_string_n("eof", 3); k_binary(KOP_EQ, _t4738, _t4739, 587); }); if (_t4737.kind != K_BOOL) k_error(587, "if condition must be true or false"); (_t4737.i ? ({ Value _t4745 = k_bound(g_m1_set_error, "set_error", 587); Value _t4746 = v_p_4710; Value _t4747 = k_string_n("unterminated dict", 17); Value _t4748[] = {_t4746, _t4747}; k_tailcall(_t4745, _t4748, 2, NULL, NULL, 0, 587); }) : ({ Value _t4749 = k_bound(g_m1_dict_loop, "dict_loop", 587); Value _t4750 = v_p_4710; Value _t4751 = v_pairs_4711; Value _t4752[] = {_t4750, _t4751}; k_tailcall(_t4749, _t4752, 2, NULL, NULL, 0, 587); })); }); });
    }
    _next183: ;
    k_no_match("dict_more", args, 2, 583);
    return k_nap();
}

static Value fn_m1_parse_params(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4752 = k_nap();
        Value _t4754 = args[0];
        v_p_4752 = _t4754;
        return ({ Value _t4755 = ({ Value _t4756[] = {k_nap()}; k_list_from(_t4756, 0); }); Value v_acc_4756 = k_nap(); Value _t4758 = _t4755; v_acc_4756 = _t4758; (void)(({ Value _t4759 = k_bound(g_m1_params_loop, "params_loop", 592); Value _t4760 = v_p_4752; Value _t4761 = v_acc_4756; Value _t4762[] = {_t4760, _t4761}; k_apply(_t4759, _t4762, 2, NULL, NULL, 0, 592); })); v_acc_4756; });
    }
    _next184: ;
    k_no_match("parse_params", args, 1, 590);
    return k_nap();
}

static Value fn_m1_params_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4762 = k_nap();
        Value v_acc_4763 = k_nap();
        Value _t4765 = args[0];
        v_p_4762 = _t4765;
        Value _t4766 = args[1];
        v_acc_4763 = _t4766;
        return ({  ({ Value _t4767 = ({ Value _t4768 = ({ Value _t4770 = ({ Value _t4772 = k_bound(g_m1_peek_tok, "peek_tok", 596); Value _t4773 = v_p_4762; Value _t4774[] = {_t4773}; k_apply(_t4772, _t4774, 1, NULL, NULL, 0, 596); }); Value _t4771 = k_string_n("kind", 4); k_index(_t4770, _t4771, 0, 596); }); Value _t4769 = k_string_n("eof", 3); k_binary(KOP_EQ, _t4768, _t4769, 596); }); if (_t4767.kind != K_BOOL) k_error(596, "if condition must be true or false"); (_t4767.i ? v_acc_4763 : ({ Value _t4775 = k_bound(g_m1_params_more, "params_more", 596); Value _t4776 = v_p_4762; Value _t4777 = v_acc_4763; Value _t4778[] = {_t4776, _t4777}; k_tailcall(_t4775, _t4778, 2, NULL, NULL, 0, 596); })); }); });
    }
    _next185: ;
    k_no_match("params_loop", args, 2, 595);
    return k_nap();
}

static Value fn_m1_params_more(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4778 = k_nap();
        Value v_acc_4779 = k_nap();
        Value _t4781 = args[0];
        v_p_4778 = _t4781;
        Value _t4782 = args[1];
        v_acc_4779 = _t4782;
        return ({ Value _t4783 = ({ Value _t4784 = k_bound(g_m1_parse_pattern, "parse_pattern", 599); Value _t4785 = v_p_4778; Value _t4786[] = {_t4785}; k_apply(_t4784, _t4786, 1, NULL, NULL, 0, 599); }); Value v_pat_4786 = k_nap(); Value _t4788 = _t4783; v_pat_4786 = _t4788; Value _t4789 = ({ Value _t4790 = k_bound(g_m1_param_default, "param_default", 600); Value _t4791 = v_p_4778; Value _t4792 = v_pat_4786; Value _t4793[] = {_t4791, _t4792}; k_apply(_t4790, _t4793, 2, NULL, NULL, 0, 600); }); Value v_default_4793 = k_nap(); Value _t4795 = _t4789; v_default_4793 = _t4795; (void)(({ Value _t4796 = g_b_m1_push; Value _t4797 = v_acc_4779; Value _t4798 = ({ Value _t4799 = ({ Value _t4801 = v_pat_4786; Value _t4802[] = {_t4801}; k_list_from(_t4802, 1); }); Value _t4800 = ({ Value _t4803 = v_default_4793; Value _t4804[] = {_t4803}; k_list_from(_t4804, 1); }); k_binary(KOP_CONCAT, _t4799, _t4800, 601); }); Value _t4805[] = {_t4797, _t4798}; k_apply(_t4796, _t4805, 2, NULL, NULL, 0, 601); })); ({ Value _t4806 = k_bound(g_m1_params_loop, "params_loop", 602); Value _t4807 = v_p_4778; Value _t4808 = v_acc_4779; Value _t4809[] = {_t4807, _t4808}; k_tailcall(_t4806, _t4809, 2, NULL, NULL, 0, 602); }); });
    }
    _next186: ;
    k_no_match("params_more", args, 2, 598);
    return k_nap();
}

static Value fn_m1_param_default(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4809 = k_nap();
        Value v_pat_4810 = k_nap();
        Value _t4812 = args[0];
        v_p_4809 = _t4812;
        Value _t4813 = args[1];
        v_pat_4810 = _t4813;
        return ({ Value _t4814 = ({ Value _t4815 = ({ Value _t4817 = v_p_4809; Value _t4818 = k_string_n("toks", 4); k_index(_t4817, _t4818, 0, 605); }); Value _t4816 = ({ Value _t4819 = ({ Value _t4821 = v_p_4809; Value _t4822 = k_string_n("pos", 3); k_index(_t4821, _t4822, 0, 605); }); Value _t4820 = k_int(1LL); k_binary(KOP_SUB, _t4819, _t4820, 605); }); k_index(_t4815, _t4816, 0, 605); }); Value v_prev_4822 = k_nap(); Value _t4824 = _t4814; v_prev_4822 = _t4824; ({ Value _t4825 = ({ Value _t4826 = ({ Value _t4828 = ({ Value _t4830 = ({ Value _t4832 = v_pat_4810; Value _t4833 = k_string_n("kind", 4); k_index(_t4832, _t4833, 0, 606); }); Value _t4831 = k_string_n("pvar", 4); k_binary(KOP_EQ, _t4830, _t4831, 606); }); int _t4829 = k_need_bool(_t4828, "and", 606); (_t4829 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t4834 = k_bound(g_m1_at_sym, "at_sym", 606); Value _t4835 = v_p_4809; Value _t4836 = k_string_n("=", 1); Value _t4837[] = {_t4835, _t4836}; k_apply(_t4834, _t4837, 2, NULL, NULL, 0, 606); }), "and", 606))); }); int _t4827 = k_need_bool(_t4826, "and", 606); (_t4827 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t4838 = ({ Value _t4840 = ({ Value _t4842 = k_bound(g_m1_peek_tok, "peek_tok", 606); Value _t4843 = v_p_4809; Value _t4844[] = {_t4843}; k_apply(_t4842, _t4844, 1, NULL, NULL, 0, 606); }); Value _t4841 = k_string_n("start", 5); k_index(_t4840, _t4841, 0, 606); }); Value _t4839 = ({ Value _t4845 = v_prev_4822; Value _t4846 = k_string_n("end", 3); k_index(_t4845, _t4846, 0, 606); }); k_binary(KOP_EQ, _t4838, _t4839, 606); }), "and", 606))); }); if (_t4825.kind != K_BOOL) k_error(606, "if condition must be true or false"); (_t4825.i ? ({ Value _t4847 = k_bound(g_m1_read_default, "read_default", 606); Value _t4848 = v_p_4809; Value _t4849[] = {_t4848}; k_tailcall(_t4847, _t4849, 1, NULL, NULL, 0, 606); }) : k_bound(g_m1_nap_value, "nap_value", 606)); }); });
    }
    _next187: ;
    k_no_match("param_default", args, 2, 604);
    return k_nap();
}

static Value fn_m1_read_default(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4849 = k_nap();
        Value _t4851 = args[0];
        v_p_4849 = _t4851;
        return ({ (void)(({ Value _t4852 = k_bound(g_m1_next_tok, "next_tok", 609); Value _t4853 = v_p_4849; Value _t4854[] = {_t4853}; k_apply(_t4852, _t4854, 1, NULL, NULL, 0, 609); })); ({ Value _t4855 = k_bound(g_m1_parse_literal_expr, "parse_literal_expr", 610); Value _t4856 = v_p_4849; Value _t4857[] = {_t4856}; k_tailcall(_t4855, _t4857, 1, NULL, NULL, 0, 610); }); });
    }
    _next188: ;
    k_no_match("read_default", args, 1, 608);
    return k_nap();
}

static Value fn_lambda_11(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_4895 = k_nap();
        Value _t4897 = args[0];
        v_part_4895 = _t4897;
        return ({ Value _t4898 = v_part_4895; Value _t4899 = k_string_n("value", 5); k_index(_t4898, _t4899, 0, 614); });
    }
    _next190: ;
    k_no_match("<lambda>", args, 1, 614);
    return k_nap();
}

static Value fn_m1_parse_literal_expr(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4857 = k_nap();
        Value _t4859 = args[0];
        v_p_4857 = _t4859;
        return ({ Value _t4860 = ({ Value _t4861 = k_bound(g_m1_next_tok, "next_tok", 613); Value _t4862 = v_p_4857; Value _t4863[] = {_t4862}; k_apply(_t4861, _t4863, 1, NULL, NULL, 0, 613); }); Value v_t_4863 = k_nap(); Value _t4865 = _t4860; v_t_4863 = _t4865; ({ Value _t4866 = ({ Value _t4867 = ({ Value _t4869 = v_t_4863; Value _t4870 = k_string_n("kind", 4); k_index(_t4869, _t4870, 0, 614); }); Value _t4868 = k_string_n("num", 3); k_binary(KOP_EQ, _t4867, _t4868, 614); }); if (_t4866.kind != K_BOOL) k_error(614, "if condition must be true or false"); (_t4866.i ? ({ Value _t4871 = k_bound(g_m1_make_node, "make_node", 614); Value _t4872 = k_string_n("lit", 3); Value _t4873 = ({ Value _t4874 = v_t_4863; Value _t4875 = k_string_n("value", 5); k_index(_t4874, _t4875, 0, 614); }); Value _t4876 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4877 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4878 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4879 = ({ Value _t4880 = v_p_4857; Value _t4881 = k_string_n("line", 4); k_index(_t4880, _t4881, 0, 614); }); Value _t4882[] = {_t4872, _t4873, _t4876, _t4877, _t4878, _t4879}; k_tailcall(_t4871, _t4882, 6, NULL, NULL, 0, 614); }) : ({ Value _t4883 = ({ Value _t4884 = ({ Value _t4886 = v_t_4863; Value _t4887 = k_string_n("kind", 4); k_index(_t4886, _t4887, 0, 614); }); Value _t4885 = k_string_n("str", 3); k_binary(KOP_EQ, _t4884, _t4885, 614); }); if (_t4883.kind != K_BOOL) k_error(614, "if condition must be true or false"); (_t4883.i ? ({ Value _t4888 = k_bound(g_m1_make_node, "make_node", 614); Value _t4889 = k_string_n("lit", 3); Value _t4890 = ({ Value _t4891 = g_b_m1_join; Value _t4892 = k_string_n("", 0); Value _t4893 = ({ Value _t4894 = k_bound(g_m0_map, "map", 614); Value _t4895 = k_make_func(fn_lambda_11, k_capture(0), 0, "<lambda>", 1, fn_lambda_11_params, NULL, NULL, NULL, 0, NULL, 0); Value _t4900 = ({ Value _t4901 = v_t_4863; Value _t4902 = k_string_n("value", 5); k_index(_t4901, _t4902, 0, 614); }); Value _t4903[] = {_t4895, _t4900}; k_apply(_t4894, _t4903, 2, NULL, NULL, 0, 614); }); Value _t4904[] = {_t4892, _t4893}; k_apply(_t4891, _t4904, 2, NULL, NULL, 0, 614); }); Value _t4905 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4906 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4907 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4908 = ({ Value _t4909 = v_p_4857; Value _t4910 = k_string_n("line", 4); k_index(_t4909, _t4910, 0, 614); }); Value _t4911[] = {_t4889, _t4890, _t4905, _t4906, _t4907, _t4908}; k_tailcall(_t4888, _t4911, 6, NULL, NULL, 0, 614); }) : ({ Value _t4912 = ({ Value _t4913 = ({ Value _t4915 = v_t_4863; Value _t4916 = k_string_n("value", 5); k_index(_t4915, _t4916, 0, 614); }); Value _t4914 = k_string_n("true", 4); k_binary(KOP_EQ, _t4913, _t4914, 614); }); if (_t4912.kind != K_BOOL) k_error(614, "if condition must be true or false"); (_t4912.i ? ({ Value _t4917 = k_bound(g_m1_make_node, "make_node", 614); Value _t4918 = k_string_n("lit", 3); Value _t4919 = k_bool(1); Value _t4920 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4921 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4922 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4923 = ({ Value _t4924 = v_p_4857; Value _t4925 = k_string_n("line", 4); k_index(_t4924, _t4925, 0, 614); }); Value _t4926[] = {_t4918, _t4919, _t4920, _t4921, _t4922, _t4923}; k_tailcall(_t4917, _t4926, 6, NULL, NULL, 0, 614); }) : ({ Value _t4927 = ({ Value _t4928 = ({ Value _t4930 = v_t_4863; Value _t4931 = k_string_n("value", 5); k_index(_t4930, _t4931, 0, 614); }); Value _t4929 = k_string_n("false", 5); k_binary(KOP_EQ, _t4928, _t4929, 614); }); if (_t4927.kind != K_BOOL) k_error(614, "if condition must be true or false"); (_t4927.i ? ({ Value _t4932 = k_bound(g_m1_make_node, "make_node", 614); Value _t4933 = k_string_n("lit", 3); Value _t4934 = k_bool(0); Value _t4935 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4936 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4937 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4938 = ({ Value _t4939 = v_p_4857; Value _t4940 = k_string_n("line", 4); k_index(_t4939, _t4940, 0, 614); }); Value _t4941[] = {_t4933, _t4934, _t4935, _t4936, _t4937, _t4938}; k_tailcall(_t4932, _t4941, 6, NULL, NULL, 0, 614); }) : ({ Value _t4942 = ({ Value _t4943 = ({ Value _t4945 = v_t_4863; Value _t4946 = k_string_n("value", 5); k_index(_t4945, _t4946, 0, 614); }); Value _t4944 = k_string_n("nap", 3); k_binary(KOP_EQ, _t4943, _t4944, 614); }); if (_t4942.kind != K_BOOL) k_error(614, "if condition must be true or false"); (_t4942.i ? ({ Value _t4947 = k_bound(g_m1_make_node, "make_node", 614); Value _t4948 = k_string_n("lit", 3); Value _t4949 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4950 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4951 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4952 = k_bound(g_m1_nap_value, "nap_value", 614); Value _t4953 = ({ Value _t4954 = v_p_4857; Value _t4955 = k_string_n("line", 4); k_index(_t4954, _t4955, 0, 614); }); Value _t4956[] = {_t4948, _t4949, _t4950, _t4951, _t4952, _t4953}; k_tailcall(_t4947, _t4956, 6, NULL, NULL, 0, 614); }) : ({ Value _t4957 = ({ Value _t4958 = ({ Value _t4960 = v_t_4863; Value _t4961 = k_string_n("value", 5); k_index(_t4960, _t4961, 0, 614); }); Value _t4959 = k_string_n("-", 1); k_binary(KOP_EQ, _t4958, _t4959, 614); }); if (_t4957.kind != K_BOOL) k_error(614, "if condition must be true or false"); (_t4957.i ? ({ Value _t4962 = k_bound(g_m1_neg_literal, "neg_literal", 614); Value _t4963 = v_p_4857; Value _t4964[] = {_t4963}; k_tailcall(_t4962, _t4964, 1, NULL, NULL, 0, 614); }) : ({ Value _t4965 = k_bound(g_m1_bad_literal, "bad_literal", 614); Value _t4966 = v_p_4857; Value _t4967[] = {_t4966}; k_tailcall(_t4965, _t4967, 1, NULL, NULL, 0, 614); })); })); })); })); })); })); }); });
    }
    _next189: ;
    k_no_match("parse_literal_expr", args, 1, 612);
    return k_nap();
}

static Value fn_m1_neg_literal(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4967 = k_nap();
        Value _t4969 = args[0];
        v_p_4967 = _t4969;
        return ({ Value _t4970 = ({ Value _t4971 = k_bound(g_m1_parse_literal_expr, "parse_literal_expr", 617); Value _t4972 = v_p_4967; Value _t4973[] = {_t4972}; k_apply(_t4971, _t4973, 1, NULL, NULL, 0, 617); }); Value v_inner_4973 = k_nap(); Value _t4975 = _t4970; v_inner_4973 = _t4975; ({ Value _t4976 = k_bound(g_m1_make_node, "make_node", 618); Value _t4977 = k_string_n("lit", 3); Value _t4978 = ({ Value _t4979 = k_int(0LL); Value _t4980 = ({ Value _t4981 = v_inner_4973; Value _t4982 = k_string_n("a", 1); k_index(_t4981, _t4982, 0, 618); }); k_binary(KOP_SUB, _t4979, _t4980, 618); }); Value _t4983 = k_bound(g_m1_nap_value, "nap_value", 618); Value _t4984 = k_bound(g_m1_nap_value, "nap_value", 618); Value _t4985 = k_bound(g_m1_nap_value, "nap_value", 618); Value _t4986 = ({ Value _t4987 = v_p_4967; Value _t4988 = k_string_n("line", 4); k_index(_t4987, _t4988, 0, 618); }); Value _t4989[] = {_t4977, _t4978, _t4983, _t4984, _t4985, _t4986}; k_tailcall(_t4976, _t4989, 6, NULL, NULL, 0, 618); }); });
    }
    _next191: ;
    k_no_match("neg_literal", args, 1, 616);
    return k_nap();
}

static Value fn_m1_bad_literal(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_4989 = k_nap();
        Value _t4991 = args[0];
        v_p_4989 = _t4991;
        return ({ (void)(({ Value _t4992 = k_bound(g_m1_set_error, "set_error", 621); Value _t4993 = v_p_4989; Value _t4994 = k_string_n("default value must be a literal", 31); Value _t4995[] = {_t4993, _t4994}; k_apply(_t4992, _t4995, 2, NULL, NULL, 0, 621); })); ({ Value _t4996 = k_bound(g_m1_make_node, "make_node", 622); Value _t4997 = k_string_n("lit", 3); Value _t4998 = k_bound(g_m1_nap_value, "nap_value", 622); Value _t4999 = k_bound(g_m1_nap_value, "nap_value", 622); Value _t5000 = k_bound(g_m1_nap_value, "nap_value", 622); Value _t5001 = k_bound(g_m1_nap_value, "nap_value", 622); Value _t5002 = ({ Value _t5003 = v_p_4989; Value _t5004 = k_string_n("line", 4); k_index(_t5003, _t5004, 0, 622); }); Value _t5005[] = {_t4997, _t4998, _t4999, _t5000, _t5001, _t5002}; k_tailcall(_t4996, _t5005, 6, NULL, NULL, 0, 622); }); });
    }
    _next192: ;
    k_no_match("bad_literal", args, 1, 620);
    return k_nap();
}

static Value fn_m1_parse_pattern(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5005 = k_nap();
        Value _t5007 = args[0];
        v_p_5005 = _t5007;
        return ({ Value _t5008 = ({ Value _t5009 = k_bound(g_m1_parse_pattern_primary, "parse_pattern_primary", 625); Value _t5010 = v_p_5005; Value _t5011[] = {_t5010}; k_apply(_t5009, _t5011, 1, NULL, NULL, 0, 625); }); Value v_pat_5011 = k_nap(); Value _t5013 = _t5008; v_pat_5011 = _t5013; ({ Value _t5014 = ({ Value _t5015 = k_bound(g_m1_at_sym, "at_sym", 626); Value _t5016 = v_p_5005; Value _t5017 = k_string_n(":", 1); Value _t5018[] = {_t5016, _t5017}; k_apply(_t5015, _t5018, 2, NULL, NULL, 0, 626); }); if (_t5014.kind != K_BOOL) k_error(626, "if condition must be true or false"); (_t5014.i ? ({ Value _t5019 = k_bound(g_m1_cons_pattern, "cons_pattern", 626); Value _t5020 = v_p_5005; Value _t5021 = v_pat_5011; Value _t5022[] = {_t5020, _t5021}; k_tailcall(_t5019, _t5022, 2, NULL, NULL, 0, 626); }) : ({ Value _t5023 = ({ Value _t5024 = k_bound(g_m1_at_sym, "at_sym", 626); Value _t5025 = v_p_5005; Value _t5026 = k_string_n("++", 2); Value _t5027[] = {_t5025, _t5026}; k_apply(_t5024, _t5027, 2, NULL, NULL, 0, 626); }); if (_t5023.kind != K_BOOL) k_error(626, "if condition must be true or false"); (_t5023.i ? ({ Value _t5028 = k_bound(g_m1_strhead_pattern, "strhead_pattern", 626); Value _t5029 = v_p_5005; Value _t5030 = v_pat_5011; Value _t5031[] = {_t5029, _t5030}; k_tailcall(_t5028, _t5031, 2, NULL, NULL, 0, 626); }) : v_pat_5011); })); }); });
    }
    _next193: ;
    k_no_match("parse_pattern", args, 1, 624);
    return k_nap();
}

static Value fn_m1_cons_pattern(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5031 = k_nap();
        Value v_pat_5032 = k_nap();
        Value _t5034 = args[0];
        v_p_5031 = _t5034;
        Value _t5035 = args[1];
        v_pat_5032 = _t5035;
        return ({ (void)(({ Value _t5036 = k_bound(g_m1_next_tok, "next_tok", 629); Value _t5037 = v_p_5031; Value _t5038[] = {_t5037}; k_apply(_t5036, _t5038, 1, NULL, NULL, 0, 629); })); ({ Value _t5039 = k_bound(g_m1_make_node, "make_node", 630); Value _t5040 = k_string_n("pcons", 5); Value _t5041 = v_pat_5032; Value _t5042 = ({ Value _t5043 = k_bound(g_m1_parse_pattern, "parse_pattern", 630); Value _t5044 = v_p_5031; Value _t5045[] = {_t5044}; k_apply(_t5043, _t5045, 1, NULL, NULL, 0, 630); }); Value _t5046 = k_bound(g_m1_nap_value, "nap_value", 630); Value _t5047 = k_bound(g_m1_nap_value, "nap_value", 630); Value _t5048 = ({ Value _t5049 = v_p_5031; Value _t5050 = k_string_n("line", 4); k_index(_t5049, _t5050, 0, 630); }); Value _t5051[] = {_t5040, _t5041, _t5042, _t5046, _t5047, _t5048}; k_tailcall(_t5039, _t5051, 6, NULL, NULL, 0, 630); }); });
    }
    _next194: ;
    k_no_match("cons_pattern", args, 2, 628);
    return k_nap();
}

static Value fn_m1_strhead_pattern(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5051 = k_nap();
        Value v_pat_5052 = k_nap();
        Value _t5054 = args[0];
        v_p_5051 = _t5054;
        Value _t5055 = args[1];
        v_pat_5052 = _t5055;
        return ({ (void)(({ Value _t5056 = k_bound(g_m1_next_tok, "next_tok", 633); Value _t5057 = v_p_5051; Value _t5058[] = {_t5057}; k_apply(_t5056, _t5058, 1, NULL, NULL, 0, 633); })); ({ Value _t5059 = k_bound(g_m1_make_node, "make_node", 634); Value _t5060 = k_string_n("pstrhead", 8); Value _t5061 = v_pat_5052; Value _t5062 = ({ Value _t5063 = k_bound(g_m1_parse_pattern, "parse_pattern", 634); Value _t5064 = v_p_5051; Value _t5065[] = {_t5064}; k_apply(_t5063, _t5065, 1, NULL, NULL, 0, 634); }); Value _t5066 = k_bound(g_m1_nap_value, "nap_value", 634); Value _t5067 = k_bound(g_m1_nap_value, "nap_value", 634); Value _t5068 = ({ Value _t5069 = v_p_5051; Value _t5070 = k_string_n("line", 4); k_index(_t5069, _t5070, 0, 634); }); Value _t5071[] = {_t5060, _t5061, _t5062, _t5066, _t5067, _t5068}; k_tailcall(_t5059, _t5071, 6, NULL, NULL, 0, 634); }); });
    }
    _next195: ;
    k_no_match("strhead_pattern", args, 2, 632);
    return k_nap();
}

static Value fn_lambda_12(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_5101 = k_nap();
        Value _t5103 = args[0];
        v_part_5101 = _t5103;
        return ({ Value _t5104 = v_part_5101; Value _t5105 = k_string_n("value", 5); k_index(_t5104, _t5105, 0, 638); });
    }
    _next197: ;
    k_no_match("<lambda>", args, 1, 638);
    return k_nap();
}

static Value fn_m1_parse_pattern_primary(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5071 = k_nap();
        Value _t5073 = args[0];
        v_p_5071 = _t5073;
        return ({ Value _t5074 = ({ Value _t5075 = k_bound(g_m1_next_tok, "next_tok", 637); Value _t5076 = v_p_5071; Value _t5077[] = {_t5076}; k_apply(_t5075, _t5077, 1, NULL, NULL, 0, 637); }); Value v_t_5077 = k_nap(); Value _t5079 = _t5074; v_t_5077 = _t5079; ({ Value _t5080 = ({ Value _t5081 = ({ Value _t5083 = v_t_5077; Value _t5084 = k_string_n("kind", 4); k_index(_t5083, _t5084, 0, 638); }); Value _t5082 = k_string_n("num", 3); k_binary(KOP_EQ, _t5081, _t5082, 638); }); if (_t5080.kind != K_BOOL) k_error(638, "if condition must be true or false"); (_t5080.i ? ({ Value _t5085 = k_bound(g_m1_num_pattern, "num_pattern", 638); Value _t5086 = v_p_5071; Value _t5087 = v_t_5077; Value _t5088[] = {_t5086, _t5087}; k_tailcall(_t5085, _t5088, 2, NULL, NULL, 0, 638); }) : ({ Value _t5089 = ({ Value _t5090 = ({ Value _t5092 = v_t_5077; Value _t5093 = k_string_n("kind", 4); k_index(_t5092, _t5093, 0, 638); }); Value _t5091 = k_string_n("str", 3); k_binary(KOP_EQ, _t5090, _t5091, 638); }); if (_t5089.kind != K_BOOL) k_error(638, "if condition must be true or false"); (_t5089.i ? ({ Value _t5094 = k_bound(g_m1_make_node, "make_node", 638); Value _t5095 = k_string_n("plit", 4); Value _t5096 = ({ Value _t5097 = g_b_m1_join; Value _t5098 = k_string_n("", 0); Value _t5099 = ({ Value _t5100 = k_bound(g_m0_map, "map", 638); Value _t5101 = k_make_func(fn_lambda_12, k_capture(0), 0, "<lambda>", 1, fn_lambda_12_params, NULL, NULL, NULL, 0, NULL, 0); Value _t5106 = ({ Value _t5107 = v_t_5077; Value _t5108 = k_string_n("value", 5); k_index(_t5107, _t5108, 0, 638); }); Value _t5109[] = {_t5101, _t5106}; k_apply(_t5100, _t5109, 2, NULL, NULL, 0, 638); }); Value _t5110[] = {_t5098, _t5099}; k_apply(_t5097, _t5110, 2, NULL, NULL, 0, 638); }); Value _t5111 = k_bound(g_m1_nap_value, "nap_value", 638); Value _t5112 = k_bound(g_m1_nap_value, "nap_value", 638); Value _t5113 = k_bound(g_m1_nap_value, "nap_value", 638); Value _t5114 = ({ Value _t5115 = v_p_5071; Value _t5116 = k_string_n("line", 4); k_index(_t5115, _t5116, 0, 638); }); Value _t5117[] = {_t5095, _t5096, _t5111, _t5112, _t5113, _t5114}; k_tailcall(_t5094, _t5117, 6, NULL, NULL, 0, 638); }) : ({ Value _t5118 = ({ Value _t5119 = ({ Value _t5121 = v_t_5077; Value _t5122 = k_string_n("kind", 4); k_index(_t5121, _t5122, 0, 638); }); Value _t5120 = k_string_n("ident", 5); k_binary(KOP_EQ, _t5119, _t5120, 638); }); if (_t5118.kind != K_BOOL) k_error(638, "if condition must be true or false"); (_t5118.i ? ({ Value _t5123 = k_bound(g_m1_ident_pattern, "ident_pattern", 638); Value _t5124 = v_p_5071; Value _t5125 = v_t_5077; Value _t5126[] = {_t5124, _t5125}; k_tailcall(_t5123, _t5126, 2, NULL, NULL, 0, 638); }) : ({ Value _t5127 = ({ Value _t5128 = ({ Value _t5130 = v_t_5077; Value _t5131 = k_string_n("value", 5); k_index(_t5130, _t5131, 0, 638); }); Value _t5129 = k_string_n("-", 1); k_binary(KOP_EQ, _t5128, _t5129, 638); }); if (_t5127.kind != K_BOOL) k_error(638, "if condition must be true or false"); (_t5127.i ? ({ Value _t5132 = k_bound(g_m1_neg_pattern, "neg_pattern", 638); Value _t5133 = v_p_5071; Value _t5134[] = {_t5133}; k_tailcall(_t5132, _t5134, 1, NULL, NULL, 0, 638); }) : ({ Value _t5135 = ({ Value _t5136 = ({ Value _t5138 = v_t_5077; Value _t5139 = k_string_n("value", 5); k_index(_t5138, _t5139, 0, 638); }); Value _t5137 = k_string_n("[", 1); k_binary(KOP_EQ, _t5136, _t5137, 638); }); if (_t5135.kind != K_BOOL) k_error(638, "if condition must be true or false"); (_t5135.i ? ({ Value _t5140 = k_bound(g_m1_list_pattern, "list_pattern", 638); Value _t5141 = v_p_5071; Value _t5142[] = {_t5141}; k_tailcall(_t5140, _t5142, 1, NULL, NULL, 0, 638); }) : ({ Value _t5143 = ({ Value _t5144 = ({ Value _t5146 = v_t_5077; Value _t5147 = k_string_n("value", 5); k_index(_t5146, _t5147, 0, 638); }); Value _t5145 = k_string_n("{", 1); k_binary(KOP_EQ, _t5144, _t5145, 638); }); if (_t5143.kind != K_BOOL) k_error(638, "if condition must be true or false"); (_t5143.i ? ({ Value _t5148 = k_bound(g_m1_dict_pattern, "dict_pattern", 638); Value _t5149 = v_p_5071; Value _t5150[] = {_t5149}; k_tailcall(_t5148, _t5150, 1, NULL, NULL, 0, 638); }) : ({ Value _t5151 = ({ Value _t5152 = ({ Value _t5154 = v_t_5077; Value _t5155 = k_string_n("value", 5); k_index(_t5154, _t5155, 0, 638); }); Value _t5153 = k_string_n("(", 1); k_binary(KOP_EQ, _t5152, _t5153, 638); }); if (_t5151.kind != K_BOOL) k_error(638, "if condition must be true or false"); (_t5151.i ? ({ Value _t5156 = k_bound(g_m1_paren_pattern, "paren_pattern", 638); Value _t5157 = v_p_5071; Value _t5158[] = {_t5157}; k_tailcall(_t5156, _t5158, 1, NULL, NULL, 0, 638); }) : ({ Value _t5159 = k_bound(g_m1_bad_pattern, "bad_pattern", 638); Value _t5160 = v_p_5071; Value _t5161 = v_t_5077; Value _t5162[] = {_t5160, _t5161}; k_tailcall(_t5159, _t5162, 2, NULL, NULL, 0, 638); })); })); })); })); })); })); })); }); });
    }
    _next196: ;
    k_no_match("parse_pattern_primary", args, 1, 636);
    return k_nap();
}

static Value fn_m1_num_pattern(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5162 = k_nap();
        Value v_t_5163 = k_nap();
        Value _t5165 = args[0];
        v_p_5162 = _t5165;
        Value _t5166 = args[1];
        v_t_5163 = _t5166;
        return ({  ({ Value _t5167 = ({ Value _t5168 = k_bound(g_m1_at_sym, "at_sym", 641); Value _t5169 = v_p_5162; Value _t5170 = k_string_n("..", 2); Value _t5171[] = {_t5169, _t5170}; k_apply(_t5168, _t5171, 2, NULL, NULL, 0, 641); }); if (_t5167.kind != K_BOOL) k_error(641, "if condition must be true or false"); (_t5167.i ? ({ Value _t5172 = k_bound(g_m1_range_pattern, "range_pattern", 641); Value _t5173 = v_p_5162; Value _t5174 = v_t_5163; Value _t5175[] = {_t5173, _t5174}; k_tailcall(_t5172, _t5175, 2, NULL, NULL, 0, 641); }) : ({ Value _t5176 = k_bound(g_m1_make_node, "make_node", 641); Value _t5177 = k_string_n("plit", 4); Value _t5178 = ({ Value _t5179 = v_t_5163; Value _t5180 = k_string_n("value", 5); k_index(_t5179, _t5180, 0, 641); }); Value _t5181 = k_bound(g_m1_nap_value, "nap_value", 641); Value _t5182 = k_bound(g_m1_nap_value, "nap_value", 641); Value _t5183 = k_bound(g_m1_nap_value, "nap_value", 641); Value _t5184 = ({ Value _t5185 = v_p_5162; Value _t5186 = k_string_n("line", 4); k_index(_t5185, _t5186, 0, 641); }); Value _t5187[] = {_t5177, _t5178, _t5181, _t5182, _t5183, _t5184}; k_tailcall(_t5176, _t5187, 6, NULL, NULL, 0, 641); })); }); });
    }
    _next198: ;
    k_no_match("num_pattern", args, 2, 640);
    return k_nap();
}

static Value fn_m1_range_pattern(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5187 = k_nap();
        Value v_t_5188 = k_nap();
        Value _t5190 = args[0];
        v_p_5187 = _t5190;
        Value _t5191 = args[1];
        v_t_5188 = _t5191;
        return ({ (void)(({ Value _t5192 = k_bound(g_m1_next_tok, "next_tok", 644); Value _t5193 = v_p_5187; Value _t5194[] = {_t5193}; k_apply(_t5192, _t5194, 1, NULL, NULL, 0, 644); })); Value _t5195 = ({ Value _t5196 = k_bound(g_m1_next_tok, "next_tok", 645); Value _t5197 = v_p_5187; Value _t5198[] = {_t5197}; k_apply(_t5196, _t5198, 1, NULL, NULL, 0, 645); }); Value v_hi_5198 = k_nap(); Value _t5200 = _t5195; v_hi_5198 = _t5200; ({ Value _t5201 = k_bound(g_m1_make_node, "make_node", 646); Value _t5202 = k_string_n("prange", 6); Value _t5203 = ({ Value _t5204 = v_t_5188; Value _t5205 = k_string_n("value", 5); k_index(_t5204, _t5205, 0, 646); }); Value _t5206 = ({ Value _t5207 = v_hi_5198; Value _t5208 = k_string_n("value", 5); k_index(_t5207, _t5208, 0, 646); }); Value _t5209 = k_bound(g_m1_nap_value, "nap_value", 646); Value _t5210 = k_bound(g_m1_nap_value, "nap_value", 646); Value _t5211 = ({ Value _t5212 = v_p_5187; Value _t5213 = k_string_n("line", 4); k_index(_t5212, _t5213, 0, 646); }); Value _t5214[] = {_t5202, _t5203, _t5206, _t5209, _t5210, _t5211}; k_tailcall(_t5201, _t5214, 6, NULL, NULL, 0, 646); }); });
    }
    _next199: ;
    k_no_match("range_pattern", args, 2, 643);
    return k_nap();
}

static Value fn_m1_ident_pattern(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5214 = k_nap();
        Value v_t_5215 = k_nap();
        Value _t5217 = args[0];
        v_p_5214 = _t5217;
        Value _t5218 = args[1];
        v_t_5215 = _t5218;
        return ({  ({ Value _t5219 = ({ Value _t5220 = ({ Value _t5222 = v_t_5215; Value _t5223 = k_string_n("value", 5); k_index(_t5222, _t5223, 0, 649); }); Value _t5221 = k_string_n("_", 1); k_binary(KOP_EQ, _t5220, _t5221, 649); }); if (_t5219.kind != K_BOOL) k_error(649, "if condition must be true or false"); (_t5219.i ? ({ Value _t5224 = k_bound(g_m1_make_node, "make_node", 649); Value _t5225 = k_string_n("pwild", 5); Value _t5226 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5227 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5228 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5229 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5230 = ({ Value _t5231 = v_p_5214; Value _t5232 = k_string_n("line", 4); k_index(_t5231, _t5232, 0, 649); }); Value _t5233[] = {_t5225, _t5226, _t5227, _t5228, _t5229, _t5230}; k_tailcall(_t5224, _t5233, 6, NULL, NULL, 0, 649); }) : ({ Value _t5234 = ({ Value _t5235 = ({ Value _t5237 = v_t_5215; Value _t5238 = k_string_n("value", 5); k_index(_t5237, _t5238, 0, 649); }); Value _t5236 = k_string_n("true", 4); k_binary(KOP_EQ, _t5235, _t5236, 649); }); if (_t5234.kind != K_BOOL) k_error(649, "if condition must be true or false"); (_t5234.i ? ({ Value _t5239 = k_bound(g_m1_make_node, "make_node", 649); Value _t5240 = k_string_n("plit", 4); Value _t5241 = k_bool(1); Value _t5242 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5243 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5244 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5245 = ({ Value _t5246 = v_p_5214; Value _t5247 = k_string_n("line", 4); k_index(_t5246, _t5247, 0, 649); }); Value _t5248[] = {_t5240, _t5241, _t5242, _t5243, _t5244, _t5245}; k_tailcall(_t5239, _t5248, 6, NULL, NULL, 0, 649); }) : ({ Value _t5249 = ({ Value _t5250 = ({ Value _t5252 = v_t_5215; Value _t5253 = k_string_n("value", 5); k_index(_t5252, _t5253, 0, 649); }); Value _t5251 = k_string_n("false", 5); k_binary(KOP_EQ, _t5250, _t5251, 649); }); if (_t5249.kind != K_BOOL) k_error(649, "if condition must be true or false"); (_t5249.i ? ({ Value _t5254 = k_bound(g_m1_make_node, "make_node", 649); Value _t5255 = k_string_n("plit", 4); Value _t5256 = k_bool(0); Value _t5257 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5258 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5259 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5260 = ({ Value _t5261 = v_p_5214; Value _t5262 = k_string_n("line", 4); k_index(_t5261, _t5262, 0, 649); }); Value _t5263[] = {_t5255, _t5256, _t5257, _t5258, _t5259, _t5260}; k_tailcall(_t5254, _t5263, 6, NULL, NULL, 0, 649); }) : ({ Value _t5264 = ({ Value _t5265 = ({ Value _t5267 = v_t_5215; Value _t5268 = k_string_n("value", 5); k_index(_t5267, _t5268, 0, 649); }); Value _t5266 = k_string_n("nap", 3); k_binary(KOP_EQ, _t5265, _t5266, 649); }); if (_t5264.kind != K_BOOL) k_error(649, "if condition must be true or false"); (_t5264.i ? ({ Value _t5269 = k_bound(g_m1_make_node, "make_node", 649); Value _t5270 = k_string_n("plit", 4); Value _t5271 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5272 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5273 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5274 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5275 = ({ Value _t5276 = v_p_5214; Value _t5277 = k_string_n("line", 4); k_index(_t5276, _t5277, 0, 649); }); Value _t5278[] = {_t5270, _t5271, _t5272, _t5273, _t5274, _t5275}; k_tailcall(_t5269, _t5278, 6, NULL, NULL, 0, 649); }) : ({ Value _t5279 = ({ Value _t5280 = ({ Value _t5282 = ({ Value _t5284 = v_t_5215; Value _t5285 = k_string_n("value", 5); k_index(_t5284, _t5285, 0, 649); }); Value _t5283 = k_string_n("ok", 2); k_binary(KOP_EQ, _t5282, _t5283, 649); }); int _t5281 = k_need_bool(_t5280, "or", 649); (_t5281 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t5286 = ({ Value _t5288 = v_t_5215; Value _t5289 = k_string_n("value", 5); k_index(_t5288, _t5289, 0, 649); }); Value _t5287 = k_string_n("err", 3); k_binary(KOP_EQ, _t5286, _t5287, 649); }), "or", 649))); }); if (_t5279.kind != K_BOOL) k_error(649, "if condition must be true or false"); (_t5279.i ? ({ Value _t5290 = k_bound(g_m1_make_node, "make_node", 649); Value _t5291 = k_string_n("ptag", 4); Value _t5292 = ({ Value _t5293 = v_t_5215; Value _t5294 = k_string_n("value", 5); k_index(_t5293, _t5294, 0, 649); }); Value _t5295 = ({ Value _t5296 = k_bound(g_m1_parse_pattern_primary, "parse_pattern_primary", 649); Value _t5297 = v_p_5214; Value _t5298[] = {_t5297}; k_apply(_t5296, _t5298, 1, NULL, NULL, 0, 649); }); Value _t5299 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5300 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5301 = ({ Value _t5302 = v_p_5214; Value _t5303 = k_string_n("line", 4); k_index(_t5302, _t5303, 0, 649); }); Value _t5304[] = {_t5291, _t5292, _t5295, _t5299, _t5300, _t5301}; k_tailcall(_t5290, _t5304, 6, NULL, NULL, 0, 649); }) : ({ Value _t5305 = k_bound(g_m1_make_node, "make_node", 649); Value _t5306 = k_string_n("pvar", 4); Value _t5307 = ({ Value _t5308 = v_t_5215; Value _t5309 = k_string_n("value", 5); k_index(_t5308, _t5309, 0, 649); }); Value _t5310 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5311 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5312 = k_bound(g_m1_nap_value, "nap_value", 649); Value _t5313 = ({ Value _t5314 = v_p_5214; Value _t5315 = k_string_n("line", 4); k_index(_t5314, _t5315, 0, 649); }); Value _t5316[] = {_t5306, _t5307, _t5310, _t5311, _t5312, _t5313}; k_tailcall(_t5305, _t5316, 6, NULL, NULL, 0, 649); })); })); })); })); })); }); });
    }
    _next200: ;
    k_no_match("ident_pattern", args, 2, 648);
    return k_nap();
}

static Value fn_m1_neg_pattern(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5316 = k_nap();
        Value _t5318 = args[0];
        v_p_5316 = _t5318;
        return ({ Value _t5319 = ({ Value _t5320 = k_bound(g_m1_parse_pattern_primary, "parse_pattern_primary", 652); Value _t5321 = v_p_5316; Value _t5322[] = {_t5321}; k_apply(_t5320, _t5322, 1, NULL, NULL, 0, 652); }); Value v_inner_5322 = k_nap(); Value _t5324 = _t5319; v_inner_5322 = _t5324; ({ Value _t5325 = k_bound(g_m1_make_node, "make_node", 653); Value _t5326 = k_string_n("plit", 4); Value _t5327 = ({ Value _t5328 = k_int(0LL); Value _t5329 = ({ Value _t5330 = v_inner_5322; Value _t5331 = k_string_n("a", 1); k_index(_t5330, _t5331, 0, 653); }); k_binary(KOP_SUB, _t5328, _t5329, 653); }); Value _t5332 = k_bound(g_m1_nap_value, "nap_value", 653); Value _t5333 = k_bound(g_m1_nap_value, "nap_value", 653); Value _t5334 = k_bound(g_m1_nap_value, "nap_value", 653); Value _t5335 = ({ Value _t5336 = v_p_5316; Value _t5337 = k_string_n("line", 4); k_index(_t5336, _t5337, 0, 653); }); Value _t5338[] = {_t5326, _t5327, _t5332, _t5333, _t5334, _t5335}; k_tailcall(_t5325, _t5338, 6, NULL, NULL, 0, 653); }); });
    }
    _next201: ;
    k_no_match("neg_pattern", args, 1, 651);
    return k_nap();
}

static Value fn_m1_list_pattern(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5338 = k_nap();
        Value _t5340 = args[0];
        v_p_5338 = _t5340;
        return ({ Value _t5341 = ({ Value _t5342[] = {k_nap()}; k_list_from(_t5342, 0); }); Value v_pats_5342 = k_nap(); Value _t5344 = _t5341; v_pats_5342 = _t5344; (void)(({ Value _t5345 = k_bound(g_m1_list_pattern_loop, "list_pattern_loop", 657); Value _t5346 = v_p_5338; Value _t5347 = v_pats_5342; Value _t5348[] = {_t5346, _t5347}; k_apply(_t5345, _t5348, 2, NULL, NULL, 0, 657); })); ({ Value _t5349 = k_bound(g_m1_make_node, "make_node", 658); Value _t5350 = k_string_n("plist", 5); Value _t5351 = v_pats_5342; Value _t5352 = k_bound(g_m1_nap_value, "nap_value", 658); Value _t5353 = k_bound(g_m1_nap_value, "nap_value", 658); Value _t5354 = k_bound(g_m1_nap_value, "nap_value", 658); Value _t5355 = ({ Value _t5356 = v_p_5338; Value _t5357 = k_string_n("line", 4); k_index(_t5356, _t5357, 0, 658); }); Value _t5358[] = {_t5350, _t5351, _t5352, _t5353, _t5354, _t5355}; k_tailcall(_t5349, _t5358, 6, NULL, NULL, 0, 658); }); });
    }
    _next202: ;
    k_no_match("list_pattern", args, 1, 655);
    return k_nap();
}

static Value fn_m1_list_pattern_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5358 = k_nap();
        Value v_pats_5359 = k_nap();
        Value _t5361 = args[0];
        v_p_5358 = _t5361;
        Value _t5362 = args[1];
        v_pats_5359 = _t5362;
        return ({  ({ Value _t5363 = ({ Value _t5364 = k_bound(g_m1_at_sym, "at_sym", 661); Value _t5365 = v_p_5358; Value _t5366 = k_string_n("]", 1); Value _t5367[] = {_t5365, _t5366}; k_apply(_t5364, _t5367, 2, NULL, NULL, 0, 661); }); if (_t5363.kind != K_BOOL) k_error(661, "if condition must be true or false"); (_t5363.i ? ({ Value _t5368 = k_bound(g_m1_next_tok, "next_tok", 661); Value _t5369 = v_p_5358; Value _t5370[] = {_t5369}; k_tailcall(_t5368, _t5370, 1, NULL, NULL, 0, 661); }) : ({ Value _t5371 = k_bound(g_m1_list_pattern_more, "list_pattern_more", 661); Value _t5372 = v_p_5358; Value _t5373 = v_pats_5359; Value _t5374[] = {_t5372, _t5373}; k_tailcall(_t5371, _t5374, 2, NULL, NULL, 0, 661); })); }); });
    }
    _next203: ;
    k_no_match("list_pattern_loop", args, 2, 660);
    return k_nap();
}

static Value fn_m1_list_pattern_more(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5374 = k_nap();
        Value v_pats_5375 = k_nap();
        Value _t5377 = args[0];
        v_p_5374 = _t5377;
        Value _t5378 = args[1];
        v_pats_5375 = _t5378;
        return ({ (void)(({ Value _t5379 = g_b_m1_push; Value _t5380 = v_pats_5375; Value _t5381 = ({ Value _t5382 = k_bound(g_m1_parse_pattern, "parse_pattern", 664); Value _t5383 = v_p_5374; Value _t5384[] = {_t5383}; k_apply(_t5382, _t5384, 1, NULL, NULL, 0, 664); }); Value _t5385[] = {_t5380, _t5381}; k_apply(_t5379, _t5385, 2, NULL, NULL, 0, 664); })); ({ Value _t5386 = k_bound(g_m1_list_pattern_loop, "list_pattern_loop", 665); Value _t5387 = v_p_5374; Value _t5388 = v_pats_5375; Value _t5389[] = {_t5387, _t5388}; k_tailcall(_t5386, _t5389, 2, NULL, NULL, 0, 665); }); });
    }
    _next204: ;
    k_no_match("list_pattern_more", args, 2, 663);
    return k_nap();
}

static Value fn_m1_dict_pattern(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5389 = k_nap();
        Value _t5391 = args[0];
        v_p_5389 = _t5391;
        return ({ Value _t5392 = ({ Value _t5393[] = {k_nap()}; k_list_from(_t5393, 0); }); Value v_pairs_5393 = k_nap(); Value _t5395 = _t5392; v_pairs_5393 = _t5395; (void)(({ Value _t5396 = k_bound(g_m1_dict_pattern_loop, "dict_pattern_loop", 669); Value _t5397 = v_p_5389; Value _t5398 = v_pairs_5393; Value _t5399[] = {_t5397, _t5398}; k_apply(_t5396, _t5399, 2, NULL, NULL, 0, 669); })); ({ Value _t5400 = k_bound(g_m1_make_node, "make_node", 670); Value _t5401 = k_string_n("pdict", 5); Value _t5402 = v_pairs_5393; Value _t5403 = k_bound(g_m1_nap_value, "nap_value", 670); Value _t5404 = k_bound(g_m1_nap_value, "nap_value", 670); Value _t5405 = k_bound(g_m1_nap_value, "nap_value", 670); Value _t5406 = ({ Value _t5407 = v_p_5389; Value _t5408 = k_string_n("line", 4); k_index(_t5407, _t5408, 0, 670); }); Value _t5409[] = {_t5401, _t5402, _t5403, _t5404, _t5405, _t5406}; k_tailcall(_t5400, _t5409, 6, NULL, NULL, 0, 670); }); });
    }
    _next205: ;
    k_no_match("dict_pattern", args, 1, 667);
    return k_nap();
}

static Value fn_m1_dict_pattern_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5409 = k_nap();
        Value v_pairs_5410 = k_nap();
        Value _t5412 = args[0];
        v_p_5409 = _t5412;
        Value _t5413 = args[1];
        v_pairs_5410 = _t5413;
        return ({  ({ Value _t5414 = ({ Value _t5415 = k_bound(g_m1_at_sym, "at_sym", 673); Value _t5416 = v_p_5409; Value _t5417 = k_string_n("}", 1); Value _t5418[] = {_t5416, _t5417}; k_apply(_t5415, _t5418, 2, NULL, NULL, 0, 673); }); if (_t5414.kind != K_BOOL) k_error(673, "if condition must be true or false"); (_t5414.i ? ({ Value _t5419 = k_bound(g_m1_next_tok, "next_tok", 673); Value _t5420 = v_p_5409; Value _t5421[] = {_t5420}; k_tailcall(_t5419, _t5421, 1, NULL, NULL, 0, 673); }) : ({ Value _t5422 = k_bound(g_m1_dict_pattern_more, "dict_pattern_more", 673); Value _t5423 = v_p_5409; Value _t5424 = v_pairs_5410; Value _t5425[] = {_t5423, _t5424}; k_tailcall(_t5422, _t5425, 2, NULL, NULL, 0, 673); })); }); });
    }
    _next206: ;
    k_no_match("dict_pattern_loop", args, 2, 672);
    return k_nap();
}

static Value fn_lambda_13(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_5441 = k_nap();
        Value _t5443 = args[0];
        v_part_5441 = _t5443;
        return ({ Value _t5444 = v_part_5441; Value _t5445 = k_string_n("value", 5); k_index(_t5444, _t5445, 0, 677); });
    }
    _next208: ;
    k_no_match("<lambda>", args, 1, 677);
    return k_nap();
}

static Value fn_m1_dict_pattern_more(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5425 = k_nap();
        Value v_pairs_5426 = k_nap();
        Value _t5428 = args[0];
        v_p_5425 = _t5428;
        Value _t5429 = args[1];
        v_pairs_5426 = _t5429;
        return ({ Value _t5430 = ({ Value _t5431 = k_bound(g_m1_next_tok, "next_tok", 676); Value _t5432 = v_p_5425; Value _t5433[] = {_t5432}; k_apply(_t5431, _t5433, 1, NULL, NULL, 0, 676); }); Value v_key_tok_5433 = k_nap(); Value _t5435 = _t5430; v_key_tok_5433 = _t5435; Value _t5436 = ({ Value _t5437 = g_b_m1_join; Value _t5438 = k_string_n("", 0); Value _t5439 = ({ Value _t5440 = k_bound(g_m0_map, "map", 677); Value _t5441 = k_make_func(fn_lambda_13, k_capture(0), 0, "<lambda>", 1, fn_lambda_13_params, NULL, NULL, NULL, 0, NULL, 0); Value _t5446 = ({ Value _t5447 = v_key_tok_5433; Value _t5448 = k_string_n("value", 5); k_index(_t5447, _t5448, 0, 677); }); Value _t5449[] = {_t5441, _t5446}; k_apply(_t5440, _t5449, 2, NULL, NULL, 0, 677); }); Value _t5450[] = {_t5438, _t5439}; k_apply(_t5437, _t5450, 2, NULL, NULL, 0, 677); }); Value v_key_5450 = k_nap(); Value _t5452 = _t5436; v_key_5450 = _t5452; Value _t5453 = ({ Value _t5454 = k_bound(g_m1_parse_pattern, "parse_pattern", 678); Value _t5455 = v_p_5425; Value _t5456[] = {_t5455}; k_apply(_t5454, _t5456, 1, NULL, NULL, 0, 678); }); Value v_pat_5456 = k_nap(); Value _t5458 = _t5453; v_pat_5456 = _t5458; (void)(({ Value _t5459 = g_b_m1_push; Value _t5460 = v_pairs_5426; Value _t5461 = ({ Value _t5462 = ({ Value _t5464 = v_key_5450; Value _t5465[] = {_t5464}; k_list_from(_t5465, 1); }); Value _t5463 = ({ Value _t5466 = v_pat_5456; Value _t5467[] = {_t5466}; k_list_from(_t5467, 1); }); k_binary(KOP_CONCAT, _t5462, _t5463, 679); }); Value _t5468[] = {_t5460, _t5461}; k_apply(_t5459, _t5468, 2, NULL, NULL, 0, 679); })); ({ Value _t5469 = k_bound(g_m1_dict_pattern_loop, "dict_pattern_loop", 680); Value _t5470 = v_p_5425; Value _t5471 = v_pairs_5426; Value _t5472[] = {_t5470, _t5471}; k_tailcall(_t5469, _t5472, 2, NULL, NULL, 0, 680); }); });
    }
    _next207: ;
    k_no_match("dict_pattern_more", args, 2, 675);
    return k_nap();
}

static Value fn_m1_paren_pattern(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5472 = k_nap();
        Value _t5474 = args[0];
        v_p_5472 = _t5474;
        return ({ Value _t5475 = ({ Value _t5476 = k_bound(g_m1_parse_pattern, "parse_pattern", 683); Value _t5477 = v_p_5472; Value _t5478[] = {_t5477}; k_apply(_t5476, _t5478, 1, NULL, NULL, 0, 683); }); Value v_pat_5478 = k_nap(); Value _t5480 = _t5475; v_pat_5478 = _t5480; (void)(({ Value _t5481 = k_bound(g_m1_expect_sym, "expect_sym", 684); Value _t5482 = v_p_5472; Value _t5483 = k_string_n(")", 1); Value _t5484[] = {_t5482, _t5483}; k_apply(_t5481, _t5484, 2, NULL, NULL, 0, 684); })); v_pat_5478; });
    }
    _next209: ;
    k_no_match("paren_pattern", args, 1, 682);
    return k_nap();
}

static Value fn_m1_bad_pattern(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_p_5484 = k_nap();
        Value v_t_5485 = k_nap();
        Value _t5487 = args[0];
        v_p_5484 = _t5487;
        Value _t5488 = args[1];
        v_t_5485 = _t5488;
        return ({ (void)(({ Value _t5489 = k_bound(g_m1_set_error, "set_error", 688); Value _t5490 = v_p_5484; Value _t5491 = ({ Value _t5492 = k_string_n("bad pattern: ", 13); Value _t5493 = ({ Value _t5494 = g_b_m1_text; Value _t5495 = ({ Value _t5496 = v_t_5485; Value _t5497 = k_string_n("value", 5); k_index(_t5496, _t5497, 0, 688); }); Value _t5498[] = {_t5495}; k_apply(_t5494, _t5498, 1, NULL, NULL, 0, 688); }); k_binary(KOP_CONCAT, _t5492, _t5493, 688); }); Value _t5499[] = {_t5490, _t5491}; k_apply(_t5489, _t5499, 2, NULL, NULL, 0, 688); })); ({ Value _t5500 = k_bound(g_m1_make_node, "make_node", 689); Value _t5501 = k_string_n("pwild", 5); Value _t5502 = k_bound(g_m1_nap_value, "nap_value", 689); Value _t5503 = k_bound(g_m1_nap_value, "nap_value", 689); Value _t5504 = k_bound(g_m1_nap_value, "nap_value", 689); Value _t5505 = k_bound(g_m1_nap_value, "nap_value", 689); Value _t5506 = ({ Value _t5507 = v_p_5484; Value _t5508 = k_string_n("line", 4); k_index(_t5507, _t5508, 0, 689); }); Value _t5509[] = {_t5501, _t5502, _t5503, _t5504, _t5505, _t5506}; k_tailcall(_t5500, _t5509, 6, NULL, NULL, 0, 689); }); });
    }
    _next210: ;
    k_no_match("bad_pattern", args, 2, 687);
    return k_nap();
}

static Value fn_m1_make_prog_state(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_lines_5509 = k_nap();
        Value _t5511 = args[0];
        v_lines_5509 = _t5511;
        return ({ Value _t5512 = ({ Value _t5513[] = {k_nap()}; Value _t5514[] = {k_nap()}; k_dict_from(_t5513, _t5514, 0, 693); }); Value v_d_5514 = k_nap(); Value _t5516 = _t5512; v_d_5514 = _t5516; Value _t5517 = v_d_5514; Value _t5518 = k_string_n("lines", 5); Value _t5519 = v_lines_5509; k_mutate(_t5517, _t5518, _t5519, 694); Value _t5520 = v_d_5514; Value _t5521 = k_string_n("pos", 3); Value _t5522 = k_int(0LL); k_mutate(_t5520, _t5521, _t5522, 695); Value _t5523 = v_d_5514; Value _t5524 = k_string_n("error", 5); Value _t5525 = k_bound(g_m1_nap_value, "nap_value", 696); k_mutate(_t5523, _t5524, _t5525, 696); Value _t5526 = v_d_5514; Value _t5527 = k_string_n("pending", 7); Value _t5528 = k_bound(g_m1_nap_value, "nap_value", 697); k_mutate(_t5526, _t5527, _t5528, 697); v_d_5514; });
    }
    _next211: ;
    k_no_match("make_prog_state", args, 1, 692);
    return k_nap();
}

static Value fn_m1_prog_error(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_5528 = k_nap();
        Value v_msg_5529 = k_nap();
        Value v_line_5530 = k_nap();
        Value _t5532 = args[0];
        v_state_5528 = _t5532;
        Value _t5533 = args[1];
        v_msg_5529 = _t5533;
        Value _t5534 = args[2];
        v_line_5530 = _t5534;
        return ({  ({ Value _t5535 = ({ Value _t5536 = k_bound(g_m1_is_nap, "is_nap", 701); Value _t5537 = ({ Value _t5538 = v_state_5528; Value _t5539 = k_string_n("error", 5); k_index(_t5538, _t5539, 0, 701); }); Value _t5540[] = {_t5537}; k_apply(_t5536, _t5540, 1, NULL, NULL, 0, 701); }); if (_t5535.kind != K_BOOL) k_error(701, "if condition must be true or false"); (_t5535.i ? ({ Value _t5541 = k_bound(g_m1_assign_prog_error, "assign_prog_error", 701); Value _t5542 = v_state_5528; Value _t5543 = v_msg_5529; Value _t5544 = v_line_5530; Value _t5545[] = {_t5542, _t5543, _t5544}; k_tailcall(_t5541, _t5545, 3, NULL, NULL, 0, 701); }) : k_bound(g_m1_nap_value, "nap_value", 701)); }); });
    }
    _next212: ;
    k_no_match("prog_error", args, 3, 700);
    return k_nap();
}

static Value fn_m1_assign_prog_error(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_5545 = k_nap();
        Value v_msg_5546 = k_nap();
        Value v_line_5547 = k_nap();
        Value _t5549 = args[0];
        v_state_5545 = _t5549;
        Value _t5550 = args[1];
        v_msg_5546 = _t5550;
        Value _t5551 = args[2];
        v_line_5547 = _t5551;
        return ({ Value _t5552 = v_state_5545; Value _t5553 = k_string_n("error", 5); Value _t5554 = ({ Value _t5555 = ({ Value _t5557 = v_msg_5546; Value _t5558 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t5557, _t5558, 704); }); Value _t5556 = ({ Value _t5559 = g_b_m1_text; Value _t5560 = v_line_5547; Value _t5561[] = {_t5560}; k_apply(_t5559, _t5561, 1, NULL, NULL, 0, 704); }); k_binary(KOP_CONCAT, _t5555, _t5556, 704); }); k_mutate(_t5552, _t5553, _t5554, 704); k_bound(g_m1_nap_value, "nap_value", 705); });
    }
    _next213: ;
    k_no_match("assign_prog_error", args, 3, 703);
    return k_nap();
}

static Value fn_m1_unwrap(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_5561 = k_nap();
        Value v_result_5562 = k_nap();
        Value v_line_5563 = k_nap();
        Value _t5565 = args[0];
        v_state_5561 = _t5565;
        Value _t5566 = args[1];
        v_result_5562 = _t5566;
        Value _t5567 = args[2];
        v_line_5563 = _t5567;
        return ({  ({ Value _t5568 = ({ Value _t5569 = k_bound(g_m1_is_tagged, "is_tagged", 708); Value _t5570 = v_result_5562; Value _t5571 = k_string_n("ok", 2); Value _t5572[] = {_t5570, _t5571}; k_apply(_t5569, _t5572, 2, NULL, NULL, 0, 708); }); if (_t5568.kind != K_BOOL) k_error(708, "if condition must be true or false"); (_t5568.i ? ({ Value _t5573 = k_bound(g_m1_tagged_value, "tagged_value", 708); Value _t5574 = v_result_5562; Value _t5575[] = {_t5574}; k_tailcall(_t5573, _t5575, 1, NULL, NULL, 0, 708); }) : ({ Value _t5576 = k_bound(g_m1_unwrap_fail, "unwrap_fail", 708); Value _t5577 = v_state_5561; Value _t5578 = v_result_5562; Value _t5579 = v_line_5563; Value _t5580[] = {_t5577, _t5578, _t5579}; k_tailcall(_t5576, _t5580, 3, NULL, NULL, 0, 708); })); }); });
    }
    _next214: ;
    k_no_match("unwrap", args, 3, 707);
    return k_nap();
}

static Value fn_m1_unwrap_fail(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_5580 = k_nap();
        Value v_result_5581 = k_nap();
        Value v_line_5582 = k_nap();
        Value _t5584 = args[0];
        v_state_5580 = _t5584;
        Value _t5585 = args[1];
        v_result_5581 = _t5585;
        Value _t5586 = args[2];
        v_line_5582 = _t5586;
        return ({ (void)(({ Value _t5587 = k_bound(g_m1_prog_error, "prog_error", 711); Value _t5588 = v_state_5580; Value _t5589 = ({ Value _t5590 = k_bound(g_m1_tagged_value, "tagged_value", 711); Value _t5591 = v_result_5581; Value _t5592[] = {_t5591}; k_apply(_t5590, _t5592, 1, NULL, NULL, 0, 711); }); Value _t5593 = v_line_5582; Value _t5594[] = {_t5588, _t5589, _t5593}; k_apply(_t5587, _t5594, 3, NULL, NULL, 0, 711); })); ({ Value _t5595 = k_bound(g_m1_make_node, "make_node", 712); Value _t5596 = k_string_n("lit", 3); Value _t5597 = k_bound(g_m1_nap_value, "nap_value", 712); Value _t5598 = k_bound(g_m1_nap_value, "nap_value", 712); Value _t5599 = k_bound(g_m1_nap_value, "nap_value", 712); Value _t5600 = k_bound(g_m1_nap_value, "nap_value", 712); Value _t5601 = v_line_5582; Value _t5602[] = {_t5596, _t5597, _t5598, _t5599, _t5600, _t5601}; k_tailcall(_t5595, _t5602, 6, NULL, NULL, 0, 712); }); });
    }
    _next215: ;
    k_no_match("unwrap_fail", args, 3, 710);
    return k_nap();
}

static Value fn_m1_find_top(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_toks_5602 = k_nap();
        Value v_sym_5603 = k_nap();
        Value _t5605 = args[0];
        v_toks_5602 = _t5605;
        Value _t5606 = args[1];
        v_sym_5603 = _t5606;
        return ({ Value _t5607 = k_bound(g_m1_find_top_loop, "find_top_loop", 714); Value _t5608 = v_toks_5602; Value _t5609 = v_sym_5603; Value _t5610 = k_int(0LL); Value _t5611 = k_int(0LL); Value _t5612[] = {_t5608, _t5609, _t5610, _t5611}; k_tailcall(_t5607, _t5612, 4, NULL, NULL, 0, 714); });
    }
    _next216: ;
    k_no_match("find_top", args, 2, 714);
    return k_nap();
}

static Value fn_m1_find_top_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_toks_5612 = k_nap();
        Value v_sym_5613 = k_nap();
        Value v_i_5614 = k_nap();
        Value v_depth_5615 = k_nap();
        Value _t5617 = args[0];
        v_toks_5612 = _t5617;
        Value _t5618 = args[1];
        v_sym_5613 = _t5618;
        Value _t5619 = args[2];
        v_i_5614 = _t5619;
        Value _t5620 = args[3];
        v_depth_5615 = _t5620;
        return ({  ({ Value _t5621 = ({ Value _t5622 = v_i_5614; Value _t5623 = ({ Value _t5624 = g_b_m1_len; Value _t5625 = v_toks_5612; Value _t5626[] = {_t5625}; k_apply(_t5624, _t5626, 1, NULL, NULL, 0, 717); }); k_binary(KOP_GE, _t5622, _t5623, 717); }); if (_t5621.kind != K_BOOL) k_error(717, "if condition must be true or false"); (_t5621.i ? ({ Value _t5627 = k_int(0LL); Value _t5628 = k_int(1LL); k_binary(KOP_SUB, _t5627, _t5628, 717); }) : ({ Value _t5629 = k_bound(g_m1_find_top_char, "find_top_char", 717); Value _t5630 = v_toks_5612; Value _t5631 = v_sym_5613; Value _t5632 = v_i_5614; Value _t5633 = v_depth_5615; Value _t5634 = ({ Value _t5635 = v_toks_5612; Value _t5636 = v_i_5614; k_index(_t5635, _t5636, 0, 717); }); Value _t5637[] = {_t5630, _t5631, _t5632, _t5633, _t5634}; k_tailcall(_t5629, _t5637, 5, NULL, NULL, 0, 717); })); }); });
    }
    _next217: ;
    k_no_match("find_top_loop", args, 4, 716);
    return k_nap();
}

static Value fn_m1_find_top_char(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_toks_5637 = k_nap();
        Value v_sym_5638 = k_nap();
        Value v_i_5639 = k_nap();
        Value v_depth_5640 = k_nap();
        Value v_t_5641 = k_nap();
        Value _t5643 = args[0];
        v_toks_5637 = _t5643;
        Value _t5644 = args[1];
        v_sym_5638 = _t5644;
        Value _t5645 = args[2];
        v_i_5639 = _t5645;
        Value _t5646 = args[3];
        v_depth_5640 = _t5646;
        Value _t5647 = args[4];
        v_t_5641 = _t5647;
        return ({  ({ Value _t5648 = ({ Value _t5649 = ({ Value _t5651 = ({ Value _t5653 = v_t_5641; Value _t5654 = k_string_n("kind", 4); k_index(_t5653, _t5654, 0, 720); }); Value _t5652 = k_string_n("sym", 3); k_binary(KOP_EQ, _t5651, _t5652, 720); }); int _t5650 = k_need_bool(_t5649, "and", 720); (_t5650 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t5655 = ({ Value _t5657 = ({ Value _t5659 = ({ Value _t5661 = v_t_5641; Value _t5662 = k_string_n("value", 5); k_index(_t5661, _t5662, 0, 720); }); Value _t5660 = k_string_n("[", 1); k_binary(KOP_EQ, _t5659, _t5660, 720); }); int _t5658 = k_need_bool(_t5657, "or", 720); (_t5658 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t5663 = ({ Value _t5665 = v_t_5641; Value _t5666 = k_string_n("value", 5); k_index(_t5665, _t5666, 0, 720); }); Value _t5664 = k_string_n("{", 1); k_binary(KOP_EQ, _t5663, _t5664, 720); }), "or", 720))); }); int _t5656 = k_need_bool(_t5655, "or", 720); (_t5656 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t5667 = ({ Value _t5669 = v_t_5641; Value _t5670 = k_string_n("value", 5); k_index(_t5669, _t5670, 0, 720); }); Value _t5668 = k_string_n("(", 1); k_binary(KOP_EQ, _t5667, _t5668, 720); }), "or", 720))); }), "and", 720))); }); if (_t5648.kind != K_BOOL) k_error(720, "if condition must be true or false"); (_t5648.i ? ({ Value _t5671 = k_bound(g_m1_find_top_loop, "find_top_loop", 720); Value _t5672 = v_toks_5637; Value _t5673 = v_sym_5638; Value _t5674 = ({ Value _t5675 = v_i_5639; Value _t5676 = k_int(1LL); k_binary(KOP_ADD, _t5675, _t5676, 720); }); Value _t5677 = ({ Value _t5678 = v_depth_5640; Value _t5679 = k_int(1LL); k_binary(KOP_ADD, _t5678, _t5679, 720); }); Value _t5680[] = {_t5672, _t5673, _t5674, _t5677}; k_tailcall(_t5671, _t5680, 4, NULL, NULL, 0, 720); }) : ({ Value _t5681 = ({ Value _t5682 = ({ Value _t5684 = ({ Value _t5686 = v_t_5641; Value _t5687 = k_string_n("kind", 4); k_index(_t5686, _t5687, 0, 720); }); Value _t5685 = k_string_n("sym", 3); k_binary(KOP_EQ, _t5684, _t5685, 720); }); int _t5683 = k_need_bool(_t5682, "and", 720); (_t5683 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t5688 = ({ Value _t5690 = ({ Value _t5692 = ({ Value _t5694 = v_t_5641; Value _t5695 = k_string_n("value", 5); k_index(_t5694, _t5695, 0, 720); }); Value _t5693 = k_string_n("]", 1); k_binary(KOP_EQ, _t5692, _t5693, 720); }); int _t5691 = k_need_bool(_t5690, "or", 720); (_t5691 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t5696 = ({ Value _t5698 = v_t_5641; Value _t5699 = k_string_n("value", 5); k_index(_t5698, _t5699, 0, 720); }); Value _t5697 = k_string_n("}", 1); k_binary(KOP_EQ, _t5696, _t5697, 720); }), "or", 720))); }); int _t5689 = k_need_bool(_t5688, "or", 720); (_t5689 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t5700 = ({ Value _t5702 = v_t_5641; Value _t5703 = k_string_n("value", 5); k_index(_t5702, _t5703, 0, 720); }); Value _t5701 = k_string_n(")", 1); k_binary(KOP_EQ, _t5700, _t5701, 720); }), "or", 720))); }), "and", 720))); }); if (_t5681.kind != K_BOOL) k_error(720, "if condition must be true or false"); (_t5681.i ? ({ Value _t5704 = k_bound(g_m1_find_top_loop, "find_top_loop", 720); Value _t5705 = v_toks_5637; Value _t5706 = v_sym_5638; Value _t5707 = ({ Value _t5708 = v_i_5639; Value _t5709 = k_int(1LL); k_binary(KOP_ADD, _t5708, _t5709, 720); }); Value _t5710 = ({ Value _t5711 = v_depth_5640; Value _t5712 = k_int(1LL); k_binary(KOP_SUB, _t5711, _t5712, 720); }); Value _t5713[] = {_t5705, _t5706, _t5707, _t5710}; k_tailcall(_t5704, _t5713, 4, NULL, NULL, 0, 720); }) : ({ Value _t5714 = ({ Value _t5715 = ({ Value _t5717 = ({ Value _t5719 = ({ Value _t5721 = v_t_5641; Value _t5722 = k_string_n("kind", 4); k_index(_t5721, _t5722, 0, 720); }); Value _t5720 = k_string_n("sym", 3); k_binary(KOP_EQ, _t5719, _t5720, 720); }); int _t5718 = k_need_bool(_t5717, "and", 720); (_t5718 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t5723 = ({ Value _t5725 = v_t_5641; Value _t5726 = k_string_n("value", 5); k_index(_t5725, _t5726, 0, 720); }); Value _t5724 = v_sym_5638; k_binary(KOP_EQ, _t5723, _t5724, 720); }), "and", 720))); }); int _t5716 = k_need_bool(_t5715, "and", 720); (_t5716 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t5727 = v_depth_5640; Value _t5728 = k_int(0LL); k_binary(KOP_EQ, _t5727, _t5728, 720); }), "and", 720))); }); if (_t5714.kind != K_BOOL) k_error(720, "if condition must be true or false"); (_t5714.i ? v_i_5639 : ({ Value _t5729 = k_bound(g_m1_find_top_loop, "find_top_loop", 720); Value _t5730 = v_toks_5637; Value _t5731 = v_sym_5638; Value _t5732 = ({ Value _t5733 = v_i_5639; Value _t5734 = k_int(1LL); k_binary(KOP_ADD, _t5733, _t5734, 720); }); Value _t5735 = v_depth_5640; Value _t5736[] = {_t5730, _t5731, _t5732, _t5735}; k_tailcall(_t5729, _t5736, 4, NULL, NULL, 0, 720); })); })); })); }); });
    }
    _next218: ;
    k_no_match("find_top_char", args, 5, 719);
    return k_nap();
}

static Value fn_m1_parse_program(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_src_5736 = k_nap();
        Value _t5738 = args[0];
        v_src_5736 = _t5738;
        return ({ Value _t5739 = ({ Value _t5740 = k_bound(g_m1_make_prog_state, "make_prog_state", 723); Value _t5741 = ({ Value _t5742 = k_bound(g_m1_logical_lines, "logical_lines", 723); Value _t5743 = v_src_5736; Value _t5744[] = {_t5743}; k_apply(_t5742, _t5744, 1, NULL, NULL, 0, 723); }); Value _t5745[] = {_t5741}; k_apply(_t5740, _t5745, 1, NULL, NULL, 0, 723); }); Value v_state_5745 = k_nap(); Value _t5747 = _t5739; v_state_5745 = _t5747; Value _t5748 = ({ Value _t5749[] = {k_nap()}; k_list_from(_t5749, 0); }); Value v_items_5749 = k_nap(); Value _t5751 = _t5748; v_items_5749 = _t5751; (void)(({ Value _t5752 = k_bound(g_m1_program_loop, "program_loop", 725); Value _t5753 = v_state_5745; Value _t5754 = v_items_5749; Value _t5755[] = {_t5753, _t5754}; k_apply(_t5752, _t5755, 2, NULL, NULL, 0, 725); })); ({ Value _t5756 = ({ Value _t5757 = k_bound(g_m1_is_nap, "is_nap", 726); Value _t5758 = ({ Value _t5759 = v_state_5745; Value _t5760 = k_string_n("error", 5); k_index(_t5759, _t5760, 0, 726); }); Value _t5761[] = {_t5758}; k_apply(_t5757, _t5761, 1, NULL, NULL, 0, 726); }); if (_t5756.kind != K_BOOL) k_error(726, "if condition must be true or false"); (_t5756.i ? ({ Value _t5762 = k_bound(g_m1_make_tag, "make_tag", 726); Value _t5763 = k_string_n("ok", 2); Value _t5764 = v_items_5749; Value _t5765[] = {_t5763, _t5764}; k_tailcall(_t5762, _t5765, 2, NULL, NULL, 0, 726); }) : ({ Value _t5766 = k_bound(g_m1_make_tag, "make_tag", 726); Value _t5767 = k_string_n("err", 3); Value _t5768 = ({ Value _t5769 = v_state_5745; Value _t5770 = k_string_n("error", 5); k_index(_t5769, _t5770, 0, 726); }); Value _t5771[] = {_t5767, _t5768}; k_tailcall(_t5766, _t5771, 2, NULL, NULL, 0, 726); })); }); });
    }
    _next219: ;
    k_no_match("parse_program", args, 1, 722);
    return k_nap();
}

static Value fn_m1_program_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_5771 = k_nap();
        Value v_items_5772 = k_nap();
        Value _t5774 = args[0];
        v_state_5771 = _t5774;
        Value _t5775 = args[1];
        v_items_5772 = _t5775;
        return ({  ({ Value _t5776 = ({ Value _t5777 = ({ Value _t5779 = v_state_5771; Value _t5780 = k_string_n("pos", 3); k_index(_t5779, _t5780, 0, 729); }); Value _t5778 = ({ Value _t5781 = g_b_m1_len; Value _t5782 = ({ Value _t5783 = v_state_5771; Value _t5784 = k_string_n("lines", 5); k_index(_t5783, _t5784, 0, 729); }); Value _t5785[] = {_t5782}; k_apply(_t5781, _t5785, 1, NULL, NULL, 0, 729); }); k_binary(KOP_GE, _t5777, _t5778, 729); }); if (_t5776.kind != K_BOOL) k_error(729, "if condition must be true or false"); (_t5776.i ? v_items_5772 : ({ Value _t5786 = k_bound(g_m1_program_step, "program_step", 729); Value _t5787 = v_state_5771; Value _t5788 = v_items_5772; Value _t5789[] = {_t5787, _t5788}; k_tailcall(_t5786, _t5789, 2, NULL, NULL, 0, 729); })); }); });
    }
    _next220: ;
    k_no_match("program_loop", args, 2, 728);
    return k_nap();
}

static Value fn_m1_program_step(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_5789 = k_nap();
        Value v_items_5790 = k_nap();
        Value _t5792 = args[0];
        v_state_5789 = _t5792;
        Value _t5793 = args[1];
        v_items_5790 = _t5793;
        return ({ Value _t5794 = ({ Value _t5795 = ({ Value _t5797 = v_state_5789; Value _t5798 = k_string_n("lines", 5); k_index(_t5797, _t5798, 0, 732); }); Value _t5796 = ({ Value _t5799 = v_state_5789; Value _t5800 = k_string_n("pos", 3); k_index(_t5799, _t5800, 0, 732); }); k_index(_t5795, _t5796, 0, 732); }); Value v_ln_5800 = k_nap(); Value _t5802 = _t5794; v_ln_5800 = _t5802; ({ Value _t5803 = ({ Value _t5804 = ({ Value _t5806 = v_ln_5800; Value _t5807 = k_string_n("indent", 6); k_index(_t5806, _t5807, 0, 733); }); Value _t5805 = k_int(0LL); k_binary(KOP_EQ, _t5804, _t5805, 733); }); if (_t5803.kind != K_BOOL) k_error(733, "if condition must be true or false"); (_t5803.i ? ({ Value _t5808 = k_bound(g_m1_program_dispatch, "program_dispatch", 733); Value _t5809 = v_state_5789; Value _t5810 = v_items_5790; Value _t5811 = v_ln_5800; Value _t5812[] = {_t5809, _t5810, _t5811}; k_tailcall(_t5808, _t5812, 3, NULL, NULL, 0, 733); }) : ({ Value _t5813 = k_bound(g_m1_program_indent_error, "program_indent_error", 733); Value _t5814 = v_state_5789; Value _t5815 = v_items_5790; Value _t5816 = v_ln_5800; Value _t5817[] = {_t5814, _t5815, _t5816}; k_tailcall(_t5813, _t5817, 3, NULL, NULL, 0, 733); })); }); });
    }
    _next221: ;
    k_no_match("program_step", args, 2, 731);
    return k_nap();
}

static Value fn_m1_program_indent_error(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_5817 = k_nap();
        Value v_items_5818 = k_nap();
        Value v_ln_5819 = k_nap();
        Value _t5821 = args[0];
        v_state_5817 = _t5821;
        Value _t5822 = args[1];
        v_items_5818 = _t5822;
        Value _t5823 = args[2];
        v_ln_5819 = _t5823;
        return ({ (void)(({ Value _t5824 = k_bound(g_m1_prog_error, "prog_error", 736); Value _t5825 = v_state_5817; Value _t5826 = k_string_n("unexpected indentation", 22); Value _t5827 = ({ Value _t5828 = v_ln_5819; Value _t5829 = k_string_n("no", 2); k_index(_t5828, _t5829, 0, 736); }); Value _t5830[] = {_t5825, _t5826, _t5827}; k_apply(_t5824, _t5830, 3, NULL, NULL, 0, 736); })); Value _t5831 = v_state_5817; Value _t5832 = k_string_n("pos", 3); Value _t5833 = ({ Value _t5834 = ({ Value _t5836 = v_state_5817; Value _t5837 = k_string_n("pos", 3); k_index(_t5836, _t5837, 0, 737); }); Value _t5835 = k_int(1LL); k_binary(KOP_ADD, _t5834, _t5835, 737); }); k_mutate(_t5831, _t5832, _t5833, 737); ({ Value _t5838 = k_bound(g_m1_program_loop, "program_loop", 738); Value _t5839 = v_state_5817; Value _t5840 = v_items_5818; Value _t5841[] = {_t5839, _t5840}; k_tailcall(_t5838, _t5841, 2, NULL, NULL, 0, 738); }); });
    }
    _next222: ;
    k_no_match("program_indent_error", args, 3, 735);
    return k_nap();
}

static Value fn_m1_program_dispatch(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_5841 = k_nap();
        Value v_items_5842 = k_nap();
        Value v_ln_5843 = k_nap();
        Value _t5845 = args[0];
        v_state_5841 = _t5845;
        Value _t5846 = args[1];
        v_items_5842 = _t5846;
        Value _t5847 = args[2];
        v_ln_5843 = _t5847;
        return ({ Value _t5848 = ({ Value _t5849 = k_bound(g_m1_tokenize_line, "tokenize_line", 741); Value _t5850 = v_ln_5843; Value _t5851[] = {_t5850}; k_apply(_t5849, _t5851, 1, NULL, NULL, 0, 741); }); Value v_toks_5851 = k_nap(); Value _t5853 = _t5848; v_toks_5851 = _t5853; Value _t5854 = ({ Value _t5855 = v_toks_5851; Value _t5856 = k_int(0LL); k_index(_t5855, _t5856, 0, 742); }); Value v_first_5856 = k_nap(); Value _t5858 = _t5854; v_first_5856 = _t5858; ({ Value _t5859 = ({ Value _t5860 = ({ Value _t5862 = v_first_5856; Value _t5863 = k_string_n("value", 5); k_index(_t5862, _t5863, 0, 743); }); Value _t5861 = k_string_n("preset", 6); k_binary(KOP_EQ, _t5860, _t5861, 743); }); if (_t5859.kind != K_BOOL) k_error(743, "if condition must be true or false"); (_t5859.i ? ({ Value _t5864 = k_bound(g_m1_preset_item, "preset_item", 743); Value _t5865 = v_state_5841; Value _t5866 = v_items_5842; Value _t5867 = v_ln_5843; Value _t5868 = v_toks_5851; Value _t5869[] = {_t5865, _t5866, _t5867, _t5868}; k_tailcall(_t5864, _t5869, 4, NULL, NULL, 0, 743); }) : ({ Value _t5870 = ({ Value _t5871 = ({ Value _t5873 = v_first_5856; Value _t5874 = k_string_n("value", 5); k_index(_t5873, _t5874, 0, 743); }); Value _t5872 = k_string_n("use", 3); k_binary(KOP_EQ, _t5871, _t5872, 743); }); if (_t5870.kind != K_BOOL) k_error(743, "if condition must be true or false"); (_t5870.i ? ({ Value _t5875 = k_bound(g_m1_use_item, "use_item", 743); Value _t5876 = v_state_5841; Value _t5877 = v_items_5842; Value _t5878 = v_ln_5843; Value _t5879 = v_toks_5851; Value _t5880[] = {_t5876, _t5877, _t5878, _t5879}; k_tailcall(_t5875, _t5880, 4, NULL, NULL, 0, 743); }) : ({ Value _t5881 = ({ Value _t5882 = ({ Value _t5884 = v_first_5856; Value _t5885 = k_string_n("value", 5); k_index(_t5884, _t5885, 0, 743); }); Value _t5883 = k_string_n("test", 4); k_binary(KOP_EQ, _t5882, _t5883, 743); }); if (_t5881.kind != K_BOOL) k_error(743, "if condition must be true or false"); (_t5881.i ? ({ Value _t5886 = k_bound(g_m1_test_item, "test_item", 743); Value _t5887 = v_state_5841; Value _t5888 = v_items_5842; Value _t5889 = v_ln_5843; Value _t5890 = v_toks_5851; Value _t5891[] = {_t5887, _t5888, _t5889, _t5890}; k_tailcall(_t5886, _t5891, 4, NULL, NULL, 0, 743); }) : ({ Value _t5892 = ({ Value _t5893 = k_bound(g_m1_is_annotation, "is_annotation", 743); Value _t5894 = v_toks_5851; Value _t5895[] = {_t5894}; k_apply(_t5893, _t5895, 1, NULL, NULL, 0, 743); }); if (_t5892.kind != K_BOOL) k_error(743, "if condition must be true or false"); (_t5892.i ? ({ Value _t5896 = k_bound(g_m1_annotation_item, "annotation_item", 743); Value _t5897 = v_state_5841; Value _t5898 = v_items_5842; Value _t5899 = v_ln_5843; Value _t5900 = v_toks_5851; Value _t5901[] = {_t5897, _t5898, _t5899, _t5900}; k_tailcall(_t5896, _t5901, 4, NULL, NULL, 0, 743); }) : ({ Value _t5902 = ({ Value _t5903 = ({ Value _t5905 = ({ Value _t5907 = v_first_5856; Value _t5908 = k_string_n("kind", 4); k_index(_t5907, _t5908, 0, 743); }); Value _t5906 = k_string_n("ident", 5); k_binary(KOP_EQ, _t5905, _t5906, 743); }); int _t5904 = k_need_bool(_t5903, "and", 743); (_t5904 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t5909 = ({ Value _t5911 = ({ Value _t5913 = v_toks_5851; Value _t5914 = k_int(1LL); k_index(_t5913, _t5914, 0, 743); }); Value _t5912 = k_string_n("kind", 4); k_index(_t5911, _t5912, 0, 743); }); Value _t5910 = k_string_n("eof", 3); k_binary(KOP_EQ, _t5909, _t5910, 743); }), "and", 743))); }); if (_t5902.kind != K_BOOL) k_error(743, "if condition must be true or false"); (_t5902.i ? ({ Value _t5915 = k_bound(g_m1_group_item, "group_item", 743); Value _t5916 = v_state_5841; Value _t5917 = v_items_5842; Value _t5918 = v_ln_5843; Value _t5919 = v_first_5856; Value _t5920[] = {_t5916, _t5917, _t5918, _t5919}; k_tailcall(_t5915, _t5920, 4, NULL, NULL, 0, 743); }) : ({ Value _t5921 = k_bound(g_m1_def_or_const_item, "def_or_const_item", 743); Value _t5922 = v_state_5841; Value _t5923 = v_items_5842; Value _t5924 = v_ln_5843; Value _t5925 = v_toks_5851; Value _t5926 = v_first_5856; Value _t5927[] = {_t5922, _t5923, _t5924, _t5925, _t5926}; k_tailcall(_t5921, _t5927, 5, NULL, NULL, 0, 743); })); })); })); })); })); }); });
    }
    _next223: ;
    k_no_match("program_dispatch", args, 3, 740);
    return k_nap();
}

static Value fn_m1_tokenize_line(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_ln_5927 = k_nap();
        Value _t5929 = args[0];
        v_ln_5927 = _t5929;
        return ({ Value _t5930 = k_bound(g_m1_lex_all_at, "lex_all_at", 745); Value _t5931 = ({ Value _t5932 = v_ln_5927; Value _t5933 = k_string_n("text", 4); k_index(_t5932, _t5933, 0, 745); }); Value _t5934 = ({ Value _t5935 = v_ln_5927; Value _t5936 = k_string_n("no", 2); k_index(_t5935, _t5936, 0, 745); }); Value _t5937[] = {_t5931, _t5934}; k_tailcall(_t5930, _t5937, 2, NULL, NULL, 0, 745); });
    }
    _next224: ;
    k_no_match("tokenize_line", args, 1, 745);
    return k_nap();
}

static Value fn_m1_preset_item(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_5937 = k_nap();
        Value v_items_5938 = k_nap();
        Value v_ln_5939 = k_nap();
        Value v_toks_5940 = k_nap();
        Value _t5942 = args[0];
        v_state_5937 = _t5942;
        Value _t5943 = args[1];
        v_items_5938 = _t5943;
        Value _t5944 = args[2];
        v_ln_5939 = _t5944;
        Value _t5945 = args[3];
        v_toks_5940 = _t5945;
        return ({ (void)(({ Value _t5946 = g_b_m1_push; Value _t5947 = v_items_5938; Value _t5948 = ({ Value _t5949 = k_bound(g_m1_make_node, "make_node", 748); Value _t5950 = k_string_n("preset", 6); Value _t5951 = ({ Value _t5952 = ({ Value _t5954 = v_toks_5940; Value _t5955 = k_int(1LL); k_index(_t5954, _t5955, 0, 748); }); Value _t5953 = k_string_n("value", 5); k_index(_t5952, _t5953, 0, 748); }); Value _t5956 = ({ Value _t5957 = ({ Value _t5959 = v_toks_5940; Value _t5960 = k_int(3LL); k_index(_t5959, _t5960, 0, 748); }); Value _t5958 = k_string_n("value", 5); k_index(_t5957, _t5958, 0, 748); }); Value _t5961 = k_bound(g_m1_nap_value, "nap_value", 748); Value _t5962 = k_bound(g_m1_nap_value, "nap_value", 748); Value _t5963 = ({ Value _t5964 = v_ln_5939; Value _t5965 = k_string_n("no", 2); k_index(_t5964, _t5965, 0, 748); }); Value _t5966[] = {_t5950, _t5951, _t5956, _t5961, _t5962, _t5963}; k_apply(_t5949, _t5966, 6, NULL, NULL, 0, 748); }); Value _t5967[] = {_t5947, _t5948}; k_apply(_t5946, _t5967, 2, NULL, NULL, 0, 748); })); Value _t5968 = v_state_5937; Value _t5969 = k_string_n("pos", 3); Value _t5970 = ({ Value _t5971 = ({ Value _t5973 = v_state_5937; Value _t5974 = k_string_n("pos", 3); k_index(_t5973, _t5974, 0, 749); }); Value _t5972 = k_int(1LL); k_binary(KOP_ADD, _t5971, _t5972, 749); }); k_mutate(_t5968, _t5969, _t5970, 749); ({ Value _t5975 = k_bound(g_m1_program_loop, "program_loop", 750); Value _t5976 = v_state_5937; Value _t5977 = v_items_5938; Value _t5978[] = {_t5976, _t5977}; k_tailcall(_t5975, _t5978, 2, NULL, NULL, 0, 750); }); });
    }
    _next225: ;
    k_no_match("preset_item", args, 4, 747);
    return k_nap();
}

static Value fn_lambda_14(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_5992 = k_nap();
        Value _t5994 = args[0];
        v_part_5992 = _t5994;
        return ({ Value _t5995 = v_part_5992; Value _t5996 = k_string_n("value", 5); k_index(_t5995, _t5996, 0, 753); });
    }
    _next227: ;
    k_no_match("<lambda>", args, 1, 753);
    return k_nap();
}

static Value fn_m1_use_item(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_5978 = k_nap();
        Value v_items_5979 = k_nap();
        Value v_ln_5980 = k_nap();
        Value v_toks_5981 = k_nap();
        Value _t5983 = args[0];
        v_state_5978 = _t5983;
        Value _t5984 = args[1];
        v_items_5979 = _t5984;
        Value _t5985 = args[2];
        v_ln_5980 = _t5985;
        Value _t5986 = args[3];
        v_toks_5981 = _t5986;
        return ({ Value _t5987 = ({ Value _t5988 = g_b_m1_join; Value _t5989 = k_string_n("", 0); Value _t5990 = ({ Value _t5991 = k_bound(g_m0_map, "map", 753); Value _t5992 = k_make_func(fn_lambda_14, k_capture(0), 0, "<lambda>", 1, fn_lambda_14_params, NULL, NULL, NULL, 0, NULL, 0); Value _t5997 = ({ Value _t5998 = ({ Value _t6000 = v_toks_5981; Value _t6001 = k_int(1LL); k_index(_t6000, _t6001, 0, 753); }); Value _t5999 = k_string_n("value", 5); k_index(_t5998, _t5999, 0, 753); }); Value _t6002[] = {_t5992, _t5997}; k_apply(_t5991, _t6002, 2, NULL, NULL, 0, 753); }); Value _t6003[] = {_t5989, _t5990}; k_apply(_t5988, _t6003, 2, NULL, NULL, 0, 753); }); Value v_path_6003 = k_nap(); Value _t6005 = _t5987; v_path_6003 = _t6005; (void)(({ Value _t6006 = g_b_m1_push; Value _t6007 = v_items_5979; Value _t6008 = ({ Value _t6009 = k_bound(g_m1_make_node, "make_node", 754); Value _t6010 = k_string_n("use", 3); Value _t6011 = v_path_6003; Value _t6012 = k_bound(g_m1_nap_value, "nap_value", 754); Value _t6013 = k_bound(g_m1_nap_value, "nap_value", 754); Value _t6014 = k_bound(g_m1_nap_value, "nap_value", 754); Value _t6015 = ({ Value _t6016 = v_ln_5980; Value _t6017 = k_string_n("no", 2); k_index(_t6016, _t6017, 0, 754); }); Value _t6018[] = {_t6010, _t6011, _t6012, _t6013, _t6014, _t6015}; k_apply(_t6009, _t6018, 6, NULL, NULL, 0, 754); }); Value _t6019[] = {_t6007, _t6008}; k_apply(_t6006, _t6019, 2, NULL, NULL, 0, 754); })); Value _t6020 = v_state_5978; Value _t6021 = k_string_n("pos", 3); Value _t6022 = ({ Value _t6023 = ({ Value _t6025 = v_state_5978; Value _t6026 = k_string_n("pos", 3); k_index(_t6025, _t6026, 0, 755); }); Value _t6024 = k_int(1LL); k_binary(KOP_ADD, _t6023, _t6024, 755); }); k_mutate(_t6020, _t6021, _t6022, 755); ({ Value _t6027 = k_bound(g_m1_program_loop, "program_loop", 756); Value _t6028 = v_state_5978; Value _t6029 = v_items_5979; Value _t6030[] = {_t6028, _t6029}; k_tailcall(_t6027, _t6030, 2, NULL, NULL, 0, 756); }); });
    }
    _next226: ;
    k_no_match("use_item", args, 4, 752);
    return k_nap();
}

static Value fn_lambda_15(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_6051 = k_nap();
        Value _t6053 = args[0];
        v_part_6051 = _t6053;
        return ({ Value _t6054 = v_part_6051; Value _t6055 = k_string_n("value", 5); k_index(_t6054, _t6055, 0, 760); });
    }
    _next229: ;
    k_no_match("<lambda>", args, 1, 760);
    return k_nap();
}

static Value fn_m1_test_item(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6030 = k_nap();
        Value v_items_6031 = k_nap();
        Value v_ln_6032 = k_nap();
        Value v_toks_6033 = k_nap();
        Value _t6035 = args[0];
        v_state_6030 = _t6035;
        Value _t6036 = args[1];
        v_items_6031 = _t6036;
        Value _t6037 = args[2];
        v_ln_6032 = _t6037;
        Value _t6038 = args[3];
        v_toks_6033 = _t6038;
        return ({ Value _t6039 = ({ Value _t6040 = k_bound(g_m1_find_top, "find_top", 759); Value _t6041 = v_toks_6033; Value _t6042 = k_string_n("~>", 2); Value _t6043[] = {_t6041, _t6042}; k_apply(_t6040, _t6043, 2, NULL, NULL, 0, 759); }); Value v_arrow_6043 = k_nap(); Value _t6045 = _t6039; v_arrow_6043 = _t6045; Value _t6046 = ({ Value _t6047 = g_b_m1_join; Value _t6048 = k_string_n("", 0); Value _t6049 = ({ Value _t6050 = k_bound(g_m0_map, "map", 760); Value _t6051 = k_make_func(fn_lambda_15, k_capture(0), 0, "<lambda>", 1, fn_lambda_15_params, NULL, NULL, NULL, 0, NULL, 0); Value _t6056 = ({ Value _t6057 = ({ Value _t6059 = v_toks_6033; Value _t6060 = k_int(1LL); k_index(_t6059, _t6060, 0, 760); }); Value _t6058 = k_string_n("value", 5); k_index(_t6057, _t6058, 0, 760); }); Value _t6061[] = {_t6051, _t6056}; k_apply(_t6050, _t6061, 2, NULL, NULL, 0, 760); }); Value _t6062[] = {_t6048, _t6049}; k_apply(_t6047, _t6062, 2, NULL, NULL, 0, 760); }); Value v_name_6062 = k_nap(); Value _t6064 = _t6046; v_name_6062 = _t6064; Value _t6065 = ({ Value _t6066 = k_bound(g_m1_unwrap, "unwrap", 761); Value _t6067 = v_state_6030; Value _t6068 = ({ Value _t6069 = k_bound(g_m1_parse_expr_toks, "parse_expr_toks", 761); Value _t6070 = ({ Value _t6071 = g_b_m1_slice; Value _t6072 = v_toks_6033; Value _t6073 = ({ Value _t6074 = v_arrow_6043; Value _t6075 = k_int(1LL); k_binary(KOP_ADD, _t6074, _t6075, 761); }); Value _t6076 = ({ Value _t6077 = g_b_m1_len; Value _t6078 = v_toks_6033; Value _t6079[] = {_t6078}; k_apply(_t6077, _t6079, 1, NULL, NULL, 0, 761); }); Value _t6080[] = {_t6072, _t6073, _t6076}; k_apply(_t6071, _t6080, 3, NULL, NULL, 0, 761); }); Value _t6081 = ({ Value _t6082 = v_ln_6032; Value _t6083 = k_string_n("no", 2); k_index(_t6082, _t6083, 0, 761); }); Value _t6084[] = {_t6070, _t6081}; k_apply(_t6069, _t6084, 2, NULL, NULL, 0, 761); }); Value _t6085 = ({ Value _t6086 = v_ln_6032; Value _t6087 = k_string_n("no", 2); k_index(_t6086, _t6087, 0, 761); }); Value _t6088[] = {_t6067, _t6068, _t6085}; k_apply(_t6066, _t6088, 3, NULL, NULL, 0, 761); }); Value v_expr_6088 = k_nap(); Value _t6090 = _t6065; v_expr_6088 = _t6090; (void)(({ Value _t6091 = g_b_m1_push; Value _t6092 = v_items_6031; Value _t6093 = ({ Value _t6094 = k_bound(g_m1_make_node, "make_node", 762); Value _t6095 = k_string_n("test", 4); Value _t6096 = v_name_6062; Value _t6097 = v_expr_6088; Value _t6098 = k_bound(g_m1_nap_value, "nap_value", 762); Value _t6099 = k_bound(g_m1_nap_value, "nap_value", 762); Value _t6100 = ({ Value _t6101 = v_ln_6032; Value _t6102 = k_string_n("no", 2); k_index(_t6101, _t6102, 0, 762); }); Value _t6103[] = {_t6095, _t6096, _t6097, _t6098, _t6099, _t6100}; k_apply(_t6094, _t6103, 6, NULL, NULL, 0, 762); }); Value _t6104[] = {_t6092, _t6093}; k_apply(_t6091, _t6104, 2, NULL, NULL, 0, 762); })); Value _t6105 = v_state_6030; Value _t6106 = k_string_n("pos", 3); Value _t6107 = ({ Value _t6108 = ({ Value _t6110 = v_state_6030; Value _t6111 = k_string_n("pos", 3); k_index(_t6110, _t6111, 0, 763); }); Value _t6109 = k_int(1LL); k_binary(KOP_ADD, _t6108, _t6109, 763); }); k_mutate(_t6105, _t6106, _t6107, 763); ({ Value _t6112 = k_bound(g_m1_program_loop, "program_loop", 764); Value _t6113 = v_state_6030; Value _t6114 = v_items_6031; Value _t6115[] = {_t6113, _t6114}; k_tailcall(_t6112, _t6115, 2, NULL, NULL, 0, 764); }); });
    }
    _next228: ;
    k_no_match("test_item", args, 4, 758);
    return k_nap();
}

static Value fn_m1_is_annotation(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_toks_6115 = k_nap();
        Value _t6117 = args[0];
        v_toks_6115 = _t6117;
        return ({  ({ Value _t6118 = ({ Value _t6120 = ({ Value _t6122 = ({ Value _t6124 = ({ Value _t6126 = g_b_m1_len; Value _t6127 = v_toks_6115; Value _t6128[] = {_t6127}; k_apply(_t6126, _t6128, 1, NULL, NULL, 0, 767); }); Value _t6125 = k_int(2LL); k_binary(KOP_GT, _t6124, _t6125, 767); }); int _t6123 = k_need_bool(_t6122, "and", 767); (_t6123 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t6129 = ({ Value _t6131 = ({ Value _t6133 = v_toks_6115; Value _t6134 = k_int(0LL); k_index(_t6133, _t6134, 0, 767); }); Value _t6132 = k_string_n("kind", 4); k_index(_t6131, _t6132, 0, 767); }); Value _t6130 = k_string_n("ident", 5); k_binary(KOP_EQ, _t6129, _t6130, 767); }), "and", 767))); }); int _t6121 = k_need_bool(_t6120, "and", 767); (_t6121 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t6135 = ({ Value _t6137 = ({ Value _t6139 = v_toks_6115; Value _t6140 = k_int(1LL); k_index(_t6139, _t6140, 0, 767); }); Value _t6138 = k_string_n("kind", 4); k_index(_t6137, _t6138, 0, 767); }); Value _t6136 = k_string_n("sym", 3); k_binary(KOP_EQ, _t6135, _t6136, 767); }), "and", 767))); }); int _t6119 = k_need_bool(_t6118, "and", 767); (_t6119 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t6141 = ({ Value _t6143 = ({ Value _t6145 = v_toks_6115; Value _t6146 = k_int(1LL); k_index(_t6145, _t6146, 0, 767); }); Value _t6144 = k_string_n("value", 5); k_index(_t6143, _t6144, 0, 767); }); Value _t6142 = k_string_n(":", 1); k_binary(KOP_EQ, _t6141, _t6142, 767); }), "and", 767))); }); });
    }
    _next230: ;
    k_no_match("is_annotation", args, 1, 766);
    return k_nap();
}

static Value fn_lambda_16(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_t_6164 = k_nap();
        Value _t6166 = args[0];
        v_t_6164 = _t6166;
        return ({ Value _t6167 = v_t_6164; Value _t6168 = k_string_n("value", 5); k_index(_t6167, _t6168, 0, 771); });
    }
    _next232: ;
    k_no_match("<lambda>", args, 1, 771);
    return k_nap();
}

static Value fn_lambda_17(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_t_6171 = k_nap();
        Value _t6173 = args[0];
        v_t_6171 = _t6173;
        return ({ Value _t6174 = ({ Value _t6176 = v_t_6171; Value _t6177 = k_string_n("kind", 4); k_index(_t6176, _t6177, 0, 771); }); Value _t6175 = k_string_n("ident", 5); k_binary(KOP_EQ, _t6174, _t6175, 771); });
    }
    _next233: ;
    k_no_match("<lambda>", args, 1, 771);
    return k_nap();
}

static Value fn_lambda_18(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_t_6190 = k_nap();
        Value _t6192 = args[0];
        v_t_6190 = _t6192;
        return ({ Value _t6193 = v_t_6190; Value _t6194 = k_string_n("value", 5); k_index(_t6193, _t6194, 0, 772); });
    }
    _next234: ;
    k_no_match("<lambda>", args, 1, 772);
    return k_nap();
}

static Value fn_lambda_19(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_t_6197 = k_nap();
        Value _t6199 = args[0];
        v_t_6197 = _t6199;
        return ({ Value _t6200 = ({ Value _t6202 = v_t_6197; Value _t6203 = k_string_n("kind", 4); k_index(_t6202, _t6203, 0, 772); }); Value _t6201 = k_string_n("ident", 5); k_binary(KOP_EQ, _t6200, _t6201, 772); });
    }
    _next235: ;
    k_no_match("<lambda>", args, 1, 772);
    return k_nap();
}

static Value fn_m1_annotation_item(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6146 = k_nap();
        Value v_items_6147 = k_nap();
        Value v_ln_6148 = k_nap();
        Value v_toks_6149 = k_nap();
        Value _t6151 = args[0];
        v_state_6146 = _t6151;
        Value _t6152 = args[1];
        v_items_6147 = _t6152;
        Value _t6153 = args[2];
        v_ln_6148 = _t6153;
        Value _t6154 = args[3];
        v_toks_6149 = _t6154;
        return ({ Value _t6155 = ({ Value _t6156 = k_bound(g_m1_find_top, "find_top", 770); Value _t6157 = v_toks_6149; Value _t6158 = k_string_n("~>", 2); Value _t6159[] = {_t6157, _t6158}; k_apply(_t6156, _t6159, 2, NULL, NULL, 0, 770); }); Value v_arrow_6159 = k_nap(); Value _t6161 = _t6155; v_arrow_6159 = _t6161; Value _t6162 = ({ Value _t6163 = k_bound(g_m0_map, "map", 771); Value _t6164 = k_make_func(fn_lambda_16, k_capture(0), 0, "<lambda>", 1, fn_lambda_16_params, NULL, NULL, NULL, 0, NULL, 0); Value _t6169 = ({ Value _t6170 = k_bound(g_m0_filter, "filter", 771); Value _t6171 = k_make_func(fn_lambda_17, k_capture(0), 0, "<lambda>", 1, fn_lambda_17_params, NULL, NULL, NULL, 0, NULL, 0); Value _t6178 = ({ Value _t6179 = g_b_m1_slice; Value _t6180 = v_toks_6149; Value _t6181 = k_int(2LL); Value _t6182 = v_arrow_6159; Value _t6183[] = {_t6180, _t6181, _t6182}; k_apply(_t6179, _t6183, 3, NULL, NULL, 0, 771); }); Value _t6184[] = {_t6171, _t6178}; k_apply(_t6170, _t6184, 2, NULL, NULL, 0, 771); }); Value _t6185[] = {_t6164, _t6169}; k_apply(_t6163, _t6185, 2, NULL, NULL, 0, 771); }); Value v_arg_types_6185 = k_nap(); Value _t6187 = _t6162; v_arg_types_6185 = _t6187; Value _t6188 = ({ Value _t6189 = k_bound(g_m0_map, "map", 772); Value _t6190 = k_make_func(fn_lambda_18, k_capture(0), 0, "<lambda>", 1, fn_lambda_18_params, NULL, NULL, NULL, 0, NULL, 0); Value _t6195 = ({ Value _t6196 = k_bound(g_m0_filter, "filter", 772); Value _t6197 = k_make_func(fn_lambda_19, k_capture(0), 0, "<lambda>", 1, fn_lambda_19_params, NULL, NULL, NULL, 0, NULL, 0); Value _t6204 = ({ Value _t6205 = g_b_m1_slice; Value _t6206 = v_toks_6149; Value _t6207 = ({ Value _t6208 = v_arrow_6159; Value _t6209 = k_int(1LL); k_binary(KOP_ADD, _t6208, _t6209, 772); }); Value _t6210 = ({ Value _t6211 = g_b_m1_len; Value _t6212 = v_toks_6149; Value _t6213[] = {_t6212}; k_apply(_t6211, _t6213, 1, NULL, NULL, 0, 772); }); Value _t6214[] = {_t6206, _t6207, _t6210}; k_apply(_t6205, _t6214, 3, NULL, NULL, 0, 772); }); Value _t6215[] = {_t6197, _t6204}; k_apply(_t6196, _t6215, 2, NULL, NULL, 0, 772); }); Value _t6216[] = {_t6190, _t6195}; k_apply(_t6189, _t6216, 2, NULL, NULL, 0, 772); }); Value v_ret_types_6216 = k_nap(); Value _t6218 = _t6188; v_ret_types_6216 = _t6218; Value _t6219 = ({ Value _t6220 = ({ Value _t6222 = ({ Value _t6224 = ({ Value _t6225 = ({ Value _t6227 = v_toks_6149; Value _t6228 = k_int(0LL); k_index(_t6227, _t6228, 0, 773); }); Value _t6226 = k_string_n("value", 5); k_index(_t6225, _t6226, 0, 773); }); Value _t6229[] = {_t6224}; k_list_from(_t6229, 1); }); Value _t6223 = ({ Value _t6230 = v_arg_types_6185; Value _t6231[] = {_t6230}; k_list_from(_t6231, 1); }); k_binary(KOP_CONCAT, _t6222, _t6223, 773); }); Value _t6221 = ({ Value _t6232 = ({ Value _t6233 = ({ Value _t6234 = v_ret_types_6216; Value _t6235 = ({ Value _t6236[] = {k_nap()}; k_list_from(_t6236, 0); }); k_binary(KOP_EQ, _t6234, _t6235, 773); }); if (_t6233.kind != K_BOOL) k_error(773, "if condition must be true or false"); (_t6233.i ? k_string_n("any", 3) : ({ Value _t6237 = v_ret_types_6216; Value _t6238 = k_int(0LL); k_index(_t6237, _t6238, 0, 773); })); }); Value _t6239[] = {_t6232}; k_list_from(_t6239, 1); }); k_binary(KOP_CONCAT, _t6220, _t6221, 773); }); Value v_ann_6239 = k_nap(); Value _t6241 = _t6219; v_ann_6239 = _t6241; Value _t6242 = v_state_6146; Value _t6243 = k_string_n("pos", 3); Value _t6244 = ({ Value _t6245 = ({ Value _t6247 = v_state_6146; Value _t6248 = k_string_n("pos", 3); k_index(_t6247, _t6248, 0, 774); }); Value _t6246 = k_int(1LL); k_binary(KOP_ADD, _t6245, _t6246, 774); }); k_mutate(_t6242, _t6243, _t6244, 774); ({ Value _t6249 = ({ Value _t6250 = ({ Value _t6252 = ({ Value _t6254 = v_state_6146; Value _t6255 = k_string_n("pos", 3); k_index(_t6254, _t6255, 0, 775); }); Value _t6253 = ({ Value _t6256 = g_b_m1_len; Value _t6257 = ({ Value _t6258 = v_state_6146; Value _t6259 = k_string_n("lines", 5); k_index(_t6258, _t6259, 0, 775); }); Value _t6260[] = {_t6257}; k_apply(_t6256, _t6260, 1, NULL, NULL, 0, 775); }); k_binary(KOP_LT, _t6252, _t6253, 775); }); int _t6251 = k_need_bool(_t6250, "and", 775); (_t6251 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t6261 = ({ Value _t6263 = ({ Value _t6265 = ({ Value _t6267 = v_state_6146; Value _t6268 = k_string_n("lines", 5); k_index(_t6267, _t6268, 0, 775); }); Value _t6266 = ({ Value _t6269 = v_state_6146; Value _t6270 = k_string_n("pos", 3); k_index(_t6269, _t6270, 0, 775); }); k_index(_t6265, _t6266, 0, 775); }); Value _t6264 = k_string_n("indent", 6); k_index(_t6263, _t6264, 0, 775); }); Value _t6262 = k_int(0LL); k_binary(KOP_GT, _t6261, _t6262, 775); }), "and", 775))); }); if (_t6249.kind != K_BOOL) k_error(775, "if condition must be true or false"); (_t6249.i ? ({ Value _t6271 = k_bound(g_m1_annotated_group, "annotated_group", 775); Value _t6272 = v_state_6146; Value _t6273 = v_items_6147; Value _t6274 = v_ln_6148; Value _t6275 = v_ann_6239; Value _t6276[] = {_t6272, _t6273, _t6274, _t6275}; k_tailcall(_t6271, _t6276, 4, NULL, NULL, 0, 775); }) : ({ Value _t6277 = k_bound(g_m1_pending_annotation, "pending_annotation", 775); Value _t6278 = v_state_6146; Value _t6279 = v_items_6147; Value _t6280 = v_ann_6239; Value _t6281[] = {_t6278, _t6279, _t6280}; k_tailcall(_t6277, _t6281, 3, NULL, NULL, 0, 775); })); }); });
    }
    _next231: ;
    k_no_match("annotation_item", args, 4, 769);
    return k_nap();
}

static Value fn_m1_pending_annotation(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6281 = k_nap();
        Value v_items_6282 = k_nap();
        Value v_ann_6283 = k_nap();
        Value _t6285 = args[0];
        v_state_6281 = _t6285;
        Value _t6286 = args[1];
        v_items_6282 = _t6286;
        Value _t6287 = args[2];
        v_ann_6283 = _t6287;
        return ({ Value _t6288 = v_state_6281; Value _t6289 = k_string_n("pending", 7); Value _t6290 = v_ann_6283; k_mutate(_t6288, _t6289, _t6290, 778); ({ Value _t6291 = k_bound(g_m1_program_loop, "program_loop", 779); Value _t6292 = v_state_6281; Value _t6293 = v_items_6282; Value _t6294[] = {_t6292, _t6293}; k_tailcall(_t6291, _t6294, 2, NULL, NULL, 0, 779); }); });
    }
    _next236: ;
    k_no_match("pending_annotation", args, 3, 777);
    return k_nap();
}

static Value fn_m1_annotated_group(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6294 = k_nap();
        Value v_items_6295 = k_nap();
        Value v_ln_6296 = k_nap();
        Value v_ann_6297 = k_nap();
        Value _t6299 = args[0];
        v_state_6294 = _t6299;
        Value _t6300 = args[1];
        v_items_6295 = _t6300;
        Value _t6301 = args[2];
        v_ln_6296 = _t6301;
        Value _t6302 = args[3];
        v_ann_6297 = _t6302;
        return ({ Value _t6303 = ({ Value _t6304 = k_bound(g_m1_parse_rules, "parse_rules", 782); Value _t6305 = v_state_6294; Value _t6306[] = {_t6305}; k_apply(_t6304, _t6306, 1, NULL, NULL, 0, 782); }); Value v_rules_6306 = k_nap(); Value _t6308 = _t6303; v_rules_6306 = _t6308; (void)(({ Value _t6309 = g_b_m1_push; Value _t6310 = v_items_6295; Value _t6311 = ({ Value _t6312 = k_bound(g_m1_make_node, "make_node", 783); Value _t6313 = k_string_n("def", 3); Value _t6314 = ({ Value _t6315 = v_ann_6297; Value _t6316 = k_int(0LL); k_index(_t6315, _t6316, 0, 783); }); Value _t6317 = v_rules_6306; Value _t6318 = v_ann_6297; Value _t6319 = k_bound(g_m1_nap_value, "nap_value", 783); Value _t6320 = ({ Value _t6321 = v_ln_6296; Value _t6322 = k_string_n("no", 2); k_index(_t6321, _t6322, 0, 783); }); Value _t6323[] = {_t6313, _t6314, _t6317, _t6318, _t6319, _t6320}; k_apply(_t6312, _t6323, 6, NULL, NULL, 0, 783); }); Value _t6324[] = {_t6310, _t6311}; k_apply(_t6309, _t6324, 2, NULL, NULL, 0, 783); })); ({ Value _t6325 = k_bound(g_m1_program_loop, "program_loop", 784); Value _t6326 = v_state_6294; Value _t6327 = v_items_6295; Value _t6328[] = {_t6326, _t6327}; k_tailcall(_t6325, _t6328, 2, NULL, NULL, 0, 784); }); });
    }
    _next237: ;
    k_no_match("annotated_group", args, 4, 781);
    return k_nap();
}

static Value fn_m1_group_item(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6328 = k_nap();
        Value v_items_6329 = k_nap();
        Value v_ln_6330 = k_nap();
        Value v_first_6331 = k_nap();
        Value _t6333 = args[0];
        v_state_6328 = _t6333;
        Value _t6334 = args[1];
        v_items_6329 = _t6334;
        Value _t6335 = args[2];
        v_ln_6330 = _t6335;
        Value _t6336 = args[3];
        v_first_6331 = _t6336;
        return ({ Value _t6337 = v_state_6328; Value _t6338 = k_string_n("pos", 3); Value _t6339 = ({ Value _t6340 = ({ Value _t6342 = v_state_6328; Value _t6343 = k_string_n("pos", 3); k_index(_t6342, _t6343, 0, 787); }); Value _t6341 = k_int(1LL); k_binary(KOP_ADD, _t6340, _t6341, 787); }); k_mutate(_t6337, _t6338, _t6339, 787); Value _t6344 = ({ Value _t6345 = k_bound(g_m1_parse_rules, "parse_rules", 788); Value _t6346 = v_state_6328; Value _t6347[] = {_t6346}; k_apply(_t6345, _t6347, 1, NULL, NULL, 0, 788); }); Value v_rules_6347 = k_nap(); Value _t6349 = _t6344; v_rules_6347 = _t6349; Value _t6350 = ({ Value _t6351 = k_bound(g_m1_take_pending, "take_pending", 789); Value _t6352 = v_state_6328; Value _t6353 = ({ Value _t6354 = v_first_6331; Value _t6355 = k_string_n("value", 5); k_index(_t6354, _t6355, 0, 789); }); Value _t6356[] = {_t6352, _t6353}; k_apply(_t6351, _t6356, 2, NULL, NULL, 0, 789); }); Value v_ann_6356 = k_nap(); Value _t6358 = _t6350; v_ann_6356 = _t6358; (void)(({ Value _t6359 = g_b_m1_push; Value _t6360 = v_items_6329; Value _t6361 = ({ Value _t6362 = k_bound(g_m1_make_node, "make_node", 790); Value _t6363 = k_string_n("def", 3); Value _t6364 = ({ Value _t6365 = v_first_6331; Value _t6366 = k_string_n("value", 5); k_index(_t6365, _t6366, 0, 790); }); Value _t6367 = v_rules_6347; Value _t6368 = v_ann_6356; Value _t6369 = k_bound(g_m1_nap_value, "nap_value", 790); Value _t6370 = ({ Value _t6371 = v_ln_6330; Value _t6372 = k_string_n("no", 2); k_index(_t6371, _t6372, 0, 790); }); Value _t6373[] = {_t6363, _t6364, _t6367, _t6368, _t6369, _t6370}; k_apply(_t6362, _t6373, 6, NULL, NULL, 0, 790); }); Value _t6374[] = {_t6360, _t6361}; k_apply(_t6359, _t6374, 2, NULL, NULL, 0, 790); })); ({ Value _t6375 = k_bound(g_m1_program_loop, "program_loop", 791); Value _t6376 = v_state_6328; Value _t6377 = v_items_6329; Value _t6378[] = {_t6376, _t6377}; k_tailcall(_t6375, _t6378, 2, NULL, NULL, 0, 791); }); });
    }
    _next238: ;
    k_no_match("group_item", args, 4, 786);
    return k_nap();
}

static Value fn_m1_take_pending(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6378 = k_nap();
        Value v_name_6379 = k_nap();
        Value _t6381 = args[0];
        v_state_6378 = _t6381;
        Value _t6382 = args[1];
        v_name_6379 = _t6382;
        return ({ Value _t6383 = ({ Value _t6384 = v_state_6378; Value _t6385 = k_string_n("pending", 7); k_index(_t6384, _t6385, 0, 794); }); Value v_ann_6385 = k_nap(); Value _t6387 = _t6383; v_ann_6385 = _t6387; Value _t6388 = v_state_6378; Value _t6389 = k_string_n("pending", 7); Value _t6390 = k_bound(g_m1_nap_value, "nap_value", 795); k_mutate(_t6388, _t6389, _t6390, 795); ({ Value _t6391 = ({ Value _t6392 = ({ Value _t6394 = k_bound(g_m1_is_nap, "is_nap", 796); Value _t6395 = v_ann_6385; Value _t6396[] = {_t6395}; k_apply(_t6394, _t6396, 1, NULL, NULL, 0, 796); }); int _t6393 = k_need_bool(_t6392, "or", 796); (_t6393 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t6397 = ({ Value _t6398 = ({ Value _t6400 = v_ann_6385; Value _t6401 = k_int(0LL); k_index(_t6400, _t6401, 0, 796); }); Value _t6399 = v_name_6379; k_binary(KOP_EQ, _t6398, _t6399, 796); }); k_bool(!k_need_bool(_t6397, "not", 796)); }), "or", 796))); }); if (_t6391.kind != K_BOOL) k_error(796, "if condition must be true or false"); (_t6391.i ? k_bound(g_m1_nap_value, "nap_value", 796) : v_ann_6385); }); });
    }
    _next239: ;
    k_no_match("take_pending", args, 2, 793);
    return k_nap();
}

static Value fn_m1_parse_rules(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6401 = k_nap();
        Value _t6403 = args[0];
        v_state_6401 = _t6403;
        return ({ Value _t6404 = ({ Value _t6405[] = {k_nap()}; k_list_from(_t6405, 0); }); Value v_rules_6405 = k_nap(); Value _t6407 = _t6404; v_rules_6405 = _t6407; (void)(({ Value _t6408 = k_bound(g_m1_rules_loop, "rules_loop", 800); Value _t6409 = v_state_6401; Value _t6410 = v_rules_6405; Value _t6411[] = {_t6409, _t6410}; k_apply(_t6408, _t6411, 2, NULL, NULL, 0, 800); })); v_rules_6405; });
    }
    _next240: ;
    k_no_match("parse_rules", args, 1, 798);
    return k_nap();
}

static Value fn_m1_rules_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6411 = k_nap();
        Value v_rules_6412 = k_nap();
        Value _t6414 = args[0];
        v_state_6411 = _t6414;
        Value _t6415 = args[1];
        v_rules_6412 = _t6415;
        return ({  ({ Value _t6416 = ({ Value _t6417 = ({ Value _t6419 = ({ Value _t6421 = v_state_6411; Value _t6422 = k_string_n("pos", 3); k_index(_t6421, _t6422, 0, 804); }); Value _t6420 = ({ Value _t6423 = g_b_m1_len; Value _t6424 = ({ Value _t6425 = v_state_6411; Value _t6426 = k_string_n("lines", 5); k_index(_t6425, _t6426, 0, 804); }); Value _t6427[] = {_t6424}; k_apply(_t6423, _t6427, 1, NULL, NULL, 0, 804); }); k_binary(KOP_LT, _t6419, _t6420, 804); }); int _t6418 = k_need_bool(_t6417, "and", 804); (_t6418 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t6428 = ({ Value _t6430 = ({ Value _t6432 = ({ Value _t6434 = v_state_6411; Value _t6435 = k_string_n("lines", 5); k_index(_t6434, _t6435, 0, 804); }); Value _t6433 = ({ Value _t6436 = v_state_6411; Value _t6437 = k_string_n("pos", 3); k_index(_t6436, _t6437, 0, 804); }); k_index(_t6432, _t6433, 0, 804); }); Value _t6431 = k_string_n("indent", 6); k_index(_t6430, _t6431, 0, 804); }); Value _t6429 = k_int(0LL); k_binary(KOP_GT, _t6428, _t6429, 804); }), "and", 804))); }); if (_t6416.kind != K_BOOL) k_error(804, "if condition must be true or false"); (_t6416.i ? ({ Value _t6438 = k_bound(g_m1_rules_more, "rules_more", 804); Value _t6439 = v_state_6411; Value _t6440 = v_rules_6412; Value _t6441[] = {_t6439, _t6440}; k_tailcall(_t6438, _t6441, 2, NULL, NULL, 0, 804); }) : v_rules_6412); }); });
    }
    _next241: ;
    k_no_match("rules_loop", args, 2, 803);
    return k_nap();
}

static Value fn_m1_rules_more(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6441 = k_nap();
        Value v_rules_6442 = k_nap();
        Value _t6444 = args[0];
        v_state_6441 = _t6444;
        Value _t6445 = args[1];
        v_rules_6442 = _t6445;
        return ({ Value _t6446 = ({ Value _t6447 = ({ Value _t6449 = v_state_6441; Value _t6450 = k_string_n("lines", 5); k_index(_t6449, _t6450, 0, 807); }); Value _t6448 = ({ Value _t6451 = v_state_6441; Value _t6452 = k_string_n("pos", 3); k_index(_t6451, _t6452, 0, 807); }); k_index(_t6447, _t6448, 0, 807); }); Value v_ln_6452 = k_nap(); Value _t6454 = _t6446; v_ln_6452 = _t6454; Value _t6455 = v_state_6441; Value _t6456 = k_string_n("pos", 3); Value _t6457 = ({ Value _t6458 = ({ Value _t6460 = v_state_6441; Value _t6461 = k_string_n("pos", 3); k_index(_t6460, _t6461, 0, 808); }); Value _t6459 = k_int(1LL); k_binary(KOP_ADD, _t6458, _t6459, 808); }); k_mutate(_t6455, _t6456, _t6457, 808); (void)(({ Value _t6462 = g_b_m1_push; Value _t6463 = v_rules_6442; Value _t6464 = ({ Value _t6465 = k_bound(g_m1_parse_rule, "parse_rule", 809); Value _t6466 = v_state_6441; Value _t6467 = v_ln_6452; Value _t6468[] = {_t6466, _t6467}; k_apply(_t6465, _t6468, 2, NULL, NULL, 0, 809); }); Value _t6469[] = {_t6463, _t6464}; k_apply(_t6462, _t6469, 2, NULL, NULL, 0, 809); })); ({ Value _t6470 = k_bound(g_m1_rules_loop, "rules_loop", 810); Value _t6471 = v_state_6441; Value _t6472 = v_rules_6442; Value _t6473[] = {_t6471, _t6472}; k_tailcall(_t6470, _t6473, 2, NULL, NULL, 0, 810); }); });
    }
    _next242: ;
    k_no_match("rules_more", args, 2, 806);
    return k_nap();
}

static Value fn_m1_parse_rule(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6473 = k_nap();
        Value v_ln_6474 = k_nap();
        Value _t6476 = args[0];
        v_state_6473 = _t6476;
        Value _t6477 = args[1];
        v_ln_6474 = _t6477;
        return ({ Value _t6478 = ({ Value _t6479 = k_bound(g_m1_tokenize_line, "tokenize_line", 813); Value _t6480 = v_ln_6474; Value _t6481[] = {_t6480}; k_apply(_t6479, _t6481, 1, NULL, NULL, 0, 813); }); Value v_toks_6481 = k_nap(); Value _t6483 = _t6478; v_toks_6481 = _t6483; Value _t6484 = ({ Value _t6485 = k_bound(g_m1_find_top, "find_top", 814); Value _t6486 = v_toks_6481; Value _t6487 = k_string_n("~>", 2); Value _t6488[] = {_t6486, _t6487}; k_apply(_t6485, _t6488, 2, NULL, NULL, 0, 814); }); Value v_arrow_6488 = k_nap(); Value _t6490 = _t6484; v_arrow_6488 = _t6490; Value _t6491 = ({ Value _t6492 = g_b_m1_slice; Value _t6493 = v_toks_6481; Value _t6494 = k_int(0LL); Value _t6495 = v_arrow_6488; Value _t6496[] = {_t6493, _t6494, _t6495}; k_apply(_t6492, _t6496, 3, NULL, NULL, 0, 815); }); Value v_left_6496 = k_nap(); Value _t6498 = _t6491; v_left_6496 = _t6498; Value _t6499 = ({ Value _t6500 = g_b_m1_slice; Value _t6501 = v_toks_6481; Value _t6502 = ({ Value _t6503 = v_arrow_6488; Value _t6504 = k_int(1LL); k_binary(KOP_ADD, _t6503, _t6504, 816); }); Value _t6505 = ({ Value _t6506 = g_b_m1_len; Value _t6507 = v_toks_6481; Value _t6508[] = {_t6507}; k_apply(_t6506, _t6508, 1, NULL, NULL, 0, 816); }); Value _t6509[] = {_t6501, _t6502, _t6505}; k_apply(_t6500, _t6509, 3, NULL, NULL, 0, 816); }); Value v_right_6509 = k_nap(); Value _t6511 = _t6499; v_right_6509 = _t6511; Value _t6512 = ({ Value _t6513 = k_bound(g_m1_find_top, "find_top", 817); Value _t6514 = v_left_6496; Value _t6515 = k_string_n("|", 1); Value _t6516[] = {_t6514, _t6515}; k_apply(_t6513, _t6516, 2, NULL, NULL, 0, 817); }); Value v_bar_6516 = k_nap(); Value _t6518 = _t6512; v_bar_6516 = _t6518; Value _t6519 = ({ Value _t6520 = ({ Value _t6521 = v_bar_6516; Value _t6522 = k_int(0LL); k_binary(KOP_GE, _t6521, _t6522, 818); }); if (_t6520.kind != K_BOOL) k_error(818, "if condition must be true or false"); (_t6520.i ? ({ Value _t6523 = k_bound(g_m1_unwrap, "unwrap", 818); Value _t6524 = v_state_6473; Value _t6525 = ({ Value _t6526 = k_bound(g_m1_parse_expr_toks, "parse_expr_toks", 818); Value _t6527 = ({ Value _t6528 = g_b_m1_slice; Value _t6529 = v_left_6496; Value _t6530 = ({ Value _t6531 = v_bar_6516; Value _t6532 = k_int(1LL); k_binary(KOP_ADD, _t6531, _t6532, 818); }); Value _t6533 = ({ Value _t6534 = g_b_m1_len; Value _t6535 = v_left_6496; Value _t6536[] = {_t6535}; k_apply(_t6534, _t6536, 1, NULL, NULL, 0, 818); }); Value _t6537[] = {_t6529, _t6530, _t6533}; k_apply(_t6528, _t6537, 3, NULL, NULL, 0, 818); }); Value _t6538 = ({ Value _t6539 = v_ln_6474; Value _t6540 = k_string_n("no", 2); k_index(_t6539, _t6540, 0, 818); }); Value _t6541[] = {_t6527, _t6538}; k_apply(_t6526, _t6541, 2, NULL, NULL, 0, 818); }); Value _t6542 = ({ Value _t6543 = v_ln_6474; Value _t6544 = k_string_n("no", 2); k_index(_t6543, _t6544, 0, 818); }); Value _t6545[] = {_t6524, _t6525, _t6542}; k_apply(_t6523, _t6545, 3, NULL, NULL, 0, 818); }) : k_bound(g_m1_nap_value, "nap_value", 818)); }); Value v_guard_6545 = k_nap(); Value _t6547 = _t6519; v_guard_6545 = _t6547; Value _t6548 = ({ Value _t6549 = ({ Value _t6550 = v_bar_6516; Value _t6551 = k_int(0LL); k_binary(KOP_GE, _t6550, _t6551, 819); }); if (_t6549.kind != K_BOOL) k_error(819, "if condition must be true or false"); (_t6549.i ? ({ Value _t6552 = g_b_m1_slice; Value _t6553 = v_left_6496; Value _t6554 = k_int(0LL); Value _t6555 = v_bar_6516; Value _t6556[] = {_t6553, _t6554, _t6555}; k_apply(_t6552, _t6556, 3, NULL, NULL, 0, 819); }) : v_left_6496); }); Value v_param_toks_6556 = k_nap(); Value _t6558 = _t6548; v_param_toks_6556 = _t6558; Value _t6559 = ({ Value _t6560 = k_bound(g_m1_parse_params_from, "parse_params_from", 820); Value _t6561 = v_state_6473; Value _t6562 = v_param_toks_6556; Value _t6563 = ({ Value _t6564 = v_ln_6474; Value _t6565 = k_string_n("no", 2); k_index(_t6564, _t6565, 0, 820); }); Value _t6566[] = {_t6561, _t6562, _t6563}; k_apply(_t6560, _t6566, 3, NULL, NULL, 0, 820); }); Value v_params_6566 = k_nap(); Value _t6568 = _t6559; v_params_6566 = _t6568; Value _t6569 = ({ Value _t6570 = k_bound(g_m1_rule_body, "rule_body", 821); Value _t6571 = v_state_6473; Value _t6572 = v_right_6509; Value _t6573 = v_ln_6474; Value _t6574[] = {_t6571, _t6572, _t6573}; k_apply(_t6570, _t6574, 3, NULL, NULL, 0, 821); }); Value v_body_6574 = k_nap(); Value _t6576 = _t6569; v_body_6574 = _t6576; ({ Value _t6577 = k_bound(g_m1_make_node, "make_node", 822); Value _t6578 = k_string_n("rule", 4); Value _t6579 = v_params_6566; Value _t6580 = v_guard_6545; Value _t6581 = v_body_6574; Value _t6582 = k_bound(g_m1_nap_value, "nap_value", 822); Value _t6583 = ({ Value _t6584 = v_ln_6474; Value _t6585 = k_string_n("no", 2); k_index(_t6584, _t6585, 0, 822); }); Value _t6586[] = {_t6578, _t6579, _t6580, _t6581, _t6582, _t6583}; k_tailcall(_t6577, _t6586, 6, NULL, NULL, 0, 822); }); });
    }
    _next243: ;
    k_no_match("parse_rule", args, 2, 812);
    return k_nap();
}

static Value fn_m1_parse_params_from(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6586 = k_nap();
        Value v_toks_6587 = k_nap();
        Value v_line_6588 = k_nap();
        Value _t6590 = args[0];
        v_state_6586 = _t6590;
        Value _t6591 = args[1];
        v_toks_6587 = _t6591;
        Value _t6592 = args[2];
        v_line_6588 = _t6592;
        return ({ Value _t6593 = ({ Value _t6594 = k_bound(g_m1_make_parser, "make_parser", 825); Value _t6595 = ({ Value _t6596 = v_toks_6587; Value _t6597 = ({ Value _t6598 = ({ Value _t6599 = k_bound(g_m1_make_tok, "make_tok", 825); Value _t6600 = k_string_n("eof", 3); Value _t6601 = k_bound(g_m1_nap_value, "nap_value", 825); Value _t6602 = v_line_6588; Value _t6603 = k_int(0LL); Value _t6604 = k_int(0LL); Value _t6605[] = {_t6600, _t6601, _t6602, _t6603, _t6604}; k_apply(_t6599, _t6605, 5, NULL, NULL, 0, 825); }); Value _t6606[] = {_t6598}; k_list_from(_t6606, 1); }); k_binary(KOP_CONCAT, _t6596, _t6597, 825); }); Value _t6607 = v_line_6588; Value _t6608[] = {_t6595, _t6607}; k_apply(_t6594, _t6608, 2, NULL, NULL, 0, 825); }); Value v_p_6608 = k_nap(); Value _t6610 = _t6593; v_p_6608 = _t6610; Value _t6611 = ({ Value _t6612 = k_bound(g_m1_parse_params, "parse_params", 826); Value _t6613 = v_p_6608; Value _t6614[] = {_t6613}; k_apply(_t6612, _t6614, 1, NULL, NULL, 0, 826); }); Value v_params_6614 = k_nap(); Value _t6616 = _t6611; v_params_6614 = _t6616; ({ Value _t6617 = ({ Value _t6618 = k_bound(g_m1_is_nap, "is_nap", 827); Value _t6619 = ({ Value _t6620 = v_p_6608; Value _t6621 = k_string_n("error", 5); k_index(_t6620, _t6621, 0, 827); }); Value _t6622[] = {_t6619}; k_apply(_t6618, _t6622, 1, NULL, NULL, 0, 827); }); if (_t6617.kind != K_BOOL) k_error(827, "if condition must be true or false"); (_t6617.i ? v_params_6614 : ({ Value _t6623 = k_bound(g_m1_params_fail, "params_fail", 827); Value _t6624 = v_state_6586; Value _t6625 = v_p_6608; Value _t6626 = v_params_6614; Value _t6627 = v_line_6588; Value _t6628[] = {_t6624, _t6625, _t6626, _t6627}; k_tailcall(_t6623, _t6628, 4, NULL, NULL, 0, 827); })); }); });
    }
    _next244: ;
    k_no_match("parse_params_from", args, 3, 824);
    return k_nap();
}

static Value fn_m1_params_fail(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6628 = k_nap();
        Value v_p_6629 = k_nap();
        Value v_params_6630 = k_nap();
        Value v_line_6631 = k_nap();
        Value _t6633 = args[0];
        v_state_6628 = _t6633;
        Value _t6634 = args[1];
        v_p_6629 = _t6634;
        Value _t6635 = args[2];
        v_params_6630 = _t6635;
        Value _t6636 = args[3];
        v_line_6631 = _t6636;
        return ({ (void)(({ Value _t6637 = k_bound(g_m1_prog_error, "prog_error", 830); Value _t6638 = v_state_6628; Value _t6639 = ({ Value _t6640 = v_p_6629; Value _t6641 = k_string_n("error", 5); k_index(_t6640, _t6641, 0, 830); }); Value _t6642 = v_line_6631; Value _t6643[] = {_t6638, _t6639, _t6642}; k_apply(_t6637, _t6643, 3, NULL, NULL, 0, 830); })); v_params_6630; });
    }
    _next245: ;
    k_no_match("params_fail", args, 4, 829);
    return k_nap();
}

static Value fn_m1_rule_body(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6643 = k_nap();
        Value v_right_6644 = k_nap();
        Value v_ln_6645 = k_nap();
        Value _t6647 = args[0];
        v_state_6643 = _t6647;
        Value _t6648 = args[1];
        v_right_6644 = _t6648;
        Value _t6649 = args[2];
        v_ln_6645 = _t6649;
        return ({  ({ Value _t6650 = ({ Value _t6651 = ({ Value _t6653 = g_b_m1_len; Value _t6654 = v_right_6644; Value _t6655[] = {_t6654}; k_apply(_t6653, _t6655, 1, NULL, NULL, 0, 834); }); Value _t6652 = k_int(1LL); k_binary(KOP_GT, _t6651, _t6652, 834); }); if (_t6650.kind != K_BOOL) k_error(834, "if condition must be true or false"); (_t6650.i ? ({ Value _t6656 = k_bound(g_m1_unwrap, "unwrap", 834); Value _t6657 = v_state_6643; Value _t6658 = ({ Value _t6659 = k_bound(g_m1_parse_expr_toks, "parse_expr_toks", 834); Value _t6660 = v_right_6644; Value _t6661 = ({ Value _t6662 = v_ln_6645; Value _t6663 = k_string_n("no", 2); k_index(_t6662, _t6663, 0, 834); }); Value _t6664[] = {_t6660, _t6661}; k_apply(_t6659, _t6664, 2, NULL, NULL, 0, 834); }); Value _t6665 = ({ Value _t6666 = v_ln_6645; Value _t6667 = k_string_n("no", 2); k_index(_t6666, _t6667, 0, 834); }); Value _t6668[] = {_t6657, _t6658, _t6665}; k_tailcall(_t6656, _t6668, 3, NULL, NULL, 0, 834); }) : ({ Value _t6669 = k_bound(g_m1_parse_block, "parse_block", 834); Value _t6670 = v_state_6643; Value _t6671 = ({ Value _t6672 = v_ln_6645; Value _t6673 = k_string_n("indent", 6); k_index(_t6672, _t6673, 0, 834); }); Value _t6674[] = {_t6670, _t6671}; k_tailcall(_t6669, _t6674, 2, NULL, NULL, 0, 834); })); }); });
    }
    _next246: ;
    k_no_match("rule_body", args, 3, 833);
    return k_nap();
}

static Value fn_m1_def_or_const_item(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6674 = k_nap();
        Value v_items_6675 = k_nap();
        Value v_ln_6676 = k_nap();
        Value v_toks_6677 = k_nap();
        Value v_first_6678 = k_nap();
        Value _t6680 = args[0];
        v_state_6674 = _t6680;
        Value _t6681 = args[1];
        v_items_6675 = _t6681;
        Value _t6682 = args[2];
        v_ln_6676 = _t6682;
        Value _t6683 = args[3];
        v_toks_6677 = _t6683;
        Value _t6684 = args[4];
        v_first_6678 = _t6684;
        return ({ Value _t6685 = ({ Value _t6686 = k_bound(g_m1_find_top, "find_top", 837); Value _t6687 = v_toks_6677; Value _t6688 = k_string_n("~>", 2); Value _t6689[] = {_t6687, _t6688}; k_apply(_t6686, _t6689, 2, NULL, NULL, 0, 837); }); Value v_arrow_6689 = k_nap(); Value _t6691 = _t6685; v_arrow_6689 = _t6691; Value _t6692 = ({ Value _t6693 = k_bound(g_m1_find_top, "find_top", 838); Value _t6694 = v_toks_6677; Value _t6695 = k_string_n("=", 1); Value _t6696[] = {_t6694, _t6695}; k_apply(_t6693, _t6696, 2, NULL, NULL, 0, 838); }); Value v_eq_6696 = k_nap(); Value _t6698 = _t6692; v_eq_6696 = _t6698; ({ Value _t6699 = ({ Value _t6700 = ({ Value _t6702 = ({ Value _t6704 = ({ Value _t6706 = v_first_6678; Value _t6707 = k_string_n("kind", 4); k_index(_t6706, _t6707, 0, 839); }); Value _t6705 = k_string_n("ident", 5); k_binary(KOP_EQ, _t6704, _t6705, 839); }); int _t6703 = k_need_bool(_t6702, "and", 839); (_t6703 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t6708 = v_arrow_6689; Value _t6709 = k_int(0LL); k_binary(KOP_GT, _t6708, _t6709, 839); }), "and", 839))); }); int _t6701 = k_need_bool(_t6700, "and", 839); (_t6701 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t6710 = ({ Value _t6712 = ({ Value _t6714 = v_eq_6696; Value _t6715 = k_int(0LL); k_binary(KOP_LT, _t6714, _t6715, 839); }); int _t6713 = k_need_bool(_t6712, "or", 839); (_t6713 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t6716 = v_arrow_6689; Value _t6717 = v_eq_6696; k_binary(KOP_LT, _t6716, _t6717, 839); }), "or", 839))); }); int _t6711 = k_need_bool(_t6710, "or", 839); (_t6711 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t6718 = ({ Value _t6720 = ({ Value _t6722 = v_toks_6677; Value _t6723 = ({ Value _t6724 = v_eq_6696; Value _t6725 = k_int(1LL); k_binary(KOP_SUB, _t6724, _t6725, 839); }); k_index(_t6722, _t6723, 0, 839); }); Value _t6721 = k_string_n("end", 3); k_index(_t6720, _t6721, 0, 839); }); Value _t6719 = ({ Value _t6726 = ({ Value _t6728 = v_toks_6677; Value _t6729 = v_eq_6696; k_index(_t6728, _t6729, 0, 839); }); Value _t6727 = k_string_n("start", 5); k_index(_t6726, _t6727, 0, 839); }); k_binary(KOP_EQ, _t6718, _t6719, 839); }), "or", 839))); }), "and", 839))); }); if (_t6699.kind != K_BOOL) k_error(839, "if condition must be true or false"); (_t6699.i ? ({ Value _t6730 = k_bound(g_m1_oneline_def, "oneline_def", 839); Value _t6731 = v_state_6674; Value _t6732 = v_items_6675; Value _t6733 = v_ln_6676; Value _t6734 = v_first_6678; Value _t6735[] = {_t6731, _t6732, _t6733, _t6734}; k_tailcall(_t6730, _t6735, 4, NULL, NULL, 0, 839); }) : ({ Value _t6736 = ({ Value _t6737 = ({ Value _t6739 = v_eq_6696; Value _t6740 = k_int(0LL); k_binary(KOP_GT, _t6739, _t6740, 839); }); int _t6738 = k_need_bool(_t6737, "and", 839); (_t6738 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t6741 = ({ Value _t6743 = v_arrow_6689; Value _t6744 = k_int(0LL); k_binary(KOP_LT, _t6743, _t6744, 839); }); int _t6742 = k_need_bool(_t6741, "or", 839); (_t6742 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t6745 = v_eq_6696; Value _t6746 = v_arrow_6689; k_binary(KOP_LT, _t6745, _t6746, 839); }), "or", 839))); }), "and", 839))); }); if (_t6736.kind != K_BOOL) k_error(839, "if condition must be true or false"); (_t6736.i ? ({ Value _t6747 = k_bound(g_m1_const_item, "const_item", 839); Value _t6748 = v_state_6674; Value _t6749 = v_items_6675; Value _t6750 = v_ln_6676; Value _t6751 = v_toks_6677; Value _t6752 = v_eq_6696; Value _t6753[] = {_t6748, _t6749, _t6750, _t6751, _t6752}; k_tailcall(_t6747, _t6753, 5, NULL, NULL, 0, 839); }) : ({ Value _t6754 = k_bound(g_m1_toplevel_error, "toplevel_error", 839); Value _t6755 = v_state_6674; Value _t6756 = v_items_6675; Value _t6757 = v_ln_6676; Value _t6758[] = {_t6755, _t6756, _t6757}; k_tailcall(_t6754, _t6758, 3, NULL, NULL, 0, 839); })); })); }); });
    }
    _next247: ;
    k_no_match("def_or_const_item", args, 5, 836);
    return k_nap();
}

static Value fn_m1_toplevel_error(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6758 = k_nap();
        Value v_items_6759 = k_nap();
        Value v_ln_6760 = k_nap();
        Value _t6762 = args[0];
        v_state_6758 = _t6762;
        Value _t6763 = args[1];
        v_items_6759 = _t6763;
        Value _t6764 = args[2];
        v_ln_6760 = _t6764;
        return ({ (void)(({ Value _t6765 = k_bound(g_m1_prog_error, "prog_error", 842); Value _t6766 = v_state_6758; Value _t6767 = k_string_n("top-level expressions are not allowed; put them in main", 55); Value _t6768 = ({ Value _t6769 = v_ln_6760; Value _t6770 = k_string_n("no", 2); k_index(_t6769, _t6770, 0, 842); }); Value _t6771[] = {_t6766, _t6767, _t6768}; k_apply(_t6765, _t6771, 3, NULL, NULL, 0, 842); })); Value _t6772 = v_state_6758; Value _t6773 = k_string_n("pos", 3); Value _t6774 = ({ Value _t6775 = ({ Value _t6777 = v_state_6758; Value _t6778 = k_string_n("pos", 3); k_index(_t6777, _t6778, 0, 843); }); Value _t6776 = k_int(1LL); k_binary(KOP_ADD, _t6775, _t6776, 843); }); k_mutate(_t6772, _t6773, _t6774, 843); ({ Value _t6779 = k_bound(g_m1_program_loop, "program_loop", 844); Value _t6780 = v_state_6758; Value _t6781 = v_items_6759; Value _t6782[] = {_t6780, _t6781}; k_tailcall(_t6779, _t6782, 2, NULL, NULL, 0, 844); }); });
    }
    _next248: ;
    k_no_match("toplevel_error", args, 3, 841);
    return k_nap();
}

static Value fn_m1_oneline_def(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6782 = k_nap();
        Value v_items_6783 = k_nap();
        Value v_ln_6784 = k_nap();
        Value v_first_6785 = k_nap();
        Value _t6787 = args[0];
        v_state_6782 = _t6787;
        Value _t6788 = args[1];
        v_items_6783 = _t6788;
        Value _t6789 = args[2];
        v_ln_6784 = _t6789;
        Value _t6790 = args[3];
        v_first_6785 = _t6790;
        return ({ Value _t6791 = ({ Value _t6792 = v_first_6785; Value _t6793 = k_string_n("value", 5); k_index(_t6792, _t6793, 0, 847); }); Value v_name_6793 = k_nap(); Value _t6795 = _t6791; v_name_6793 = _t6795; Value _t6796 = ({ Value _t6797 = k_bound(g_m1_strip_text, "strip_text", 848); Value _t6798 = ({ Value _t6799 = g_b_m1_slice; Value _t6800 = ({ Value _t6801 = v_ln_6784; Value _t6802 = k_string_n("text", 4); k_index(_t6801, _t6802, 0, 848); }); Value _t6803 = ({ Value _t6804 = g_b_m1_len; Value _t6805 = v_name_6793; Value _t6806[] = {_t6805}; k_apply(_t6804, _t6806, 1, NULL, NULL, 0, 848); }); Value _t6807 = ({ Value _t6808 = g_b_m1_len; Value _t6809 = ({ Value _t6810 = v_ln_6784; Value _t6811 = k_string_n("text", 4); k_index(_t6810, _t6811, 0, 848); }); Value _t6812[] = {_t6809}; k_apply(_t6808, _t6812, 1, NULL, NULL, 0, 848); }); Value _t6813[] = {_t6800, _t6803, _t6807}; k_apply(_t6799, _t6813, 3, NULL, NULL, 0, 848); }); Value _t6814[] = {_t6798}; k_apply(_t6797, _t6814, 1, NULL, NULL, 0, 848); }); Value v_rest_6814 = k_nap(); Value _t6816 = _t6796; v_rest_6814 = _t6816; Value _t6817 = ({ Value _t6818 = k_bound(g_m1_make_line, "make_line", 849); Value _t6819 = k_int(0LL); Value _t6820 = v_rest_6814; Value _t6821 = ({ Value _t6822 = v_ln_6784; Value _t6823 = k_string_n("no", 2); k_index(_t6822, _t6823, 0, 849); }); Value _t6824[] = {_t6819, _t6820, _t6821}; k_apply(_t6818, _t6824, 3, NULL, NULL, 0, 849); }); Value v_fake_6824 = k_nap(); Value _t6826 = _t6817; v_fake_6824 = _t6826; Value _t6827 = v_state_6782; Value _t6828 = k_string_n("pos", 3); Value _t6829 = ({ Value _t6830 = ({ Value _t6832 = v_state_6782; Value _t6833 = k_string_n("pos", 3); k_index(_t6832, _t6833, 0, 850); }); Value _t6831 = k_int(1LL); k_binary(KOP_ADD, _t6830, _t6831, 850); }); k_mutate(_t6827, _t6828, _t6829, 850); Value _t6834 = ({ Value _t6835 = k_bound(g_m1_parse_rule, "parse_rule", 851); Value _t6836 = v_state_6782; Value _t6837 = v_fake_6824; Value _t6838[] = {_t6836, _t6837}; k_apply(_t6835, _t6838, 2, NULL, NULL, 0, 851); }); Value v_rule_6838 = k_nap(); Value _t6840 = _t6834; v_rule_6838 = _t6840; Value _t6841 = ({ Value _t6842 = k_bound(g_m1_take_pending, "take_pending", 852); Value _t6843 = v_state_6782; Value _t6844 = v_name_6793; Value _t6845[] = {_t6843, _t6844}; k_apply(_t6842, _t6845, 2, NULL, NULL, 0, 852); }); Value v_ann_6845 = k_nap(); Value _t6847 = _t6841; v_ann_6845 = _t6847; (void)(({ Value _t6848 = g_b_m1_push; Value _t6849 = v_items_6783; Value _t6850 = ({ Value _t6851 = k_bound(g_m1_make_node, "make_node", 853); Value _t6852 = k_string_n("def", 3); Value _t6853 = v_name_6793; Value _t6854 = ({ Value _t6855 = v_rule_6838; Value _t6856[] = {_t6855}; k_list_from(_t6856, 1); }); Value _t6857 = v_ann_6845; Value _t6858 = k_bound(g_m1_nap_value, "nap_value", 853); Value _t6859 = ({ Value _t6860 = v_ln_6784; Value _t6861 = k_string_n("no", 2); k_index(_t6860, _t6861, 0, 853); }); Value _t6862[] = {_t6852, _t6853, _t6854, _t6857, _t6858, _t6859}; k_apply(_t6851, _t6862, 6, NULL, NULL, 0, 853); }); Value _t6863[] = {_t6849, _t6850}; k_apply(_t6848, _t6863, 2, NULL, NULL, 0, 853); })); ({ Value _t6864 = k_bound(g_m1_program_loop, "program_loop", 854); Value _t6865 = v_state_6782; Value _t6866 = v_items_6783; Value _t6867[] = {_t6865, _t6866}; k_tailcall(_t6864, _t6867, 2, NULL, NULL, 0, 854); }); });
    }
    _next249: ;
    k_no_match("oneline_def", args, 4, 846);
    return k_nap();
}

static Value fn_m1_const_item(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6867 = k_nap();
        Value v_items_6868 = k_nap();
        Value v_ln_6869 = k_nap();
        Value v_toks_6870 = k_nap();
        Value v_eq_6871 = k_nap();
        Value _t6873 = args[0];
        v_state_6867 = _t6873;
        Value _t6874 = args[1];
        v_items_6868 = _t6874;
        Value _t6875 = args[2];
        v_ln_6869 = _t6875;
        Value _t6876 = args[3];
        v_toks_6870 = _t6876;
        Value _t6877 = args[4];
        v_eq_6871 = _t6877;
        return ({ Value _t6878 = ({ Value _t6879 = g_b_m1_slice; Value _t6880 = v_toks_6870; Value _t6881 = k_int(0LL); Value _t6882 = v_eq_6871; Value _t6883[] = {_t6880, _t6881, _t6882}; k_apply(_t6879, _t6883, 3, NULL, NULL, 0, 857); }); Value v_left_6883 = k_nap(); Value _t6885 = _t6878; v_left_6883 = _t6885; Value _t6886 = ({ Value _t6887 = k_bound(g_m1_make_parser, "make_parser", 858); Value _t6888 = ({ Value _t6889 = v_left_6883; Value _t6890 = ({ Value _t6891 = ({ Value _t6892 = k_bound(g_m1_make_tok, "make_tok", 858); Value _t6893 = k_string_n("eof", 3); Value _t6894 = k_bound(g_m1_nap_value, "nap_value", 858); Value _t6895 = ({ Value _t6896 = v_ln_6869; Value _t6897 = k_string_n("no", 2); k_index(_t6896, _t6897, 0, 858); }); Value _t6898 = k_int(0LL); Value _t6899 = k_int(0LL); Value _t6900[] = {_t6893, _t6894, _t6895, _t6898, _t6899}; k_apply(_t6892, _t6900, 5, NULL, NULL, 0, 858); }); Value _t6901[] = {_t6891}; k_list_from(_t6901, 1); }); k_binary(KOP_CONCAT, _t6889, _t6890, 858); }); Value _t6902 = ({ Value _t6903 = v_ln_6869; Value _t6904 = k_string_n("no", 2); k_index(_t6903, _t6904, 0, 858); }); Value _t6905[] = {_t6888, _t6902}; k_apply(_t6887, _t6905, 2, NULL, NULL, 0, 858); }); Value v_p_6905 = k_nap(); Value _t6907 = _t6886; v_p_6905 = _t6907; Value _t6908 = ({ Value _t6909 = k_bound(g_m1_parse_pattern, "parse_pattern", 859); Value _t6910 = v_p_6905; Value _t6911[] = {_t6910}; k_apply(_t6909, _t6911, 1, NULL, NULL, 0, 859); }); Value v_pattern_6911 = k_nap(); Value _t6913 = _t6908; v_pattern_6911 = _t6913; Value _t6914 = ({ Value _t6915 = k_bound(g_m1_unwrap, "unwrap", 860); Value _t6916 = v_state_6867; Value _t6917 = ({ Value _t6918 = k_bound(g_m1_parse_expr_toks, "parse_expr_toks", 860); Value _t6919 = ({ Value _t6920 = g_b_m1_slice; Value _t6921 = v_toks_6870; Value _t6922 = ({ Value _t6923 = v_eq_6871; Value _t6924 = k_int(1LL); k_binary(KOP_ADD, _t6923, _t6924, 860); }); Value _t6925 = ({ Value _t6926 = g_b_m1_len; Value _t6927 = v_toks_6870; Value _t6928[] = {_t6927}; k_apply(_t6926, _t6928, 1, NULL, NULL, 0, 860); }); Value _t6929[] = {_t6921, _t6922, _t6925}; k_apply(_t6920, _t6929, 3, NULL, NULL, 0, 860); }); Value _t6930 = ({ Value _t6931 = v_ln_6869; Value _t6932 = k_string_n("no", 2); k_index(_t6931, _t6932, 0, 860); }); Value _t6933[] = {_t6919, _t6930}; k_apply(_t6918, _t6933, 2, NULL, NULL, 0, 860); }); Value _t6934 = ({ Value _t6935 = v_ln_6869; Value _t6936 = k_string_n("no", 2); k_index(_t6935, _t6936, 0, 860); }); Value _t6937[] = {_t6916, _t6917, _t6934}; k_apply(_t6915, _t6937, 3, NULL, NULL, 0, 860); }); Value v_expr_6937 = k_nap(); Value _t6939 = _t6914; v_expr_6937 = _t6939; (void)(({ Value _t6940 = g_b_m1_push; Value _t6941 = v_items_6868; Value _t6942 = ({ Value _t6943 = k_bound(g_m1_make_node, "make_node", 861); Value _t6944 = k_string_n("const", 5); Value _t6945 = v_pattern_6911; Value _t6946 = v_expr_6937; Value _t6947 = k_bound(g_m1_nap_value, "nap_value", 861); Value _t6948 = k_bound(g_m1_nap_value, "nap_value", 861); Value _t6949 = ({ Value _t6950 = v_ln_6869; Value _t6951 = k_string_n("no", 2); k_index(_t6950, _t6951, 0, 861); }); Value _t6952[] = {_t6944, _t6945, _t6946, _t6947, _t6948, _t6949}; k_apply(_t6943, _t6952, 6, NULL, NULL, 0, 861); }); Value _t6953[] = {_t6941, _t6942}; k_apply(_t6940, _t6953, 2, NULL, NULL, 0, 861); })); Value _t6954 = v_state_6867; Value _t6955 = k_string_n("pos", 3); Value _t6956 = ({ Value _t6957 = ({ Value _t6959 = v_state_6867; Value _t6960 = k_string_n("pos", 3); k_index(_t6959, _t6960, 0, 862); }); Value _t6958 = k_int(1LL); k_binary(KOP_ADD, _t6957, _t6958, 862); }); k_mutate(_t6954, _t6955, _t6956, 862); ({ Value _t6961 = k_bound(g_m1_program_loop, "program_loop", 863); Value _t6962 = v_state_6867; Value _t6963 = v_items_6868; Value _t6964[] = {_t6962, _t6963}; k_tailcall(_t6961, _t6964, 2, NULL, NULL, 0, 863); }); });
    }
    _next250: ;
    k_no_match("const_item", args, 5, 856);
    return k_nap();
}

static Value fn_m1_parse_block(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6964 = k_nap();
        Value v_parent_indent_6965 = k_nap();
        Value _t6967 = args[0];
        v_state_6964 = _t6967;
        Value _t6968 = args[1];
        v_parent_indent_6965 = _t6968;
        return ({ Value _t6969 = ({ Value _t6970[] = {k_nap()}; k_list_from(_t6970, 0); }); Value v_stmts_6970 = k_nap(); Value _t6972 = _t6969; v_stmts_6970 = _t6972; (void)(({ Value _t6973 = k_bound(g_m1_block_loop, "block_loop", 867); Value _t6974 = v_state_6964; Value _t6975 = v_parent_indent_6965; Value _t6976 = v_stmts_6970; Value _t6977[] = {_t6974, _t6975, _t6976}; k_apply(_t6973, _t6977, 3, NULL, NULL, 0, 867); })); ({ Value _t6978 = k_bound(g_m1_make_node, "make_node", 868); Value _t6979 = k_string_n("block", 5); Value _t6980 = v_stmts_6970; Value _t6981 = k_bound(g_m1_nap_value, "nap_value", 868); Value _t6982 = k_bound(g_m1_nap_value, "nap_value", 868); Value _t6983 = k_bound(g_m1_nap_value, "nap_value", 868); Value _t6984 = k_int(0LL); Value _t6985[] = {_t6979, _t6980, _t6981, _t6982, _t6983, _t6984}; k_tailcall(_t6978, _t6985, 6, NULL, NULL, 0, 868); }); });
    }
    _next251: ;
    k_no_match("parse_block", args, 2, 865);
    return k_nap();
}

static Value fn_m1_block_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_6985 = k_nap();
        Value v_parent_indent_6986 = k_nap();
        Value v_stmts_6987 = k_nap();
        Value _t6989 = args[0];
        v_state_6985 = _t6989;
        Value _t6990 = args[1];
        v_parent_indent_6986 = _t6990;
        Value _t6991 = args[2];
        v_stmts_6987 = _t6991;
        return ({  ({ Value _t6992 = ({ Value _t6993 = ({ Value _t6995 = ({ Value _t6997 = v_state_6985; Value _t6998 = k_string_n("pos", 3); k_index(_t6997, _t6998, 0, 871); }); Value _t6996 = ({ Value _t6999 = g_b_m1_len; Value _t7000 = ({ Value _t7001 = v_state_6985; Value _t7002 = k_string_n("lines", 5); k_index(_t7001, _t7002, 0, 871); }); Value _t7003[] = {_t7000}; k_apply(_t6999, _t7003, 1, NULL, NULL, 0, 871); }); k_binary(KOP_LT, _t6995, _t6996, 871); }); int _t6994 = k_need_bool(_t6993, "and", 871); (_t6994 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t7004 = ({ Value _t7006 = ({ Value _t7008 = ({ Value _t7010 = v_state_6985; Value _t7011 = k_string_n("lines", 5); k_index(_t7010, _t7011, 0, 871); }); Value _t7009 = ({ Value _t7012 = v_state_6985; Value _t7013 = k_string_n("pos", 3); k_index(_t7012, _t7013, 0, 871); }); k_index(_t7008, _t7009, 0, 871); }); Value _t7007 = k_string_n("indent", 6); k_index(_t7006, _t7007, 0, 871); }); Value _t7005 = v_parent_indent_6986; k_binary(KOP_GT, _t7004, _t7005, 871); }), "and", 871))); }); if (_t6992.kind != K_BOOL) k_error(871, "if condition must be true or false"); (_t6992.i ? ({ Value _t7014 = k_bound(g_m1_block_more, "block_more", 871); Value _t7015 = v_state_6985; Value _t7016 = v_parent_indent_6986; Value _t7017 = v_stmts_6987; Value _t7018[] = {_t7015, _t7016, _t7017}; k_tailcall(_t7014, _t7018, 3, NULL, NULL, 0, 871); }) : v_stmts_6987); }); });
    }
    _next252: ;
    k_no_match("block_loop", args, 3, 870);
    return k_nap();
}

static Value fn_m1_block_more(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_7018 = k_nap();
        Value v_parent_indent_7019 = k_nap();
        Value v_stmts_7020 = k_nap();
        Value _t7022 = args[0];
        v_state_7018 = _t7022;
        Value _t7023 = args[1];
        v_parent_indent_7019 = _t7023;
        Value _t7024 = args[2];
        v_stmts_7020 = _t7024;
        return ({ Value _t7025 = ({ Value _t7026 = ({ Value _t7028 = v_state_7018; Value _t7029 = k_string_n("lines", 5); k_index(_t7028, _t7029, 0, 874); }); Value _t7027 = ({ Value _t7030 = v_state_7018; Value _t7031 = k_string_n("pos", 3); k_index(_t7030, _t7031, 0, 874); }); k_index(_t7026, _t7027, 0, 874); }); Value v_ln_7031 = k_nap(); Value _t7033 = _t7025; v_ln_7031 = _t7033; Value _t7034 = v_state_7018; Value _t7035 = k_string_n("pos", 3); Value _t7036 = ({ Value _t7037 = ({ Value _t7039 = v_state_7018; Value _t7040 = k_string_n("pos", 3); k_index(_t7039, _t7040, 0, 875); }); Value _t7038 = k_int(1LL); k_binary(KOP_ADD, _t7037, _t7038, 875); }); k_mutate(_t7034, _t7035, _t7036, 875); (void)(({ Value _t7041 = g_b_m1_push; Value _t7042 = v_stmts_7020; Value _t7043 = ({ Value _t7044 = k_bound(g_m1_parse_statement, "parse_statement", 876); Value _t7045 = v_state_7018; Value _t7046 = v_ln_7031; Value _t7047[] = {_t7045, _t7046}; k_apply(_t7044, _t7047, 2, NULL, NULL, 0, 876); }); Value _t7048[] = {_t7042, _t7043}; k_apply(_t7041, _t7048, 2, NULL, NULL, 0, 876); })); ({ Value _t7049 = k_bound(g_m1_block_loop, "block_loop", 877); Value _t7050 = v_state_7018; Value _t7051 = v_parent_indent_7019; Value _t7052 = v_stmts_7020; Value _t7053[] = {_t7050, _t7051, _t7052}; k_tailcall(_t7049, _t7053, 3, NULL, NULL, 0, 877); }); });
    }
    _next253: ;
    k_no_match("block_more", args, 3, 873);
    return k_nap();
}

static Value fn_lambda_20(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_t_7059 = k_nap();
        Value _t7061 = args[0];
        v_t_7059 = _t7061;
        return ({ Value _t7062 = ({ Value _t7064 = ({ Value _t7066 = ({ Value _t7068 = v_t_7059; Value _t7069 = k_string_n("kind", 4); k_index(_t7068, _t7069, 0, 880); }); Value _t7067 = k_string_n("ident", 5); k_binary(KOP_EQ, _t7066, _t7067, 880); }); int _t7065 = k_need_bool(_t7064, "and", 880); (_t7065 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t7070 = ({ Value _t7072 = ({ Value _t7074 = ({ Value _t7076 = ({ Value _t7078 = ({ Value _t7080 = ({ Value _t7082 = v_t_7059; Value _t7083 = k_string_n("value", 5); k_index(_t7082, _t7083, 0, 880); }); Value _t7081 = k_string_n("if", 2); k_binary(KOP_EQ, _t7080, _t7081, 880); }); int _t7079 = k_need_bool(_t7078, "or", 880); (_t7079 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t7084 = ({ Value _t7086 = v_t_7059; Value _t7087 = k_string_n("value", 5); k_index(_t7086, _t7087, 0, 880); }); Value _t7085 = k_string_n("and", 3); k_binary(KOP_EQ, _t7084, _t7085, 880); }), "or", 880))); }); int _t7077 = k_need_bool(_t7076, "or", 880); (_t7077 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t7088 = ({ Value _t7090 = v_t_7059; Value _t7091 = k_string_n("value", 5); k_index(_t7090, _t7091, 0, 880); }); Value _t7089 = k_string_n("or", 2); k_binary(KOP_EQ, _t7088, _t7089, 880); }), "or", 880))); }); int _t7075 = k_need_bool(_t7074, "or", 880); (_t7075 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t7092 = ({ Value _t7094 = v_t_7059; Value _t7095 = k_string_n("value", 5); k_index(_t7094, _t7095, 0, 880); }); Value _t7093 = k_string_n("not", 3); k_binary(KOP_EQ, _t7092, _t7093, 880); }), "or", 880))); }); int _t7073 = k_need_bool(_t7072, "or", 880); (_t7073 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t7096 = ({ Value _t7098 = v_t_7059; Value _t7099 = k_string_n("value", 5); k_index(_t7098, _t7099, 0, 880); }); Value _t7097 = k_string_n("then", 4); k_binary(KOP_EQ, _t7096, _t7097, 880); }), "or", 880))); }); int _t7071 = k_need_bool(_t7070, "or", 880); (_t7071 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t7100 = ({ Value _t7102 = v_t_7059; Value _t7103 = k_string_n("value", 5); k_index(_t7102, _t7103, 0, 880); }); Value _t7101 = k_string_n("else", 4); k_binary(KOP_EQ, _t7100, _t7101, 880); }), "or", 880))); }), "and", 880))); }); int _t7063 = k_need_bool(_t7062, "or", 880); (_t7063 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t7104 = ({ Value _t7106 = ({ Value _t7108 = v_t_7059; Value _t7109 = k_string_n("kind", 4); k_index(_t7108, _t7109, 0, 880); }); Value _t7107 = k_string_n("sym", 3); k_binary(KOP_EQ, _t7106, _t7107, 880); }); int _t7105 = k_need_bool(_t7104, "and", 880); (_t7105 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t7110 = ({ Value _t7112 = ({ Value _t7114 = ({ Value _t7116 = ({ Value _t7118 = v_t_7059; Value _t7119 = k_string_n("value", 5); k_index(_t7118, _t7119, 0, 880); }); Value _t7117 = k_string_n("<", 1); k_binary(KOP_EQ, _t7116, _t7117, 880); }); int _t7115 = k_need_bool(_t7114, "or", 880); (_t7115 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t7120 = ({ Value _t7122 = v_t_7059; Value _t7123 = k_string_n("value", 5); k_index(_t7122, _t7123, 0, 880); }); Value _t7121 = k_string_n(">", 1); k_binary(KOP_EQ, _t7120, _t7121, 880); }), "or", 880))); }); int _t7113 = k_need_bool(_t7112, "or", 880); (_t7113 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t7124 = ({ Value _t7126 = v_t_7059; Value _t7127 = k_string_n("value", 5); k_index(_t7126, _t7127, 0, 880); }); Value _t7125 = k_string_n("<=", 2); k_binary(KOP_EQ, _t7124, _t7125, 880); }), "or", 880))); }); int _t7111 = k_need_bool(_t7110, "or", 880); (_t7111 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t7128 = ({ Value _t7130 = v_t_7059; Value _t7131 = k_string_n("value", 5); k_index(_t7130, _t7131, 0, 880); }); Value _t7129 = k_string_n(">=", 2); k_binary(KOP_EQ, _t7128, _t7129, 880); }), "or", 880))); }), "and", 880))); }), "or", 880))); });
    }
    _next255: ;
    k_no_match("<lambda>", args, 1, 880);
    return k_nap();
}

static Value fn_m1_left_is_expr(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_toks_7053 = k_nap();
        Value v_eq_7054 = k_nap();
        Value _t7056 = args[0];
        v_toks_7053 = _t7056;
        Value _t7057 = args[1];
        v_eq_7054 = _t7057;
        return ({  ({ Value _t7058 = k_bound(g_m0_any, "any", 880); Value _t7059 = k_make_func(fn_lambda_20, k_capture(0), 0, "<lambda>", 1, fn_lambda_20_params, NULL, NULL, NULL, 0, NULL, 0); Value _t7132 = ({ Value _t7133 = g_b_m1_slice; Value _t7134 = v_toks_7053; Value _t7135 = k_int(0LL); Value _t7136 = v_eq_7054; Value _t7137[] = {_t7134, _t7135, _t7136}; k_apply(_t7133, _t7137, 3, NULL, NULL, 0, 880); }); Value _t7138[] = {_t7059, _t7132}; k_tailcall(_t7058, _t7138, 2, NULL, NULL, 0, 880); }); });
    }
    _next254: ;
    k_no_match("left_is_expr", args, 2, 879);
    return k_nap();
}

static Value fn_m1_parse_statement(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_7138 = k_nap();
        Value v_ln_7139 = k_nap();
        Value _t7141 = args[0];
        v_state_7138 = _t7141;
        Value _t7142 = args[1];
        v_ln_7139 = _t7142;
        return ({ Value _t7143 = ({ Value _t7144 = k_bound(g_m1_tokenize_line, "tokenize_line", 883); Value _t7145 = v_ln_7139; Value _t7146[] = {_t7145}; k_apply(_t7144, _t7146, 1, NULL, NULL, 0, 883); }); Value v_toks_7146 = k_nap(); Value _t7148 = _t7143; v_toks_7146 = _t7148; Value _t7149 = ({ Value _t7150 = k_bound(g_m1_find_top, "find_top", 884); Value _t7151 = v_toks_7146; Value _t7152 = k_string_n("=", 1); Value _t7153[] = {_t7151, _t7152}; k_apply(_t7150, _t7153, 2, NULL, NULL, 0, 884); }); Value v_eq_7153 = k_nap(); Value _t7155 = _t7149; v_eq_7153 = _t7155; Value _t7156 = ({ Value _t7157 = k_bound(g_m1_find_top, "find_top", 885); Value _t7158 = v_toks_7146; Value _t7159 = k_string_n("~>", 2); Value _t7160[] = {_t7158, _t7159}; k_apply(_t7157, _t7160, 2, NULL, NULL, 0, 885); }); Value v_arrow_7160 = k_nap(); Value _t7162 = _t7156; v_arrow_7160 = _t7162; ({ Value _t7163 = ({ Value _t7164 = ({ Value _t7166 = ({ Value _t7168 = v_eq_7153; Value _t7169 = k_int(0LL); k_binary(KOP_GT, _t7168, _t7169, 886); }); int _t7167 = k_need_bool(_t7166, "and", 886); (_t7167 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t7170 = ({ Value _t7172 = v_arrow_7160; Value _t7173 = k_int(0LL); k_binary(KOP_LT, _t7172, _t7173, 886); }); int _t7171 = k_need_bool(_t7170, "or", 886); (_t7171 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t7174 = v_eq_7153; Value _t7175 = v_arrow_7160; k_binary(KOP_LT, _t7174, _t7175, 886); }), "or", 886))); }), "and", 886))); }); int _t7165 = k_need_bool(_t7164, "and", 886); (_t7165 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t7176 = ({ Value _t7177 = k_bound(g_m1_left_is_expr, "left_is_expr", 886); Value _t7178 = v_toks_7146; Value _t7179 = v_eq_7153; Value _t7180[] = {_t7178, _t7179}; k_apply(_t7177, _t7180, 2, NULL, NULL, 0, 886); }); k_bool(!k_need_bool(_t7176, "not", 886)); }), "and", 886))); }); if (_t7163.kind != K_BOOL) k_error(886, "if condition must be true or false"); (_t7163.i ? ({ Value _t7181 = k_bound(g_m1_binding_or_mutate, "binding_or_mutate", 886); Value _t7182 = v_state_7138; Value _t7183 = v_ln_7139; Value _t7184 = v_toks_7146; Value _t7185 = v_eq_7153; Value _t7186[] = {_t7182, _t7183, _t7184, _t7185}; k_tailcall(_t7181, _t7186, 4, NULL, NULL, 0, 886); }) : ({ Value _t7187 = k_bound(g_m1_make_node, "make_node", 886); Value _t7188 = k_string_n("expr", 4); Value _t7189 = ({ Value _t7190 = k_bound(g_m1_unwrap, "unwrap", 886); Value _t7191 = v_state_7138; Value _t7192 = ({ Value _t7193 = k_bound(g_m1_parse_expr_toks, "parse_expr_toks", 886); Value _t7194 = v_toks_7146; Value _t7195 = ({ Value _t7196 = v_ln_7139; Value _t7197 = k_string_n("no", 2); k_index(_t7196, _t7197, 0, 886); }); Value _t7198[] = {_t7194, _t7195}; k_apply(_t7193, _t7198, 2, NULL, NULL, 0, 886); }); Value _t7199 = ({ Value _t7200 = v_ln_7139; Value _t7201 = k_string_n("no", 2); k_index(_t7200, _t7201, 0, 886); }); Value _t7202[] = {_t7191, _t7192, _t7199}; k_apply(_t7190, _t7202, 3, NULL, NULL, 0, 886); }); Value _t7203 = k_bound(g_m1_nap_value, "nap_value", 886); Value _t7204 = k_bound(g_m1_nap_value, "nap_value", 886); Value _t7205 = k_bound(g_m1_nap_value, "nap_value", 886); Value _t7206 = ({ Value _t7207 = v_ln_7139; Value _t7208 = k_string_n("no", 2); k_index(_t7207, _t7208, 0, 886); }); Value _t7209[] = {_t7188, _t7189, _t7203, _t7204, _t7205, _t7206}; k_tailcall(_t7187, _t7209, 6, NULL, NULL, 0, 886); })); }); });
    }
    _next256: ;
    k_no_match("parse_statement", args, 2, 882);
    return k_nap();
}

static Value fn_lambda_21(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_t_7285 = k_nap();
        Value _t7287 = args[0];
        v_t_7285 = _t7287;
        return ({ Value _t7288 = ({ Value _t7290 = ({ Value _t7292 = v_t_7285; Value _t7293 = k_string_n("kind", 4); k_index(_t7292, _t7293, 0, 891); }); Value _t7291 = k_string_n("ident", 5); k_binary(KOP_EQ, _t7290, _t7291, 891); }); int _t7289 = k_need_bool(_t7288, "and", 891); (_t7289 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t7294 = ({ Value _t7296 = ({ Value _t7298 = v_t_7285; Value _t7299 = k_string_n("value", 5); k_index(_t7298, _t7299, 0, 891); }); Value _t7297 = k_string_n("and", 3); k_binary(KOP_EQ, _t7296, _t7297, 891); }); int _t7295 = k_need_bool(_t7294, "or", 891); (_t7295 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t7300 = ({ Value _t7302 = v_t_7285; Value _t7303 = k_string_n("value", 5); k_index(_t7302, _t7303, 0, 891); }); Value _t7301 = k_string_n("or", 2); k_binary(KOP_EQ, _t7300, _t7301, 891); }), "or", 891))); }), "and", 891))); });
    }
    _next258: ;
    k_no_match("<lambda>", args, 1, 891);
    return k_nap();
}

static Value fn_m1_binding_or_mutate(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_7209 = k_nap();
        Value v_ln_7210 = k_nap();
        Value v_toks_7211 = k_nap();
        Value v_eq_7212 = k_nap();
        Value _t7214 = args[0];
        v_state_7209 = _t7214;
        Value _t7215 = args[1];
        v_ln_7210 = _t7215;
        Value _t7216 = args[2];
        v_toks_7211 = _t7216;
        Value _t7217 = args[3];
        v_eq_7212 = _t7217;
        return ({ Value _t7218 = ({ Value _t7219 = g_b_m1_slice; Value _t7220 = v_toks_7211; Value _t7221 = k_int(0LL); Value _t7222 = v_eq_7212; Value _t7223[] = {_t7220, _t7221, _t7222}; k_apply(_t7219, _t7223, 3, NULL, NULL, 0, 889); }); Value v_left_7223 = k_nap(); Value _t7225 = _t7218; v_left_7223 = _t7225; Value _t7226 = ({ Value _t7227 = g_b_m1_slice; Value _t7228 = v_toks_7211; Value _t7229 = ({ Value _t7230 = v_eq_7212; Value _t7231 = k_int(1LL); k_binary(KOP_ADD, _t7230, _t7231, 890); }); Value _t7232 = ({ Value _t7233 = g_b_m1_len; Value _t7234 = v_toks_7211; Value _t7235[] = {_t7234}; k_apply(_t7233, _t7235, 1, NULL, NULL, 0, 890); }); Value _t7236[] = {_t7228, _t7229, _t7232}; k_apply(_t7227, _t7236, 3, NULL, NULL, 0, 890); }); Value v_right_7236 = k_nap(); Value _t7238 = _t7226; v_right_7236 = _t7238; ({ Value _t7239 = ({ Value _t7240 = ({ Value _t7242 = ({ Value _t7244 = ({ Value _t7246 = v_left_7223; Value _t7247 = k_int(0LL); k_index(_t7246, _t7247, 0, 891); }); Value _t7245 = k_string_n("kind", 4); k_index(_t7244, _t7245, 0, 891); }); Value _t7243 = k_string_n("sym", 3); k_binary(KOP_EQ, _t7242, _t7243, 891); }); int _t7241 = k_need_bool(_t7240, "and", 891); (_t7241 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t7248 = ({ Value _t7250 = ({ Value _t7252 = ({ Value _t7254 = v_left_7223; Value _t7255 = k_int(0LL); k_index(_t7254, _t7255, 0, 891); }); Value _t7253 = k_string_n("value", 5); k_index(_t7252, _t7253, 0, 891); }); Value _t7251 = k_string_n("[", 1); k_binary(KOP_EQ, _t7250, _t7251, 891); }); int _t7249 = k_need_bool(_t7248, "or", 891); (_t7249 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t7256 = ({ Value _t7258 = ({ Value _t7260 = v_left_7223; Value _t7261 = k_int(0LL); k_index(_t7260, _t7261, 0, 891); }); Value _t7259 = k_string_n("value", 5); k_index(_t7258, _t7259, 0, 891); }); Value _t7257 = k_string_n("{", 1); k_binary(KOP_EQ, _t7256, _t7257, 891); }), "or", 891))); }), "and", 891))); }); if (_t7239.kind != K_BOOL) k_error(891, "if condition must be true or false"); (_t7239.i ? ({ Value _t7262 = k_bound(g_m1_bind_statement, "bind_statement", 891); Value _t7263 = v_state_7209; Value _t7264 = v_ln_7210; Value _t7265 = v_toks_7211; Value _t7266 = v_left_7223; Value _t7267 = v_right_7236; Value _t7268[] = {_t7263, _t7264, _t7265, _t7266, _t7267}; k_tailcall(_t7262, _t7268, 5, NULL, NULL, 0, 891); }) : ({ Value _t7269 = ({ Value _t7270 = ({ Value _t7272 = ({ Value _t7274 = ({ Value _t7276 = v_left_7223; Value _t7277 = ({ Value _t7278 = ({ Value _t7280 = g_b_m1_len; Value _t7281 = v_left_7223; Value _t7282[] = {_t7281}; k_apply(_t7280, _t7282, 1, NULL, NULL, 0, 891); }); Value _t7279 = k_int(1LL); k_binary(KOP_SUB, _t7278, _t7279, 891); }); k_index(_t7276, _t7277, 0, 891); }); Value _t7275 = k_string_n("value", 5); k_index(_t7274, _t7275, 0, 891); }); Value _t7273 = k_string_n("]", 1); k_binary(KOP_EQ, _t7272, _t7273, 891); }); int _t7271 = k_need_bool(_t7270, "and", 891); (_t7271 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t7283 = ({ Value _t7284 = k_bound(g_m0_any, "any", 891); Value _t7285 = k_make_func(fn_lambda_21, k_capture(0), 0, "<lambda>", 1, fn_lambda_21_params, NULL, NULL, NULL, 0, NULL, 0); Value _t7304 = v_right_7236; Value _t7305[] = {_t7285, _t7304}; k_apply(_t7284, _t7305, 2, NULL, NULL, 0, 891); }); k_bool(!k_need_bool(_t7283, "not", 891)); }), "and", 891))); }); if (_t7269.kind != K_BOOL) k_error(891, "if condition must be true or false"); (_t7269.i ? ({ Value _t7306 = k_bound(g_m1_mutate_statement, "mutate_statement", 891); Value _t7307 = v_state_7209; Value _t7308 = v_ln_7210; Value _t7309 = v_left_7223; Value _t7310 = v_right_7236; Value _t7311[] = {_t7307, _t7308, _t7309, _t7310}; k_tailcall(_t7306, _t7311, 4, NULL, NULL, 0, 891); }) : ({ Value _t7312 = k_bound(g_m1_bind_statement, "bind_statement", 891); Value _t7313 = v_state_7209; Value _t7314 = v_ln_7210; Value _t7315 = v_toks_7211; Value _t7316 = v_left_7223; Value _t7317 = v_right_7236; Value _t7318[] = {_t7313, _t7314, _t7315, _t7316, _t7317}; k_tailcall(_t7312, _t7318, 5, NULL, NULL, 0, 891); })); })); }); });
    }
    _next257: ;
    k_no_match("binding_or_mutate", args, 4, 888);
    return k_nap();
}

static Value fn_m1_mutate_statement(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_7318 = k_nap();
        Value v_ln_7319 = k_nap();
        Value v_left_7320 = k_nap();
        Value v_right_7321 = k_nap();
        Value _t7323 = args[0];
        v_state_7318 = _t7323;
        Value _t7324 = args[1];
        v_ln_7319 = _t7324;
        Value _t7325 = args[2];
        v_left_7320 = _t7325;
        Value _t7326 = args[3];
        v_right_7321 = _t7326;
        return ({ Value _t7327 = ({ Value _t7328 = k_bound(g_m1_unwrap, "unwrap", 894); Value _t7329 = v_state_7318; Value _t7330 = ({ Value _t7331 = k_bound(g_m1_parse_expr_toks, "parse_expr_toks", 894); Value _t7332 = v_left_7320; Value _t7333 = ({ Value _t7334 = v_ln_7319; Value _t7335 = k_string_n("no", 2); k_index(_t7334, _t7335, 0, 894); }); Value _t7336[] = {_t7332, _t7333}; k_apply(_t7331, _t7336, 2, NULL, NULL, 0, 894); }); Value _t7337 = ({ Value _t7338 = v_ln_7319; Value _t7339 = k_string_n("no", 2); k_index(_t7338, _t7339, 0, 894); }); Value _t7340[] = {_t7329, _t7330, _t7337}; k_apply(_t7328, _t7340, 3, NULL, NULL, 0, 894); }); Value v_obj_7340 = k_nap(); Value _t7342 = _t7327; v_obj_7340 = _t7342; ({ Value _t7343 = ({ Value _t7344 = ({ Value _t7346 = v_obj_7340; Value _t7347 = k_string_n("kind", 4); k_index(_t7346, _t7347, 0, 895); }); Value _t7345 = k_string_n("index", 5); k_binary(KOP_EQ, _t7344, _t7345, 895); }); if (_t7343.kind != K_BOOL) k_error(895, "if condition must be true or false"); (_t7343.i ? ({ Value _t7348 = k_bound(g_m1_make_node, "make_node", 895); Value _t7349 = k_string_n("mutate", 6); Value _t7350 = ({ Value _t7351 = v_obj_7340; Value _t7352 = k_string_n("a", 1); k_index(_t7351, _t7352, 0, 895); }); Value _t7353 = ({ Value _t7354 = v_obj_7340; Value _t7355 = k_string_n("b", 1); k_index(_t7354, _t7355, 0, 895); }); Value _t7356 = ({ Value _t7357 = k_bound(g_m1_unwrap, "unwrap", 895); Value _t7358 = v_state_7318; Value _t7359 = ({ Value _t7360 = k_bound(g_m1_parse_expr_toks, "parse_expr_toks", 895); Value _t7361 = v_right_7321; Value _t7362 = ({ Value _t7363 = v_ln_7319; Value _t7364 = k_string_n("no", 2); k_index(_t7363, _t7364, 0, 895); }); Value _t7365[] = {_t7361, _t7362}; k_apply(_t7360, _t7365, 2, NULL, NULL, 0, 895); }); Value _t7366 = ({ Value _t7367 = v_ln_7319; Value _t7368 = k_string_n("no", 2); k_index(_t7367, _t7368, 0, 895); }); Value _t7369[] = {_t7358, _t7359, _t7366}; k_apply(_t7357, _t7369, 3, NULL, NULL, 0, 895); }); Value _t7370 = k_bound(g_m1_nap_value, "nap_value", 895); Value _t7371 = ({ Value _t7372 = v_ln_7319; Value _t7373 = k_string_n("no", 2); k_index(_t7372, _t7373, 0, 895); }); Value _t7374[] = {_t7349, _t7350, _t7353, _t7356, _t7370, _t7371}; k_tailcall(_t7348, _t7374, 6, NULL, NULL, 0, 895); }) : ({ Value _t7375 = k_bound(g_m1_bind_fallback, "bind_fallback", 895); Value _t7376 = v_state_7318; Value _t7377 = v_ln_7319; Value _t7378 = v_left_7320; Value _t7379 = v_right_7321; Value _t7380[] = {_t7376, _t7377, _t7378, _t7379}; k_tailcall(_t7375, _t7380, 4, NULL, NULL, 0, 895); })); }); });
    }
    _next259: ;
    k_no_match("mutate_statement", args, 4, 893);
    return k_nap();
}

static Value fn_m1_bind_statement(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_7380 = k_nap();
        Value v_ln_7381 = k_nap();
        Value v_toks_7382 = k_nap();
        Value v_left_7383 = k_nap();
        Value v_right_7384 = k_nap();
        Value _t7386 = args[0];
        v_state_7380 = _t7386;
        Value _t7387 = args[1];
        v_ln_7381 = _t7387;
        Value _t7388 = args[2];
        v_toks_7382 = _t7388;
        Value _t7389 = args[3];
        v_left_7383 = _t7389;
        Value _t7390 = args[4];
        v_right_7384 = _t7390;
        return ({ Value _t7391 = ({ Value _t7392 = k_bound(g_m1_make_parser, "make_parser", 898); Value _t7393 = ({ Value _t7394 = v_left_7383; Value _t7395 = ({ Value _t7396 = ({ Value _t7397 = k_bound(g_m1_make_tok, "make_tok", 898); Value _t7398 = k_string_n("eof", 3); Value _t7399 = k_bound(g_m1_nap_value, "nap_value", 898); Value _t7400 = ({ Value _t7401 = v_ln_7381; Value _t7402 = k_string_n("no", 2); k_index(_t7401, _t7402, 0, 898); }); Value _t7403 = k_int(0LL); Value _t7404 = k_int(0LL); Value _t7405[] = {_t7398, _t7399, _t7400, _t7403, _t7404}; k_apply(_t7397, _t7405, 5, NULL, NULL, 0, 898); }); Value _t7406[] = {_t7396}; k_list_from(_t7406, 1); }); k_binary(KOP_CONCAT, _t7394, _t7395, 898); }); Value _t7407 = ({ Value _t7408 = v_ln_7381; Value _t7409 = k_string_n("no", 2); k_index(_t7408, _t7409, 0, 898); }); Value _t7410[] = {_t7393, _t7407}; k_apply(_t7392, _t7410, 2, NULL, NULL, 0, 898); }); Value v_p_7410 = k_nap(); Value _t7412 = _t7391; v_p_7410 = _t7412; Value _t7413 = ({ Value _t7414 = k_bound(g_m1_parse_pattern, "parse_pattern", 899); Value _t7415 = v_p_7410; Value _t7416[] = {_t7415}; k_apply(_t7414, _t7416, 1, NULL, NULL, 0, 899); }); Value v_pattern_7416 = k_nap(); Value _t7418 = _t7413; v_pattern_7416 = _t7418; ({ Value _t7419 = ({ Value _t7420 = ({ Value _t7422 = k_bound(g_m1_is_nap, "is_nap", 900); Value _t7423 = ({ Value _t7424 = v_p_7410; Value _t7425 = k_string_n("error", 5); k_index(_t7424, _t7425, 0, 900); }); Value _t7426[] = {_t7423}; k_apply(_t7422, _t7426, 1, NULL, NULL, 0, 900); }); int _t7421 = k_need_bool(_t7420, "and", 900); (_t7421 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t7427 = ({ Value _t7429 = ({ Value _t7431 = k_bound(g_m1_peek_tok, "peek_tok", 900); Value _t7432 = v_p_7410; Value _t7433[] = {_t7432}; k_apply(_t7431, _t7433, 1, NULL, NULL, 0, 900); }); Value _t7430 = k_string_n("kind", 4); k_index(_t7429, _t7430, 0, 900); }); Value _t7428 = k_string_n("eof", 3); k_binary(KOP_EQ, _t7427, _t7428, 900); }), "and", 900))); }); if (_t7419.kind != K_BOOL) k_error(900, "if condition must be true or false"); (_t7419.i ? ({ Value _t7434 = k_bound(g_m1_make_node, "make_node", 900); Value _t7435 = k_string_n("bind", 4); Value _t7436 = v_pattern_7416; Value _t7437 = ({ Value _t7438 = k_bound(g_m1_unwrap, "unwrap", 900); Value _t7439 = v_state_7380; Value _t7440 = ({ Value _t7441 = k_bound(g_m1_parse_expr_toks, "parse_expr_toks", 900); Value _t7442 = v_right_7384; Value _t7443 = ({ Value _t7444 = v_ln_7381; Value _t7445 = k_string_n("no", 2); k_index(_t7444, _t7445, 0, 900); }); Value _t7446[] = {_t7442, _t7443}; k_apply(_t7441, _t7446, 2, NULL, NULL, 0, 900); }); Value _t7447 = ({ Value _t7448 = v_ln_7381; Value _t7449 = k_string_n("no", 2); k_index(_t7448, _t7449, 0, 900); }); Value _t7450[] = {_t7439, _t7440, _t7447}; k_apply(_t7438, _t7450, 3, NULL, NULL, 0, 900); }); Value _t7451 = k_bound(g_m1_nap_value, "nap_value", 900); Value _t7452 = k_bound(g_m1_nap_value, "nap_value", 900); Value _t7453 = ({ Value _t7454 = v_ln_7381; Value _t7455 = k_string_n("no", 2); k_index(_t7454, _t7455, 0, 900); }); Value _t7456[] = {_t7435, _t7436, _t7437, _t7451, _t7452, _t7453}; k_tailcall(_t7434, _t7456, 6, NULL, NULL, 0, 900); }) : ({ Value _t7457 = k_bound(g_m1_make_node, "make_node", 900); Value _t7458 = k_string_n("expr", 4); Value _t7459 = ({ Value _t7460 = k_bound(g_m1_unwrap, "unwrap", 900); Value _t7461 = v_state_7380; Value _t7462 = ({ Value _t7463 = k_bound(g_m1_parse_expr_toks, "parse_expr_toks", 900); Value _t7464 = v_toks_7382; Value _t7465 = ({ Value _t7466 = v_ln_7381; Value _t7467 = k_string_n("no", 2); k_index(_t7466, _t7467, 0, 900); }); Value _t7468[] = {_t7464, _t7465}; k_apply(_t7463, _t7468, 2, NULL, NULL, 0, 900); }); Value _t7469 = ({ Value _t7470 = v_ln_7381; Value _t7471 = k_string_n("no", 2); k_index(_t7470, _t7471, 0, 900); }); Value _t7472[] = {_t7461, _t7462, _t7469}; k_apply(_t7460, _t7472, 3, NULL, NULL, 0, 900); }); Value _t7473 = k_bound(g_m1_nap_value, "nap_value", 900); Value _t7474 = k_bound(g_m1_nap_value, "nap_value", 900); Value _t7475 = k_bound(g_m1_nap_value, "nap_value", 900); Value _t7476 = ({ Value _t7477 = v_ln_7381; Value _t7478 = k_string_n("no", 2); k_index(_t7477, _t7478, 0, 900); }); Value _t7479[] = {_t7458, _t7459, _t7473, _t7474, _t7475, _t7476}; k_tailcall(_t7457, _t7479, 6, NULL, NULL, 0, 900); })); }); });
    }
    _next260: ;
    k_no_match("bind_statement", args, 5, 897);
    return k_nap();
}

static Value fn_m1_bind_fallback(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_7479 = k_nap();
        Value v_ln_7480 = k_nap();
        Value v_left_7481 = k_nap();
        Value v_right_7482 = k_nap();
        Value _t7484 = args[0];
        v_state_7479 = _t7484;
        Value _t7485 = args[1];
        v_ln_7480 = _t7485;
        Value _t7486 = args[2];
        v_left_7481 = _t7486;
        Value _t7487 = args[3];
        v_right_7482 = _t7487;
        return ({  ({ Value _t7488 = k_bound(g_m1_make_node, "make_node", 903); Value _t7489 = k_string_n("expr", 4); Value _t7490 = ({ Value _t7491 = k_bound(g_m1_unwrap, "unwrap", 903); Value _t7492 = v_state_7479; Value _t7493 = ({ Value _t7494 = k_bound(g_m1_parse_expr_toks, "parse_expr_toks", 903); Value _t7495 = ({ Value _t7496 = ({ Value _t7498 = v_left_7481; Value _t7499 = ({ Value _t7500 = ({ Value _t7501 = k_bound(g_m1_make_tok, "make_tok", 903); Value _t7502 = k_string_n("sym", 3); Value _t7503 = k_string_n("=", 1); Value _t7504 = ({ Value _t7505 = v_ln_7480; Value _t7506 = k_string_n("no", 2); k_index(_t7505, _t7506, 0, 903); }); Value _t7507 = k_int(0LL); Value _t7508 = k_int(0LL); Value _t7509[] = {_t7502, _t7503, _t7504, _t7507, _t7508}; k_apply(_t7501, _t7509, 5, NULL, NULL, 0, 903); }); Value _t7510[] = {_t7500}; k_list_from(_t7510, 1); }); k_binary(KOP_CONCAT, _t7498, _t7499, 903); }); Value _t7497 = v_right_7482; k_binary(KOP_CONCAT, _t7496, _t7497, 903); }); Value _t7511 = ({ Value _t7512 = v_ln_7480; Value _t7513 = k_string_n("no", 2); k_index(_t7512, _t7513, 0, 903); }); Value _t7514[] = {_t7495, _t7511}; k_apply(_t7494, _t7514, 2, NULL, NULL, 0, 903); }); Value _t7515 = ({ Value _t7516 = v_ln_7480; Value _t7517 = k_string_n("no", 2); k_index(_t7516, _t7517, 0, 903); }); Value _t7518[] = {_t7492, _t7493, _t7515}; k_apply(_t7491, _t7518, 3, NULL, NULL, 0, 903); }); Value _t7519 = k_bound(g_m1_nap_value, "nap_value", 903); Value _t7520 = k_bound(g_m1_nap_value, "nap_value", 903); Value _t7521 = k_bound(g_m1_nap_value, "nap_value", 903); Value _t7522 = ({ Value _t7523 = v_ln_7480; Value _t7524 = k_string_n("no", 2); k_index(_t7523, _t7524, 0, 903); }); Value _t7525[] = {_t7489, _t7490, _t7519, _t7520, _t7521, _t7522}; k_tailcall(_t7488, _t7525, 6, NULL, NULL, 0, 903); }); });
    }
    _next261: ;
    k_no_match("bind_fallback", args, 4, 902);
    return k_nap();
}

static Value fn_m1_make_module(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_name_7525 = k_nap();
        Value v_path_7526 = k_nap();
        Value _t7528 = args[0];
        v_name_7525 = _t7528;
        Value _t7529 = args[1];
        v_path_7526 = _t7529;
        return ({ Value _t7530 = ({ Value _t7531[] = {k_nap()}; Value _t7532[] = {k_nap()}; k_dict_from(_t7531, _t7532, 0, 907); }); Value v_d_7532 = k_nap(); Value _t7534 = _t7530; v_d_7532 = _t7534; Value _t7535 = v_d_7532; Value _t7536 = k_string_n("name", 4); Value _t7537 = v_name_7525; k_mutate(_t7535, _t7536, _t7537, 908); Value _t7538 = v_d_7532; Value _t7539 = k_string_n("path", 4); Value _t7540 = v_path_7526; k_mutate(_t7538, _t7539, _t7540, 909); Value _t7541 = v_d_7532; Value _t7542 = k_string_n("globals", 7); Value _t7543 = ({ Value _t7544[] = {k_nap()}; Value _t7545[] = {k_nap()}; k_dict_from(_t7544, _t7545, 0, 910); }); k_mutate(_t7541, _t7542, _t7543, 910); Value _t7546 = v_d_7532; Value _t7547 = k_string_n("namespaces", 10); Value _t7548 = ({ Value _t7549[] = {k_nap()}; Value _t7550[] = {k_nap()}; k_dict_from(_t7549, _t7550, 0, 911); }); k_mutate(_t7546, _t7547, _t7548, 911); Value _t7551 = v_d_7532; Value _t7552 = k_string_n("presets", 7); Value _t7553 = ({ Value _t7554[] = {k_nap()}; Value _t7555[] = {k_nap()}; k_dict_from(_t7554, _t7555, 0, 912); }); k_mutate(_t7551, _t7552, _t7553, 912); Value _t7556 = v_d_7532; Value _t7557 = k_string_n("tests", 5); Value _t7558 = ({ Value _t7559[] = {k_nap()}; k_list_from(_t7559, 0); }); k_mutate(_t7556, _t7557, _t7558, 913); v_d_7532; });
    }
    _next262: ;
    k_no_match("make_module", args, 2, 906);
    return k_nap();
}

static Value fn_lambda_22(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_param_7607 = k_nap();
        Value _t7609 = args[0];
        v_param_7607 = _t7609;
        return ({ Value _t7610 = ({ Value _t7611 = ({ Value _t7613 = ({ Value _t7615 = v_param_7607; Value _t7616 = k_int(0LL); k_index(_t7615, _t7616, 0, 925); }); Value _t7614 = k_string_n("kind", 4); k_index(_t7613, _t7614, 0, 925); }); Value _t7612 = k_string_n("pvar", 4); k_binary(KOP_EQ, _t7611, _t7612, 925); }); if (_t7610.kind != K_BOOL) k_error(925, "if condition must be true or false"); (_t7610.i ? ({ Value _t7617 = ({ Value _t7619 = v_param_7607; Value _t7620 = k_int(0LL); k_index(_t7619, _t7620, 0, 925); }); Value _t7618 = k_string_n("a", 1); k_index(_t7617, _t7618, 0, 925); }) : k_bound(g_m1_nap_value, "nap_value", 925)); });
    }
    _next264: ;
    k_no_match("<lambda>", args, 1, 925);
    return k_nap();
}

static Value fn_lambda_23(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_param_7661 = k_nap();
        Value _t7663 = args[0];
        v_param_7661 = _t7663;
        return ({ Value _t7664 = ({ Value _t7666 = ({ Value _t7668 = ({ Value _t7670 = v_param_7661; Value _t7671 = k_int(0LL); k_index(_t7670, _t7671, 0, 927); }); Value _t7669 = k_string_n("kind", 4); k_index(_t7668, _t7669, 0, 927); }); Value _t7667 = k_string_n("pvar", 4); k_binary(KOP_EQ, _t7666, _t7667, 927); }); int _t7665 = k_need_bool(_t7664, "or", 927); (_t7665 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t7672 = ({ Value _t7674 = ({ Value _t7676 = v_param_7661; Value _t7677 = k_int(0LL); k_index(_t7676, _t7677, 0, 927); }); Value _t7675 = k_string_n("kind", 4); k_index(_t7674, _t7675, 0, 927); }); Value _t7673 = k_string_n("pwild", 5); k_binary(KOP_EQ, _t7672, _t7673, 927); }), "or", 927))); });
    }
    _next265: ;
    k_no_match("<lambda>", args, 1, 927);
    return k_nap();
}

static Value fn_m1_make_function(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_name_7559 = k_nap();
        Value v_rules_7560 = k_nap();
        Value v_module_7561 = k_nap();
        Value v_ann_7562 = k_nap();
        Value v_env_7563 = k_nap();
        Value _t7565 = args[0];
        v_name_7559 = _t7565;
        Value _t7566 = args[1];
        v_rules_7560 = _t7566;
        Value _t7567 = args[2];
        v_module_7561 = _t7567;
        Value _t7568 = args[3];
        v_ann_7562 = _t7568;
        Value _t7569 = args[4];
        v_env_7563 = _t7569;
        return ({ Value _t7570 = ({ Value _t7571[] = {k_nap()}; Value _t7572[] = {k_nap()}; k_dict_from(_t7571, _t7572, 0, 917); }); Value v_d_7572 = k_nap(); Value _t7574 = _t7570; v_d_7572 = _t7574; Value _t7575 = v_d_7572; Value _t7576 = k_string_n("__kalang", 8); Value _t7577 = k_string_n("function", 8); k_mutate(_t7575, _t7576, _t7577, 918); Value _t7578 = v_d_7572; Value _t7579 = k_string_n("name", 4); Value _t7580 = v_name_7559; k_mutate(_t7578, _t7579, _t7580, 919); Value _t7581 = v_d_7572; Value _t7582 = k_string_n("rules", 5); Value _t7583 = v_rules_7560; k_mutate(_t7581, _t7582, _t7583, 920); Value _t7584 = v_d_7572; Value _t7585 = k_string_n("module", 6); Value _t7586 = v_module_7561; k_mutate(_t7584, _t7585, _t7586, 921); Value _t7587 = v_d_7572; Value _t7588 = k_string_n("annotation", 10); Value _t7589 = v_ann_7562; k_mutate(_t7587, _t7588, _t7589, 922); Value _t7590 = v_d_7572; Value _t7591 = k_string_n("env", 3); Value _t7592 = v_env_7563; k_mutate(_t7590, _t7591, _t7592, 923); Value _t7593 = v_d_7572; Value _t7594 = k_string_n("arity", 5); Value _t7595 = ({ Value _t7596 = g_b_m1_len; Value _t7597 = ({ Value _t7598 = ({ Value _t7600 = v_rules_7560; Value _t7601 = k_int(0LL); k_index(_t7600, _t7601, 0, 924); }); Value _t7599 = k_string_n("a", 1); k_index(_t7598, _t7599, 0, 924); }); Value _t7602[] = {_t7597}; k_apply(_t7596, _t7602, 1, NULL, NULL, 0, 924); }); k_mutate(_t7593, _t7594, _t7595, 924); Value _t7603 = v_d_7572; Value _t7604 = k_string_n("param_names", 11); Value _t7605 = ({ Value _t7606 = k_bound(g_m0_map, "map", 925); Value _t7607 = k_make_func(fn_lambda_22, k_capture(0), 0, "<lambda>", 1, fn_lambda_22_params, NULL, NULL, NULL, 0, NULL, 0); Value _t7621 = ({ Value _t7622 = ({ Value _t7624 = v_rules_7560; Value _t7625 = k_int(0LL); k_index(_t7624, _t7625, 0, 925); }); Value _t7623 = k_string_n("a", 1); k_index(_t7622, _t7623, 0, 925); }); Value _t7626[] = {_t7607, _t7621}; k_apply(_t7606, _t7626, 2, NULL, NULL, 0, 925); }); k_mutate(_t7603, _t7604, _t7605, 925); Value _t7627 = v_d_7572; Value _t7628 = k_string_n("defaults", 8); Value _t7629 = ({ Value _t7630 = k_bound(g_m1_collect_defaults, "collect_defaults", 926); Value _t7631 = ({ Value _t7632 = ({ Value _t7634 = v_rules_7560; Value _t7635 = k_int(0LL); k_index(_t7634, _t7635, 0, 926); }); Value _t7633 = k_string_n("a", 1); k_index(_t7632, _t7633, 0, 926); }); Value _t7636 = k_int(0LL); Value _t7637 = ({ Value _t7638[] = {k_nap()}; Value _t7639[] = {k_nap()}; k_dict_from(_t7638, _t7639, 0, 926); }); Value _t7640[] = {_t7631, _t7636, _t7637}; k_apply(_t7630, _t7640, 3, NULL, NULL, 0, 926); }); k_mutate(_t7627, _t7628, _t7629, 926); Value _t7641 = ({ Value _t7642 = ({ Value _t7644 = ({ Value _t7646 = ({ Value _t7648 = ({ Value _t7650 = g_b_m1_len; Value _t7651 = v_rules_7560; Value _t7652[] = {_t7651}; k_apply(_t7650, _t7652, 1, NULL, NULL, 0, 927); }); Value _t7649 = k_int(1LL); k_binary(KOP_EQ, _t7648, _t7649, 927); }); int _t7647 = k_need_bool(_t7646, "and", 927); (_t7647 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t7653 = k_bound(g_m1_is_nap, "is_nap", 927); Value _t7654 = ({ Value _t7655 = ({ Value _t7657 = v_rules_7560; Value _t7658 = k_int(0LL); k_index(_t7657, _t7658, 0, 927); }); Value _t7656 = k_string_n("b", 1); k_index(_t7655, _t7656, 0, 927); }); Value _t7659[] = {_t7654}; k_apply(_t7653, _t7659, 1, NULL, NULL, 0, 927); }), "and", 927))); }); int _t7645 = k_need_bool(_t7644, "and", 927); (_t7645 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t7660 = k_bound(g_m0_all, "all", 927); Value _t7661 = k_make_func(fn_lambda_23, k_capture(0), 0, "<lambda>", 1, fn_lambda_23_params, NULL, NULL, NULL, 0, NULL, 0); Value _t7678 = ({ Value _t7679 = ({ Value _t7681 = v_rules_7560; Value _t7682 = k_int(0LL); k_index(_t7681, _t7682, 0, 927); }); Value _t7680 = k_string_n("a", 1); k_index(_t7679, _t7680, 0, 927); }); Value _t7683[] = {_t7661, _t7678}; k_apply(_t7660, _t7683, 2, NULL, NULL, 0, 927); }), "and", 927))); }); int _t7643 = k_need_bool(_t7642, "and", 927); (_t7643 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t7684 = k_bound(g_m1_unique_names, "unique_names", 927); Value _t7685 = ({ Value _t7686 = v_d_7572; Value _t7687 = k_string_n("param_names", 11); k_index(_t7686, _t7687, 0, 927); }); Value _t7688 = k_int(0LL); Value _t7689 = ({ Value _t7690[] = {k_nap()}; Value _t7691[] = {k_nap()}; k_dict_from(_t7690, _t7691, 0, 927); }); Value _t7692[] = {_t7685, _t7688, _t7689}; k_apply(_t7684, _t7692, 3, NULL, NULL, 0, 927); }), "and", 927))); }); Value v_simple_7692 = k_nap(); Value _t7694 = _t7641; v_simple_7692 = _t7694; Value _t7695 = v_d_7572; Value _t7696 = k_string_n("simple", 6); Value _t7697 = v_simple_7692; k_mutate(_t7695, _t7696, _t7697, 928); v_d_7572; });
    }
    _next263: ;
    k_no_match("make_function", args, 5, 916);
    return k_nap();
}

static Value fn_m1_collect_defaults(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_params_7697 = k_nap();
        Value v_i_7698 = k_nap();
        Value v_acc_7699 = k_nap();
        Value _t7701 = args[0];
        v_params_7697 = _t7701;
        Value _t7702 = args[1];
        v_i_7698 = _t7702;
        Value _t7703 = args[2];
        v_acc_7699 = _t7703;
        return ({  ({ Value _t7704 = ({ Value _t7705 = v_i_7698; Value _t7706 = ({ Value _t7707 = g_b_m1_len; Value _t7708 = v_params_7697; Value _t7709[] = {_t7708}; k_apply(_t7707, _t7709, 1, NULL, NULL, 0, 932); }); k_binary(KOP_GE, _t7705, _t7706, 932); }); if (_t7704.kind != K_BOOL) k_error(932, "if condition must be true or false"); (_t7704.i ? v_acc_7699 : ({ Value _t7710 = k_bound(g_m1_collect_default, "collect_default", 932); Value _t7711 = v_params_7697; Value _t7712 = v_i_7698; Value _t7713 = v_acc_7699; Value _t7714[] = {_t7711, _t7712, _t7713}; k_tailcall(_t7710, _t7714, 3, NULL, NULL, 0, 932); })); }); });
    }
    _next266: ;
    k_no_match("collect_defaults", args, 3, 931);
    return k_nap();
}

static Value fn_m1_collect_default(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_params_7714 = k_nap();
        Value v_i_7715 = k_nap();
        Value v_acc_7716 = k_nap();
        Value _t7718 = args[0];
        v_params_7714 = _t7718;
        Value _t7719 = args[1];
        v_i_7715 = _t7719;
        Value _t7720 = args[2];
        v_acc_7716 = _t7720;
        return ({  ({ Value _t7721 = ({ Value _t7722 = k_bound(g_m1_is_nap, "is_nap", 935); Value _t7723 = ({ Value _t7724 = ({ Value _t7726 = v_params_7714; Value _t7727 = v_i_7715; k_index(_t7726, _t7727, 0, 935); }); Value _t7725 = k_int(1LL); k_index(_t7724, _t7725, 0, 935); }); Value _t7728[] = {_t7723}; k_apply(_t7722, _t7728, 1, NULL, NULL, 0, 935); }); if (_t7721.kind != K_BOOL) k_error(935, "if condition must be true or false"); (_t7721.i ? ({ Value _t7729 = k_bound(g_m1_collect_defaults, "collect_defaults", 935); Value _t7730 = v_params_7714; Value _t7731 = ({ Value _t7732 = v_i_7715; Value _t7733 = k_int(1LL); k_binary(KOP_ADD, _t7732, _t7733, 935); }); Value _t7734 = v_acc_7716; Value _t7735[] = {_t7730, _t7731, _t7734}; k_tailcall(_t7729, _t7735, 3, NULL, NULL, 0, 935); }) : ({ Value _t7736 = k_bound(g_m1_store_default, "store_default", 935); Value _t7737 = v_params_7714; Value _t7738 = v_i_7715; Value _t7739 = v_acc_7716; Value _t7740[] = {_t7737, _t7738, _t7739}; k_tailcall(_t7736, _t7740, 3, NULL, NULL, 0, 935); })); }); });
    }
    _next267: ;
    k_no_match("collect_default", args, 3, 934);
    return k_nap();
}

static Value fn_m1_store_default(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_params_7740 = k_nap();
        Value v_i_7741 = k_nap();
        Value v_acc_7742 = k_nap();
        Value _t7744 = args[0];
        v_params_7740 = _t7744;
        Value _t7745 = args[1];
        v_i_7741 = _t7745;
        Value _t7746 = args[2];
        v_acc_7742 = _t7746;
        return ({ Value _t7747 = v_acc_7742; Value _t7748 = ({ Value _t7750 = g_b_m1_text; Value _t7751 = v_i_7741; Value _t7752[] = {_t7751}; k_apply(_t7750, _t7752, 1, NULL, NULL, 0, 938); }); Value _t7749 = ({ Value _t7753 = ({ Value _t7755 = v_params_7740; Value _t7756 = v_i_7741; k_index(_t7755, _t7756, 0, 938); }); Value _t7754 = k_int(1LL); k_index(_t7753, _t7754, 0, 938); }); k_mutate(_t7747, _t7748, _t7749, 938); ({ Value _t7757 = k_bound(g_m1_collect_defaults, "collect_defaults", 939); Value _t7758 = v_params_7740; Value _t7759 = ({ Value _t7760 = v_i_7741; Value _t7761 = k_int(1LL); k_binary(KOP_ADD, _t7760, _t7761, 939); }); Value _t7762 = v_acc_7742; Value _t7763[] = {_t7758, _t7759, _t7762}; k_tailcall(_t7757, _t7763, 3, NULL, NULL, 0, 939); }); });
    }
    _next268: ;
    k_no_match("store_default", args, 3, 937);
    return k_nap();
}

static Value fn_m1_make_builtin(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_name_7763 = k_nap();
        Value _t7765 = args[0];
        v_name_7763 = _t7765;
        return ({ Value _t7766 = ({ Value _t7767[] = {k_nap()}; Value _t7768[] = {k_nap()}; k_dict_from(_t7767, _t7768, 0, 942); }); Value v_d_7768 = k_nap(); Value _t7770 = _t7766; v_d_7768 = _t7770; Value _t7771 = v_d_7768; Value _t7772 = k_string_n("__kalang", 8); Value _t7773 = k_string_n("builtin", 7); k_mutate(_t7771, _t7772, _t7773, 943); Value _t7774 = v_d_7768; Value _t7775 = k_string_n("name", 4); Value _t7776 = v_name_7763; k_mutate(_t7774, _t7775, _t7776, 944); v_d_7768; });
    }
    _next269: ;
    k_no_match("make_builtin", args, 1, 941);
    return k_nap();
}

static Value fn_m1_lookup_name(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_env_7776 = k_nap();
        Value v_module_7777 = k_nap();
        Value v_name_7778 = k_nap();
        Value v_line_7779 = k_nap();
        Value _t7781 = args[0];
        v_env_7776 = _t7781;
        Value _t7782 = args[1];
        v_module_7777 = _t7782;
        Value _t7783 = args[2];
        v_name_7778 = _t7783;
        Value _t7784 = args[3];
        v_line_7779 = _t7784;
        return ({ Value _t7785 = ({ Value _t7786 = k_bound(g_m1_lookup_scopes, "lookup_scopes", 952); Value _t7787 = v_env_7776; Value _t7788 = v_name_7778; Value _t7789 = k_int(0LL); Value _t7790[] = {_t7787, _t7788, _t7789}; k_apply(_t7786, _t7790, 3, NULL, NULL, 0, 952); }); Value v_found_7790 = k_nap(); Value _t7792 = _t7785; v_found_7790 = _t7792; ({ Value _t7793 = ({ Value _t7794 = k_bound(g_m1_is_tagged, "is_tagged", 953); Value _t7795 = v_found_7790; Value _t7796 = k_string_n("ok", 2); Value _t7797[] = {_t7795, _t7796}; k_apply(_t7794, _t7797, 2, NULL, NULL, 0, 953); }); if (_t7793.kind != K_BOOL) k_error(953, "if condition must be true or false"); (_t7793.i ? v_found_7790 : ({ Value _t7798 = ({ Value _t7799 = g_b_m1_has; Value _t7800 = ({ Value _t7801 = v_module_7777; Value _t7802 = k_string_n("globals", 7); k_index(_t7801, _t7802, 0, 953); }); Value _t7803 = v_name_7778; Value _t7804[] = {_t7800, _t7803}; k_apply(_t7799, _t7804, 2, NULL, NULL, 0, 953); }); if (_t7798.kind != K_BOOL) k_error(953, "if condition must be true or false"); (_t7798.i ? ({ Value _t7805 = k_bound(g_m1_make_tag, "make_tag", 953); Value _t7806 = k_string_n("ok", 2); Value _t7807 = ({ Value _t7808 = ({ Value _t7810 = v_module_7777; Value _t7811 = k_string_n("globals", 7); k_index(_t7810, _t7811, 0, 953); }); Value _t7809 = v_name_7778; k_index(_t7808, _t7809, 0, 953); }); Value _t7812[] = {_t7806, _t7807}; k_tailcall(_t7805, _t7812, 2, NULL, NULL, 0, 953); }) : ({ Value _t7813 = ({ Value _t7814 = g_b_m1_has; Value _t7815 = k_bound(g_m1_builtin_set, "builtin_set", 953); Value _t7816 = v_name_7778; Value _t7817[] = {_t7815, _t7816}; k_apply(_t7814, _t7817, 2, NULL, NULL, 0, 953); }); if (_t7813.kind != K_BOOL) k_error(953, "if condition must be true or false"); (_t7813.i ? ({ Value _t7818 = k_bound(g_m1_make_tag, "make_tag", 953); Value _t7819 = k_string_n("ok", 2); Value _t7820 = ({ Value _t7821 = k_bound(g_m1_make_builtin, "make_builtin", 953); Value _t7822 = v_name_7778; Value _t7823[] = {_t7822}; k_apply(_t7821, _t7823, 1, NULL, NULL, 0, 953); }); Value _t7824[] = {_t7819, _t7820}; k_tailcall(_t7818, _t7824, 2, NULL, NULL, 0, 953); }) : ({ Value _t7825 = k_bound(g_m1_make_tag, "make_tag", 953); Value _t7826 = k_string_n("err", 3); Value _t7827 = ({ Value _t7828 = ({ Value _t7830 = ({ Value _t7832 = k_string_n("unbound name: ", 14); Value _t7833 = v_name_7778; k_binary(KOP_CONCAT, _t7832, _t7833, 953); }); Value _t7831 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t7830, _t7831, 953); }); Value _t7829 = ({ Value _t7834 = g_b_m1_text; Value _t7835 = v_line_7779; Value _t7836[] = {_t7835}; k_apply(_t7834, _t7836, 1, NULL, NULL, 0, 953); }); k_binary(KOP_CONCAT, _t7828, _t7829, 953); }); Value _t7837[] = {_t7826, _t7827}; k_tailcall(_t7825, _t7837, 2, NULL, NULL, 0, 953); })); })); })); }); });
    }
    _next270: ;
    k_no_match("lookup_name", args, 4, 951);
    return k_nap();
}

static Value fn_m1_lookup_scopes(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_env_7837 = k_nap();
        Value v_name_7838 = k_nap();
        Value v_i_7839 = k_nap();
        Value _t7841 = args[0];
        v_env_7837 = _t7841;
        Value _t7842 = args[1];
        v_name_7838 = _t7842;
        Value _t7843 = args[2];
        v_i_7839 = _t7843;
        return ({  ({ Value _t7844 = ({ Value _t7845 = v_i_7839; Value _t7846 = ({ Value _t7847 = g_b_m1_len; Value _t7848 = v_env_7837; Value _t7849[] = {_t7848}; k_apply(_t7847, _t7849, 1, NULL, NULL, 0, 956); }); k_binary(KOP_GE, _t7845, _t7846, 956); }); if (_t7844.kind != K_BOOL) k_error(956, "if condition must be true or false"); (_t7844.i ? ({ Value _t7850 = k_bound(g_m1_make_tag, "make_tag", 956); Value _t7851 = k_string_n("err", 3); Value _t7852 = k_bound(g_m1_nap_value, "nap_value", 956); Value _t7853[] = {_t7851, _t7852}; k_tailcall(_t7850, _t7853, 2, NULL, NULL, 0, 956); }) : ({ Value _t7854 = ({ Value _t7855 = g_b_m1_has; Value _t7856 = ({ Value _t7857 = v_env_7837; Value _t7858 = v_i_7839; k_index(_t7857, _t7858, 0, 956); }); Value _t7859 = v_name_7838; Value _t7860[] = {_t7856, _t7859}; k_apply(_t7855, _t7860, 2, NULL, NULL, 0, 956); }); if (_t7854.kind != K_BOOL) k_error(956, "if condition must be true or false"); (_t7854.i ? ({ Value _t7861 = k_bound(g_m1_make_tag, "make_tag", 956); Value _t7862 = k_string_n("ok", 2); Value _t7863 = ({ Value _t7864 = ({ Value _t7866 = v_env_7837; Value _t7867 = v_i_7839; k_index(_t7866, _t7867, 0, 956); }); Value _t7865 = v_name_7838; k_index(_t7864, _t7865, 0, 956); }); Value _t7868[] = {_t7862, _t7863}; k_tailcall(_t7861, _t7868, 2, NULL, NULL, 0, 956); }) : ({ Value _t7869 = k_bound(g_m1_lookup_scopes, "lookup_scopes", 956); Value _t7870 = v_env_7837; Value _t7871 = v_name_7838; Value _t7872 = ({ Value _t7873 = v_i_7839; Value _t7874 = k_int(1LL); k_binary(KOP_ADD, _t7873, _t7874, 956); }); Value _t7875[] = {_t7870, _t7871, _t7872}; k_tailcall(_t7869, _t7875, 3, NULL, NULL, 0, 956); })); })); }); });
    }
    _next271: ;
    k_no_match("lookup_scopes", args, 3, 955);
    return k_nap();
}

static Value fn_m1_eval_node(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_7875 = k_nap();
        Value v_env_7876 = k_nap();
        Value v_module_7877 = k_nap();
        Value v_tail_7878 = k_nap();
        Value _t7880 = args[0];
        v_node_7875 = _t7880;
        Value _t7881 = args[1];
        v_env_7876 = _t7881;
        Value _t7882 = args[2];
        v_module_7877 = _t7882;
        Value _t7883 = args[3];
        v_tail_7878 = _t7883;
        return ({ Value _t7884 = ({ Value _t7885 = v_node_7875; Value _t7886 = k_string_n("kind", 4); k_index(_t7885, _t7886, 0, 959); }); Value v_k_7886 = k_nap(); Value _t7888 = _t7884; v_k_7886 = _t7888; ({ Value _t7889 = ({ Value _t7890 = v_k_7886; Value _t7891 = k_string_n("call", 4); k_binary(KOP_EQ, _t7890, _t7891, 960); }); if (_t7889.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t7889.i ? ({ Value _t7892 = k_bound(g_m1_eval_call, "eval_call", 960); Value _t7893 = v_node_7875; Value _t7894 = v_env_7876; Value _t7895 = v_module_7877; Value _t7896 = v_tail_7878; Value _t7897[] = {_t7893, _t7894, _t7895, _t7896}; k_tailcall(_t7892, _t7897, 4, NULL, NULL, 0, 960); }) : ({ Value _t7898 = ({ Value _t7899 = v_k_7886; Value _t7900 = k_string_n("var", 3); k_binary(KOP_EQ, _t7899, _t7900, 960); }); if (_t7898.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t7898.i ? ({ Value _t7901 = k_bound(g_m1_lookup_name, "lookup_name", 960); Value _t7902 = v_env_7876; Value _t7903 = v_module_7877; Value _t7904 = ({ Value _t7905 = v_node_7875; Value _t7906 = k_string_n("a", 1); k_index(_t7905, _t7906, 0, 960); }); Value _t7907 = ({ Value _t7908 = v_node_7875; Value _t7909 = k_string_n("line", 4); k_index(_t7908, _t7909, 0, 960); }); Value _t7910[] = {_t7902, _t7903, _t7904, _t7907}; k_tailcall(_t7901, _t7910, 4, NULL, NULL, 0, 960); }) : ({ Value _t7911 = ({ Value _t7912 = v_k_7886; Value _t7913 = k_string_n("bin", 3); k_binary(KOP_EQ, _t7912, _t7913, 960); }); if (_t7911.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t7911.i ? ({ Value _t7914 = k_bound(g_m1_eval_binary_node, "eval_binary_node", 960); Value _t7915 = v_node_7875; Value _t7916 = v_env_7876; Value _t7917 = v_module_7877; Value _t7918[] = {_t7915, _t7916, _t7917}; k_tailcall(_t7914, _t7918, 3, NULL, NULL, 0, 960); }) : ({ Value _t7919 = ({ Value _t7920 = v_k_7886; Value _t7921 = k_string_n("lit", 3); k_binary(KOP_EQ, _t7920, _t7921, 960); }); if (_t7919.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t7919.i ? ({ Value _t7922 = k_bound(g_m1_make_tag, "make_tag", 960); Value _t7923 = k_string_n("ok", 2); Value _t7924 = ({ Value _t7925 = v_node_7875; Value _t7926 = k_string_n("a", 1); k_index(_t7925, _t7926, 0, 960); }); Value _t7927[] = {_t7923, _t7924}; k_tailcall(_t7922, _t7927, 2, NULL, NULL, 0, 960); }) : ({ Value _t7928 = ({ Value _t7929 = v_k_7886; Value _t7930 = k_string_n("index", 5); k_binary(KOP_EQ, _t7929, _t7930, 960); }); if (_t7928.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t7928.i ? ({ Value _t7931 = k_bound(g_m1_eval_index, "eval_index", 960); Value _t7932 = v_node_7875; Value _t7933 = v_env_7876; Value _t7934 = v_module_7877; Value _t7935[] = {_t7932, _t7933, _t7934}; k_tailcall(_t7931, _t7935, 3, NULL, NULL, 0, 960); }) : ({ Value _t7936 = ({ Value _t7937 = v_k_7886; Value _t7938 = k_string_n("if", 2); k_binary(KOP_EQ, _t7937, _t7938, 960); }); if (_t7936.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t7936.i ? ({ Value _t7939 = k_bound(g_m1_eval_if, "eval_if", 960); Value _t7940 = v_node_7875; Value _t7941 = v_env_7876; Value _t7942 = v_module_7877; Value _t7943 = v_tail_7878; Value _t7944[] = {_t7940, _t7941, _t7942, _t7943}; k_tailcall(_t7939, _t7944, 4, NULL, NULL, 0, 960); }) : ({ Value _t7945 = ({ Value _t7946 = v_k_7886; Value _t7947 = k_string_n("block", 5); k_binary(KOP_EQ, _t7946, _t7947, 960); }); if (_t7945.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t7945.i ? ({ Value _t7948 = k_bound(g_m1_eval_block, "eval_block", 960); Value _t7949 = v_node_7875; Value _t7950 = v_env_7876; Value _t7951 = v_module_7877; Value _t7952 = v_tail_7878; Value _t7953[] = {_t7949, _t7950, _t7951, _t7952}; k_tailcall(_t7948, _t7953, 4, NULL, NULL, 0, 960); }) : ({ Value _t7954 = ({ Value _t7955 = v_k_7886; Value _t7956 = k_string_n("pipe", 4); k_binary(KOP_EQ, _t7955, _t7956, 960); }); if (_t7954.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t7954.i ? ({ Value _t7957 = k_bound(g_m1_eval_pipe, "eval_pipe", 960); Value _t7958 = v_node_7875; Value _t7959 = v_env_7876; Value _t7960 = v_module_7877; Value _t7961 = v_tail_7878; Value _t7962[] = {_t7958, _t7959, _t7960, _t7961}; k_tailcall(_t7957, _t7962, 4, NULL, NULL, 0, 960); }) : ({ Value _t7963 = ({ Value _t7964 = v_k_7886; Value _t7965 = k_string_n("propagate", 9); k_binary(KOP_EQ, _t7964, _t7965, 960); }); if (_t7963.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t7963.i ? ({ Value _t7966 = k_bound(g_m1_eval_propagate, "eval_propagate", 960); Value _t7967 = v_node_7875; Value _t7968 = v_env_7876; Value _t7969 = v_module_7877; Value _t7970[] = {_t7967, _t7968, _t7969}; k_tailcall(_t7966, _t7970, 3, NULL, NULL, 0, 960); }) : ({ Value _t7971 = ({ Value _t7972 = v_k_7886; Value _t7973 = k_string_n("un", 2); k_binary(KOP_EQ, _t7972, _t7973, 960); }); if (_t7971.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t7971.i ? ({ Value _t7974 = k_bound(g_m1_eval_unary, "eval_unary", 960); Value _t7975 = v_node_7875; Value _t7976 = v_env_7876; Value _t7977 = v_module_7877; Value _t7978[] = {_t7975, _t7976, _t7977}; k_tailcall(_t7974, _t7978, 3, NULL, NULL, 0, 960); }) : ({ Value _t7979 = ({ Value _t7980 = v_k_7886; Value _t7981 = k_string_n("list", 4); k_binary(KOP_EQ, _t7980, _t7981, 960); }); if (_t7979.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t7979.i ? ({ Value _t7982 = k_bound(g_m1_eval_list, "eval_list", 960); Value _t7983 = v_node_7875; Value _t7984 = v_env_7876; Value _t7985 = v_module_7877; Value _t7986[] = {_t7983, _t7984, _t7985}; k_tailcall(_t7982, _t7986, 3, NULL, NULL, 0, 960); }) : ({ Value _t7987 = ({ Value _t7988 = v_k_7886; Value _t7989 = k_string_n("dict", 4); k_binary(KOP_EQ, _t7988, _t7989, 960); }); if (_t7987.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t7987.i ? ({ Value _t7990 = k_bound(g_m1_eval_dict, "eval_dict", 960); Value _t7991 = v_node_7875; Value _t7992 = v_env_7876; Value _t7993 = v_module_7877; Value _t7994[] = {_t7991, _t7992, _t7993}; k_tailcall(_t7990, _t7994, 3, NULL, NULL, 0, 960); }) : ({ Value _t7995 = ({ Value _t7996 = v_k_7886; Value _t7997 = k_string_n("interp", 6); k_binary(KOP_EQ, _t7996, _t7997, 960); }); if (_t7995.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t7995.i ? ({ Value _t7998 = k_bound(g_m1_eval_interp, "eval_interp", 960); Value _t7999 = v_node_7875; Value _t8000 = v_env_7876; Value _t8001 = v_module_7877; Value _t8002[] = {_t7999, _t8000, _t8001}; k_tailcall(_t7998, _t8002, 3, NULL, NULL, 0, 960); }) : ({ Value _t8003 = ({ Value _t8004 = v_k_7886; Value _t8005 = k_string_n("range", 5); k_binary(KOP_EQ, _t8004, _t8005, 960); }); if (_t8003.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t8003.i ? ({ Value _t8006 = k_bound(g_m1_eval_range, "eval_range", 960); Value _t8007 = v_node_7875; Value _t8008 = v_env_7876; Value _t8009 = v_module_7877; Value _t8010[] = {_t8007, _t8008, _t8009}; k_tailcall(_t8006, _t8010, 3, NULL, NULL, 0, 960); }) : ({ Value _t8011 = ({ Value _t8012 = v_k_7886; Value _t8013 = k_string_n("lambda", 6); k_binary(KOP_EQ, _t8012, _t8013, 960); }); if (_t8011.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t8011.i ? ({ Value _t8014 = k_bound(g_m1_eval_lambda, "eval_lambda", 960); Value _t8015 = v_node_7875; Value _t8016 = v_env_7876; Value _t8017 = v_module_7877; Value _t8018[] = {_t8015, _t8016, _t8017}; k_tailcall(_t8014, _t8018, 3, NULL, NULL, 0, 960); }) : ({ Value _t8019 = ({ Value _t8020 = v_k_7886; Value _t8021 = k_string_n("member", 6); k_binary(KOP_EQ, _t8020, _t8021, 960); }); if (_t8019.kind != K_BOOL) k_error(960, "if condition must be true or false"); (_t8019.i ? ({ Value _t8022 = k_bound(g_m1_eval_member, "eval_member", 960); Value _t8023 = v_node_7875; Value _t8024 = v_env_7876; Value _t8025 = v_module_7877; Value _t8026[] = {_t8023, _t8024, _t8025}; k_tailcall(_t8022, _t8026, 3, NULL, NULL, 0, 960); }) : ({ Value _t8027 = k_bound(g_m1_make_tag, "make_tag", 960); Value _t8028 = k_string_n("err", 3); Value _t8029 = ({ Value _t8030 = k_string_n("internal: unknown node ", 23); Value _t8031 = v_k_7886; k_binary(KOP_CONCAT, _t8030, _t8031, 960); }); Value _t8032[] = {_t8028, _t8029}; k_tailcall(_t8027, _t8032, 2, NULL, NULL, 0, 960); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); }); });
    }
    _next272: ;
    k_no_match("eval_node", args, 4, 958);
    return k_nap();
}

static Value fn_lambda_24(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_8041 = k_nap();
        Value _t8043 = args[0];
        v_part_8041 = _t8043;
        return ({ Value _t8044 = k_bound(g_m1_interp_part, "interp_part", 963); Value _t8045 = v_part_8041; Value _t8046 = captured[0]; Value _t8047 = captured[1]; Value _t8048[] = {_t8045, _t8046, _t8047}; k_tailcall(_t8044, _t8048, 3, NULL, NULL, 0, 963); });
    }
    _next274: ;
    k_no_match("<lambda>", args, 1, 963);
    return k_nap();
}

static Value fn_lambda_25(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_8057 = k_nap();
        Value _t8059 = args[0];
        v_part_8057 = _t8059;
        return ({ Value _t8060 = k_bound(g_m1_is_tagged, "is_tagged", 964); Value _t8061 = v_part_8057; Value _t8062 = k_string_n("err", 3); Value _t8063[] = {_t8061, _t8062}; k_tailcall(_t8060, _t8063, 2, NULL, NULL, 0, 964); });
    }
    _next275: ;
    k_no_match("<lambda>", args, 1, 964);
    return k_nap();
}

static Value fn_lambda_26(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_8076 = k_nap();
        Value _t8078 = args[0];
        v_part_8076 = _t8078;
        return ({ Value _t8079 = k_bound(g_m1_tagged_value, "tagged_value", 964); Value _t8080 = v_part_8076; Value _t8081[] = {_t8080}; k_tailcall(_t8079, _t8081, 1, NULL, NULL, 0, 964); });
    }
    _next276: ;
    k_no_match("<lambda>", args, 1, 964);
    return k_nap();
}

static Value fn_m1_eval_interp(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_8032 = k_nap();
        Value v_env_8033 = k_nap();
        Value v_module_8034 = k_nap();
        Value _t8036 = args[0];
        v_node_8032 = _t8036;
        Value _t8037 = args[1];
        v_env_8033 = _t8037;
        Value _t8038 = args[2];
        v_module_8034 = _t8038;
        return ({ Value _t8039 = ({ Value _t8040 = k_bound(g_m0_map, "map", 963); Value _t8041 = k_make_func(fn_lambda_24, k_capture(2, v_env_8033, v_module_8034), 2, "<lambda>", 1, fn_lambda_24_params, NULL, NULL, NULL, 0, NULL, 0); Value _t8049 = ({ Value _t8050 = v_node_8032; Value _t8051 = k_string_n("a", 1); k_index(_t8050, _t8051, 0, 963); }); Value _t8052[] = {_t8041, _t8049}; k_apply(_t8040, _t8052, 2, NULL, NULL, 0, 963); }); Value v_parts_8052 = k_nap(); Value _t8054 = _t8039; v_parts_8052 = _t8054; ({ Value _t8055 = ({ Value _t8056 = k_bound(g_m0_any, "any", 964); Value _t8057 = k_make_func(fn_lambda_25, k_capture(0), 0, "<lambda>", 1, fn_lambda_25_params, NULL, NULL, NULL, 0, NULL, 0); Value _t8064 = v_parts_8052; Value _t8065[] = {_t8057, _t8064}; k_apply(_t8056, _t8065, 2, NULL, NULL, 0, 964); }); if (_t8055.kind != K_BOOL) k_error(964, "if condition must be true or false"); (_t8055.i ? ({ Value _t8066 = k_bound(g_m1_first_err, "first_err", 964); Value _t8067 = v_parts_8052; Value _t8068[] = {_t8067}; k_tailcall(_t8066, _t8068, 1, NULL, NULL, 0, 964); }) : ({ Value _t8069 = k_bound(g_m1_make_tag, "make_tag", 964); Value _t8070 = k_string_n("ok", 2); Value _t8071 = ({ Value _t8072 = g_b_m1_join; Value _t8073 = k_string_n("", 0); Value _t8074 = ({ Value _t8075 = k_bound(g_m0_map, "map", 964); Value _t8076 = k_make_func(fn_lambda_26, k_capture(0), 0, "<lambda>", 1, fn_lambda_26_params, NULL, NULL, NULL, 0, NULL, 0); Value _t8082 = v_parts_8052; Value _t8083[] = {_t8076, _t8082}; k_apply(_t8075, _t8083, 2, NULL, NULL, 0, 964); }); Value _t8084[] = {_t8073, _t8074}; k_apply(_t8072, _t8084, 2, NULL, NULL, 0, 964); }); Value _t8085[] = {_t8070, _t8071}; k_tailcall(_t8069, _t8085, 2, NULL, NULL, 0, 964); })); }); });
    }
    _next273: ;
    k_no_match("eval_interp", args, 3, 962);
    return k_nap();
}

static Value fn_m1_interp_part(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_8085 = k_nap();
        Value v_env_8086 = k_nap();
        Value v_module_8087 = k_nap();
        Value _t8089 = args[0];
        v_part_8085 = _t8089;
        Value _t8090 = args[1];
        v_env_8086 = _t8090;
        Value _t8091 = args[2];
        v_module_8087 = _t8091;
        return ({  ({ Value _t8092 = ({ Value _t8093 = ({ Value _t8095 = v_part_8085; Value _t8096 = k_string_n("kind", 4); k_index(_t8095, _t8096, 0, 967); }); Value _t8094 = k_string_n("text", 4); k_binary(KOP_EQ, _t8093, _t8094, 967); }); if (_t8092.kind != K_BOOL) k_error(967, "if condition must be true or false"); (_t8092.i ? ({ Value _t8097 = k_bound(g_m1_make_tag, "make_tag", 967); Value _t8098 = k_string_n("ok", 2); Value _t8099 = ({ Value _t8100 = v_part_8085; Value _t8101 = k_string_n("value", 5); k_index(_t8100, _t8101, 0, 967); }); Value _t8102[] = {_t8098, _t8099}; k_tailcall(_t8097, _t8102, 2, NULL, NULL, 0, 967); }) : ({ Value _t8103 = k_bound(g_m1_interp_expr_part, "interp_expr_part", 967); Value _t8104 = v_part_8085; Value _t8105 = v_env_8086; Value _t8106 = v_module_8087; Value _t8107[] = {_t8104, _t8105, _t8106}; k_tailcall(_t8103, _t8107, 3, NULL, NULL, 0, 967); })); }); });
    }
    _next277: ;
    k_no_match("interp_part", args, 3, 966);
    return k_nap();
}

static Value fn_m1_interp_expr_part(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_8107 = k_nap();
        Value v_env_8108 = k_nap();
        Value v_module_8109 = k_nap();
        Value _t8111 = args[0];
        v_part_8107 = _t8111;
        Value _t8112 = args[1];
        v_env_8108 = _t8112;
        Value _t8113 = args[2];
        v_module_8109 = _t8113;
        return ({ Value _t8114 = ({ Value _t8115 = ({ Value _t8116 = k_bound(g_m1_eval_node, "eval_node", 970); Value _t8117 = ({ Value _t8118 = v_part_8107; Value _t8119 = k_string_n("value", 5); k_index(_t8118, _t8119, 0, 970); }); Value _t8120 = v_env_8108; Value _t8121 = v_module_8109; Value _t8122 = k_bool(0); Value _t8123[] = {_t8117, _t8120, _t8121, _t8122}; k_apply(_t8116, _t8123, 4, NULL, NULL, 0, 970); }); k_propagate(_t8115, 970); }); Value v_value_8123 = k_nap(); Value _t8125 = _t8114; v_value_8123 = _t8125; ({ Value _t8126 = k_bound(g_m1_make_tag, "make_tag", 971); Value _t8127 = k_string_n("ok", 2); Value _t8128 = ({ Value _t8129 = k_bound(g_m1_show_value, "show_value", 971); Value _t8130 = v_value_8123; Value _t8131[] = {_t8130}; k_apply(_t8129, _t8131, 1, NULL, NULL, 0, 971); }); Value _t8132[] = {_t8127, _t8128}; k_tailcall(_t8126, _t8132, 2, NULL, NULL, 0, 971); }); });
    }
    _next278: ;
    k_no_match("interp_expr_part", args, 3, 969);
    return k_nap();
}

static Value fn_lambda_27(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_part_8136 = k_nap();
        Value _t8138 = args[0];
        v_part_8136 = _t8138;
        return ({ Value _t8139 = k_bound(g_m1_is_tagged, "is_tagged", 973); Value _t8140 = v_part_8136; Value _t8141 = k_string_n("err", 3); Value _t8142[] = {_t8140, _t8141}; k_tailcall(_t8139, _t8142, 2, NULL, NULL, 0, 973); });
    }
    _next280: ;
    k_no_match("<lambda>", args, 1, 973);
    return k_nap();
}

static Value fn_m1_first_err(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_parts_8132 = k_nap();
        Value _t8134 = args[0];
        v_parts_8132 = _t8134;
        return ({ Value _t8135 = k_bound(g_m0_filter, "filter", 973); Value _t8136 = k_make_func(fn_lambda_27, k_capture(0), 0, "<lambda>", 1, fn_lambda_27_params, NULL, NULL, NULL, 0, NULL, 0); Value _t8143 = ({ Value _t8144 = v_parts_8132; Value _t8145 = k_int(0LL); k_index(_t8144, _t8145, 0, 973); }); Value _t8146[] = {_t8136, _t8143}; k_tailcall(_t8135, _t8146, 2, NULL, NULL, 0, 973); });
    }
    _next279: ;
    k_no_match("first_err", args, 1, 973);
    return k_nap();
}

static Value fn_m1_eval_args(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_nodes_8146 = k_nap();
        Value v_env_8147 = k_nap();
        Value v_module_8148 = k_nap();
        Value _t8150 = args[0];
        v_nodes_8146 = _t8150;
        Value _t8151 = args[1];
        v_env_8147 = _t8151;
        Value _t8152 = args[2];
        v_module_8148 = _t8152;
        return ({ Value _t8153 = k_bound(g_m1_eval_args_loop, "eval_args_loop", 975); Value _t8154 = v_nodes_8146; Value _t8155 = v_env_8147; Value _t8156 = v_module_8148; Value _t8157 = k_int(0LL); Value _t8158 = ({ Value _t8159[] = {k_nap()}; k_list_from(_t8159, 0); }); Value _t8160[] = {_t8154, _t8155, _t8156, _t8157, _t8158}; k_tailcall(_t8153, _t8160, 5, NULL, NULL, 0, 975); });
    }
    _next281: ;
    k_no_match("eval_args", args, 3, 975);
    return k_nap();
}

static Value fn_m1_eval_args_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_nodes_8160 = k_nap();
        Value v_env_8161 = k_nap();
        Value v_module_8162 = k_nap();
        Value v_i_8163 = k_nap();
        Value v_acc_8164 = k_nap();
        Value _t8166 = args[0];
        v_nodes_8160 = _t8166;
        Value _t8167 = args[1];
        v_env_8161 = _t8167;
        Value _t8168 = args[2];
        v_module_8162 = _t8168;
        Value _t8169 = args[3];
        v_i_8163 = _t8169;
        Value _t8170 = args[4];
        v_acc_8164 = _t8170;
        return ({  ({ Value _t8171 = ({ Value _t8172 = v_i_8163; Value _t8173 = ({ Value _t8174 = g_b_m1_len; Value _t8175 = v_nodes_8160; Value _t8176[] = {_t8175}; k_apply(_t8174, _t8176, 1, NULL, NULL, 0, 978); }); k_binary(KOP_GE, _t8172, _t8173, 978); }); if (_t8171.kind != K_BOOL) k_error(978, "if condition must be true or false"); (_t8171.i ? ({ Value _t8177 = k_bound(g_m1_make_tag, "make_tag", 978); Value _t8178 = k_string_n("ok", 2); Value _t8179 = v_acc_8164; Value _t8180[] = {_t8178, _t8179}; k_tailcall(_t8177, _t8180, 2, NULL, NULL, 0, 978); }) : ({ Value _t8181 = k_bound(g_m1_eval_arg_more, "eval_arg_more", 978); Value _t8182 = v_nodes_8160; Value _t8183 = v_env_8161; Value _t8184 = v_module_8162; Value _t8185 = v_i_8163; Value _t8186 = v_acc_8164; Value _t8187[] = {_t8182, _t8183, _t8184, _t8185, _t8186}; k_tailcall(_t8181, _t8187, 5, NULL, NULL, 0, 978); })); }); });
    }
    _next282: ;
    k_no_match("eval_args_loop", args, 5, 977);
    return k_nap();
}

static Value fn_m1_eval_arg_more(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_nodes_8187 = k_nap();
        Value v_env_8188 = k_nap();
        Value v_module_8189 = k_nap();
        Value v_i_8190 = k_nap();
        Value v_acc_8191 = k_nap();
        Value _t8193 = args[0];
        v_nodes_8187 = _t8193;
        Value _t8194 = args[1];
        v_env_8188 = _t8194;
        Value _t8195 = args[2];
        v_module_8189 = _t8195;
        Value _t8196 = args[3];
        v_i_8190 = _t8196;
        Value _t8197 = args[4];
        v_acc_8191 = _t8197;
        return ({ Value _t8198 = ({ Value _t8199 = ({ Value _t8200 = k_bound(g_m1_eval_node, "eval_node", 981); Value _t8201 = ({ Value _t8202 = v_nodes_8187; Value _t8203 = v_i_8190; k_index(_t8202, _t8203, 0, 981); }); Value _t8204 = v_env_8188; Value _t8205 = v_module_8189; Value _t8206 = k_bool(0); Value _t8207[] = {_t8201, _t8204, _t8205, _t8206}; k_apply(_t8200, _t8207, 4, NULL, NULL, 0, 981); }); k_propagate(_t8199, 981); }); Value v_value_8207 = k_nap(); Value _t8209 = _t8198; v_value_8207 = _t8209; (void)(({ Value _t8210 = g_b_m1_push; Value _t8211 = v_acc_8191; Value _t8212 = v_value_8207; Value _t8213[] = {_t8211, _t8212}; k_apply(_t8210, _t8213, 2, NULL, NULL, 0, 982); })); ({ Value _t8214 = k_bound(g_m1_eval_args_loop, "eval_args_loop", 983); Value _t8215 = v_nodes_8187; Value _t8216 = v_env_8188; Value _t8217 = v_module_8189; Value _t8218 = ({ Value _t8219 = v_i_8190; Value _t8220 = k_int(1LL); k_binary(KOP_ADD, _t8219, _t8220, 983); }); Value _t8221 = v_acc_8191; Value _t8222[] = {_t8215, _t8216, _t8217, _t8218, _t8221}; k_tailcall(_t8214, _t8222, 5, NULL, NULL, 0, 983); }); });
    }
    _next283: ;
    k_no_match("eval_arg_more", args, 5, 980);
    return k_nap();
}

static Value fn_m1_eval_list(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_8222 = k_nap();
        Value v_env_8223 = k_nap();
        Value v_module_8224 = k_nap();
        Value _t8226 = args[0];
        v_node_8222 = _t8226;
        Value _t8227 = args[1];
        v_env_8223 = _t8227;
        Value _t8228 = args[2];
        v_module_8224 = _t8228;
        return ({ Value _t8229 = k_bound(g_m1_eval_args, "eval_args", 985); Value _t8230 = ({ Value _t8231 = v_node_8222; Value _t8232 = k_string_n("a", 1); k_index(_t8231, _t8232, 0, 985); }); Value _t8233 = v_env_8223; Value _t8234 = v_module_8224; Value _t8235[] = {_t8230, _t8233, _t8234}; k_tailcall(_t8229, _t8235, 3, NULL, NULL, 0, 985); });
    }
    _next284: ;
    k_no_match("eval_list", args, 3, 985);
    return k_nap();
}

static Value fn_m1_eval_dict(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_8235 = k_nap();
        Value v_env_8236 = k_nap();
        Value v_module_8237 = k_nap();
        Value _t8239 = args[0];
        v_node_8235 = _t8239;
        Value _t8240 = args[1];
        v_env_8236 = _t8240;
        Value _t8241 = args[2];
        v_module_8237 = _t8241;
        return ({ Value _t8242 = ({ Value _t8243[] = {k_nap()}; Value _t8244[] = {k_nap()}; k_dict_from(_t8243, _t8244, 0, 988); }); Value v_d_8244 = k_nap(); Value _t8246 = _t8242; v_d_8244 = _t8246; ({ Value _t8247 = k_bound(g_m1_eval_dict_loop, "eval_dict_loop", 989); Value _t8248 = ({ Value _t8249 = v_node_8235; Value _t8250 = k_string_n("a", 1); k_index(_t8249, _t8250, 0, 989); }); Value _t8251 = v_env_8236; Value _t8252 = v_module_8237; Value _t8253 = k_int(0LL); Value _t8254 = v_d_8244; Value _t8255[] = {_t8248, _t8251, _t8252, _t8253, _t8254}; k_tailcall(_t8247, _t8255, 5, NULL, NULL, 0, 989); }); });
    }
    _next285: ;
    k_no_match("eval_dict", args, 3, 987);
    return k_nap();
}

static Value fn_m1_eval_dict_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pairs_8255 = k_nap();
        Value v_env_8256 = k_nap();
        Value v_module_8257 = k_nap();
        Value v_i_8258 = k_nap();
        Value v_d_8259 = k_nap();
        Value _t8261 = args[0];
        v_pairs_8255 = _t8261;
        Value _t8262 = args[1];
        v_env_8256 = _t8262;
        Value _t8263 = args[2];
        v_module_8257 = _t8263;
        Value _t8264 = args[3];
        v_i_8258 = _t8264;
        Value _t8265 = args[4];
        v_d_8259 = _t8265;
        return ({  ({ Value _t8266 = ({ Value _t8267 = v_i_8258; Value _t8268 = ({ Value _t8269 = g_b_m1_len; Value _t8270 = v_pairs_8255; Value _t8271[] = {_t8270}; k_apply(_t8269, _t8271, 1, NULL, NULL, 0, 992); }); k_binary(KOP_GE, _t8267, _t8268, 992); }); if (_t8266.kind != K_BOOL) k_error(992, "if condition must be true or false"); (_t8266.i ? ({ Value _t8272 = k_bound(g_m1_make_tag, "make_tag", 992); Value _t8273 = k_string_n("ok", 2); Value _t8274 = v_d_8259; Value _t8275[] = {_t8273, _t8274}; k_tailcall(_t8272, _t8275, 2, NULL, NULL, 0, 992); }) : ({ Value _t8276 = k_bound(g_m1_eval_dict_more, "eval_dict_more", 992); Value _t8277 = v_pairs_8255; Value _t8278 = v_env_8256; Value _t8279 = v_module_8257; Value _t8280 = v_i_8258; Value _t8281 = v_d_8259; Value _t8282[] = {_t8277, _t8278, _t8279, _t8280, _t8281}; k_tailcall(_t8276, _t8282, 5, NULL, NULL, 0, 992); })); }); });
    }
    _next286: ;
    k_no_match("eval_dict_loop", args, 5, 991);
    return k_nap();
}

static Value fn_m1_eval_dict_more(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pairs_8282 = k_nap();
        Value v_env_8283 = k_nap();
        Value v_module_8284 = k_nap();
        Value v_i_8285 = k_nap();
        Value v_d_8286 = k_nap();
        Value _t8288 = args[0];
        v_pairs_8282 = _t8288;
        Value _t8289 = args[1];
        v_env_8283 = _t8289;
        Value _t8290 = args[2];
        v_module_8284 = _t8290;
        Value _t8291 = args[3];
        v_i_8285 = _t8291;
        Value _t8292 = args[4];
        v_d_8286 = _t8292;
        return ({ Value _t8293 = ({ Value _t8294 = ({ Value _t8295 = k_bound(g_m1_eval_node, "eval_node", 995); Value _t8296 = ({ Value _t8297 = ({ Value _t8299 = v_pairs_8282; Value _t8300 = v_i_8285; k_index(_t8299, _t8300, 0, 995); }); Value _t8298 = k_int(0LL); k_index(_t8297, _t8298, 0, 995); }); Value _t8301 = v_env_8283; Value _t8302 = v_module_8284; Value _t8303 = k_bool(0); Value _t8304[] = {_t8296, _t8301, _t8302, _t8303}; k_apply(_t8295, _t8304, 4, NULL, NULL, 0, 995); }); k_propagate(_t8294, 995); }); Value v_key_8304 = k_nap(); Value _t8306 = _t8293; v_key_8304 = _t8306; Value _t8307 = ({ Value _t8308 = ({ Value _t8309 = k_bound(g_m1_eval_node, "eval_node", 996); Value _t8310 = ({ Value _t8311 = ({ Value _t8313 = v_pairs_8282; Value _t8314 = v_i_8285; k_index(_t8313, _t8314, 0, 996); }); Value _t8312 = k_int(1LL); k_index(_t8311, _t8312, 0, 996); }); Value _t8315 = v_env_8283; Value _t8316 = v_module_8284; Value _t8317 = k_bool(0); Value _t8318[] = {_t8310, _t8315, _t8316, _t8317}; k_apply(_t8309, _t8318, 4, NULL, NULL, 0, 996); }); k_propagate(_t8308, 996); }); Value v_value_8318 = k_nap(); Value _t8320 = _t8307; v_value_8318 = _t8320; ({ Value _t8321 = ({ Value _t8322 = ({ Value _t8324 = k_bound(g_m1_kind_of, "kind_of", 997); Value _t8325 = v_key_8304; Value _t8326[] = {_t8325}; k_apply(_t8324, _t8326, 1, NULL, NULL, 0, 997); }); Value _t8323 = k_string_n("string", 6); k_binary(KOP_EQ, _t8322, _t8323, 997); }); if (_t8321.kind != K_BOOL) k_error(997, "if condition must be true or false"); (_t8321.i ? ({ Value _t8327 = k_bound(g_m1_store_dict, "store_dict", 997); Value _t8328 = v_pairs_8282; Value _t8329 = v_env_8283; Value _t8330 = v_module_8284; Value _t8331 = v_i_8285; Value _t8332 = v_d_8286; Value _t8333 = v_key_8304; Value _t8334 = v_value_8318; Value _t8335[] = {_t8328, _t8329, _t8330, _t8331, _t8332, _t8333, _t8334}; k_tailcall(_t8327, _t8335, 7, NULL, NULL, 0, 997); }) : ({ Value _t8336 = k_bound(g_m1_make_tag, "make_tag", 997); Value _t8337 = k_string_n("err", 3); Value _t8338 = k_string_n("dict keys must be strings", 25); Value _t8339[] = {_t8337, _t8338}; k_tailcall(_t8336, _t8339, 2, NULL, NULL, 0, 997); })); }); });
    }
    _next287: ;
    k_no_match("eval_dict_more", args, 5, 994);
    return k_nap();
}

static Value fn_m1_store_dict(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pairs_8339 = k_nap();
        Value v_env_8340 = k_nap();
        Value v_module_8341 = k_nap();
        Value v_i_8342 = k_nap();
        Value v_d_8343 = k_nap();
        Value v_key_8344 = k_nap();
        Value v_value_8345 = k_nap();
        Value _t8347 = args[0];
        v_pairs_8339 = _t8347;
        Value _t8348 = args[1];
        v_env_8340 = _t8348;
        Value _t8349 = args[2];
        v_module_8341 = _t8349;
        Value _t8350 = args[3];
        v_i_8342 = _t8350;
        Value _t8351 = args[4];
        v_d_8343 = _t8351;
        Value _t8352 = args[5];
        v_key_8344 = _t8352;
        Value _t8353 = args[6];
        v_value_8345 = _t8353;
        return ({ Value _t8354 = v_d_8343; Value _t8355 = v_key_8344; Value _t8356 = v_value_8345; k_mutate(_t8354, _t8355, _t8356, 1000); ({ Value _t8357 = k_bound(g_m1_eval_dict_loop, "eval_dict_loop", 1001); Value _t8358 = v_pairs_8339; Value _t8359 = v_env_8340; Value _t8360 = v_module_8341; Value _t8361 = ({ Value _t8362 = v_i_8342; Value _t8363 = k_int(1LL); k_binary(KOP_ADD, _t8362, _t8363, 1001); }); Value _t8364 = v_d_8343; Value _t8365[] = {_t8358, _t8359, _t8360, _t8361, _t8364}; k_tailcall(_t8357, _t8365, 5, NULL, NULL, 0, 1001); }); });
    }
    _next288: ;
    k_no_match("store_dict", args, 7, 999);
    return k_nap();
}

static Value fn_m1_eval_range(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_8365 = k_nap();
        Value v_env_8366 = k_nap();
        Value v_module_8367 = k_nap();
        Value _t8369 = args[0];
        v_node_8365 = _t8369;
        Value _t8370 = args[1];
        v_env_8366 = _t8370;
        Value _t8371 = args[2];
        v_module_8367 = _t8371;
        return ({ Value _t8372 = ({ Value _t8373 = ({ Value _t8374 = k_bound(g_m1_eval_node, "eval_node", 1004); Value _t8375 = ({ Value _t8376 = v_node_8365; Value _t8377 = k_string_n("a", 1); k_index(_t8376, _t8377, 0, 1004); }); Value _t8378 = v_env_8366; Value _t8379 = v_module_8367; Value _t8380 = k_bool(0); Value _t8381[] = {_t8375, _t8378, _t8379, _t8380}; k_apply(_t8374, _t8381, 4, NULL, NULL, 0, 1004); }); k_propagate(_t8373, 1004); }); Value v_lo_8381 = k_nap(); Value _t8383 = _t8372; v_lo_8381 = _t8383; Value _t8384 = ({ Value _t8385 = ({ Value _t8386 = k_bound(g_m1_eval_node, "eval_node", 1005); Value _t8387 = ({ Value _t8388 = v_node_8365; Value _t8389 = k_string_n("b", 1); k_index(_t8388, _t8389, 0, 1005); }); Value _t8390 = v_env_8366; Value _t8391 = v_module_8367; Value _t8392 = k_bool(0); Value _t8393[] = {_t8387, _t8390, _t8391, _t8392}; k_apply(_t8386, _t8393, 4, NULL, NULL, 0, 1005); }); k_propagate(_t8385, 1005); }); Value v_hi_8393 = k_nap(); Value _t8395 = _t8384; v_hi_8393 = _t8395; ({ Value _t8396 = ({ Value _t8397 = ({ Value _t8399 = ({ Value _t8401 = k_bound(g_m1_kind_of, "kind_of", 1006); Value _t8402 = v_lo_8381; Value _t8403[] = {_t8402}; k_apply(_t8401, _t8403, 1, NULL, NULL, 0, 1006); }); Value _t8400 = k_string_n("int", 3); k_binary(KOP_EQ, _t8399, _t8400, 1006); }); int _t8398 = k_need_bool(_t8397, "and", 1006); (_t8398 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t8404 = ({ Value _t8406 = k_bound(g_m1_kind_of, "kind_of", 1006); Value _t8407 = v_hi_8393; Value _t8408[] = {_t8407}; k_apply(_t8406, _t8408, 1, NULL, NULL, 0, 1006); }); Value _t8405 = k_string_n("int", 3); k_binary(KOP_EQ, _t8404, _t8405, 1006); }), "and", 1006))); }); if (_t8396.kind != K_BOOL) k_error(1006, "if condition must be true or false"); (_t8396.i ? ({ Value _t8409 = k_bound(g_m1_make_tag, "make_tag", 1006); Value _t8410 = k_string_n("ok", 2); Value _t8411 = ({ Value _t8412 = k_bound(g_m1_build_range, "build_range", 1006); Value _t8413 = v_lo_8381; Value _t8414 = v_hi_8393; Value _t8415 = ({ Value _t8416[] = {k_nap()}; k_list_from(_t8416, 0); }); Value _t8417[] = {_t8413, _t8414, _t8415}; k_apply(_t8412, _t8417, 3, NULL, NULL, 0, 1006); }); Value _t8418[] = {_t8410, _t8411}; k_tailcall(_t8409, _t8418, 2, NULL, NULL, 0, 1006); }) : ({ Value _t8419 = k_bound(g_m1_make_tag, "make_tag", 1006); Value _t8420 = k_string_n("err", 3); Value _t8421 = k_string_n("range needs integers", 20); Value _t8422[] = {_t8420, _t8421}; k_tailcall(_t8419, _t8422, 2, NULL, NULL, 0, 1006); })); }); });
    }
    _next289: ;
    k_no_match("eval_range", args, 3, 1003);
    return k_nap();
}

static Value fn_m1_build_range(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_lo_8422 = k_nap();
        Value v_hi_8423 = k_nap();
        Value v_acc_8424 = k_nap();
        Value _t8426 = args[0];
        v_lo_8422 = _t8426;
        Value _t8427 = args[1];
        v_hi_8423 = _t8427;
        Value _t8428 = args[2];
        v_acc_8424 = _t8428;
        return ({  ({ Value _t8429 = ({ Value _t8430 = v_lo_8422; Value _t8431 = v_hi_8423; k_binary(KOP_EQ, _t8430, _t8431, 1009); }); if (_t8429.kind != K_BOOL) k_error(1009, "if condition must be true or false"); (_t8429.i ? ({ Value _t8432 = k_bound(g_m1_push_and_return, "push_and_return", 1009); Value _t8433 = v_acc_8424; Value _t8434 = v_hi_8423; Value _t8435[] = {_t8433, _t8434}; k_tailcall(_t8432, _t8435, 2, NULL, NULL, 0, 1009); }) : ({ Value _t8436 = k_bound(g_m1_build_range_step, "build_range_step", 1009); Value _t8437 = v_lo_8422; Value _t8438 = v_hi_8423; Value _t8439 = v_acc_8424; Value _t8440[] = {_t8437, _t8438, _t8439}; k_tailcall(_t8436, _t8440, 3, NULL, NULL, 0, 1009); })); }); });
    }
    _next290: ;
    k_no_match("build_range", args, 3, 1008);
    return k_nap();
}

static Value fn_m1_push_and_return(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_acc_8440 = k_nap();
        Value v_value_8441 = k_nap();
        Value _t8443 = args[0];
        v_acc_8440 = _t8443;
        Value _t8444 = args[1];
        v_value_8441 = _t8444;
        return ({ (void)(({ Value _t8445 = g_b_m1_push; Value _t8446 = v_acc_8440; Value _t8447 = v_value_8441; Value _t8448[] = {_t8446, _t8447}; k_apply(_t8445, _t8448, 2, NULL, NULL, 0, 1012); })); v_acc_8440; });
    }
    _next291: ;
    k_no_match("push_and_return", args, 2, 1011);
    return k_nap();
}

static Value fn_m1_build_range_step(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_lo_8448 = k_nap();
        Value v_hi_8449 = k_nap();
        Value v_acc_8450 = k_nap();
        Value _t8452 = args[0];
        v_lo_8448 = _t8452;
        Value _t8453 = args[1];
        v_hi_8449 = _t8453;
        Value _t8454 = args[2];
        v_acc_8450 = _t8454;
        return ({ (void)(({ Value _t8455 = g_b_m1_push; Value _t8456 = v_acc_8450; Value _t8457 = v_lo_8448; Value _t8458[] = {_t8456, _t8457}; k_apply(_t8455, _t8458, 2, NULL, NULL, 0, 1016); })); ({ Value _t8459 = k_bound(g_m1_build_range, "build_range", 1017); Value _t8460 = ({ Value _t8461 = ({ Value _t8462 = v_lo_8448; Value _t8463 = v_hi_8449; k_binary(KOP_LT, _t8462, _t8463, 1017); }); if (_t8461.kind != K_BOOL) k_error(1017, "if condition must be true or false"); (_t8461.i ? ({ Value _t8464 = v_lo_8448; Value _t8465 = k_int(1LL); k_binary(KOP_ADD, _t8464, _t8465, 1017); }) : ({ Value _t8466 = v_lo_8448; Value _t8467 = k_int(1LL); k_binary(KOP_SUB, _t8466, _t8467, 1017); })); }); Value _t8468 = v_hi_8449; Value _t8469 = v_acc_8450; Value _t8470[] = {_t8460, _t8468, _t8469}; k_tailcall(_t8459, _t8470, 3, NULL, NULL, 0, 1017); }); });
    }
    _next292: ;
    k_no_match("build_range_step", args, 3, 1015);
    return k_nap();
}

static Value fn_m1_eval_lambda(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_8470 = k_nap();
        Value v_env_8471 = k_nap();
        Value v_module_8472 = k_nap();
        Value _t8474 = args[0];
        v_node_8470 = _t8474;
        Value _t8475 = args[1];
        v_env_8471 = _t8475;
        Value _t8476 = args[2];
        v_module_8472 = _t8476;
        return ({ Value _t8477 = ({ Value _t8478 = k_bound(g_m1_make_node, "make_node", 1020); Value _t8479 = k_string_n("rule", 4); Value _t8480 = ({ Value _t8481 = v_node_8470; Value _t8482 = k_string_n("a", 1); k_index(_t8481, _t8482, 0, 1020); }); Value _t8483 = k_bound(g_m1_nap_value, "nap_value", 1020); Value _t8484 = ({ Value _t8485 = v_node_8470; Value _t8486 = k_string_n("b", 1); k_index(_t8485, _t8486, 0, 1020); }); Value _t8487 = k_bound(g_m1_nap_value, "nap_value", 1020); Value _t8488 = ({ Value _t8489 = v_node_8470; Value _t8490 = k_string_n("line", 4); k_index(_t8489, _t8490, 0, 1020); }); Value _t8491[] = {_t8479, _t8480, _t8483, _t8484, _t8487, _t8488}; k_apply(_t8478, _t8491, 6, NULL, NULL, 0, 1020); }); Value v_rule_8491 = k_nap(); Value _t8493 = _t8477; v_rule_8491 = _t8493; ({ Value _t8494 = k_bound(g_m1_make_tag, "make_tag", 1021); Value _t8495 = k_string_n("ok", 2); Value _t8496 = ({ Value _t8497 = k_bound(g_m1_make_function, "make_function", 1021); Value _t8498 = k_string_n("<lambda>", 8); Value _t8499 = ({ Value _t8500 = v_rule_8491; Value _t8501[] = {_t8500}; k_list_from(_t8501, 1); }); Value _t8502 = v_module_8472; Value _t8503 = k_bound(g_m1_nap_value, "nap_value", 1021); Value _t8504 = v_env_8471; Value _t8505[] = {_t8498, _t8499, _t8502, _t8503, _t8504}; k_apply(_t8497, _t8505, 5, NULL, NULL, 0, 1021); }); Value _t8506[] = {_t8495, _t8496}; k_tailcall(_t8494, _t8506, 2, NULL, NULL, 0, 1021); }); });
    }
    _next293: ;
    k_no_match("eval_lambda", args, 3, 1019);
    return k_nap();
}

static Value fn_m1_eval_if(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_8506 = k_nap();
        Value v_env_8507 = k_nap();
        Value v_module_8508 = k_nap();
        Value v_tail_8509 = k_nap();
        Value _t8511 = args[0];
        v_node_8506 = _t8511;
        Value _t8512 = args[1];
        v_env_8507 = _t8512;
        Value _t8513 = args[2];
        v_module_8508 = _t8513;
        Value _t8514 = args[3];
        v_tail_8509 = _t8514;
        return ({ Value _t8515 = ({ Value _t8516 = ({ Value _t8517 = k_bound(g_m1_eval_node, "eval_node", 1024); Value _t8518 = ({ Value _t8519 = v_node_8506; Value _t8520 = k_string_n("a", 1); k_index(_t8519, _t8520, 0, 1024); }); Value _t8521 = v_env_8507; Value _t8522 = v_module_8508; Value _t8523 = k_bool(0); Value _t8524[] = {_t8518, _t8521, _t8522, _t8523}; k_apply(_t8517, _t8524, 4, NULL, NULL, 0, 1024); }); k_propagate(_t8516, 1024); }); Value v_cond_8524 = k_nap(); Value _t8526 = _t8515; v_cond_8524 = _t8526; ({ Value _t8527 = ({ Value _t8528 = v_cond_8524; Value _t8529 = k_bool(1); k_binary(KOP_EQ, _t8528, _t8529, 1025); }); if (_t8527.kind != K_BOOL) k_error(1025, "if condition must be true or false"); (_t8527.i ? ({ Value _t8530 = k_bound(g_m1_eval_node, "eval_node", 1025); Value _t8531 = ({ Value _t8532 = v_node_8506; Value _t8533 = k_string_n("b", 1); k_index(_t8532, _t8533, 0, 1025); }); Value _t8534 = v_env_8507; Value _t8535 = v_module_8508; Value _t8536 = v_tail_8509; Value _t8537[] = {_t8531, _t8534, _t8535, _t8536}; k_tailcall(_t8530, _t8537, 4, NULL, NULL, 0, 1025); }) : ({ Value _t8538 = ({ Value _t8539 = v_cond_8524; Value _t8540 = k_bool(0); k_binary(KOP_EQ, _t8539, _t8540, 1025); }); if (_t8538.kind != K_BOOL) k_error(1025, "if condition must be true or false"); (_t8538.i ? ({ Value _t8541 = k_bound(g_m1_eval_node, "eval_node", 1025); Value _t8542 = ({ Value _t8543 = v_node_8506; Value _t8544 = k_string_n("c", 1); k_index(_t8543, _t8544, 0, 1025); }); Value _t8545 = v_env_8507; Value _t8546 = v_module_8508; Value _t8547 = v_tail_8509; Value _t8548[] = {_t8542, _t8545, _t8546, _t8547}; k_tailcall(_t8541, _t8548, 4, NULL, NULL, 0, 1025); }) : ({ Value _t8549 = k_bound(g_m1_make_tag, "make_tag", 1025); Value _t8550 = k_string_n("err", 3); Value _t8551 = ({ Value _t8552 = k_string_n("if condition must be true or false at line ", 43); Value _t8553 = ({ Value _t8554 = g_b_m1_text; Value _t8555 = ({ Value _t8556 = v_node_8506; Value _t8557 = k_string_n("line", 4); k_index(_t8556, _t8557, 0, 1025); }); Value _t8558[] = {_t8555}; k_apply(_t8554, _t8558, 1, NULL, NULL, 0, 1025); }); k_binary(KOP_CONCAT, _t8552, _t8553, 1025); }); Value _t8559[] = {_t8550, _t8551}; k_tailcall(_t8549, _t8559, 2, NULL, NULL, 0, 1025); })); })); }); });
    }
    _next294: ;
    k_no_match("eval_if", args, 4, 1023);
    return k_nap();
}

static Value fn_m1_eval_block(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_8559 = k_nap();
        Value v_env_8560 = k_nap();
        Value v_module_8561 = k_nap();
        Value v_tail_8562 = k_nap();
        Value _t8564 = args[0];
        v_node_8559 = _t8564;
        Value _t8565 = args[1];
        v_env_8560 = _t8565;
        Value _t8566 = args[2];
        v_module_8561 = _t8566;
        Value _t8567 = args[3];
        v_tail_8562 = _t8567;
        return ({ Value _t8568 = ({ Value _t8569[] = {k_nap()}; Value _t8570[] = {k_nap()}; k_dict_from(_t8569, _t8570, 0, 1028); }); Value v_local_8570 = k_nap(); Value _t8572 = _t8568; v_local_8570 = _t8572; ({ Value _t8573 = k_bound(g_m1_eval_statements, "eval_statements", 1029); Value _t8574 = ({ Value _t8575 = v_node_8559; Value _t8576 = k_string_n("a", 1); k_index(_t8575, _t8576, 0, 1029); }); Value _t8577 = ({ Value _t8578 = ({ Value _t8580 = v_local_8570; Value _t8581[] = {_t8580}; k_list_from(_t8581, 1); }); Value _t8579 = v_env_8560; k_binary(KOP_CONCAT, _t8578, _t8579, 1029); }); Value _t8582 = v_module_8561; Value _t8583 = v_tail_8562; Value _t8584 = k_int(0LL); Value _t8585 = k_bound(g_m1_nap_value, "nap_value", 1029); Value _t8586[] = {_t8574, _t8577, _t8582, _t8583, _t8584, _t8585}; k_tailcall(_t8573, _t8586, 6, NULL, NULL, 0, 1029); }); });
    }
    _next295: ;
    k_no_match("eval_block", args, 4, 1027);
    return k_nap();
}

static Value fn_m1_eval_statements(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_stmts_8586 = k_nap();
        Value v_env_8587 = k_nap();
        Value v_module_8588 = k_nap();
        Value v_tail_8589 = k_nap();
        Value v_i_8590 = k_nap();
        Value v_result_8591 = k_nap();
        Value _t8593 = args[0];
        v_stmts_8586 = _t8593;
        Value _t8594 = args[1];
        v_env_8587 = _t8594;
        Value _t8595 = args[2];
        v_module_8588 = _t8595;
        Value _t8596 = args[3];
        v_tail_8589 = _t8596;
        Value _t8597 = args[4];
        v_i_8590 = _t8597;
        Value _t8598 = args[5];
        v_result_8591 = _t8598;
        return ({  ({ Value _t8599 = ({ Value _t8600 = v_i_8590; Value _t8601 = ({ Value _t8602 = g_b_m1_len; Value _t8603 = v_stmts_8586; Value _t8604[] = {_t8603}; k_apply(_t8602, _t8604, 1, NULL, NULL, 0, 1032); }); k_binary(KOP_GE, _t8600, _t8601, 1032); }); if (_t8599.kind != K_BOOL) k_error(1032, "if condition must be true or false"); (_t8599.i ? ({ Value _t8605 = k_bound(g_m1_make_tag, "make_tag", 1032); Value _t8606 = k_string_n("ok", 2); Value _t8607 = v_result_8591; Value _t8608[] = {_t8606, _t8607}; k_tailcall(_t8605, _t8608, 2, NULL, NULL, 0, 1032); }) : ({ Value _t8609 = k_bound(g_m1_eval_statement, "eval_statement", 1032); Value _t8610 = v_stmts_8586; Value _t8611 = v_env_8587; Value _t8612 = v_module_8588; Value _t8613 = v_tail_8589; Value _t8614 = v_i_8590; Value _t8615[] = {_t8610, _t8611, _t8612, _t8613, _t8614}; k_tailcall(_t8609, _t8615, 5, NULL, NULL, 0, 1032); })); }); });
    }
    _next296: ;
    k_no_match("eval_statements", args, 6, 1031);
    return k_nap();
}

static Value fn_m1_eval_statement(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_stmts_8615 = k_nap();
        Value v_env_8616 = k_nap();
        Value v_module_8617 = k_nap();
        Value v_tail_8618 = k_nap();
        Value v_i_8619 = k_nap();
        Value _t8621 = args[0];
        v_stmts_8615 = _t8621;
        Value _t8622 = args[1];
        v_env_8616 = _t8622;
        Value _t8623 = args[2];
        v_module_8617 = _t8623;
        Value _t8624 = args[3];
        v_tail_8618 = _t8624;
        Value _t8625 = args[4];
        v_i_8619 = _t8625;
        return ({ Value _t8626 = ({ Value _t8627 = v_stmts_8615; Value _t8628 = v_i_8619; k_index(_t8627, _t8628, 0, 1035); }); Value v_stmt_8628 = k_nap(); Value _t8630 = _t8626; v_stmt_8628 = _t8630; Value _t8631 = ({ Value _t8632 = v_i_8619; Value _t8633 = ({ Value _t8634 = ({ Value _t8636 = g_b_m1_len; Value _t8637 = v_stmts_8615; Value _t8638[] = {_t8637}; k_apply(_t8636, _t8638, 1, NULL, NULL, 0, 1036); }); Value _t8635 = k_int(1LL); k_binary(KOP_SUB, _t8634, _t8635, 1036); }); k_binary(KOP_EQ, _t8632, _t8633, 1036); }); Value v_last_8638 = k_nap(); Value _t8640 = _t8631; v_last_8638 = _t8640; ({ Value _t8641 = ({ Value _t8642 = ({ Value _t8644 = v_stmt_8628; Value _t8645 = k_string_n("kind", 4); k_index(_t8644, _t8645, 0, 1037); }); Value _t8643 = k_string_n("bind", 4); k_binary(KOP_EQ, _t8642, _t8643, 1037); }); if (_t8641.kind != K_BOOL) k_error(1037, "if condition must be true or false"); (_t8641.i ? ({ Value _t8646 = k_bound(g_m1_eval_bind, "eval_bind", 1037); Value _t8647 = v_stmts_8615; Value _t8648 = v_env_8616; Value _t8649 = v_module_8617; Value _t8650 = v_tail_8618; Value _t8651 = v_i_8619; Value _t8652 = v_stmt_8628; Value _t8653[] = {_t8647, _t8648, _t8649, _t8650, _t8651, _t8652}; k_tailcall(_t8646, _t8653, 6, NULL, NULL, 0, 1037); }) : ({ Value _t8654 = ({ Value _t8655 = ({ Value _t8657 = v_stmt_8628; Value _t8658 = k_string_n("kind", 4); k_index(_t8657, _t8658, 0, 1037); }); Value _t8656 = k_string_n("mutate", 6); k_binary(KOP_EQ, _t8655, _t8656, 1037); }); if (_t8654.kind != K_BOOL) k_error(1037, "if condition must be true or false"); (_t8654.i ? ({ Value _t8659 = k_bound(g_m1_eval_mutate, "eval_mutate", 1037); Value _t8660 = v_stmts_8615; Value _t8661 = v_env_8616; Value _t8662 = v_module_8617; Value _t8663 = v_tail_8618; Value _t8664 = v_i_8619; Value _t8665 = v_stmt_8628; Value _t8666[] = {_t8660, _t8661, _t8662, _t8663, _t8664, _t8665}; k_tailcall(_t8659, _t8666, 6, NULL, NULL, 0, 1037); }) : ({ Value _t8667 = k_bound(g_m1_eval_expr_stmt, "eval_expr_stmt", 1037); Value _t8668 = v_stmts_8615; Value _t8669 = v_env_8616; Value _t8670 = v_module_8617; Value _t8671 = v_tail_8618; Value _t8672 = v_i_8619; Value _t8673 = v_stmt_8628; Value _t8674 = v_last_8638; Value _t8675[] = {_t8668, _t8669, _t8670, _t8671, _t8672, _t8673, _t8674}; k_tailcall(_t8667, _t8675, 7, NULL, NULL, 0, 1037); })); })); }); });
    }
    _next297: ;
    k_no_match("eval_statement", args, 5, 1034);
    return k_nap();
}

static Value fn_m1_eval_bind(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_stmts_8675 = k_nap();
        Value v_env_8676 = k_nap();
        Value v_module_8677 = k_nap();
        Value v_tail_8678 = k_nap();
        Value v_i_8679 = k_nap();
        Value v_stmt_8680 = k_nap();
        Value _t8682 = args[0];
        v_stmts_8675 = _t8682;
        Value _t8683 = args[1];
        v_env_8676 = _t8683;
        Value _t8684 = args[2];
        v_module_8677 = _t8684;
        Value _t8685 = args[3];
        v_tail_8678 = _t8685;
        Value _t8686 = args[4];
        v_i_8679 = _t8686;
        Value _t8687 = args[5];
        v_stmt_8680 = _t8687;
        return ({ Value _t8688 = ({ Value _t8689 = ({ Value _t8690 = k_bound(g_m1_eval_node, "eval_node", 1040); Value _t8691 = ({ Value _t8692 = v_stmt_8680; Value _t8693 = k_string_n("b", 1); k_index(_t8692, _t8693, 0, 1040); }); Value _t8694 = v_env_8676; Value _t8695 = v_module_8677; Value _t8696 = k_bool(0); Value _t8697[] = {_t8691, _t8694, _t8695, _t8696}; k_apply(_t8690, _t8697, 4, NULL, NULL, 0, 1040); }); k_propagate(_t8689, 1040); }); Value v_value_8697 = k_nap(); Value _t8699 = _t8688; v_value_8697 = _t8699; Value _t8700 = ({ Value _t8701[] = {k_nap()}; Value _t8702[] = {k_nap()}; k_dict_from(_t8701, _t8702, 0, 1041); }); Value v_bindings_8702 = k_nap(); Value _t8704 = _t8700; v_bindings_8702 = _t8704; ({ Value _t8705 = ({ Value _t8706 = k_bound(g_m1_match_pattern, "match_pattern", 1042); Value _t8707 = ({ Value _t8708 = v_stmt_8680; Value _t8709 = k_string_n("a", 1); k_index(_t8708, _t8709, 0, 1042); }); Value _t8710 = v_value_8697; Value _t8711 = v_bindings_8702; Value _t8712[] = {_t8707, _t8710, _t8711}; k_apply(_t8706, _t8712, 3, NULL, NULL, 0, 1042); }); if (_t8705.kind != K_BOOL) k_error(1042, "if condition must be true or false"); (_t8705.i ? ({ Value _t8713 = k_bound(g_m1_bind_locals, "bind_locals", 1042); Value _t8714 = v_stmts_8675; Value _t8715 = v_env_8676; Value _t8716 = v_module_8677; Value _t8717 = v_tail_8678; Value _t8718 = v_i_8679; Value _t8719 = v_bindings_8702; Value _t8720[] = {_t8714, _t8715, _t8716, _t8717, _t8718, _t8719}; k_tailcall(_t8713, _t8720, 6, NULL, NULL, 0, 1042); }) : ({ Value _t8721 = k_bound(g_m1_make_tag, "make_tag", 1042); Value _t8722 = k_string_n("err", 3); Value _t8723 = ({ Value _t8724 = ({ Value _t8726 = ({ Value _t8728 = k_string_n("pattern does not match ", 23); Value _t8729 = ({ Value _t8730 = k_bound(g_m1_show_quoted, "show_quoted", 1042); Value _t8731 = v_value_8697; Value _t8732[] = {_t8731}; k_apply(_t8730, _t8732, 1, NULL, NULL, 0, 1042); }); k_binary(KOP_CONCAT, _t8728, _t8729, 1042); }); Value _t8727 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t8726, _t8727, 1042); }); Value _t8725 = ({ Value _t8733 = g_b_m1_text; Value _t8734 = ({ Value _t8735 = v_stmt_8680; Value _t8736 = k_string_n("line", 4); k_index(_t8735, _t8736, 0, 1042); }); Value _t8737[] = {_t8734}; k_apply(_t8733, _t8737, 1, NULL, NULL, 0, 1042); }); k_binary(KOP_CONCAT, _t8724, _t8725, 1042); }); Value _t8738[] = {_t8722, _t8723}; k_tailcall(_t8721, _t8738, 2, NULL, NULL, 0, 1042); })); }); });
    }
    _next298: ;
    k_no_match("eval_bind", args, 6, 1039);
    return k_nap();
}

static Value fn_lambda_28(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_name_8759 = k_nap();
        Value _t8761 = args[0];
        v_name_8759 = _t8761;
        return ({ Value _t8762 = g_b_m1_has; Value _t8763 = ({ Value _t8764 = captured[0]; Value _t8765 = k_int(0LL); k_index(_t8764, _t8765, 0, 1046); }); Value _t8766 = v_name_8759; Value _t8767[] = {_t8763, _t8766}; k_tailcall(_t8762, _t8767, 2, NULL, NULL, 0, 1046); });
    }
    _next300: ;
    k_no_match("<lambda>", args, 1, 1046);
    return k_nap();
}

static Value fn_m1_bind_locals(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_stmts_8738 = k_nap();
        Value v_env_8739 = k_nap();
        Value v_module_8740 = k_nap();
        Value v_tail_8741 = k_nap();
        Value v_i_8742 = k_nap();
        Value v_bindings_8743 = k_nap();
        Value _t8745 = args[0];
        v_stmts_8738 = _t8745;
        Value _t8746 = args[1];
        v_env_8739 = _t8746;
        Value _t8747 = args[2];
        v_module_8740 = _t8747;
        Value _t8748 = args[3];
        v_tail_8741 = _t8748;
        Value _t8749 = args[4];
        v_i_8742 = _t8749;
        Value _t8750 = args[5];
        v_bindings_8743 = _t8750;
        return ({ Value _t8751 = ({ Value _t8752 = g_b_m1_keys; Value _t8753 = v_bindings_8743; Value _t8754[] = {_t8753}; k_apply(_t8752, _t8754, 1, NULL, NULL, 0, 1045); }); Value v_names_8754 = k_nap(); Value _t8756 = _t8751; v_names_8754 = _t8756; ({ Value _t8757 = ({ Value _t8758 = k_bound(g_m0_any, "any", 1046); Value _t8759 = k_make_func(fn_lambda_28, k_capture(1, v_env_8739), 1, "<lambda>", 1, fn_lambda_28_params, NULL, NULL, NULL, 0, NULL, 0); Value _t8768 = v_names_8754; Value _t8769[] = {_t8759, _t8768}; k_apply(_t8758, _t8769, 2, NULL, NULL, 0, 1046); }); if (_t8757.kind != K_BOOL) k_error(1046, "if condition must be true or false"); (_t8757.i ? ({ Value _t8770 = k_bound(g_m1_make_tag, "make_tag", 1046); Value _t8771 = k_string_n("err", 3); Value _t8772 = k_string_n("cannot rebind a name", 20); Value _t8773[] = {_t8771, _t8772}; k_tailcall(_t8770, _t8773, 2, NULL, NULL, 0, 1046); }) : ({ Value _t8774 = k_bound(g_m1_store_locals, "store_locals", 1046); Value _t8775 = v_stmts_8738; Value _t8776 = v_env_8739; Value _t8777 = v_module_8740; Value _t8778 = v_tail_8741; Value _t8779 = v_i_8742; Value _t8780 = v_bindings_8743; Value _t8781 = v_names_8754; Value _t8782 = k_int(0LL); Value _t8783[] = {_t8775, _t8776, _t8777, _t8778, _t8779, _t8780, _t8781, _t8782}; k_tailcall(_t8774, _t8783, 8, NULL, NULL, 0, 1046); })); }); });
    }
    _next299: ;
    k_no_match("bind_locals", args, 6, 1044);
    return k_nap();
}

static Value fn_m1_store_locals(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_stmts_8783 = k_nap();
        Value v_env_8784 = k_nap();
        Value v_module_8785 = k_nap();
        Value v_tail_8786 = k_nap();
        Value v_i_8787 = k_nap();
        Value v_bindings_8788 = k_nap();
        Value v_names_8789 = k_nap();
        Value v_j_8790 = k_nap();
        Value _t8792 = args[0];
        v_stmts_8783 = _t8792;
        Value _t8793 = args[1];
        v_env_8784 = _t8793;
        Value _t8794 = args[2];
        v_module_8785 = _t8794;
        Value _t8795 = args[3];
        v_tail_8786 = _t8795;
        Value _t8796 = args[4];
        v_i_8787 = _t8796;
        Value _t8797 = args[5];
        v_bindings_8788 = _t8797;
        Value _t8798 = args[6];
        v_names_8789 = _t8798;
        Value _t8799 = args[7];
        v_j_8790 = _t8799;
        return ({  ({ Value _t8800 = ({ Value _t8801 = v_j_8790; Value _t8802 = ({ Value _t8803 = g_b_m1_len; Value _t8804 = v_names_8789; Value _t8805[] = {_t8804}; k_apply(_t8803, _t8805, 1, NULL, NULL, 0, 1049); }); k_binary(KOP_GE, _t8801, _t8802, 1049); }); if (_t8800.kind != K_BOOL) k_error(1049, "if condition must be true or false"); (_t8800.i ? ({ Value _t8806 = k_bound(g_m1_eval_statements, "eval_statements", 1049); Value _t8807 = v_stmts_8783; Value _t8808 = v_env_8784; Value _t8809 = v_module_8785; Value _t8810 = v_tail_8786; Value _t8811 = ({ Value _t8812 = v_i_8787; Value _t8813 = k_int(1LL); k_binary(KOP_ADD, _t8812, _t8813, 1049); }); Value _t8814 = k_bound(g_m1_nap_value, "nap_value", 1049); Value _t8815[] = {_t8807, _t8808, _t8809, _t8810, _t8811, _t8814}; k_tailcall(_t8806, _t8815, 6, NULL, NULL, 0, 1049); }) : ({ Value _t8816 = k_bound(g_m1_store_local, "store_local", 1049); Value _t8817 = v_stmts_8783; Value _t8818 = v_env_8784; Value _t8819 = v_module_8785; Value _t8820 = v_tail_8786; Value _t8821 = v_i_8787; Value _t8822 = v_bindings_8788; Value _t8823 = v_names_8789; Value _t8824 = v_j_8790; Value _t8825[] = {_t8817, _t8818, _t8819, _t8820, _t8821, _t8822, _t8823, _t8824}; k_tailcall(_t8816, _t8825, 8, NULL, NULL, 0, 1049); })); }); });
    }
    _next301: ;
    k_no_match("store_locals", args, 8, 1048);
    return k_nap();
}

static Value fn_m1_store_local(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_stmts_8825 = k_nap();
        Value v_env_8826 = k_nap();
        Value v_module_8827 = k_nap();
        Value v_tail_8828 = k_nap();
        Value v_i_8829 = k_nap();
        Value v_bindings_8830 = k_nap();
        Value v_names_8831 = k_nap();
        Value v_j_8832 = k_nap();
        Value _t8834 = args[0];
        v_stmts_8825 = _t8834;
        Value _t8835 = args[1];
        v_env_8826 = _t8835;
        Value _t8836 = args[2];
        v_module_8827 = _t8836;
        Value _t8837 = args[3];
        v_tail_8828 = _t8837;
        Value _t8838 = args[4];
        v_i_8829 = _t8838;
        Value _t8839 = args[5];
        v_bindings_8830 = _t8839;
        Value _t8840 = args[6];
        v_names_8831 = _t8840;
        Value _t8841 = args[7];
        v_j_8832 = _t8841;
        return ({ Value _t8842 = ({ Value _t8845 = v_env_8826; Value _t8846 = k_int(0LL); k_index(_t8845, _t8846, 0, 1052); }); Value _t8843 = ({ Value _t8847 = v_names_8831; Value _t8848 = v_j_8832; k_index(_t8847, _t8848, 0, 1052); }); Value _t8844 = ({ Value _t8849 = v_bindings_8830; Value _t8850 = ({ Value _t8851 = v_names_8831; Value _t8852 = v_j_8832; k_index(_t8851, _t8852, 0, 1052); }); k_index(_t8849, _t8850, 0, 1052); }); k_mutate(_t8842, _t8843, _t8844, 1052); ({ Value _t8853 = k_bound(g_m1_store_locals, "store_locals", 1053); Value _t8854 = v_stmts_8825; Value _t8855 = v_env_8826; Value _t8856 = v_module_8827; Value _t8857 = v_tail_8828; Value _t8858 = v_i_8829; Value _t8859 = v_bindings_8830; Value _t8860 = v_names_8831; Value _t8861 = ({ Value _t8862 = v_j_8832; Value _t8863 = k_int(1LL); k_binary(KOP_ADD, _t8862, _t8863, 1053); }); Value _t8864[] = {_t8854, _t8855, _t8856, _t8857, _t8858, _t8859, _t8860, _t8861}; k_tailcall(_t8853, _t8864, 8, NULL, NULL, 0, 1053); }); });
    }
    _next302: ;
    k_no_match("store_local", args, 8, 1051);
    return k_nap();
}

static Value fn_m1_eval_mutate(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_stmts_8864 = k_nap();
        Value v_env_8865 = k_nap();
        Value v_module_8866 = k_nap();
        Value v_tail_8867 = k_nap();
        Value v_i_8868 = k_nap();
        Value v_stmt_8869 = k_nap();
        Value _t8871 = args[0];
        v_stmts_8864 = _t8871;
        Value _t8872 = args[1];
        v_env_8865 = _t8872;
        Value _t8873 = args[2];
        v_module_8866 = _t8873;
        Value _t8874 = args[3];
        v_tail_8867 = _t8874;
        Value _t8875 = args[4];
        v_i_8868 = _t8875;
        Value _t8876 = args[5];
        v_stmt_8869 = _t8876;
        return ({ Value _t8877 = ({ Value _t8878 = ({ Value _t8879 = k_bound(g_m1_eval_node, "eval_node", 1056); Value _t8880 = ({ Value _t8881 = v_stmt_8869; Value _t8882 = k_string_n("a", 1); k_index(_t8881, _t8882, 0, 1056); }); Value _t8883 = v_env_8865; Value _t8884 = v_module_8866; Value _t8885 = k_bool(0); Value _t8886[] = {_t8880, _t8883, _t8884, _t8885}; k_apply(_t8879, _t8886, 4, NULL, NULL, 0, 1056); }); k_propagate(_t8878, 1056); }); Value v_obj_8886 = k_nap(); Value _t8888 = _t8877; v_obj_8886 = _t8888; Value _t8889 = ({ Value _t8890 = ({ Value _t8891 = k_bound(g_m1_eval_node, "eval_node", 1057); Value _t8892 = ({ Value _t8893 = v_stmt_8869; Value _t8894 = k_string_n("b", 1); k_index(_t8893, _t8894, 0, 1057); }); Value _t8895 = v_env_8865; Value _t8896 = v_module_8866; Value _t8897 = k_bool(0); Value _t8898[] = {_t8892, _t8895, _t8896, _t8897}; k_apply(_t8891, _t8898, 4, NULL, NULL, 0, 1057); }); k_propagate(_t8890, 1057); }); Value v_key_8898 = k_nap(); Value _t8900 = _t8889; v_key_8898 = _t8900; Value _t8901 = ({ Value _t8902 = ({ Value _t8903 = k_bound(g_m1_eval_node, "eval_node", 1058); Value _t8904 = ({ Value _t8905 = v_stmt_8869; Value _t8906 = k_string_n("c", 1); k_index(_t8905, _t8906, 0, 1058); }); Value _t8907 = v_env_8865; Value _t8908 = v_module_8866; Value _t8909 = k_bool(0); Value _t8910[] = {_t8904, _t8907, _t8908, _t8909}; k_apply(_t8903, _t8910, 4, NULL, NULL, 0, 1058); }); k_propagate(_t8902, 1058); }); Value v_value_8910 = k_nap(); Value _t8912 = _t8901; v_value_8910 = _t8912; ({ Value _t8913 = ({ Value _t8914 = ({ Value _t8916 = ({ Value _t8918 = g_b_m1_kind; Value _t8919 = v_obj_8886; Value _t8920[] = {_t8919}; k_apply(_t8918, _t8920, 1, NULL, NULL, 0, 1059); }); Value _t8917 = k_string_n("dict", 4); k_binary(KOP_EQ, _t8916, _t8917, 1059); }); int _t8915 = k_need_bool(_t8914, "and", 1059); (_t8915 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t8921 = ({ Value _t8923 = k_bound(g_m1_kind_of, "kind_of", 1059); Value _t8924 = v_key_8898; Value _t8925[] = {_t8924}; k_apply(_t8923, _t8925, 1, NULL, NULL, 0, 1059); }); Value _t8922 = k_string_n("string", 6); k_binary(KOP_EQ, _t8921, _t8922, 1059); }), "and", 1059))); }); if (_t8913.kind != K_BOOL) k_error(1059, "if condition must be true or false"); (_t8913.i ? ({ Value _t8926 = k_bound(g_m1_mutate_dict, "mutate_dict", 1059); Value _t8927 = v_stmts_8864; Value _t8928 = v_env_8865; Value _t8929 = v_module_8866; Value _t8930 = v_tail_8867; Value _t8931 = v_i_8868; Value _t8932 = v_obj_8886; Value _t8933 = v_key_8898; Value _t8934 = v_value_8910; Value _t8935[] = {_t8927, _t8928, _t8929, _t8930, _t8931, _t8932, _t8933, _t8934}; k_tailcall(_t8926, _t8935, 8, NULL, NULL, 0, 1059); }) : ({ Value _t8936 = ({ Value _t8937 = ({ Value _t8939 = ({ Value _t8941 = ({ Value _t8943 = ({ Value _t8945 = k_bound(g_m1_kind_of, "kind_of", 1059); Value _t8946 = v_obj_8886; Value _t8947[] = {_t8946}; k_apply(_t8945, _t8947, 1, NULL, NULL, 0, 1059); }); Value _t8944 = k_string_n("list", 4); k_binary(KOP_EQ, _t8943, _t8944, 1059); }); int _t8942 = k_need_bool(_t8941, "and", 1059); (_t8942 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t8948 = ({ Value _t8950 = k_bound(g_m1_kind_of, "kind_of", 1059); Value _t8951 = v_key_8898; Value _t8952[] = {_t8951}; k_apply(_t8950, _t8952, 1, NULL, NULL, 0, 1059); }); Value _t8949 = k_string_n("int", 3); k_binary(KOP_EQ, _t8948, _t8949, 1059); }), "and", 1059))); }); int _t8940 = k_need_bool(_t8939, "and", 1059); (_t8940 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t8953 = v_key_8898; Value _t8954 = ({ Value _t8955 = k_int(0LL); Value _t8956 = ({ Value _t8957 = g_b_m1_len; Value _t8958 = v_obj_8886; Value _t8959[] = {_t8958}; k_apply(_t8957, _t8959, 1, NULL, NULL, 0, 1059); }); k_binary(KOP_SUB, _t8955, _t8956, 1059); }); k_binary(KOP_GE, _t8953, _t8954, 1059); }), "and", 1059))); }); int _t8938 = k_need_bool(_t8937, "and", 1059); (_t8938 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t8960 = v_key_8898; Value _t8961 = ({ Value _t8962 = g_b_m1_len; Value _t8963 = v_obj_8886; Value _t8964[] = {_t8963}; k_apply(_t8962, _t8964, 1, NULL, NULL, 0, 1059); }); k_binary(KOP_LT, _t8960, _t8961, 1059); }), "and", 1059))); }); if (_t8936.kind != K_BOOL) k_error(1059, "if condition must be true or false"); (_t8936.i ? ({ Value _t8965 = k_bound(g_m1_mutate_list, "mutate_list", 1059); Value _t8966 = v_stmts_8864; Value _t8967 = v_env_8865; Value _t8968 = v_module_8866; Value _t8969 = v_tail_8867; Value _t8970 = v_i_8868; Value _t8971 = v_obj_8886; Value _t8972 = v_key_8898; Value _t8973 = v_value_8910; Value _t8974[] = {_t8966, _t8967, _t8968, _t8969, _t8970, _t8971, _t8972, _t8973}; k_tailcall(_t8965, _t8974, 8, NULL, NULL, 0, 1059); }) : ({ Value _t8975 = k_bound(g_m1_make_tag, "make_tag", 1059); Value _t8976 = k_string_n("err", 3); Value _t8977 = ({ Value _t8978 = ({ Value _t8980 = ({ Value _t8982 = k_string_n("cannot assign into ", 19); Value _t8983 = ({ Value _t8984 = k_bound(g_m1_kind_of, "kind_of", 1059); Value _t8985 = v_obj_8886; Value _t8986[] = {_t8985}; k_apply(_t8984, _t8986, 1, NULL, NULL, 0, 1059); }); k_binary(KOP_CONCAT, _t8982, _t8983, 1059); }); Value _t8981 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t8980, _t8981, 1059); }); Value _t8979 = ({ Value _t8987 = g_b_m1_text; Value _t8988 = ({ Value _t8989 = v_stmt_8869; Value _t8990 = k_string_n("line", 4); k_index(_t8989, _t8990, 0, 1059); }); Value _t8991[] = {_t8988}; k_apply(_t8987, _t8991, 1, NULL, NULL, 0, 1059); }); k_binary(KOP_CONCAT, _t8978, _t8979, 1059); }); Value _t8992[] = {_t8976, _t8977}; k_tailcall(_t8975, _t8992, 2, NULL, NULL, 0, 1059); })); })); }); });
    }
    _next303: ;
    k_no_match("eval_mutate", args, 6, 1055);
    return k_nap();
}

static Value fn_m1_mutate_dict(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_stmts_8992 = k_nap();
        Value v_env_8993 = k_nap();
        Value v_module_8994 = k_nap();
        Value v_tail_8995 = k_nap();
        Value v_i_8996 = k_nap();
        Value v_obj_8997 = k_nap();
        Value v_key_8998 = k_nap();
        Value v_value_8999 = k_nap();
        Value _t9001 = args[0];
        v_stmts_8992 = _t9001;
        Value _t9002 = args[1];
        v_env_8993 = _t9002;
        Value _t9003 = args[2];
        v_module_8994 = _t9003;
        Value _t9004 = args[3];
        v_tail_8995 = _t9004;
        Value _t9005 = args[4];
        v_i_8996 = _t9005;
        Value _t9006 = args[5];
        v_obj_8997 = _t9006;
        Value _t9007 = args[6];
        v_key_8998 = _t9007;
        Value _t9008 = args[7];
        v_value_8999 = _t9008;
        return ({ Value _t9009 = v_obj_8997; Value _t9010 = v_key_8998; Value _t9011 = v_value_8999; k_mutate(_t9009, _t9010, _t9011, 1062); ({ Value _t9012 = k_bound(g_m1_eval_statements, "eval_statements", 1063); Value _t9013 = v_stmts_8992; Value _t9014 = v_env_8993; Value _t9015 = v_module_8994; Value _t9016 = v_tail_8995; Value _t9017 = ({ Value _t9018 = v_i_8996; Value _t9019 = k_int(1LL); k_binary(KOP_ADD, _t9018, _t9019, 1063); }); Value _t9020 = k_bound(g_m1_nap_value, "nap_value", 1063); Value _t9021[] = {_t9013, _t9014, _t9015, _t9016, _t9017, _t9020}; k_tailcall(_t9012, _t9021, 6, NULL, NULL, 0, 1063); }); });
    }
    _next304: ;
    k_no_match("mutate_dict", args, 8, 1061);
    return k_nap();
}

static Value fn_m1_mutate_list(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_stmts_9021 = k_nap();
        Value v_env_9022 = k_nap();
        Value v_module_9023 = k_nap();
        Value v_tail_9024 = k_nap();
        Value v_i_9025 = k_nap();
        Value v_obj_9026 = k_nap();
        Value v_key_9027 = k_nap();
        Value v_value_9028 = k_nap();
        Value _t9030 = args[0];
        v_stmts_9021 = _t9030;
        Value _t9031 = args[1];
        v_env_9022 = _t9031;
        Value _t9032 = args[2];
        v_module_9023 = _t9032;
        Value _t9033 = args[3];
        v_tail_9024 = _t9033;
        Value _t9034 = args[4];
        v_i_9025 = _t9034;
        Value _t9035 = args[5];
        v_obj_9026 = _t9035;
        Value _t9036 = args[6];
        v_key_9027 = _t9036;
        Value _t9037 = args[7];
        v_value_9028 = _t9037;
        return ({ Value _t9038 = v_obj_9026; Value _t9039 = v_key_9027; Value _t9040 = v_value_9028; k_mutate(_t9038, _t9039, _t9040, 1066); ({ Value _t9041 = k_bound(g_m1_eval_statements, "eval_statements", 1067); Value _t9042 = v_stmts_9021; Value _t9043 = v_env_9022; Value _t9044 = v_module_9023; Value _t9045 = v_tail_9024; Value _t9046 = ({ Value _t9047 = v_i_9025; Value _t9048 = k_int(1LL); k_binary(KOP_ADD, _t9047, _t9048, 1067); }); Value _t9049 = k_bound(g_m1_nap_value, "nap_value", 1067); Value _t9050[] = {_t9042, _t9043, _t9044, _t9045, _t9046, _t9049}; k_tailcall(_t9041, _t9050, 6, NULL, NULL, 0, 1067); }); });
    }
    _next305: ;
    k_no_match("mutate_list", args, 8, 1065);
    return k_nap();
}

static Value fn_m1_eval_expr_stmt(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_stmts_9050 = k_nap();
        Value v_env_9051 = k_nap();
        Value v_module_9052 = k_nap();
        Value v_tail_9053 = k_nap();
        Value v_i_9054 = k_nap();
        Value v_stmt_9055 = k_nap();
        Value v_last_9056 = k_nap();
        Value _t9058 = args[0];
        v_stmts_9050 = _t9058;
        Value _t9059 = args[1];
        v_env_9051 = _t9059;
        Value _t9060 = args[2];
        v_module_9052 = _t9060;
        Value _t9061 = args[3];
        v_tail_9053 = _t9061;
        Value _t9062 = args[4];
        v_i_9054 = _t9062;
        Value _t9063 = args[5];
        v_stmt_9055 = _t9063;
        Value _t9064 = args[6];
        v_last_9056 = _t9064;
        return ({ Value _t9065 = ({ Value _t9066 = ({ Value _t9067 = k_bound(g_m1_eval_node, "eval_node", 1070); Value _t9068 = ({ Value _t9069 = v_stmt_9055; Value _t9070 = k_string_n("a", 1); k_index(_t9069, _t9070, 0, 1070); }); Value _t9071 = v_env_9051; Value _t9072 = v_module_9052; Value _t9073 = ({ Value _t9074 = v_tail_9053; int _t9075 = k_need_bool(_t9074, "and", 1070); (_t9075 == 0 ? k_bool(0) : k_bool(k_need_bool(v_last_9056, "and", 1070))); }); Value _t9076[] = {_t9068, _t9071, _t9072, _t9073}; k_apply(_t9067, _t9076, 4, NULL, NULL, 0, 1070); }); k_propagate(_t9066, 1070); }); Value v_value_9076 = k_nap(); Value _t9078 = _t9065; v_value_9076 = _t9078; ({ Value _t9079 = k_bound(g_m1_eval_statements, "eval_statements", 1071); Value _t9080 = v_stmts_9050; Value _t9081 = v_env_9051; Value _t9082 = v_module_9052; Value _t9083 = v_tail_9053; Value _t9084 = ({ Value _t9085 = v_i_9054; Value _t9086 = k_int(1LL); k_binary(KOP_ADD, _t9085, _t9086, 1071); }); Value _t9087 = v_value_9076; Value _t9088[] = {_t9080, _t9081, _t9082, _t9083, _t9084, _t9087}; k_tailcall(_t9079, _t9088, 6, NULL, NULL, 0, 1071); }); });
    }
    _next306: ;
    k_no_match("eval_expr_stmt", args, 7, 1069);
    return k_nap();
}

static Value fn_m1_eval_call(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_9088 = k_nap();
        Value v_env_9089 = k_nap();
        Value v_module_9090 = k_nap();
        Value v_tail_9091 = k_nap();
        Value _t9093 = args[0];
        v_node_9088 = _t9093;
        Value _t9094 = args[1];
        v_env_9089 = _t9094;
        Value _t9095 = args[2];
        v_module_9090 = _t9095;
        Value _t9096 = args[3];
        v_tail_9091 = _t9096;
        return ({ Value _t9097 = ({ Value _t9098 = ({ Value _t9099 = k_bound(g_m1_eval_node, "eval_node", 1074); Value _t9100 = ({ Value _t9101 = v_node_9088; Value _t9102 = k_string_n("a", 1); k_index(_t9101, _t9102, 0, 1074); }); Value _t9103 = v_env_9089; Value _t9104 = v_module_9090; Value _t9105 = k_bool(0); Value _t9106[] = {_t9100, _t9103, _t9104, _t9105}; k_apply(_t9099, _t9106, 4, NULL, NULL, 0, 1074); }); k_propagate(_t9098, 1074); }); Value v_func_9106 = k_nap(); Value _t9108 = _t9097; v_func_9106 = _t9108; Value _t9109 = ({ Value _t9110 = ({ Value _t9111 = k_bound(g_m1_eval_args, "eval_args", 1075); Value _t9112 = ({ Value _t9113 = v_node_9088; Value _t9114 = k_string_n("b", 1); k_index(_t9113, _t9114, 0, 1075); }); Value _t9115 = v_env_9089; Value _t9116 = v_module_9090; Value _t9117[] = {_t9112, _t9115, _t9116}; k_apply(_t9111, _t9117, 3, NULL, NULL, 0, 1075); }); k_propagate(_t9110, 1075); }); Value v_args_9117 = k_nap(); Value _t9119 = _t9109; v_args_9117 = _t9119; Value _t9120 = ({ Value _t9121 = ({ Value _t9122 = k_bound(g_m1_eval_kwargs, "eval_kwargs", 1076); Value _t9123 = ({ Value _t9124 = v_node_9088; Value _t9125 = k_string_n("c", 1); k_index(_t9124, _t9125, 0, 1076); }); Value _t9126 = v_env_9089; Value _t9127 = v_module_9090; Value _t9128[] = {_t9123, _t9126, _t9127}; k_apply(_t9122, _t9128, 3, NULL, NULL, 0, 1076); }); k_propagate(_t9121, 1076); }); Value v_kwargs_9128 = k_nap(); Value _t9130 = _t9120; v_kwargs_9128 = _t9130; ({ Value _t9131 = k_bound(g_m1_call_value, "call_value", 1077); Value _t9132 = v_func_9106; Value _t9133 = v_args_9117; Value _t9134 = v_kwargs_9128; Value _t9135 = v_env_9089; Value _t9136 = v_module_9090; Value _t9137 = ({ Value _t9138 = v_node_9088; Value _t9139 = k_string_n("line", 4); k_index(_t9138, _t9139, 0, 1077); }); Value _t9140 = v_tail_9091; Value _t9141[] = {_t9132, _t9133, _t9134, _t9135, _t9136, _t9137, _t9140}; k_tailcall(_t9131, _t9141, 7, NULL, NULL, 0, 1077); }); });
    }
    _next307: ;
    k_no_match("eval_call", args, 4, 1073);
    return k_nap();
}

static Value fn_m1_eval_kwargs(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_kwarg_nodes_9141 = k_nap();
        Value v_env_9142 = k_nap();
        Value v_module_9143 = k_nap();
        Value _t9145 = args[0];
        v_kwarg_nodes_9141 = _t9145;
        Value _t9146 = args[1];
        v_env_9142 = _t9146;
        Value _t9147 = args[2];
        v_module_9143 = _t9147;
        return ({ Value _t9148 = ({ Value _t9149[] = {k_nap()}; Value _t9150[] = {k_nap()}; k_dict_from(_t9149, _t9150, 0, 1080); }); Value v_d_9150 = k_nap(); Value _t9152 = _t9148; v_d_9150 = _t9152; ({ Value _t9153 = k_bound(g_m1_eval_kwargs_loop, "eval_kwargs_loop", 1081); Value _t9154 = ({ Value _t9155 = g_b_m1_keys; Value _t9156 = v_kwarg_nodes_9141; Value _t9157[] = {_t9156}; k_apply(_t9155, _t9157, 1, NULL, NULL, 0, 1081); }); Value _t9158 = v_kwarg_nodes_9141; Value _t9159 = v_env_9142; Value _t9160 = v_module_9143; Value _t9161 = k_int(0LL); Value _t9162 = v_d_9150; Value _t9163[] = {_t9154, _t9158, _t9159, _t9160, _t9161, _t9162}; k_tailcall(_t9153, _t9163, 6, NULL, NULL, 0, 1081); }); });
    }
    _next308: ;
    k_no_match("eval_kwargs", args, 3, 1079);
    return k_nap();
}

static Value fn_m1_eval_kwargs_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_names_9163 = k_nap();
        Value v_kwarg_nodes_9164 = k_nap();
        Value v_env_9165 = k_nap();
        Value v_module_9166 = k_nap();
        Value v_i_9167 = k_nap();
        Value v_d_9168 = k_nap();
        Value _t9170 = args[0];
        v_names_9163 = _t9170;
        Value _t9171 = args[1];
        v_kwarg_nodes_9164 = _t9171;
        Value _t9172 = args[2];
        v_env_9165 = _t9172;
        Value _t9173 = args[3];
        v_module_9166 = _t9173;
        Value _t9174 = args[4];
        v_i_9167 = _t9174;
        Value _t9175 = args[5];
        v_d_9168 = _t9175;
        return ({  ({ Value _t9176 = ({ Value _t9177 = v_i_9167; Value _t9178 = ({ Value _t9179 = g_b_m1_len; Value _t9180 = v_names_9163; Value _t9181[] = {_t9180}; k_apply(_t9179, _t9181, 1, NULL, NULL, 0, 1084); }); k_binary(KOP_GE, _t9177, _t9178, 1084); }); if (_t9176.kind != K_BOOL) k_error(1084, "if condition must be true or false"); (_t9176.i ? ({ Value _t9182 = k_bound(g_m1_make_tag, "make_tag", 1084); Value _t9183 = k_string_n("ok", 2); Value _t9184 = v_d_9168; Value _t9185[] = {_t9183, _t9184}; k_tailcall(_t9182, _t9185, 2, NULL, NULL, 0, 1084); }) : ({ Value _t9186 = k_bound(g_m1_eval_kwarg_more, "eval_kwarg_more", 1084); Value _t9187 = v_names_9163; Value _t9188 = v_kwarg_nodes_9164; Value _t9189 = v_env_9165; Value _t9190 = v_module_9166; Value _t9191 = v_i_9167; Value _t9192 = v_d_9168; Value _t9193[] = {_t9187, _t9188, _t9189, _t9190, _t9191, _t9192}; k_tailcall(_t9186, _t9193, 6, NULL, NULL, 0, 1084); })); }); });
    }
    _next309: ;
    k_no_match("eval_kwargs_loop", args, 6, 1083);
    return k_nap();
}

static Value fn_m1_eval_kwarg_more(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_names_9193 = k_nap();
        Value v_kwarg_nodes_9194 = k_nap();
        Value v_env_9195 = k_nap();
        Value v_module_9196 = k_nap();
        Value v_i_9197 = k_nap();
        Value v_d_9198 = k_nap();
        Value _t9200 = args[0];
        v_names_9193 = _t9200;
        Value _t9201 = args[1];
        v_kwarg_nodes_9194 = _t9201;
        Value _t9202 = args[2];
        v_env_9195 = _t9202;
        Value _t9203 = args[3];
        v_module_9196 = _t9203;
        Value _t9204 = args[4];
        v_i_9197 = _t9204;
        Value _t9205 = args[5];
        v_d_9198 = _t9205;
        return ({ Value _t9206 = v_d_9198; Value _t9207 = ({ Value _t9209 = v_names_9193; Value _t9210 = v_i_9197; k_index(_t9209, _t9210, 0, 1087); }); Value _t9208 = ({ Value _t9211 = ({ Value _t9212 = k_bound(g_m1_eval_node, "eval_node", 1087); Value _t9213 = ({ Value _t9214 = v_kwarg_nodes_9194; Value _t9215 = ({ Value _t9216 = v_names_9193; Value _t9217 = v_i_9197; k_index(_t9216, _t9217, 0, 1087); }); k_index(_t9214, _t9215, 0, 1087); }); Value _t9218 = v_env_9195; Value _t9219 = v_module_9196; Value _t9220 = k_bool(0); Value _t9221[] = {_t9213, _t9218, _t9219, _t9220}; k_apply(_t9212, _t9221, 4, NULL, NULL, 0, 1087); }); k_propagate(_t9211, 1087); }); k_mutate(_t9206, _t9207, _t9208, 1087); ({ Value _t9222 = k_bound(g_m1_eval_kwargs_loop, "eval_kwargs_loop", 1088); Value _t9223 = v_names_9193; Value _t9224 = v_kwarg_nodes_9194; Value _t9225 = v_env_9195; Value _t9226 = v_module_9196; Value _t9227 = ({ Value _t9228 = v_i_9197; Value _t9229 = k_int(1LL); k_binary(KOP_ADD, _t9228, _t9229, 1088); }); Value _t9230 = v_d_9198; Value _t9231[] = {_t9223, _t9224, _t9225, _t9226, _t9227, _t9230}; k_tailcall(_t9222, _t9231, 6, NULL, NULL, 0, 1088); }); });
    }
    _next310: ;
    k_no_match("eval_kwarg_more", args, 6, 1086);
    return k_nap();
}

static Value fn_m1_call_value(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_9231 = k_nap();
        Value v_args_9232 = k_nap();
        Value v_kwargs_9233 = k_nap();
        Value v_env_9234 = k_nap();
        Value v_module_9235 = k_nap();
        Value v_line_9236 = k_nap();
        Value v_tail_9237 = k_nap();
        Value _t9239 = args[0];
        v_func_9231 = _t9239;
        Value _t9240 = args[1];
        v_args_9232 = _t9240;
        Value _t9241 = args[2];
        v_kwargs_9233 = _t9241;
        Value _t9242 = args[3];
        v_env_9234 = _t9242;
        Value _t9243 = args[4];
        v_module_9235 = _t9243;
        Value _t9244 = args[5];
        v_line_9236 = _t9244;
        Value _t9245 = args[6];
        v_tail_9237 = _t9245;
        return ({  ({ Value _t9246 = ({ Value _t9247 = ({ Value _t9249 = ({ Value _t9251 = k_bound(g_m1_kind_of, "kind_of", 1091); Value _t9252 = v_func_9231; Value _t9253[] = {_t9252}; k_apply(_t9251, _t9253, 1, NULL, NULL, 0, 1091); }); Value _t9250 = k_string_n("function", 8); k_binary(KOP_EQ, _t9249, _t9250, 1091); }); int _t9248 = k_need_bool(_t9247, "and", 1091); (_t9248 == 0 ? k_bool(0) : k_bool(k_need_bool(v_tail_9237, "and", 1091))); }); if (_t9246.kind != K_BOOL) k_error(1091, "if condition must be true or false"); (_t9246.i ? ({ Value _t9254 = k_bound(g_m1_make_tag, "make_tag", 1091); Value _t9255 = k_string_n("ok", 2); Value _t9256 = ({ Value _t9257 = k_bound(g_m1_make_tailcall, "make_tailcall", 1091); Value _t9258 = v_func_9231; Value _t9259 = v_args_9232; Value _t9260 = v_kwargs_9233; Value _t9261 = v_env_9234; Value _t9262 = v_module_9235; Value _t9263 = v_line_9236; Value _t9264[] = {_t9258, _t9259, _t9260, _t9261, _t9262, _t9263}; k_apply(_t9257, _t9264, 6, NULL, NULL, 0, 1091); }); Value _t9265[] = {_t9255, _t9256}; k_tailcall(_t9254, _t9265, 2, NULL, NULL, 0, 1091); }) : ({ Value _t9266 = ({ Value _t9267 = ({ Value _t9269 = ({ Value _t9271 = k_bound(g_m1_kind_of, "kind_of", 1091); Value _t9272 = v_func_9231; Value _t9273[] = {_t9272}; k_apply(_t9271, _t9273, 1, NULL, NULL, 0, 1091); }); Value _t9270 = k_string_n("function", 8); k_binary(KOP_EQ, _t9269, _t9270, 1091); }); int _t9268 = k_need_bool(_t9267, "or", 1091); (_t9268 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t9274 = ({ Value _t9276 = k_bound(g_m1_kind_of, "kind_of", 1091); Value _t9277 = v_func_9231; Value _t9278[] = {_t9277}; k_apply(_t9276, _t9278, 1, NULL, NULL, 0, 1091); }); Value _t9275 = k_string_n("builtin", 7); k_binary(KOP_EQ, _t9274, _t9275, 1091); }), "or", 1091))); }); if (_t9266.kind != K_BOOL) k_error(1091, "if condition must be true or false"); (_t9266.i ? ({ Value _t9279 = k_bound(g_m1_apply_function, "apply_function", 1091); Value _t9280 = v_func_9231; Value _t9281 = v_args_9232; Value _t9282 = v_kwargs_9233; Value _t9283 = v_env_9234; Value _t9284 = v_module_9235; Value _t9285 = v_line_9236; Value _t9286[] = {_t9280, _t9281, _t9282, _t9283, _t9284, _t9285}; k_tailcall(_t9279, _t9286, 6, NULL, NULL, 0, 1091); }) : ({ Value _t9287 = k_bound(g_m1_make_tag, "make_tag", 1091); Value _t9288 = k_string_n("err", 3); Value _t9289 = ({ Value _t9290 = ({ Value _t9292 = ({ Value _t9294 = k_bound(g_m1_show_value, "show_value", 1091); Value _t9295 = v_func_9231; Value _t9296[] = {_t9295}; k_apply(_t9294, _t9296, 1, NULL, NULL, 0, 1091); }); Value _t9293 = k_string_n(" is not a function at line ", 27); k_binary(KOP_CONCAT, _t9292, _t9293, 1091); }); Value _t9291 = ({ Value _t9297 = g_b_m1_text; Value _t9298 = v_line_9236; Value _t9299[] = {_t9298}; k_apply(_t9297, _t9299, 1, NULL, NULL, 0, 1091); }); k_binary(KOP_CONCAT, _t9290, _t9291, 1091); }); Value _t9300[] = {_t9288, _t9289}; k_tailcall(_t9287, _t9300, 2, NULL, NULL, 0, 1091); })); })); }); });
    }
    _next311: ;
    k_no_match("call_value", args, 7, 1090);
    return k_nap();
}

static Value fn_m1_make_tailcall(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_9300 = k_nap();
        Value v_args_9301 = k_nap();
        Value v_kwargs_9302 = k_nap();
        Value v_env_9303 = k_nap();
        Value v_module_9304 = k_nap();
        Value v_line_9305 = k_nap();
        Value _t9307 = args[0];
        v_func_9300 = _t9307;
        Value _t9308 = args[1];
        v_args_9301 = _t9308;
        Value _t9309 = args[2];
        v_kwargs_9302 = _t9309;
        Value _t9310 = args[3];
        v_env_9303 = _t9310;
        Value _t9311 = args[4];
        v_module_9304 = _t9311;
        Value _t9312 = args[5];
        v_line_9305 = _t9312;
        return ({ Value _t9313 = ({ Value _t9314[] = {k_nap()}; Value _t9315[] = {k_nap()}; k_dict_from(_t9314, _t9315, 0, 1094); }); Value v_d_9315 = k_nap(); Value _t9317 = _t9313; v_d_9315 = _t9317; Value _t9318 = v_d_9315; Value _t9319 = k_string_n("__kalang", 8); Value _t9320 = k_string_n("tailcall", 8); k_mutate(_t9318, _t9319, _t9320, 1095); Value _t9321 = v_d_9315; Value _t9322 = k_string_n("func", 4); Value _t9323 = v_func_9300; k_mutate(_t9321, _t9322, _t9323, 1096); Value _t9324 = v_d_9315; Value _t9325 = k_string_n("args", 4); Value _t9326 = v_args_9301; k_mutate(_t9324, _t9325, _t9326, 1097); Value _t9327 = v_d_9315; Value _t9328 = k_string_n("kwargs", 6); Value _t9329 = v_kwargs_9302; k_mutate(_t9327, _t9328, _t9329, 1098); Value _t9330 = v_d_9315; Value _t9331 = k_string_n("env", 3); Value _t9332 = v_env_9303; k_mutate(_t9330, _t9331, _t9332, 1099); Value _t9333 = v_d_9315; Value _t9334 = k_string_n("module", 6); Value _t9335 = v_module_9304; k_mutate(_t9333, _t9334, _t9335, 1100); Value _t9336 = v_d_9315; Value _t9337 = k_string_n("line", 4); Value _t9338 = v_line_9305; k_mutate(_t9336, _t9337, _t9338, 1101); v_d_9315; });
    }
    _next312: ;
    k_no_match("make_tailcall", args, 6, 1093);
    return k_nap();
}

static Value fn_m1_eval_pipe(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_9338 = k_nap();
        Value v_env_9339 = k_nap();
        Value v_module_9340 = k_nap();
        Value v_tail_9341 = k_nap();
        Value _t9343 = args[0];
        v_node_9338 = _t9343;
        Value _t9344 = args[1];
        v_env_9339 = _t9344;
        Value _t9345 = args[2];
        v_module_9340 = _t9345;
        Value _t9346 = args[3];
        v_tail_9341 = _t9346;
        return ({ Value _t9347 = ({ Value _t9348 = ({ Value _t9349 = k_bound(g_m1_eval_node, "eval_node", 1105); Value _t9350 = ({ Value _t9351 = v_node_9338; Value _t9352 = k_string_n("a", 1); k_index(_t9351, _t9352, 0, 1105); }); Value _t9353 = v_env_9339; Value _t9354 = v_module_9340; Value _t9355 = k_bool(0); Value _t9356[] = {_t9350, _t9353, _t9354, _t9355}; k_apply(_t9349, _t9356, 4, NULL, NULL, 0, 1105); }); k_propagate(_t9348, 1105); }); Value v_value_9356 = k_nap(); Value _t9358 = _t9347; v_value_9356 = _t9358; ({ Value _t9359 = ({ Value _t9360 = ({ Value _t9362 = ({ Value _t9364 = v_node_9338; Value _t9365 = k_string_n("b", 1); k_index(_t9364, _t9365, 0, 1106); }); Value _t9363 = k_string_n("kind", 4); k_index(_t9362, _t9363, 0, 1106); }); Value _t9361 = k_string_n("call", 4); k_binary(KOP_EQ, _t9360, _t9361, 1106); }); if (_t9359.kind != K_BOOL) k_error(1106, "if condition must be true or false"); (_t9359.i ? ({ Value _t9366 = k_bound(g_m1_eval_pipe_call, "eval_pipe_call", 1106); Value _t9367 = v_node_9338; Value _t9368 = v_env_9339; Value _t9369 = v_module_9340; Value _t9370 = v_tail_9341; Value _t9371 = v_value_9356; Value _t9372[] = {_t9367, _t9368, _t9369, _t9370, _t9371}; k_tailcall(_t9366, _t9372, 5, NULL, NULL, 0, 1106); }) : ({ Value _t9373 = k_bound(g_m1_eval_pipe_func, "eval_pipe_func", 1106); Value _t9374 = v_node_9338; Value _t9375 = v_env_9339; Value _t9376 = v_module_9340; Value _t9377 = v_tail_9341; Value _t9378 = v_value_9356; Value _t9379[] = {_t9374, _t9375, _t9376, _t9377, _t9378}; k_tailcall(_t9373, _t9379, 5, NULL, NULL, 0, 1106); })); }); });
    }
    _next313: ;
    k_no_match("eval_pipe", args, 4, 1104);
    return k_nap();
}

static Value fn_m1_eval_pipe_func(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_9379 = k_nap();
        Value v_env_9380 = k_nap();
        Value v_module_9381 = k_nap();
        Value v_tail_9382 = k_nap();
        Value v_value_9383 = k_nap();
        Value _t9385 = args[0];
        v_node_9379 = _t9385;
        Value _t9386 = args[1];
        v_env_9380 = _t9386;
        Value _t9387 = args[2];
        v_module_9381 = _t9387;
        Value _t9388 = args[3];
        v_tail_9382 = _t9388;
        Value _t9389 = args[4];
        v_value_9383 = _t9389;
        return ({ Value _t9390 = ({ Value _t9391 = ({ Value _t9392 = k_bound(g_m1_eval_node, "eval_node", 1109); Value _t9393 = ({ Value _t9394 = v_node_9379; Value _t9395 = k_string_n("b", 1); k_index(_t9394, _t9395, 0, 1109); }); Value _t9396 = v_env_9380; Value _t9397 = v_module_9381; Value _t9398 = k_bool(0); Value _t9399[] = {_t9393, _t9396, _t9397, _t9398}; k_apply(_t9392, _t9399, 4, NULL, NULL, 0, 1109); }); k_propagate(_t9391, 1109); }); Value v_func_9399 = k_nap(); Value _t9401 = _t9390; v_func_9399 = _t9401; ({ Value _t9402 = k_bound(g_m1_call_value, "call_value", 1110); Value _t9403 = v_func_9399; Value _t9404 = ({ Value _t9405 = v_value_9383; Value _t9406[] = {_t9405}; k_list_from(_t9406, 1); }); Value _t9407 = ({ Value _t9408[] = {k_nap()}; Value _t9409[] = {k_nap()}; k_dict_from(_t9408, _t9409, 0, 1110); }); Value _t9410 = v_env_9380; Value _t9411 = v_module_9381; Value _t9412 = ({ Value _t9413 = v_node_9379; Value _t9414 = k_string_n("line", 4); k_index(_t9413, _t9414, 0, 1110); }); Value _t9415 = v_tail_9382; Value _t9416[] = {_t9403, _t9404, _t9407, _t9410, _t9411, _t9412, _t9415}; k_tailcall(_t9402, _t9416, 7, NULL, NULL, 0, 1110); }); });
    }
    _next314: ;
    k_no_match("eval_pipe_func", args, 5, 1108);
    return k_nap();
}

static Value fn_m1_eval_pipe_call(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_9416 = k_nap();
        Value v_env_9417 = k_nap();
        Value v_module_9418 = k_nap();
        Value v_tail_9419 = k_nap();
        Value v_value_9420 = k_nap();
        Value _t9422 = args[0];
        v_node_9416 = _t9422;
        Value _t9423 = args[1];
        v_env_9417 = _t9423;
        Value _t9424 = args[2];
        v_module_9418 = _t9424;
        Value _t9425 = args[3];
        v_tail_9419 = _t9425;
        Value _t9426 = args[4];
        v_value_9420 = _t9426;
        return ({ Value _t9427 = ({ Value _t9428 = v_node_9416; Value _t9429 = k_string_n("b", 1); k_index(_t9428, _t9429, 0, 1113); }); Value v_call_9429 = k_nap(); Value _t9431 = _t9427; v_call_9429 = _t9431; Value _t9432 = ({ Value _t9433 = ({ Value _t9434 = k_bound(g_m1_eval_node, "eval_node", 1114); Value _t9435 = ({ Value _t9436 = v_call_9429; Value _t9437 = k_string_n("a", 1); k_index(_t9436, _t9437, 0, 1114); }); Value _t9438 = v_env_9417; Value _t9439 = v_module_9418; Value _t9440 = k_bool(0); Value _t9441[] = {_t9435, _t9438, _t9439, _t9440}; k_apply(_t9434, _t9441, 4, NULL, NULL, 0, 1114); }); k_propagate(_t9433, 1114); }); Value v_func_9441 = k_nap(); Value _t9443 = _t9432; v_func_9441 = _t9443; Value _t9444 = ({ Value _t9445 = ({ Value _t9446 = k_bound(g_m1_eval_args, "eval_args", 1115); Value _t9447 = ({ Value _t9448 = v_call_9429; Value _t9449 = k_string_n("b", 1); k_index(_t9448, _t9449, 0, 1115); }); Value _t9450 = v_env_9417; Value _t9451 = v_module_9418; Value _t9452[] = {_t9447, _t9450, _t9451}; k_apply(_t9446, _t9452, 3, NULL, NULL, 0, 1115); }); k_propagate(_t9445, 1115); }); Value v_args_9452 = k_nap(); Value _t9454 = _t9444; v_args_9452 = _t9454; Value _t9455 = ({ Value _t9456 = ({ Value _t9457 = k_bound(g_m1_eval_kwargs, "eval_kwargs", 1116); Value _t9458 = ({ Value _t9459 = v_call_9429; Value _t9460 = k_string_n("c", 1); k_index(_t9459, _t9460, 0, 1116); }); Value _t9461 = v_env_9417; Value _t9462 = v_module_9418; Value _t9463[] = {_t9458, _t9461, _t9462}; k_apply(_t9457, _t9463, 3, NULL, NULL, 0, 1116); }); k_propagate(_t9456, 1116); }); Value v_kwargs_9463 = k_nap(); Value _t9465 = _t9455; v_kwargs_9463 = _t9465; (void)(({ Value _t9466 = g_b_m1_push; Value _t9467 = v_args_9452; Value _t9468 = v_value_9420; Value _t9469[] = {_t9467, _t9468}; k_apply(_t9466, _t9469, 2, NULL, NULL, 0, 1117); })); ({ Value _t9470 = k_bound(g_m1_call_value, "call_value", 1118); Value _t9471 = v_func_9441; Value _t9472 = v_args_9452; Value _t9473 = v_kwargs_9463; Value _t9474 = v_env_9417; Value _t9475 = v_module_9418; Value _t9476 = ({ Value _t9477 = v_node_9416; Value _t9478 = k_string_n("line", 4); k_index(_t9477, _t9478, 0, 1118); }); Value _t9479 = v_tail_9419; Value _t9480[] = {_t9471, _t9472, _t9473, _t9474, _t9475, _t9476, _t9479}; k_tailcall(_t9470, _t9480, 7, NULL, NULL, 0, 1118); }); });
    }
    _next315: ;
    k_no_match("eval_pipe_call", args, 5, 1112);
    return k_nap();
}

static Value fn_m1_eval_propagate(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_9480 = k_nap();
        Value v_env_9481 = k_nap();
        Value v_module_9482 = k_nap();
        Value _t9484 = args[0];
        v_node_9480 = _t9484;
        Value _t9485 = args[1];
        v_env_9481 = _t9485;
        Value _t9486 = args[2];
        v_module_9482 = _t9486;
        return ({ Value _t9487 = ({ Value _t9488 = ({ Value _t9489 = k_bound(g_m1_eval_node, "eval_node", 1121); Value _t9490 = ({ Value _t9491 = v_node_9480; Value _t9492 = k_string_n("a", 1); k_index(_t9491, _t9492, 0, 1121); }); Value _t9493 = v_env_9481; Value _t9494 = v_module_9482; Value _t9495 = k_bool(0); Value _t9496[] = {_t9490, _t9493, _t9494, _t9495}; k_apply(_t9489, _t9496, 4, NULL, NULL, 0, 1121); }); k_propagate(_t9488, 1121); }); Value v_value_9496 = k_nap(); Value _t9498 = _t9487; v_value_9496 = _t9498; ({ Value _t9499 = ({ Value _t9500 = k_bound(g_m1_is_tagged, "is_tagged", 1122); Value _t9501 = v_value_9496; Value _t9502 = k_string_n("ok", 2); Value _t9503[] = {_t9501, _t9502}; k_apply(_t9500, _t9503, 2, NULL, NULL, 0, 1122); }); if (_t9499.kind != K_BOOL) k_error(1122, "if condition must be true or false"); (_t9499.i ? ({ Value _t9504 = k_bound(g_m1_make_tag, "make_tag", 1122); Value _t9505 = k_string_n("ok", 2); Value _t9506 = ({ Value _t9507 = k_bound(g_m1_tagged_value, "tagged_value", 1122); Value _t9508 = v_value_9496; Value _t9509[] = {_t9508}; k_apply(_t9507, _t9509, 1, NULL, NULL, 0, 1122); }); Value _t9510[] = {_t9505, _t9506}; k_tailcall(_t9504, _t9510, 2, NULL, NULL, 0, 1122); }) : ({ Value _t9511 = ({ Value _t9512 = k_bound(g_m1_is_tagged, "is_tagged", 1122); Value _t9513 = v_value_9496; Value _t9514 = k_string_n("err", 3); Value _t9515[] = {_t9513, _t9514}; k_apply(_t9512, _t9515, 2, NULL, NULL, 0, 1122); }); if (_t9511.kind != K_BOOL) k_error(1122, "if condition must be true or false"); (_t9511.i ? ({ Value _t9516 = k_bound(g_m1_make_tag, "make_tag", 1122); Value _t9517 = k_string_n("err", 3); Value _t9518 = ({ Value _t9519 = k_bound(g_m1_make_propagate, "make_propagate", 1122); Value _t9520 = ({ Value _t9521 = k_bound(g_m1_tagged_value, "tagged_value", 1122); Value _t9522 = v_value_9496; Value _t9523[] = {_t9522}; k_apply(_t9521, _t9523, 1, NULL, NULL, 0, 1122); }); Value _t9524[] = {_t9520}; k_apply(_t9519, _t9524, 1, NULL, NULL, 0, 1122); }); Value _t9525[] = {_t9517, _t9518}; k_tailcall(_t9516, _t9525, 2, NULL, NULL, 0, 1122); }) : ({ Value _t9526 = k_bound(g_m1_make_tag, "make_tag", 1122); Value _t9527 = k_string_n("err", 3); Value _t9528 = ({ Value _t9529 = k_string_n("? needs an ok/err value at line ", 32); Value _t9530 = ({ Value _t9531 = g_b_m1_text; Value _t9532 = ({ Value _t9533 = v_node_9480; Value _t9534 = k_string_n("line", 4); k_index(_t9533, _t9534, 0, 1122); }); Value _t9535[] = {_t9532}; k_apply(_t9531, _t9535, 1, NULL, NULL, 0, 1122); }); k_binary(KOP_CONCAT, _t9529, _t9530, 1122); }); Value _t9536[] = {_t9527, _t9528}; k_tailcall(_t9526, _t9536, 2, NULL, NULL, 0, 1122); })); })); }); });
    }
    _next316: ;
    k_no_match("eval_propagate", args, 3, 1120);
    return k_nap();
}

static Value fn_m1_make_propagate(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_value_9536 = k_nap();
        Value _t9538 = args[0];
        v_value_9536 = _t9538;
        return ({ Value _t9539 = ({ Value _t9540[] = {k_nap()}; Value _t9541[] = {k_nap()}; k_dict_from(_t9540, _t9541, 0, 1125); }); Value v_d_9541 = k_nap(); Value _t9543 = _t9539; v_d_9541 = _t9543; Value _t9544 = v_d_9541; Value _t9545 = k_string_n("__kalang", 8); Value _t9546 = k_string_n("propagate", 9); k_mutate(_t9544, _t9545, _t9546, 1126); Value _t9547 = v_d_9541; Value _t9548 = k_string_n("value", 5); Value _t9549 = v_value_9536; k_mutate(_t9547, _t9548, _t9549, 1127); v_d_9541; });
    }
    _next317: ;
    k_no_match("make_propagate", args, 1, 1124);
    return k_nap();
}

static Value fn_m1_eval_member(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_9549 = k_nap();
        Value v_env_9550 = k_nap();
        Value v_module_9551 = k_nap();
        Value _t9553 = args[0];
        v_node_9549 = _t9553;
        Value _t9554 = args[1];
        v_env_9550 = _t9554;
        Value _t9555 = args[2];
        v_module_9551 = _t9555;
        return ({ Value _t9556 = ({ Value _t9557 = v_node_9549; Value _t9558 = k_string_n("a", 1); k_index(_t9557, _t9558, 0, 1131); }); Value v_ns_9558 = k_nap(); Value _t9560 = _t9556; v_ns_9558 = _t9560; Value _t9561 = ({ Value _t9562 = v_node_9549; Value _t9563 = k_string_n("b", 1); k_index(_t9562, _t9563, 0, 1132); }); Value v_member_9563 = k_nap(); Value _t9565 = _t9561; v_member_9563 = _t9565; ({ Value _t9566 = ({ Value _t9567 = ({ Value _t9568 = g_b_m1_has; Value _t9569 = ({ Value _t9570 = v_module_9551; Value _t9571 = k_string_n("namespaces", 10); k_index(_t9570, _t9571, 0, 1133); }); Value _t9572 = v_ns_9558; Value _t9573[] = {_t9569, _t9572}; k_apply(_t9568, _t9573, 2, NULL, NULL, 0, 1133); }); k_bool(!k_need_bool(_t9567, "not", 1133)); }); if (_t9566.kind != K_BOOL) k_error(1133, "if condition must be true or false"); (_t9566.i ? ({ Value _t9574 = k_bound(g_m1_make_tag, "make_tag", 1133); Value _t9575 = k_string_n("err", 3); Value _t9576 = ({ Value _t9577 = ({ Value _t9579 = ({ Value _t9581 = k_string_n("unbound name: ", 14); Value _t9582 = v_ns_9558; k_binary(KOP_CONCAT, _t9581, _t9582, 1133); }); Value _t9580 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t9579, _t9580, 1133); }); Value _t9578 = ({ Value _t9583 = g_b_m1_text; Value _t9584 = ({ Value _t9585 = v_node_9549; Value _t9586 = k_string_n("line", 4); k_index(_t9585, _t9586, 0, 1133); }); Value _t9587[] = {_t9584}; k_apply(_t9583, _t9587, 1, NULL, NULL, 0, 1133); }); k_binary(KOP_CONCAT, _t9577, _t9578, 1133); }); Value _t9588[] = {_t9575, _t9576}; k_tailcall(_t9574, _t9588, 2, NULL, NULL, 0, 1133); }) : ({ Value _t9589 = k_bound(g_m1_member_value, "member_value", 1133); Value _t9590 = v_module_9551; Value _t9591 = v_ns_9558; Value _t9592 = v_member_9563; Value _t9593 = ({ Value _t9594 = v_node_9549; Value _t9595 = k_string_n("line", 4); k_index(_t9594, _t9595, 0, 1133); }); Value _t9596[] = {_t9590, _t9591, _t9592, _t9593}; k_tailcall(_t9589, _t9596, 4, NULL, NULL, 0, 1133); })); }); });
    }
    _next318: ;
    k_no_match("eval_member", args, 3, 1130);
    return k_nap();
}

static Value fn_m1_member_value(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_9596 = k_nap();
        Value v_ns_9597 = k_nap();
        Value v_member_9598 = k_nap();
        Value v_line_9599 = k_nap();
        Value _t9601 = args[0];
        v_module_9596 = _t9601;
        Value _t9602 = args[1];
        v_ns_9597 = _t9602;
        Value _t9603 = args[2];
        v_member_9598 = _t9603;
        Value _t9604 = args[3];
        v_line_9599 = _t9604;
        return ({ Value _t9605 = ({ Value _t9606 = ({ Value _t9608 = v_module_9596; Value _t9609 = k_string_n("namespaces", 10); k_index(_t9608, _t9609, 0, 1136); }); Value _t9607 = v_ns_9597; k_index(_t9606, _t9607, 0, 1136); }); Value v_sub_9609 = k_nap(); Value _t9611 = _t9605; v_sub_9609 = _t9611; ({ Value _t9612 = ({ Value _t9613 = k_bound(g_m1_starts_at, "starts_at", 1137); Value _t9614 = v_member_9598; Value _t9615 = k_int(0LL); Value _t9616 = k_string_n("_", 1); Value _t9617[] = {_t9614, _t9615, _t9616}; k_apply(_t9613, _t9617, 3, NULL, NULL, 0, 1137); }); if (_t9612.kind != K_BOOL) k_error(1137, "if condition must be true or false"); (_t9612.i ? ({ Value _t9618 = k_bound(g_m1_make_tag, "make_tag", 1137); Value _t9619 = k_string_n("err", 3); Value _t9620 = ({ Value _t9621 = ({ Value _t9623 = ({ Value _t9625 = v_ns_9597; Value _t9626 = k_string_n(".", 1); k_binary(KOP_CONCAT, _t9625, _t9626, 1137); }); Value _t9624 = v_member_9598; k_binary(KOP_CONCAT, _t9623, _t9624, 1137); }); Value _t9622 = k_string_n(" is private", 11); k_binary(KOP_CONCAT, _t9621, _t9622, 1137); }); Value _t9627[] = {_t9619, _t9620}; k_tailcall(_t9618, _t9627, 2, NULL, NULL, 0, 1137); }) : ({ Value _t9628 = ({ Value _t9629 = g_b_m1_has; Value _t9630 = ({ Value _t9631 = v_sub_9609; Value _t9632 = k_string_n("globals", 7); k_index(_t9631, _t9632, 0, 1137); }); Value _t9633 = v_member_9598; Value _t9634[] = {_t9630, _t9633}; k_apply(_t9629, _t9634, 2, NULL, NULL, 0, 1137); }); if (_t9628.kind != K_BOOL) k_error(1137, "if condition must be true or false"); (_t9628.i ? ({ Value _t9635 = k_bound(g_m1_make_tag, "make_tag", 1137); Value _t9636 = k_string_n("ok", 2); Value _t9637 = ({ Value _t9638 = ({ Value _t9640 = v_sub_9609; Value _t9641 = k_string_n("globals", 7); k_index(_t9640, _t9641, 0, 1137); }); Value _t9639 = v_member_9598; k_index(_t9638, _t9639, 0, 1137); }); Value _t9642[] = {_t9636, _t9637}; k_tailcall(_t9635, _t9642, 2, NULL, NULL, 0, 1137); }) : ({ Value _t9643 = k_bound(g_m1_make_tag, "make_tag", 1137); Value _t9644 = k_string_n("err", 3); Value _t9645 = ({ Value _t9646 = ({ Value _t9648 = ({ Value _t9650 = ({ Value _t9652 = ({ Value _t9654 = k_string_n("unbound name: ", 14); Value _t9655 = v_ns_9597; k_binary(KOP_CONCAT, _t9654, _t9655, 1137); }); Value _t9653 = k_string_n(".", 1); k_binary(KOP_CONCAT, _t9652, _t9653, 1137); }); Value _t9651 = v_member_9598; k_binary(KOP_CONCAT, _t9650, _t9651, 1137); }); Value _t9649 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t9648, _t9649, 1137); }); Value _t9647 = ({ Value _t9656 = g_b_m1_text; Value _t9657 = v_line_9599; Value _t9658[] = {_t9657}; k_apply(_t9656, _t9658, 1, NULL, NULL, 0, 1137); }); k_binary(KOP_CONCAT, _t9646, _t9647, 1137); }); Value _t9659[] = {_t9644, _t9645}; k_tailcall(_t9643, _t9659, 2, NULL, NULL, 0, 1137); })); })); }); });
    }
    _next319: ;
    k_no_match("member_value", args, 4, 1135);
    return k_nap();
}

static Value fn_m1_eval_index(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_9659 = k_nap();
        Value v_env_9660 = k_nap();
        Value v_module_9661 = k_nap();
        Value _t9663 = args[0];
        v_node_9659 = _t9663;
        Value _t9664 = args[1];
        v_env_9660 = _t9664;
        Value _t9665 = args[2];
        v_module_9661 = _t9665;
        return ({ Value _t9666 = ({ Value _t9667 = ({ Value _t9668 = k_bound(g_m1_eval_node, "eval_node", 1140); Value _t9669 = ({ Value _t9670 = v_node_9659; Value _t9671 = k_string_n("a", 1); k_index(_t9670, _t9671, 0, 1140); }); Value _t9672 = v_env_9660; Value _t9673 = v_module_9661; Value _t9674 = k_bool(0); Value _t9675[] = {_t9669, _t9672, _t9673, _t9674}; k_apply(_t9668, _t9675, 4, NULL, NULL, 0, 1140); }); k_propagate(_t9667, 1140); }); Value v_obj_9675 = k_nap(); Value _t9677 = _t9666; v_obj_9675 = _t9677; Value _t9678 = ({ Value _t9679 = ({ Value _t9680 = k_bound(g_m1_eval_node, "eval_node", 1141); Value _t9681 = ({ Value _t9682 = v_node_9659; Value _t9683 = k_string_n("b", 1); k_index(_t9682, _t9683, 0, 1141); }); Value _t9684 = v_env_9660; Value _t9685 = v_module_9661; Value _t9686 = k_bool(0); Value _t9687[] = {_t9681, _t9684, _t9685, _t9686}; k_apply(_t9680, _t9687, 4, NULL, NULL, 0, 1141); }); k_propagate(_t9679, 1141); }); Value v_key_9687 = k_nap(); Value _t9689 = _t9678; v_key_9687 = _t9689; ({ Value _t9690 = ({ Value _t9691 = ({ Value _t9693 = g_b_m1_kind; Value _t9694 = v_obj_9675; Value _t9695[] = {_t9694}; k_apply(_t9693, _t9695, 1, NULL, NULL, 0, 1142); }); Value _t9692 = k_string_n("dict", 4); k_binary(KOP_EQ, _t9691, _t9692, 1142); }); if (_t9690.kind != K_BOOL) k_error(1142, "if condition must be true or false"); (_t9690.i ? ({ Value _t9696 = k_bound(g_m1_index_dict, "index_dict", 1142); Value _t9697 = v_obj_9675; Value _t9698 = v_key_9687; Value _t9699 = ({ Value _t9700 = v_node_9659; Value _t9701 = k_string_n("line", 4); k_index(_t9700, _t9701, 0, 1142); }); Value _t9702[] = {_t9697, _t9698, _t9699}; k_tailcall(_t9696, _t9702, 3, NULL, NULL, 0, 1142); }) : ({ Value _t9703 = ({ Value _t9704 = ({ Value _t9706 = ({ Value _t9708 = k_bound(g_m1_kind_of, "kind_of", 1142); Value _t9709 = v_obj_9675; Value _t9710[] = {_t9709}; k_apply(_t9708, _t9710, 1, NULL, NULL, 0, 1142); }); Value _t9707 = k_string_n("list", 4); k_binary(KOP_EQ, _t9706, _t9707, 1142); }); int _t9705 = k_need_bool(_t9704, "or", 1142); (_t9705 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t9711 = ({ Value _t9713 = k_bound(g_m1_kind_of, "kind_of", 1142); Value _t9714 = v_obj_9675; Value _t9715[] = {_t9714}; k_apply(_t9713, _t9715, 1, NULL, NULL, 0, 1142); }); Value _t9712 = k_string_n("string", 6); k_binary(KOP_EQ, _t9711, _t9712, 1142); }), "or", 1142))); }); if (_t9703.kind != K_BOOL) k_error(1142, "if condition must be true or false"); (_t9703.i ? ({ Value _t9716 = k_bound(g_m1_index_seq, "index_seq", 1142); Value _t9717 = v_obj_9675; Value _t9718 = v_key_9687; Value _t9719 = v_module_9661; Value _t9720 = ({ Value _t9721 = v_node_9659; Value _t9722 = k_string_n("line", 4); k_index(_t9721, _t9722, 0, 1142); }); Value _t9723[] = {_t9717, _t9718, _t9719, _t9720}; k_tailcall(_t9716, _t9723, 4, NULL, NULL, 0, 1142); }) : ({ Value _t9724 = k_bound(g_m1_make_tag, "make_tag", 1142); Value _t9725 = k_string_n("err", 3); Value _t9726 = ({ Value _t9727 = ({ Value _t9729 = ({ Value _t9731 = k_string_n("cannot index ", 13); Value _t9732 = ({ Value _t9733 = k_bound(g_m1_kind_of, "kind_of", 1142); Value _t9734 = v_obj_9675; Value _t9735[] = {_t9734}; k_apply(_t9733, _t9735, 1, NULL, NULL, 0, 1142); }); k_binary(KOP_CONCAT, _t9731, _t9732, 1142); }); Value _t9730 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t9729, _t9730, 1142); }); Value _t9728 = ({ Value _t9736 = g_b_m1_text; Value _t9737 = ({ Value _t9738 = v_node_9659; Value _t9739 = k_string_n("line", 4); k_index(_t9738, _t9739, 0, 1142); }); Value _t9740[] = {_t9737}; k_apply(_t9736, _t9740, 1, NULL, NULL, 0, 1142); }); k_binary(KOP_CONCAT, _t9727, _t9728, 1142); }); Value _t9741[] = {_t9725, _t9726}; k_tailcall(_t9724, _t9741, 2, NULL, NULL, 0, 1142); })); })); }); });
    }
    _next320: ;
    k_no_match("eval_index", args, 3, 1139);
    return k_nap();
}

static Value fn_m1_index_dict(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_obj_9741 = k_nap();
        Value v_key_9742 = k_nap();
        Value v_line_9743 = k_nap();
        Value _t9745 = args[0];
        v_obj_9741 = _t9745;
        Value _t9746 = args[1];
        v_key_9742 = _t9746;
        Value _t9747 = args[2];
        v_line_9743 = _t9747;
        return ({  ({ Value _t9748 = ({ Value _t9749 = g_b_m1_has; Value _t9750 = v_obj_9741; Value _t9751 = v_key_9742; Value _t9752[] = {_t9750, _t9751}; k_apply(_t9749, _t9752, 2, NULL, NULL, 0, 1145); }); if (_t9748.kind != K_BOOL) k_error(1145, "if condition must be true or false"); (_t9748.i ? ({ Value _t9753 = k_bound(g_m1_make_tag, "make_tag", 1145); Value _t9754 = k_string_n("ok", 2); Value _t9755 = ({ Value _t9756 = v_obj_9741; Value _t9757 = v_key_9742; k_index(_t9756, _t9757, 0, 1145); }); Value _t9758[] = {_t9754, _t9755}; k_tailcall(_t9753, _t9758, 2, NULL, NULL, 0, 1145); }) : ({ Value _t9759 = k_bound(g_m1_make_tag, "make_tag", 1145); Value _t9760 = k_string_n("err", 3); Value _t9761 = ({ Value _t9762 = ({ Value _t9764 = ({ Value _t9766 = k_string_n("no such key: ", 13); Value _t9767 = ({ Value _t9768 = k_bound(g_m1_show_quoted, "show_quoted", 1145); Value _t9769 = v_key_9742; Value _t9770[] = {_t9769}; k_apply(_t9768, _t9770, 1, NULL, NULL, 0, 1145); }); k_binary(KOP_CONCAT, _t9766, _t9767, 1145); }); Value _t9765 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t9764, _t9765, 1145); }); Value _t9763 = ({ Value _t9771 = g_b_m1_text; Value _t9772 = v_line_9743; Value _t9773[] = {_t9772}; k_apply(_t9771, _t9773, 1, NULL, NULL, 0, 1145); }); k_binary(KOP_CONCAT, _t9762, _t9763, 1145); }); Value _t9774[] = {_t9760, _t9761}; k_tailcall(_t9759, _t9774, 2, NULL, NULL, 0, 1145); })); }); });
    }
    _next321: ;
    k_no_match("index_dict", args, 3, 1144);
    return k_nap();
}

static Value fn_m1_index_seq(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_obj_9774 = k_nap();
        Value v_key_9775 = k_nap();
        Value v_module_9776 = k_nap();
        Value v_line_9777 = k_nap();
        Value _t9779 = args[0];
        v_obj_9774 = _t9779;
        Value _t9780 = args[1];
        v_key_9775 = _t9780;
        Value _t9781 = args[2];
        v_module_9776 = _t9781;
        Value _t9782 = args[3];
        v_line_9777 = _t9782;
        return ({  ({ Value _t9783 = ({ Value _t9784 = ({ Value _t9785 = ({ Value _t9787 = k_bound(g_m1_kind_of, "kind_of", 1148); Value _t9788 = v_key_9775; Value _t9789[] = {_t9788}; k_apply(_t9787, _t9789, 1, NULL, NULL, 0, 1148); }); Value _t9786 = k_string_n("int", 3); k_binary(KOP_EQ, _t9785, _t9786, 1148); }); k_bool(!k_need_bool(_t9784, "not", 1148)); }); if (_t9783.kind != K_BOOL) k_error(1148, "if condition must be true or false"); (_t9783.i ? ({ Value _t9790 = k_bound(g_m1_make_tag, "make_tag", 1148); Value _t9791 = k_string_n("err", 3); Value _t9792 = k_string_n("index must be an integer", 24); Value _t9793[] = {_t9791, _t9792}; k_tailcall(_t9790, _t9793, 2, NULL, NULL, 0, 1148); }) : ({ Value _t9794 = ({ Value _t9795 = ({ Value _t9797 = ({ Value _t9799 = ({ Value _t9801 = k_bound(g_m1_kind_of, "kind_of", 1148); Value _t9802 = v_obj_9774; Value _t9803[] = {_t9802}; k_apply(_t9801, _t9803, 1, NULL, NULL, 0, 1148); }); Value _t9800 = k_string_n("string", 6); k_binary(KOP_EQ, _t9799, _t9800, 1148); }); int _t9798 = k_need_bool(_t9797, "and", 1148); (_t9798 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t9804 = g_b_m1_has; Value _t9805 = ({ Value _t9806 = v_module_9776; Value _t9807 = k_string_n("presets", 7); k_index(_t9806, _t9807, 0, 1148); }); Value _t9808 = k_string_n("string_index", 12); Value _t9809[] = {_t9805, _t9808}; k_apply(_t9804, _t9809, 2, NULL, NULL, 0, 1148); }), "and", 1148))); }); int _t9796 = k_need_bool(_t9795, "and", 1148); (_t9796 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t9810 = ({ Value _t9812 = ({ Value _t9814 = v_module_9776; Value _t9815 = k_string_n("presets", 7); k_index(_t9814, _t9815, 0, 1148); }); Value _t9813 = k_string_n("string_index", 12); k_index(_t9812, _t9813, 0, 1148); }); Value _t9811 = k_string_n("byte", 4); k_binary(KOP_EQ, _t9810, _t9811, 1148); }), "and", 1148))); }); if (_t9794.kind != K_BOOL) k_error(1148, "if condition must be true or false"); (_t9794.i ? ({ Value _t9816 = k_bound(g_m1_index_bytes, "index_bytes", 1148); Value _t9817 = v_obj_9774; Value _t9818 = v_key_9775; Value _t9819 = v_line_9777; Value _t9820[] = {_t9817, _t9818, _t9819}; k_tailcall(_t9816, _t9820, 3, NULL, NULL, 0, 1148); }) : ({ Value _t9821 = k_bound(g_m1_index_plain, "index_plain", 1148); Value _t9822 = v_obj_9774; Value _t9823 = v_key_9775; Value _t9824 = v_line_9777; Value _t9825[] = {_t9822, _t9823, _t9824}; k_tailcall(_t9821, _t9825, 3, NULL, NULL, 0, 1148); })); })); }); });
    }
    _next322: ;
    k_no_match("index_seq", args, 4, 1147);
    return k_nap();
}

static Value fn_m1_index_plain(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_obj_9825 = k_nap();
        Value v_key_9826 = k_nap();
        Value v_line_9827 = k_nap();
        Value _t9829 = args[0];
        v_obj_9825 = _t9829;
        Value _t9830 = args[1];
        v_key_9826 = _t9830;
        Value _t9831 = args[2];
        v_line_9827 = _t9831;
        return ({  ({ Value _t9832 = ({ Value _t9833 = ({ Value _t9835 = v_key_9826; Value _t9836 = ({ Value _t9837 = k_int(0LL); Value _t9838 = ({ Value _t9839 = g_b_m1_len; Value _t9840 = v_obj_9825; Value _t9841[] = {_t9840}; k_apply(_t9839, _t9841, 1, NULL, NULL, 0, 1151); }); k_binary(KOP_SUB, _t9837, _t9838, 1151); }); k_binary(KOP_GE, _t9835, _t9836, 1151); }); int _t9834 = k_need_bool(_t9833, "and", 1151); (_t9834 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t9842 = v_key_9826; Value _t9843 = ({ Value _t9844 = g_b_m1_len; Value _t9845 = v_obj_9825; Value _t9846[] = {_t9845}; k_apply(_t9844, _t9846, 1, NULL, NULL, 0, 1151); }); k_binary(KOP_LT, _t9842, _t9843, 1151); }), "and", 1151))); }); if (_t9832.kind != K_BOOL) k_error(1151, "if condition must be true or false"); (_t9832.i ? ({ Value _t9847 = k_bound(g_m1_make_tag, "make_tag", 1151); Value _t9848 = k_string_n("ok", 2); Value _t9849 = ({ Value _t9850 = v_obj_9825; Value _t9851 = v_key_9826; k_index(_t9850, _t9851, 0, 1151); }); Value _t9852[] = {_t9848, _t9849}; k_tailcall(_t9847, _t9852, 2, NULL, NULL, 0, 1151); }) : ({ Value _t9853 = k_bound(g_m1_make_tag, "make_tag", 1151); Value _t9854 = k_string_n("err", 3); Value _t9855 = ({ Value _t9856 = ({ Value _t9858 = ({ Value _t9860 = k_string_n("index out of range: ", 20); Value _t9861 = ({ Value _t9862 = g_b_m1_text; Value _t9863 = v_key_9826; Value _t9864[] = {_t9863}; k_apply(_t9862, _t9864, 1, NULL, NULL, 0, 1151); }); k_binary(KOP_CONCAT, _t9860, _t9861, 1151); }); Value _t9859 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t9858, _t9859, 1151); }); Value _t9857 = ({ Value _t9865 = g_b_m1_text; Value _t9866 = v_line_9827; Value _t9867[] = {_t9866}; k_apply(_t9865, _t9867, 1, NULL, NULL, 0, 1151); }); k_binary(KOP_CONCAT, _t9856, _t9857, 1151); }); Value _t9868[] = {_t9854, _t9855}; k_tailcall(_t9853, _t9868, 2, NULL, NULL, 0, 1151); })); }); });
    }
    _next323: ;
    k_no_match("index_plain", args, 3, 1150);
    return k_nap();
}

static Value fn_m1_index_bytes(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_obj_9868 = k_nap();
        Value v_key_9869 = k_nap();
        Value v_line_9870 = k_nap();
        Value _t9872 = args[0];
        v_obj_9868 = _t9872;
        Value _t9873 = args[1];
        v_key_9869 = _t9873;
        Value _t9874 = args[2];
        v_line_9870 = _t9874;
        return ({ Value _t9875 = ({ Value _t9876 = g_b_m1_bytes; Value _t9877 = v_obj_9868; Value _t9878[] = {_t9877}; k_apply(_t9876, _t9878, 1, NULL, NULL, 0, 1154); }); Value v_data_9878 = k_nap(); Value _t9880 = _t9875; v_data_9878 = _t9880; ({ Value _t9881 = ({ Value _t9882 = ({ Value _t9884 = v_key_9869; Value _t9885 = ({ Value _t9886 = k_int(0LL); Value _t9887 = ({ Value _t9888 = g_b_m1_len; Value _t9889 = v_data_9878; Value _t9890[] = {_t9889}; k_apply(_t9888, _t9890, 1, NULL, NULL, 0, 1155); }); k_binary(KOP_SUB, _t9886, _t9887, 1155); }); k_binary(KOP_GE, _t9884, _t9885, 1155); }); int _t9883 = k_need_bool(_t9882, "and", 1155); (_t9883 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t9891 = v_key_9869; Value _t9892 = ({ Value _t9893 = g_b_m1_len; Value _t9894 = v_data_9878; Value _t9895[] = {_t9894}; k_apply(_t9893, _t9895, 1, NULL, NULL, 0, 1155); }); k_binary(KOP_LT, _t9891, _t9892, 1155); }), "and", 1155))); }); if (_t9881.kind != K_BOOL) k_error(1155, "if condition must be true or false"); (_t9881.i ? ({ Value _t9896 = k_bound(g_m1_make_tag, "make_tag", 1155); Value _t9897 = k_string_n("ok", 2); Value _t9898 = ({ Value _t9899 = v_data_9878; Value _t9900 = v_key_9869; k_index(_t9899, _t9900, 0, 1155); }); Value _t9901[] = {_t9897, _t9898}; k_tailcall(_t9896, _t9901, 2, NULL, NULL, 0, 1155); }) : ({ Value _t9902 = k_bound(g_m1_make_tag, "make_tag", 1155); Value _t9903 = k_string_n("err", 3); Value _t9904 = ({ Value _t9905 = ({ Value _t9907 = ({ Value _t9909 = k_string_n("index out of range: ", 20); Value _t9910 = ({ Value _t9911 = g_b_m1_text; Value _t9912 = v_key_9869; Value _t9913[] = {_t9912}; k_apply(_t9911, _t9913, 1, NULL, NULL, 0, 1155); }); k_binary(KOP_CONCAT, _t9909, _t9910, 1155); }); Value _t9908 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t9907, _t9908, 1155); }); Value _t9906 = ({ Value _t9914 = g_b_m1_text; Value _t9915 = v_line_9870; Value _t9916[] = {_t9915}; k_apply(_t9914, _t9916, 1, NULL, NULL, 0, 1155); }); k_binary(KOP_CONCAT, _t9905, _t9906, 1155); }); Value _t9917[] = {_t9903, _t9904}; k_tailcall(_t9902, _t9917, 2, NULL, NULL, 0, 1155); })); }); });
    }
    _next324: ;
    k_no_match("index_bytes", args, 3, 1153);
    return k_nap();
}

static Value fn_m1_eval_unary(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_9917 = k_nap();
        Value v_env_9918 = k_nap();
        Value v_module_9919 = k_nap();
        Value _t9921 = args[0];
        v_node_9917 = _t9921;
        Value _t9922 = args[1];
        v_env_9918 = _t9922;
        Value _t9923 = args[2];
        v_module_9919 = _t9923;
        return ({ Value _t9924 = ({ Value _t9925 = ({ Value _t9926 = k_bound(g_m1_eval_node, "eval_node", 1158); Value _t9927 = ({ Value _t9928 = v_node_9917; Value _t9929 = k_string_n("b", 1); k_index(_t9928, _t9929, 0, 1158); }); Value _t9930 = v_env_9918; Value _t9931 = v_module_9919; Value _t9932 = k_bool(0); Value _t9933[] = {_t9927, _t9930, _t9931, _t9932}; k_apply(_t9926, _t9933, 4, NULL, NULL, 0, 1158); }); k_propagate(_t9925, 1158); }); Value v_value_9933 = k_nap(); Value _t9935 = _t9924; v_value_9933 = _t9935; ({ Value _t9936 = ({ Value _t9937 = ({ Value _t9939 = v_node_9917; Value _t9940 = k_string_n("a", 1); k_index(_t9939, _t9940, 0, 1159); }); Value _t9938 = k_string_n("not", 3); k_binary(KOP_EQ, _t9937, _t9938, 1159); }); if (_t9936.kind != K_BOOL) k_error(1159, "if condition must be true or false"); (_t9936.i ? ({ Value _t9941 = k_bound(g_m1_unary_not, "unary_not", 1159); Value _t9942 = v_value_9933; Value _t9943 = ({ Value _t9944 = v_node_9917; Value _t9945 = k_string_n("line", 4); k_index(_t9944, _t9945, 0, 1159); }); Value _t9946[] = {_t9942, _t9943}; k_tailcall(_t9941, _t9946, 2, NULL, NULL, 0, 1159); }) : ({ Value _t9947 = k_bound(g_m1_unary_neg, "unary_neg", 1159); Value _t9948 = v_value_9933; Value _t9949 = ({ Value _t9950 = v_node_9917; Value _t9951 = k_string_n("line", 4); k_index(_t9950, _t9951, 0, 1159); }); Value _t9952[] = {_t9948, _t9949}; k_tailcall(_t9947, _t9952, 2, NULL, NULL, 0, 1159); })); }); });
    }
    _next325: ;
    k_no_match("eval_unary", args, 3, 1157);
    return k_nap();
}

static Value fn_m1_unary_not(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_value_9952 = k_nap();
        Value v_line_9953 = k_nap();
        Value _t9955 = args[0];
        v_value_9952 = _t9955;
        Value _t9956 = args[1];
        v_line_9953 = _t9956;
        return ({  ({ Value _t9957 = ({ Value _t9958 = v_value_9952; Value _t9959 = k_bool(1); k_binary(KOP_EQ, _t9958, _t9959, 1162); }); if (_t9957.kind != K_BOOL) k_error(1162, "if condition must be true or false"); (_t9957.i ? ({ Value _t9960 = k_bound(g_m1_make_tag, "make_tag", 1162); Value _t9961 = k_string_n("ok", 2); Value _t9962 = k_bool(0); Value _t9963[] = {_t9961, _t9962}; k_tailcall(_t9960, _t9963, 2, NULL, NULL, 0, 1162); }) : ({ Value _t9964 = ({ Value _t9965 = v_value_9952; Value _t9966 = k_bool(0); k_binary(KOP_EQ, _t9965, _t9966, 1162); }); if (_t9964.kind != K_BOOL) k_error(1162, "if condition must be true or false"); (_t9964.i ? ({ Value _t9967 = k_bound(g_m1_make_tag, "make_tag", 1162); Value _t9968 = k_string_n("ok", 2); Value _t9969 = k_bool(1); Value _t9970[] = {_t9968, _t9969}; k_tailcall(_t9967, _t9970, 2, NULL, NULL, 0, 1162); }) : ({ Value _t9971 = k_bound(g_m1_make_tag, "make_tag", 1162); Value _t9972 = k_string_n("err", 3); Value _t9973 = ({ Value _t9974 = k_string_n("not needs true or false at line ", 32); Value _t9975 = ({ Value _t9976 = g_b_m1_text; Value _t9977 = v_line_9953; Value _t9978[] = {_t9977}; k_apply(_t9976, _t9978, 1, NULL, NULL, 0, 1162); }); k_binary(KOP_CONCAT, _t9974, _t9975, 1162); }); Value _t9979[] = {_t9972, _t9973}; k_tailcall(_t9971, _t9979, 2, NULL, NULL, 0, 1162); })); })); }); });
    }
    _next326: ;
    k_no_match("unary_not", args, 2, 1161);
    return k_nap();
}

static Value fn_m1_unary_neg(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_value_9979 = k_nap();
        Value v_line_9980 = k_nap();
        Value _t9982 = args[0];
        v_value_9979 = _t9982;
        Value _t9983 = args[1];
        v_line_9980 = _t9983;
        return ({  ({ Value _t9984 = ({ Value _t9985 = ({ Value _t9987 = ({ Value _t9989 = k_bound(g_m1_kind_of, "kind_of", 1165); Value _t9990 = v_value_9979; Value _t9991[] = {_t9990}; k_apply(_t9989, _t9991, 1, NULL, NULL, 0, 1165); }); Value _t9988 = k_string_n("int", 3); k_binary(KOP_EQ, _t9987, _t9988, 1165); }); int _t9986 = k_need_bool(_t9985, "or", 1165); (_t9986 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t9992 = ({ Value _t9994 = k_bound(g_m1_kind_of, "kind_of", 1165); Value _t9995 = v_value_9979; Value _t9996[] = {_t9995}; k_apply(_t9994, _t9996, 1, NULL, NULL, 0, 1165); }); Value _t9993 = k_string_n("float", 5); k_binary(KOP_EQ, _t9992, _t9993, 1165); }), "or", 1165))); }); if (_t9984.kind != K_BOOL) k_error(1165, "if condition must be true or false"); (_t9984.i ? ({ Value _t9997 = k_bound(g_m1_make_tag, "make_tag", 1165); Value _t9998 = k_string_n("ok", 2); Value _t9999 = ({ Value _t10000 = k_int(0LL); Value _t10001 = v_value_9979; k_binary(KOP_SUB, _t10000, _t10001, 1165); }); Value _t10002[] = {_t9998, _t9999}; k_tailcall(_t9997, _t10002, 2, NULL, NULL, 0, 1165); }) : ({ Value _t10003 = k_bound(g_m1_make_tag, "make_tag", 1165); Value _t10004 = k_string_n("err", 3); Value _t10005 = ({ Value _t10006 = k_string_n("- needs a number at line ", 25); Value _t10007 = ({ Value _t10008 = g_b_m1_text; Value _t10009 = v_line_9980; Value _t10010[] = {_t10009}; k_apply(_t10008, _t10010, 1, NULL, NULL, 0, 1165); }); k_binary(KOP_CONCAT, _t10006, _t10007, 1165); }); Value _t10011[] = {_t10004, _t10005}; k_tailcall(_t10003, _t10011, 2, NULL, NULL, 0, 1165); })); }); });
    }
    _next327: ;
    k_no_match("unary_neg", args, 2, 1164);
    return k_nap();
}

static Value fn_m1_eval_binary_node(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_10011 = k_nap();
        Value v_env_10012 = k_nap();
        Value v_module_10013 = k_nap();
        Value _t10015 = args[0];
        v_node_10011 = _t10015;
        Value _t10016 = args[1];
        v_env_10012 = _t10016;
        Value _t10017 = args[2];
        v_module_10013 = _t10017;
        return ({ Value _t10018 = ({ Value _t10019 = v_node_10011; Value _t10020 = k_string_n("a", 1); k_index(_t10019, _t10020, 0, 1168); }); Value v_op_10020 = k_nap(); Value _t10022 = _t10018; v_op_10020 = _t10022; ({ Value _t10023 = ({ Value _t10024 = v_op_10020; Value _t10025 = k_string_n("and", 3); k_binary(KOP_EQ, _t10024, _t10025, 1169); }); if (_t10023.kind != K_BOOL) k_error(1169, "if condition must be true or false"); (_t10023.i ? ({ Value _t10026 = k_bound(g_m1_eval_and, "eval_and", 1169); Value _t10027 = v_node_10011; Value _t10028 = v_env_10012; Value _t10029 = v_module_10013; Value _t10030[] = {_t10027, _t10028, _t10029}; k_tailcall(_t10026, _t10030, 3, NULL, NULL, 0, 1169); }) : ({ Value _t10031 = ({ Value _t10032 = v_op_10020; Value _t10033 = k_string_n("or", 2); k_binary(KOP_EQ, _t10032, _t10033, 1169); }); if (_t10031.kind != K_BOOL) k_error(1169, "if condition must be true or false"); (_t10031.i ? ({ Value _t10034 = k_bound(g_m1_eval_or, "eval_or", 1169); Value _t10035 = v_node_10011; Value _t10036 = v_env_10012; Value _t10037 = v_module_10013; Value _t10038[] = {_t10035, _t10036, _t10037}; k_tailcall(_t10034, _t10038, 3, NULL, NULL, 0, 1169); }) : ({ Value _t10039 = k_bound(g_m1_eval_binary_values, "eval_binary_values", 1169); Value _t10040 = v_node_10011; Value _t10041 = v_env_10012; Value _t10042 = v_module_10013; Value _t10043 = v_op_10020; Value _t10044[] = {_t10040, _t10041, _t10042, _t10043}; k_tailcall(_t10039, _t10044, 4, NULL, NULL, 0, 1169); })); })); }); });
    }
    _next328: ;
    k_no_match("eval_binary_node", args, 3, 1167);
    return k_nap();
}

static Value fn_m1_eval_and(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_10044 = k_nap();
        Value v_env_10045 = k_nap();
        Value v_module_10046 = k_nap();
        Value _t10048 = args[0];
        v_node_10044 = _t10048;
        Value _t10049 = args[1];
        v_env_10045 = _t10049;
        Value _t10050 = args[2];
        v_module_10046 = _t10050;
        return ({ Value _t10051 = ({ Value _t10052 = ({ Value _t10053 = k_bound(g_m1_eval_node, "eval_node", 1172); Value _t10054 = ({ Value _t10055 = v_node_10044; Value _t10056 = k_string_n("b", 1); k_index(_t10055, _t10056, 0, 1172); }); Value _t10057 = v_env_10045; Value _t10058 = v_module_10046; Value _t10059 = k_bool(0); Value _t10060[] = {_t10054, _t10057, _t10058, _t10059}; k_apply(_t10053, _t10060, 4, NULL, NULL, 0, 1172); }); k_propagate(_t10052, 1172); }); Value v_left_10060 = k_nap(); Value _t10062 = _t10051; v_left_10060 = _t10062; ({ Value _t10063 = ({ Value _t10064 = v_left_10060; Value _t10065 = k_bool(0); k_binary(KOP_EQ, _t10064, _t10065, 1173); }); if (_t10063.kind != K_BOOL) k_error(1173, "if condition must be true or false"); (_t10063.i ? ({ Value _t10066 = k_bound(g_m1_make_tag, "make_tag", 1173); Value _t10067 = k_string_n("ok", 2); Value _t10068 = k_bool(0); Value _t10069[] = {_t10067, _t10068}; k_tailcall(_t10066, _t10069, 2, NULL, NULL, 0, 1173); }) : ({ Value _t10070 = ({ Value _t10071 = v_left_10060; Value _t10072 = k_bool(1); k_binary(KOP_EQ, _t10071, _t10072, 1173); }); if (_t10070.kind != K_BOOL) k_error(1173, "if condition must be true or false"); (_t10070.i ? ({ Value _t10073 = k_bound(g_m1_eval_bool_right, "eval_bool_right", 1173); Value _t10074 = v_node_10044; Value _t10075 = v_env_10045; Value _t10076 = v_module_10046; Value _t10077[] = {_t10074, _t10075, _t10076}; k_tailcall(_t10073, _t10077, 3, NULL, NULL, 0, 1173); }) : ({ Value _t10078 = k_bound(g_m1_make_tag, "make_tag", 1173); Value _t10079 = k_string_n("err", 3); Value _t10080 = k_string_n("and needs true or false", 23); Value _t10081[] = {_t10079, _t10080}; k_tailcall(_t10078, _t10081, 2, NULL, NULL, 0, 1173); })); })); }); });
    }
    _next329: ;
    k_no_match("eval_and", args, 3, 1171);
    return k_nap();
}

static Value fn_m1_eval_or(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_10081 = k_nap();
        Value v_env_10082 = k_nap();
        Value v_module_10083 = k_nap();
        Value _t10085 = args[0];
        v_node_10081 = _t10085;
        Value _t10086 = args[1];
        v_env_10082 = _t10086;
        Value _t10087 = args[2];
        v_module_10083 = _t10087;
        return ({ Value _t10088 = ({ Value _t10089 = ({ Value _t10090 = k_bound(g_m1_eval_node, "eval_node", 1176); Value _t10091 = ({ Value _t10092 = v_node_10081; Value _t10093 = k_string_n("b", 1); k_index(_t10092, _t10093, 0, 1176); }); Value _t10094 = v_env_10082; Value _t10095 = v_module_10083; Value _t10096 = k_bool(0); Value _t10097[] = {_t10091, _t10094, _t10095, _t10096}; k_apply(_t10090, _t10097, 4, NULL, NULL, 0, 1176); }); k_propagate(_t10089, 1176); }); Value v_left_10097 = k_nap(); Value _t10099 = _t10088; v_left_10097 = _t10099; ({ Value _t10100 = ({ Value _t10101 = v_left_10097; Value _t10102 = k_bool(1); k_binary(KOP_EQ, _t10101, _t10102, 1177); }); if (_t10100.kind != K_BOOL) k_error(1177, "if condition must be true or false"); (_t10100.i ? ({ Value _t10103 = k_bound(g_m1_make_tag, "make_tag", 1177); Value _t10104 = k_string_n("ok", 2); Value _t10105 = k_bool(1); Value _t10106[] = {_t10104, _t10105}; k_tailcall(_t10103, _t10106, 2, NULL, NULL, 0, 1177); }) : ({ Value _t10107 = ({ Value _t10108 = v_left_10097; Value _t10109 = k_bool(0); k_binary(KOP_EQ, _t10108, _t10109, 1177); }); if (_t10107.kind != K_BOOL) k_error(1177, "if condition must be true or false"); (_t10107.i ? ({ Value _t10110 = k_bound(g_m1_eval_bool_right, "eval_bool_right", 1177); Value _t10111 = v_node_10081; Value _t10112 = v_env_10082; Value _t10113 = v_module_10083; Value _t10114[] = {_t10111, _t10112, _t10113}; k_tailcall(_t10110, _t10114, 3, NULL, NULL, 0, 1177); }) : ({ Value _t10115 = k_bound(g_m1_make_tag, "make_tag", 1177); Value _t10116 = k_string_n("err", 3); Value _t10117 = k_string_n("or needs true or false", 22); Value _t10118[] = {_t10116, _t10117}; k_tailcall(_t10115, _t10118, 2, NULL, NULL, 0, 1177); })); })); }); });
    }
    _next330: ;
    k_no_match("eval_or", args, 3, 1175);
    return k_nap();
}

static Value fn_m1_eval_bool_right(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_10118 = k_nap();
        Value v_env_10119 = k_nap();
        Value v_module_10120 = k_nap();
        Value _t10122 = args[0];
        v_node_10118 = _t10122;
        Value _t10123 = args[1];
        v_env_10119 = _t10123;
        Value _t10124 = args[2];
        v_module_10120 = _t10124;
        return ({ Value _t10125 = ({ Value _t10126 = ({ Value _t10127 = k_bound(g_m1_eval_node, "eval_node", 1180); Value _t10128 = ({ Value _t10129 = v_node_10118; Value _t10130 = k_string_n("c", 1); k_index(_t10129, _t10130, 0, 1180); }); Value _t10131 = v_env_10119; Value _t10132 = v_module_10120; Value _t10133 = k_bool(0); Value _t10134[] = {_t10128, _t10131, _t10132, _t10133}; k_apply(_t10127, _t10134, 4, NULL, NULL, 0, 1180); }); k_propagate(_t10126, 1180); }); Value v_right_10134 = k_nap(); Value _t10136 = _t10125; v_right_10134 = _t10136; ({ Value _t10137 = ({ Value _t10138 = ({ Value _t10140 = v_right_10134; Value _t10141 = k_bool(1); k_binary(KOP_EQ, _t10140, _t10141, 1181); }); int _t10139 = k_need_bool(_t10138, "or", 1181); (_t10139 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t10142 = v_right_10134; Value _t10143 = k_bool(0); k_binary(KOP_EQ, _t10142, _t10143, 1181); }), "or", 1181))); }); if (_t10137.kind != K_BOOL) k_error(1181, "if condition must be true or false"); (_t10137.i ? ({ Value _t10144 = k_bound(g_m1_make_tag, "make_tag", 1181); Value _t10145 = k_string_n("ok", 2); Value _t10146 = v_right_10134; Value _t10147[] = {_t10145, _t10146}; k_tailcall(_t10144, _t10147, 2, NULL, NULL, 0, 1181); }) : ({ Value _t10148 = k_bound(g_m1_make_tag, "make_tag", 1181); Value _t10149 = k_string_n("err", 3); Value _t10150 = k_string_n("logic needs true or false", 25); Value _t10151[] = {_t10149, _t10150}; k_tailcall(_t10148, _t10151, 2, NULL, NULL, 0, 1181); })); }); });
    }
    _next331: ;
    k_no_match("eval_bool_right", args, 3, 1179);
    return k_nap();
}

static Value fn_m1_eval_binary_values(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_node_10151 = k_nap();
        Value v_env_10152 = k_nap();
        Value v_module_10153 = k_nap();
        Value v_op_10154 = k_nap();
        Value _t10156 = args[0];
        v_node_10151 = _t10156;
        Value _t10157 = args[1];
        v_env_10152 = _t10157;
        Value _t10158 = args[2];
        v_module_10153 = _t10158;
        Value _t10159 = args[3];
        v_op_10154 = _t10159;
        return ({ Value _t10160 = ({ Value _t10161 = ({ Value _t10162 = k_bound(g_m1_eval_node, "eval_node", 1184); Value _t10163 = ({ Value _t10164 = v_node_10151; Value _t10165 = k_string_n("b", 1); k_index(_t10164, _t10165, 0, 1184); }); Value _t10166 = v_env_10152; Value _t10167 = v_module_10153; Value _t10168 = k_bool(0); Value _t10169[] = {_t10163, _t10166, _t10167, _t10168}; k_apply(_t10162, _t10169, 4, NULL, NULL, 0, 1184); }); k_propagate(_t10161, 1184); }); Value v_left_10169 = k_nap(); Value _t10171 = _t10160; v_left_10169 = _t10171; Value _t10172 = ({ Value _t10173 = ({ Value _t10174 = k_bound(g_m1_eval_node, "eval_node", 1185); Value _t10175 = ({ Value _t10176 = v_node_10151; Value _t10177 = k_string_n("c", 1); k_index(_t10176, _t10177, 0, 1185); }); Value _t10178 = v_env_10152; Value _t10179 = v_module_10153; Value _t10180 = k_bool(0); Value _t10181[] = {_t10175, _t10178, _t10179, _t10180}; k_apply(_t10174, _t10181, 4, NULL, NULL, 0, 1185); }); k_propagate(_t10173, 1185); }); Value v_right_10181 = k_nap(); Value _t10183 = _t10172; v_right_10181 = _t10183; ({ Value _t10184 = k_bound(g_m1_binary_op, "binary_op", 1186); Value _t10185 = v_op_10154; Value _t10186 = v_left_10169; Value _t10187 = v_right_10181; Value _t10188 = ({ Value _t10189 = v_node_10151; Value _t10190 = k_string_n("line", 4); k_index(_t10189, _t10190, 0, 1186); }); Value _t10191[] = {_t10185, _t10186, _t10187, _t10188}; k_tailcall(_t10184, _t10191, 4, NULL, NULL, 0, 1186); }); });
    }
    _next332: ;
    k_no_match("eval_binary_values", args, 4, 1183);
    return k_nap();
}

static Value fn_m1_binary_op(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_op_10191 = k_nap();
        Value v_left_10192 = k_nap();
        Value v_right_10193 = k_nap();
        Value v_line_10194 = k_nap();
        Value _t10196 = args[0];
        v_op_10191 = _t10196;
        Value _t10197 = args[1];
        v_left_10192 = _t10197;
        Value _t10198 = args[2];
        v_right_10193 = _t10198;
        Value _t10199 = args[3];
        v_line_10194 = _t10199;
        return ({  ({ Value _t10200 = ({ Value _t10201 = v_op_10191; Value _t10202 = k_string_n("=", 1); k_binary(KOP_EQ, _t10201, _t10202, 1189); }); if (_t10200.kind != K_BOOL) k_error(1189, "if condition must be true or false"); (_t10200.i ? ({ Value _t10203 = k_bound(g_m1_make_tag, "make_tag", 1189); Value _t10204 = k_string_n("ok", 2); Value _t10205 = ({ Value _t10206 = k_bound(g_m1_strict_eq, "strict_eq", 1189); Value _t10207 = v_left_10192; Value _t10208 = v_right_10193; Value _t10209[] = {_t10207, _t10208}; k_apply(_t10206, _t10209, 2, NULL, NULL, 0, 1189); }); Value _t10210[] = {_t10204, _t10205}; k_tailcall(_t10203, _t10210, 2, NULL, NULL, 0, 1189); }) : ({ Value _t10211 = ({ Value _t10212 = v_op_10191; Value _t10213 = k_string_n("++", 2); k_binary(KOP_EQ, _t10212, _t10213, 1189); }); if (_t10211.kind != K_BOOL) k_error(1189, "if condition must be true or false"); (_t10211.i ? ({ Value _t10214 = k_bound(g_m1_concat_op, "concat_op", 1189); Value _t10215 = v_left_10192; Value _t10216 = v_right_10193; Value _t10217 = v_line_10194; Value _t10218[] = {_t10215, _t10216, _t10217}; k_tailcall(_t10214, _t10218, 3, NULL, NULL, 0, 1189); }) : ({ Value _t10219 = ({ Value _t10220 = ({ Value _t10222 = ({ Value _t10224 = ({ Value _t10226 = v_op_10191; Value _t10227 = k_string_n("<", 1); k_binary(KOP_EQ, _t10226, _t10227, 1189); }); int _t10225 = k_need_bool(_t10224, "or", 1189); (_t10225 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t10228 = v_op_10191; Value _t10229 = k_string_n(">", 1); k_binary(KOP_EQ, _t10228, _t10229, 1189); }), "or", 1189))); }); int _t10223 = k_need_bool(_t10222, "or", 1189); (_t10223 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t10230 = v_op_10191; Value _t10231 = k_string_n("<=", 2); k_binary(KOP_EQ, _t10230, _t10231, 1189); }), "or", 1189))); }); int _t10221 = k_need_bool(_t10220, "or", 1189); (_t10221 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t10232 = v_op_10191; Value _t10233 = k_string_n(">=", 2); k_binary(KOP_EQ, _t10232, _t10233, 1189); }), "or", 1189))); }); if (_t10219.kind != K_BOOL) k_error(1189, "if condition must be true or false"); (_t10219.i ? ({ Value _t10234 = k_bound(g_m1_compare_op, "compare_op", 1189); Value _t10235 = v_op_10191; Value _t10236 = v_left_10192; Value _t10237 = v_right_10193; Value _t10238 = v_line_10194; Value _t10239[] = {_t10235, _t10236, _t10237, _t10238}; k_tailcall(_t10234, _t10239, 4, NULL, NULL, 0, 1189); }) : ({ Value _t10240 = k_bound(g_m1_arith_op, "arith_op", 1189); Value _t10241 = v_op_10191; Value _t10242 = v_left_10192; Value _t10243 = v_right_10193; Value _t10244 = v_line_10194; Value _t10245[] = {_t10241, _t10242, _t10243, _t10244}; k_tailcall(_t10240, _t10245, 4, NULL, NULL, 0, 1189); })); })); })); }); });
    }
    _next333: ;
    k_no_match("binary_op", args, 4, 1188);
    return k_nap();
}

static Value fn_m1_concat_op(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_left_10245 = k_nap();
        Value v_right_10246 = k_nap();
        Value v_line_10247 = k_nap();
        Value _t10249 = args[0];
        v_left_10245 = _t10249;
        Value _t10250 = args[1];
        v_right_10246 = _t10250;
        Value _t10251 = args[2];
        v_line_10247 = _t10251;
        return ({  ({ Value _t10252 = ({ Value _t10253 = ({ Value _t10255 = ({ Value _t10257 = k_bound(g_m1_kind_of, "kind_of", 1192); Value _t10258 = v_left_10245; Value _t10259[] = {_t10258}; k_apply(_t10257, _t10259, 1, NULL, NULL, 0, 1192); }); Value _t10256 = k_string_n("string", 6); k_binary(KOP_EQ, _t10255, _t10256, 1192); }); int _t10254 = k_need_bool(_t10253, "and", 1192); (_t10254 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10260 = ({ Value _t10262 = k_bound(g_m1_kind_of, "kind_of", 1192); Value _t10263 = v_right_10246; Value _t10264[] = {_t10263}; k_apply(_t10262, _t10264, 1, NULL, NULL, 0, 1192); }); Value _t10261 = k_string_n("string", 6); k_binary(KOP_EQ, _t10260, _t10261, 1192); }), "and", 1192))); }); if (_t10252.kind != K_BOOL) k_error(1192, "if condition must be true or false"); (_t10252.i ? ({ Value _t10265 = k_bound(g_m1_make_tag, "make_tag", 1192); Value _t10266 = k_string_n("ok", 2); Value _t10267 = ({ Value _t10268 = v_left_10245; Value _t10269 = v_right_10246; k_binary(KOP_CONCAT, _t10268, _t10269, 1192); }); Value _t10270[] = {_t10266, _t10267}; k_tailcall(_t10265, _t10270, 2, NULL, NULL, 0, 1192); }) : ({ Value _t10271 = ({ Value _t10272 = ({ Value _t10274 = ({ Value _t10276 = k_bound(g_m1_kind_of, "kind_of", 1192); Value _t10277 = v_left_10245; Value _t10278[] = {_t10277}; k_apply(_t10276, _t10278, 1, NULL, NULL, 0, 1192); }); Value _t10275 = k_string_n("list", 4); k_binary(KOP_EQ, _t10274, _t10275, 1192); }); int _t10273 = k_need_bool(_t10272, "and", 1192); (_t10273 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10279 = ({ Value _t10281 = k_bound(g_m1_kind_of, "kind_of", 1192); Value _t10282 = v_right_10246; Value _t10283[] = {_t10282}; k_apply(_t10281, _t10283, 1, NULL, NULL, 0, 1192); }); Value _t10280 = k_string_n("list", 4); k_binary(KOP_EQ, _t10279, _t10280, 1192); }), "and", 1192))); }); if (_t10271.kind != K_BOOL) k_error(1192, "if condition must be true or false"); (_t10271.i ? ({ Value _t10284 = k_bound(g_m1_make_tag, "make_tag", 1192); Value _t10285 = k_string_n("ok", 2); Value _t10286 = ({ Value _t10287 = v_left_10245; Value _t10288 = v_right_10246; k_binary(KOP_CONCAT, _t10287, _t10288, 1192); }); Value _t10289[] = {_t10285, _t10286}; k_tailcall(_t10284, _t10289, 2, NULL, NULL, 0, 1192); }) : ({ Value _t10290 = k_bound(g_m1_make_tag, "make_tag", 1192); Value _t10291 = k_string_n("err", 3); Value _t10292 = ({ Value _t10293 = k_string_n("++ needs two strings or two lists at line ", 42); Value _t10294 = ({ Value _t10295 = g_b_m1_text; Value _t10296 = v_line_10247; Value _t10297[] = {_t10296}; k_apply(_t10295, _t10297, 1, NULL, NULL, 0, 1192); }); k_binary(KOP_CONCAT, _t10293, _t10294, 1192); }); Value _t10298[] = {_t10291, _t10292}; k_tailcall(_t10290, _t10298, 2, NULL, NULL, 0, 1192); })); })); }); });
    }
    _next334: ;
    k_no_match("concat_op", args, 3, 1191);
    return k_nap();
}

static Value fn_m1_compare_op(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_op_10298 = k_nap();
        Value v_left_10299 = k_nap();
        Value v_right_10300 = k_nap();
        Value v_line_10301 = k_nap();
        Value _t10303 = args[0];
        v_op_10298 = _t10303;
        Value _t10304 = args[1];
        v_left_10299 = _t10304;
        Value _t10305 = args[2];
        v_right_10300 = _t10305;
        Value _t10306 = args[3];
        v_line_10301 = _t10306;
        return ({  ({ Value _t10307 = ({ Value _t10308 = ({ Value _t10310 = ({ Value _t10312 = k_bound(g_m1_kind_of, "kind_of", 1195); Value _t10313 = v_left_10299; Value _t10314[] = {_t10313}; k_apply(_t10312, _t10314, 1, NULL, NULL, 0, 1195); }); Value _t10311 = ({ Value _t10315 = k_bound(g_m1_kind_of, "kind_of", 1195); Value _t10316 = v_right_10300; Value _t10317[] = {_t10316}; k_apply(_t10315, _t10317, 1, NULL, NULL, 0, 1195); }); k_binary(KOP_EQ, _t10310, _t10311, 1195); }); int _t10309 = k_need_bool(_t10308, "and", 1195); (_t10309 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10318 = ({ Value _t10320 = ({ Value _t10322 = ({ Value _t10324 = k_bound(g_m1_kind_of, "kind_of", 1195); Value _t10325 = v_left_10299; Value _t10326[] = {_t10325}; k_apply(_t10324, _t10326, 1, NULL, NULL, 0, 1195); }); Value _t10323 = k_string_n("int", 3); k_binary(KOP_EQ, _t10322, _t10323, 1195); }); int _t10321 = k_need_bool(_t10320, "or", 1195); (_t10321 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t10327 = ({ Value _t10329 = k_bound(g_m1_kind_of, "kind_of", 1195); Value _t10330 = v_left_10299; Value _t10331[] = {_t10330}; k_apply(_t10329, _t10331, 1, NULL, NULL, 0, 1195); }); Value _t10328 = k_string_n("float", 5); k_binary(KOP_EQ, _t10327, _t10328, 1195); }), "or", 1195))); }); int _t10319 = k_need_bool(_t10318, "or", 1195); (_t10319 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t10332 = ({ Value _t10334 = k_bound(g_m1_kind_of, "kind_of", 1195); Value _t10335 = v_left_10299; Value _t10336[] = {_t10335}; k_apply(_t10334, _t10336, 1, NULL, NULL, 0, 1195); }); Value _t10333 = k_string_n("string", 6); k_binary(KOP_EQ, _t10332, _t10333, 1195); }), "or", 1195))); }), "and", 1195))); }); if (_t10307.kind != K_BOOL) k_error(1195, "if condition must be true or false"); (_t10307.i ? ({ Value _t10337 = k_bound(g_m1_make_tag, "make_tag", 1195); Value _t10338 = k_string_n("ok", 2); Value _t10339 = ({ Value _t10340 = k_bound(g_m1_apply_compare, "apply_compare", 1195); Value _t10341 = v_op_10298; Value _t10342 = v_left_10299; Value _t10343 = v_right_10300; Value _t10344[] = {_t10341, _t10342, _t10343}; k_apply(_t10340, _t10344, 3, NULL, NULL, 0, 1195); }); Value _t10345[] = {_t10338, _t10339}; k_tailcall(_t10337, _t10345, 2, NULL, NULL, 0, 1195); }) : ({ Value _t10346 = k_bound(g_m1_make_tag, "make_tag", 1195); Value _t10347 = k_string_n("err", 3); Value _t10348 = ({ Value _t10349 = ({ Value _t10351 = ({ Value _t10353 = ({ Value _t10355 = ({ Value _t10357 = k_string_n("cannot compare ", 15); Value _t10358 = ({ Value _t10359 = k_bound(g_m1_kind_of, "kind_of", 1195); Value _t10360 = v_left_10299; Value _t10361[] = {_t10360}; k_apply(_t10359, _t10361, 1, NULL, NULL, 0, 1195); }); k_binary(KOP_CONCAT, _t10357, _t10358, 1195); }); Value _t10356 = k_string_n(" and ", 5); k_binary(KOP_CONCAT, _t10355, _t10356, 1195); }); Value _t10354 = ({ Value _t10362 = k_bound(g_m1_kind_of, "kind_of", 1195); Value _t10363 = v_right_10300; Value _t10364[] = {_t10363}; k_apply(_t10362, _t10364, 1, NULL, NULL, 0, 1195); }); k_binary(KOP_CONCAT, _t10353, _t10354, 1195); }); Value _t10352 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t10351, _t10352, 1195); }); Value _t10350 = ({ Value _t10365 = g_b_m1_text; Value _t10366 = v_line_10301; Value _t10367[] = {_t10366}; k_apply(_t10365, _t10367, 1, NULL, NULL, 0, 1195); }); k_binary(KOP_CONCAT, _t10349, _t10350, 1195); }); Value _t10368[] = {_t10347, _t10348}; k_tailcall(_t10346, _t10368, 2, NULL, NULL, 0, 1195); })); }); });
    }
    _next335: ;
    k_no_match("compare_op", args, 4, 1194);
    return k_nap();
}

static Value fn_m1_apply_compare(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_op_10368 = k_nap();
        Value v_left_10369 = k_nap();
        Value v_right_10370 = k_nap();
        Value _t10372 = args[0];
        v_op_10368 = _t10372;
        Value _t10373 = args[1];
        v_left_10369 = _t10373;
        Value _t10374 = args[2];
        v_right_10370 = _t10374;
        return ({  ({ Value _t10375 = ({ Value _t10376 = v_op_10368; Value _t10377 = k_string_n("<", 1); k_binary(KOP_EQ, _t10376, _t10377, 1198); }); if (_t10375.kind != K_BOOL) k_error(1198, "if condition must be true or false"); (_t10375.i ? ({ Value _t10378 = v_left_10369; Value _t10379 = v_right_10370; k_binary(KOP_LT, _t10378, _t10379, 1198); }) : ({ Value _t10380 = ({ Value _t10381 = v_op_10368; Value _t10382 = k_string_n(">", 1); k_binary(KOP_EQ, _t10381, _t10382, 1198); }); if (_t10380.kind != K_BOOL) k_error(1198, "if condition must be true or false"); (_t10380.i ? ({ Value _t10383 = v_left_10369; Value _t10384 = v_right_10370; k_binary(KOP_GT, _t10383, _t10384, 1198); }) : ({ Value _t10385 = ({ Value _t10386 = v_op_10368; Value _t10387 = k_string_n("<=", 2); k_binary(KOP_EQ, _t10386, _t10387, 1198); }); if (_t10385.kind != K_BOOL) k_error(1198, "if condition must be true or false"); (_t10385.i ? ({ Value _t10388 = v_left_10369; Value _t10389 = v_right_10370; k_binary(KOP_LE, _t10388, _t10389, 1198); }) : ({ Value _t10390 = v_left_10369; Value _t10391 = v_right_10370; k_binary(KOP_GE, _t10390, _t10391, 1198); })); })); })); }); });
    }
    _next336: ;
    k_no_match("apply_compare", args, 3, 1197);
    return k_nap();
}

static Value fn_m1_arith_op(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_op_10391 = k_nap();
        Value v_left_10392 = k_nap();
        Value v_right_10393 = k_nap();
        Value v_line_10394 = k_nap();
        Value _t10396 = args[0];
        v_op_10391 = _t10396;
        Value _t10397 = args[1];
        v_left_10392 = _t10397;
        Value _t10398 = args[2];
        v_right_10393 = _t10398;
        Value _t10399 = args[3];
        v_line_10394 = _t10399;
        return ({  ({ Value _t10400 = ({ Value _t10401 = ({ Value _t10403 = ({ Value _t10405 = ({ Value _t10407 = k_bound(g_m1_kind_of, "kind_of", 1201); Value _t10408 = v_left_10392; Value _t10409[] = {_t10408}; k_apply(_t10407, _t10409, 1, NULL, NULL, 0, 1201); }); Value _t10406 = k_string_n("int", 3); k_binary(KOP_EQ, _t10405, _t10406, 1201); }); int _t10404 = k_need_bool(_t10403, "or", 1201); (_t10404 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t10410 = ({ Value _t10412 = k_bound(g_m1_kind_of, "kind_of", 1201); Value _t10413 = v_left_10392; Value _t10414[] = {_t10413}; k_apply(_t10412, _t10414, 1, NULL, NULL, 0, 1201); }); Value _t10411 = k_string_n("float", 5); k_binary(KOP_EQ, _t10410, _t10411, 1201); }), "or", 1201))); }); int _t10402 = k_need_bool(_t10401, "and", 1201); (_t10402 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10415 = ({ Value _t10417 = ({ Value _t10419 = k_bound(g_m1_kind_of, "kind_of", 1201); Value _t10420 = v_right_10393; Value _t10421[] = {_t10420}; k_apply(_t10419, _t10421, 1, NULL, NULL, 0, 1201); }); Value _t10418 = k_string_n("int", 3); k_binary(KOP_EQ, _t10417, _t10418, 1201); }); int _t10416 = k_need_bool(_t10415, "or", 1201); (_t10416 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t10422 = ({ Value _t10424 = k_bound(g_m1_kind_of, "kind_of", 1201); Value _t10425 = v_right_10393; Value _t10426[] = {_t10425}; k_apply(_t10424, _t10426, 1, NULL, NULL, 0, 1201); }); Value _t10423 = k_string_n("float", 5); k_binary(KOP_EQ, _t10422, _t10423, 1201); }), "or", 1201))); }), "and", 1201))); }); if (_t10400.kind != K_BOOL) k_error(1201, "if condition must be true or false"); (_t10400.i ? ({ Value _t10427 = k_bound(g_m1_arith_checked, "arith_checked", 1201); Value _t10428 = v_op_10391; Value _t10429 = v_left_10392; Value _t10430 = v_right_10393; Value _t10431 = v_line_10394; Value _t10432[] = {_t10428, _t10429, _t10430, _t10431}; k_tailcall(_t10427, _t10432, 4, NULL, NULL, 0, 1201); }) : ({ Value _t10433 = k_bound(g_m1_make_tag, "make_tag", 1201); Value _t10434 = k_string_n("err", 3); Value _t10435 = ({ Value _t10436 = ({ Value _t10438 = v_op_10391; Value _t10439 = k_string_n(" needs numbers at line ", 23); k_binary(KOP_CONCAT, _t10438, _t10439, 1201); }); Value _t10437 = ({ Value _t10440 = g_b_m1_text; Value _t10441 = v_line_10394; Value _t10442[] = {_t10441}; k_apply(_t10440, _t10442, 1, NULL, NULL, 0, 1201); }); k_binary(KOP_CONCAT, _t10436, _t10437, 1201); }); Value _t10443[] = {_t10434, _t10435}; k_tailcall(_t10433, _t10443, 2, NULL, NULL, 0, 1201); })); }); });
    }
    _next337: ;
    k_no_match("arith_op", args, 4, 1200);
    return k_nap();
}

static Value fn_m1_arith_checked(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_op_10443 = k_nap();
        Value v_left_10444 = k_nap();
        Value v_right_10445 = k_nap();
        Value v_line_10446 = k_nap();
        Value _t10448 = args[0];
        v_op_10443 = _t10448;
        Value _t10449 = args[1];
        v_left_10444 = _t10449;
        Value _t10450 = args[2];
        v_right_10445 = _t10450;
        Value _t10451 = args[3];
        v_line_10446 = _t10451;
        return ({  ({ Value _t10452 = ({ Value _t10453 = ({ Value _t10455 = ({ Value _t10457 = ({ Value _t10459 = v_op_10443; Value _t10460 = k_string_n("/", 1); k_binary(KOP_EQ, _t10459, _t10460, 1204); }); int _t10458 = k_need_bool(_t10457, "or", 1204); (_t10458 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t10461 = v_op_10443; Value _t10462 = k_string_n("//", 2); k_binary(KOP_EQ, _t10461, _t10462, 1204); }), "or", 1204))); }); int _t10456 = k_need_bool(_t10455, "or", 1204); (_t10456 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t10463 = v_op_10443; Value _t10464 = k_string_n("%", 1); k_binary(KOP_EQ, _t10463, _t10464, 1204); }), "or", 1204))); }); int _t10454 = k_need_bool(_t10453, "and", 1204); (_t10454 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10465 = v_right_10445; Value _t10466 = k_int(0LL); k_binary(KOP_EQ, _t10465, _t10466, 1204); }), "and", 1204))); }); if (_t10452.kind != K_BOOL) k_error(1204, "if condition must be true or false"); (_t10452.i ? ({ Value _t10467 = k_bound(g_m1_make_tag, "make_tag", 1204); Value _t10468 = k_string_n("err", 3); Value _t10469 = ({ Value _t10470 = k_string_n("division by zero at line ", 25); Value _t10471 = ({ Value _t10472 = g_b_m1_text; Value _t10473 = v_line_10446; Value _t10474[] = {_t10473}; k_apply(_t10472, _t10474, 1, NULL, NULL, 0, 1204); }); k_binary(KOP_CONCAT, _t10470, _t10471, 1204); }); Value _t10475[] = {_t10468, _t10469}; k_tailcall(_t10467, _t10475, 2, NULL, NULL, 0, 1204); }) : ({ Value _t10476 = k_bound(g_m1_make_tag, "make_tag", 1204); Value _t10477 = k_string_n("ok", 2); Value _t10478 = ({ Value _t10479 = k_bound(g_m1_apply_arith, "apply_arith", 1204); Value _t10480 = v_op_10443; Value _t10481 = v_left_10444; Value _t10482 = v_right_10445; Value _t10483[] = {_t10480, _t10481, _t10482}; k_apply(_t10479, _t10483, 3, NULL, NULL, 0, 1204); }); Value _t10484[] = {_t10477, _t10478}; k_tailcall(_t10476, _t10484, 2, NULL, NULL, 0, 1204); })); }); });
    }
    _next338: ;
    k_no_match("arith_checked", args, 4, 1203);
    return k_nap();
}

static Value fn_m1_apply_arith(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_op_10484 = k_nap();
        Value v_left_10485 = k_nap();
        Value v_right_10486 = k_nap();
        Value _t10488 = args[0];
        v_op_10484 = _t10488;
        Value _t10489 = args[1];
        v_left_10485 = _t10489;
        Value _t10490 = args[2];
        v_right_10486 = _t10490;
        return ({  ({ Value _t10491 = ({ Value _t10492 = v_op_10484; Value _t10493 = k_string_n("+", 1); k_binary(KOP_EQ, _t10492, _t10493, 1207); }); if (_t10491.kind != K_BOOL) k_error(1207, "if condition must be true or false"); (_t10491.i ? ({ Value _t10494 = v_left_10485; Value _t10495 = v_right_10486; k_binary(KOP_ADD, _t10494, _t10495, 1207); }) : ({ Value _t10496 = ({ Value _t10497 = v_op_10484; Value _t10498 = k_string_n("-", 1); k_binary(KOP_EQ, _t10497, _t10498, 1207); }); if (_t10496.kind != K_BOOL) k_error(1207, "if condition must be true or false"); (_t10496.i ? ({ Value _t10499 = v_left_10485; Value _t10500 = v_right_10486; k_binary(KOP_SUB, _t10499, _t10500, 1207); }) : ({ Value _t10501 = ({ Value _t10502 = v_op_10484; Value _t10503 = k_string_n("*", 1); k_binary(KOP_EQ, _t10502, _t10503, 1207); }); if (_t10501.kind != K_BOOL) k_error(1207, "if condition must be true or false"); (_t10501.i ? ({ Value _t10504 = v_left_10485; Value _t10505 = v_right_10486; k_binary(KOP_MUL, _t10504, _t10505, 1207); }) : ({ Value _t10506 = ({ Value _t10507 = v_op_10484; Value _t10508 = k_string_n("/", 1); k_binary(KOP_EQ, _t10507, _t10508, 1207); }); if (_t10506.kind != K_BOOL) k_error(1207, "if condition must be true or false"); (_t10506.i ? ({ Value _t10509 = v_left_10485; Value _t10510 = v_right_10486; k_binary(KOP_DIV, _t10509, _t10510, 1207); }) : ({ Value _t10511 = ({ Value _t10512 = v_op_10484; Value _t10513 = k_string_n("//", 2); k_binary(KOP_EQ, _t10512, _t10513, 1207); }); if (_t10511.kind != K_BOOL) k_error(1207, "if condition must be true or false"); (_t10511.i ? ({ Value _t10514 = v_left_10485; Value _t10515 = v_right_10486; k_binary(KOP_FLOORDIV, _t10514, _t10515, 1207); }) : ({ Value _t10516 = v_left_10485; Value _t10517 = v_right_10486; k_binary(KOP_MOD, _t10516, _t10517, 1207); })); })); })); })); })); }); });
    }
    _next339: ;
    k_no_match("apply_arith", args, 3, 1206);
    return k_nap();
}

static Value fn_m1_match_pattern(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pat_10517 = k_nap();
        Value v_value_10518 = k_nap();
        Value v_bindings_10519 = k_nap();
        Value _t10521 = args[0];
        v_pat_10517 = _t10521;
        Value _t10522 = args[1];
        v_value_10518 = _t10522;
        Value _t10523 = args[2];
        v_bindings_10519 = _t10523;
        return ({ Value _t10524 = ({ Value _t10525 = v_pat_10517; Value _t10526 = k_string_n("kind", 4); k_index(_t10525, _t10526, 0, 1211); }); Value v_k_10526 = k_nap(); Value _t10528 = _t10524; v_k_10526 = _t10528; ({ Value _t10529 = ({ Value _t10530 = v_k_10526; Value _t10531 = k_string_n("pwild", 5); k_binary(KOP_EQ, _t10530, _t10531, 1212); }); if (_t10529.kind != K_BOOL) k_error(1212, "if condition must be true or false"); (_t10529.i ? k_bool(1) : ({ Value _t10532 = ({ Value _t10533 = v_k_10526; Value _t10534 = k_string_n("pvar", 4); k_binary(KOP_EQ, _t10533, _t10534, 1212); }); if (_t10532.kind != K_BOOL) k_error(1212, "if condition must be true or false"); (_t10532.i ? ({ Value _t10535 = k_bound(g_m1_match_var, "match_var", 1212); Value _t10536 = v_pat_10517; Value _t10537 = v_value_10518; Value _t10538 = v_bindings_10519; Value _t10539[] = {_t10536, _t10537, _t10538}; k_tailcall(_t10535, _t10539, 3, NULL, NULL, 0, 1212); }) : ({ Value _t10540 = ({ Value _t10541 = v_k_10526; Value _t10542 = k_string_n("plit", 4); k_binary(KOP_EQ, _t10541, _t10542, 1212); }); if (_t10540.kind != K_BOOL) k_error(1212, "if condition must be true or false"); (_t10540.i ? ({ Value _t10543 = k_bound(g_m1_strict_eq, "strict_eq", 1212); Value _t10544 = ({ Value _t10545 = v_pat_10517; Value _t10546 = k_string_n("a", 1); k_index(_t10545, _t10546, 0, 1212); }); Value _t10547 = v_value_10518; Value _t10548[] = {_t10544, _t10547}; k_tailcall(_t10543, _t10548, 2, NULL, NULL, 0, 1212); }) : ({ Value _t10549 = ({ Value _t10550 = v_k_10526; Value _t10551 = k_string_n("prange", 6); k_binary(KOP_EQ, _t10550, _t10551, 1212); }); if (_t10549.kind != K_BOOL) k_error(1212, "if condition must be true or false"); (_t10549.i ? ({ Value _t10552 = k_bound(g_m1_match_range, "match_range", 1212); Value _t10553 = v_pat_10517; Value _t10554 = v_value_10518; Value _t10555[] = {_t10553, _t10554}; k_tailcall(_t10552, _t10555, 2, NULL, NULL, 0, 1212); }) : ({ Value _t10556 = ({ Value _t10557 = v_k_10526; Value _t10558 = k_string_n("plist", 5); k_binary(KOP_EQ, _t10557, _t10558, 1212); }); if (_t10556.kind != K_BOOL) k_error(1212, "if condition must be true or false"); (_t10556.i ? ({ Value _t10559 = k_bound(g_m1_match_list, "match_list", 1212); Value _t10560 = v_pat_10517; Value _t10561 = v_value_10518; Value _t10562 = v_bindings_10519; Value _t10563[] = {_t10560, _t10561, _t10562}; k_tailcall(_t10559, _t10563, 3, NULL, NULL, 0, 1212); }) : ({ Value _t10564 = ({ Value _t10565 = v_k_10526; Value _t10566 = k_string_n("pcons", 5); k_binary(KOP_EQ, _t10565, _t10566, 1212); }); if (_t10564.kind != K_BOOL) k_error(1212, "if condition must be true or false"); (_t10564.i ? ({ Value _t10567 = k_bound(g_m1_match_cons, "match_cons", 1212); Value _t10568 = v_pat_10517; Value _t10569 = v_value_10518; Value _t10570 = v_bindings_10519; Value _t10571[] = {_t10568, _t10569, _t10570}; k_tailcall(_t10567, _t10571, 3, NULL, NULL, 0, 1212); }) : ({ Value _t10572 = ({ Value _t10573 = v_k_10526; Value _t10574 = k_string_n("pdict", 5); k_binary(KOP_EQ, _t10573, _t10574, 1212); }); if (_t10572.kind != K_BOOL) k_error(1212, "if condition must be true or false"); (_t10572.i ? ({ Value _t10575 = k_bound(g_m1_match_dict, "match_dict", 1212); Value _t10576 = v_pat_10517; Value _t10577 = v_value_10518; Value _t10578 = v_bindings_10519; Value _t10579[] = {_t10576, _t10577, _t10578}; k_tailcall(_t10575, _t10579, 3, NULL, NULL, 0, 1212); }) : ({ Value _t10580 = ({ Value _t10581 = v_k_10526; Value _t10582 = k_string_n("pstrhead", 8); k_binary(KOP_EQ, _t10581, _t10582, 1212); }); if (_t10580.kind != K_BOOL) k_error(1212, "if condition must be true or false"); (_t10580.i ? ({ Value _t10583 = k_bound(g_m1_match_strhead, "match_strhead", 1212); Value _t10584 = v_pat_10517; Value _t10585 = v_value_10518; Value _t10586 = v_bindings_10519; Value _t10587[] = {_t10584, _t10585, _t10586}; k_tailcall(_t10583, _t10587, 3, NULL, NULL, 0, 1212); }) : ({ Value _t10588 = ({ Value _t10589 = v_k_10526; Value _t10590 = k_string_n("ptag", 4); k_binary(KOP_EQ, _t10589, _t10590, 1212); }); if (_t10588.kind != K_BOOL) k_error(1212, "if condition must be true or false"); (_t10588.i ? ({ Value _t10591 = k_bound(g_m1_match_tag, "match_tag", 1212); Value _t10592 = v_pat_10517; Value _t10593 = v_value_10518; Value _t10594 = v_bindings_10519; Value _t10595[] = {_t10592, _t10593, _t10594}; k_tailcall(_t10591, _t10595, 3, NULL, NULL, 0, 1212); }) : k_bool(0)); })); })); })); })); })); })); })); })); }); });
    }
    _next340: ;
    k_no_match("match_pattern", args, 3, 1210);
    return k_nap();
}

static Value fn_m1_match_var(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pat_10595 = k_nap();
        Value v_value_10596 = k_nap();
        Value v_bindings_10597 = k_nap();
        Value _t10599 = args[0];
        v_pat_10595 = _t10599;
        Value _t10600 = args[1];
        v_value_10596 = _t10600;
        Value _t10601 = args[2];
        v_bindings_10597 = _t10601;
        return ({  ({ Value _t10602 = ({ Value _t10603 = g_b_m1_has; Value _t10604 = v_bindings_10597; Value _t10605 = ({ Value _t10606 = v_pat_10595; Value _t10607 = k_string_n("a", 1); k_index(_t10606, _t10607, 0, 1215); }); Value _t10608[] = {_t10604, _t10605}; k_apply(_t10603, _t10608, 2, NULL, NULL, 0, 1215); }); if (_t10602.kind != K_BOOL) k_error(1215, "if condition must be true or false"); (_t10602.i ? ({ Value _t10609 = k_bound(g_m1_strict_eq, "strict_eq", 1215); Value _t10610 = ({ Value _t10611 = v_bindings_10597; Value _t10612 = ({ Value _t10613 = v_pat_10595; Value _t10614 = k_string_n("a", 1); k_index(_t10613, _t10614, 0, 1215); }); k_index(_t10611, _t10612, 0, 1215); }); Value _t10615 = v_value_10596; Value _t10616[] = {_t10610, _t10615}; k_tailcall(_t10609, _t10616, 2, NULL, NULL, 0, 1215); }) : ({ Value _t10617 = k_bound(g_m1_bind_var, "bind_var", 1215); Value _t10618 = v_pat_10595; Value _t10619 = v_value_10596; Value _t10620 = v_bindings_10597; Value _t10621[] = {_t10618, _t10619, _t10620}; k_tailcall(_t10617, _t10621, 3, NULL, NULL, 0, 1215); })); }); });
    }
    _next341: ;
    k_no_match("match_var", args, 3, 1214);
    return k_nap();
}

static Value fn_m1_bind_var(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pat_10621 = k_nap();
        Value v_value_10622 = k_nap();
        Value v_bindings_10623 = k_nap();
        Value _t10625 = args[0];
        v_pat_10621 = _t10625;
        Value _t10626 = args[1];
        v_value_10622 = _t10626;
        Value _t10627 = args[2];
        v_bindings_10623 = _t10627;
        return ({ Value _t10628 = v_bindings_10623; Value _t10629 = ({ Value _t10631 = v_pat_10621; Value _t10632 = k_string_n("a", 1); k_index(_t10631, _t10632, 0, 1218); }); Value _t10630 = v_value_10622; k_mutate(_t10628, _t10629, _t10630, 1218); k_bool(1); });
    }
    _next342: ;
    k_no_match("bind_var", args, 3, 1217);
    return k_nap();
}

static Value fn_m1_match_range(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pat_10632 = k_nap();
        Value v_value_10633 = k_nap();
        Value _t10635 = args[0];
        v_pat_10632 = _t10635;
        Value _t10636 = args[1];
        v_value_10633 = _t10636;
        return ({  ({ Value _t10637 = ({ Value _t10639 = ({ Value _t10641 = ({ Value _t10643 = ({ Value _t10645 = k_bound(g_m1_kind_of, "kind_of", 1222); Value _t10646 = v_value_10633; Value _t10647[] = {_t10646}; k_apply(_t10645, _t10647, 1, NULL, NULL, 0, 1222); }); Value _t10644 = k_string_n("int", 3); k_binary(KOP_EQ, _t10643, _t10644, 1222); }); int _t10642 = k_need_bool(_t10641, "or", 1222); (_t10642 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t10648 = ({ Value _t10650 = k_bound(g_m1_kind_of, "kind_of", 1222); Value _t10651 = v_value_10633; Value _t10652[] = {_t10651}; k_apply(_t10650, _t10652, 1, NULL, NULL, 0, 1222); }); Value _t10649 = k_string_n("float", 5); k_binary(KOP_EQ, _t10648, _t10649, 1222); }), "or", 1222))); }); int _t10640 = k_need_bool(_t10639, "and", 1222); (_t10640 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10653 = v_value_10633; Value _t10654 = ({ Value _t10655 = v_pat_10632; Value _t10656 = k_string_n("a", 1); k_index(_t10655, _t10656, 0, 1222); }); k_binary(KOP_GE, _t10653, _t10654, 1222); }), "and", 1222))); }); int _t10638 = k_need_bool(_t10637, "and", 1222); (_t10638 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10657 = v_value_10633; Value _t10658 = ({ Value _t10659 = v_pat_10632; Value _t10660 = k_string_n("b", 1); k_index(_t10659, _t10660, 0, 1222); }); k_binary(KOP_LE, _t10657, _t10658, 1222); }), "and", 1222))); }); });
    }
    _next343: ;
    k_no_match("match_range", args, 2, 1221);
    return k_nap();
}

static Value fn_m1_match_list(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pat_10660 = k_nap();
        Value v_value_10661 = k_nap();
        Value v_bindings_10662 = k_nap();
        Value _t10664 = args[0];
        v_pat_10660 = _t10664;
        Value _t10665 = args[1];
        v_value_10661 = _t10665;
        Value _t10666 = args[2];
        v_bindings_10662 = _t10666;
        return ({  ({ Value _t10667 = ({ Value _t10669 = ({ Value _t10671 = ({ Value _t10673 = k_bound(g_m1_kind_of, "kind_of", 1225); Value _t10674 = v_value_10661; Value _t10675[] = {_t10674}; k_apply(_t10673, _t10675, 1, NULL, NULL, 0, 1225); }); Value _t10672 = k_string_n("list", 4); k_binary(KOP_EQ, _t10671, _t10672, 1225); }); int _t10670 = k_need_bool(_t10669, "and", 1225); (_t10670 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10676 = ({ Value _t10678 = g_b_m1_len; Value _t10679 = v_value_10661; Value _t10680[] = {_t10679}; k_apply(_t10678, _t10680, 1, NULL, NULL, 0, 1225); }); Value _t10677 = ({ Value _t10681 = g_b_m1_len; Value _t10682 = ({ Value _t10683 = v_pat_10660; Value _t10684 = k_string_n("a", 1); k_index(_t10683, _t10684, 0, 1225); }); Value _t10685[] = {_t10682}; k_apply(_t10681, _t10685, 1, NULL, NULL, 0, 1225); }); k_binary(KOP_EQ, _t10676, _t10677, 1225); }), "and", 1225))); }); int _t10668 = k_need_bool(_t10667, "and", 1225); (_t10668 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10686 = k_bound(g_m1_match_list_loop, "match_list_loop", 1225); Value _t10687 = ({ Value _t10688 = v_pat_10660; Value _t10689 = k_string_n("a", 1); k_index(_t10688, _t10689, 0, 1225); }); Value _t10690 = v_value_10661; Value _t10691 = v_bindings_10662; Value _t10692 = k_int(0LL); Value _t10693[] = {_t10687, _t10690, _t10691, _t10692}; k_apply(_t10686, _t10693, 4, NULL, NULL, 0, 1225); }), "and", 1225))); }); });
    }
    _next344: ;
    k_no_match("match_list", args, 3, 1224);
    return k_nap();
}

static Value fn_m1_match_list_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pats_10693 = k_nap();
        Value v_value_10694 = k_nap();
        Value v_bindings_10695 = k_nap();
        Value v_i_10696 = k_nap();
        Value _t10698 = args[0];
        v_pats_10693 = _t10698;
        Value _t10699 = args[1];
        v_value_10694 = _t10699;
        Value _t10700 = args[2];
        v_bindings_10695 = _t10700;
        Value _t10701 = args[3];
        v_i_10696 = _t10701;
        return ({  ({ Value _t10702 = ({ Value _t10703 = v_i_10696; Value _t10704 = ({ Value _t10705 = g_b_m1_len; Value _t10706 = v_pats_10693; Value _t10707[] = {_t10706}; k_apply(_t10705, _t10707, 1, NULL, NULL, 0, 1228); }); k_binary(KOP_GE, _t10703, _t10704, 1228); }); if (_t10702.kind != K_BOOL) k_error(1228, "if condition must be true or false"); (_t10702.i ? k_bool(1) : ({ Value _t10708 = ({ Value _t10710 = k_bound(g_m1_match_pattern, "match_pattern", 1228); Value _t10711 = ({ Value _t10712 = v_pats_10693; Value _t10713 = v_i_10696; k_index(_t10712, _t10713, 0, 1228); }); Value _t10714 = ({ Value _t10715 = v_value_10694; Value _t10716 = v_i_10696; k_index(_t10715, _t10716, 0, 1228); }); Value _t10717 = v_bindings_10695; Value _t10718[] = {_t10711, _t10714, _t10717}; k_apply(_t10710, _t10718, 3, NULL, NULL, 0, 1228); }); int _t10709 = k_need_bool(_t10708, "and", 1228); (_t10709 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10719 = k_bound(g_m1_match_list_loop, "match_list_loop", 1228); Value _t10720 = v_pats_10693; Value _t10721 = v_value_10694; Value _t10722 = v_bindings_10695; Value _t10723 = ({ Value _t10724 = v_i_10696; Value _t10725 = k_int(1LL); k_binary(KOP_ADD, _t10724, _t10725, 1228); }); Value _t10726[] = {_t10720, _t10721, _t10722, _t10723}; k_apply(_t10719, _t10726, 4, NULL, NULL, 0, 1228); }), "and", 1228))); })); }); });
    }
    _next345: ;
    k_no_match("match_list_loop", args, 4, 1227);
    return k_nap();
}

static Value fn_m1_match_cons(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pat_10726 = k_nap();
        Value v_value_10727 = k_nap();
        Value v_bindings_10728 = k_nap();
        Value _t10730 = args[0];
        v_pat_10726 = _t10730;
        Value _t10731 = args[1];
        v_value_10727 = _t10731;
        Value _t10732 = args[2];
        v_bindings_10728 = _t10732;
        return ({  ({ Value _t10733 = ({ Value _t10735 = ({ Value _t10737 = ({ Value _t10739 = ({ Value _t10741 = k_bound(g_m1_kind_of, "kind_of", 1231); Value _t10742 = v_value_10727; Value _t10743[] = {_t10742}; k_apply(_t10741, _t10743, 1, NULL, NULL, 0, 1231); }); Value _t10740 = k_string_n("list", 4); k_binary(KOP_EQ, _t10739, _t10740, 1231); }); int _t10738 = k_need_bool(_t10737, "and", 1231); (_t10738 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10744 = ({ Value _t10746 = g_b_m1_len; Value _t10747 = v_value_10727; Value _t10748[] = {_t10747}; k_apply(_t10746, _t10748, 1, NULL, NULL, 0, 1231); }); Value _t10745 = k_int(0LL); k_binary(KOP_GT, _t10744, _t10745, 1231); }), "and", 1231))); }); int _t10736 = k_need_bool(_t10735, "and", 1231); (_t10736 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10749 = k_bound(g_m1_match_pattern, "match_pattern", 1231); Value _t10750 = ({ Value _t10751 = v_pat_10726; Value _t10752 = k_string_n("a", 1); k_index(_t10751, _t10752, 0, 1231); }); Value _t10753 = ({ Value _t10754 = v_value_10727; Value _t10755 = k_int(0LL); k_index(_t10754, _t10755, 0, 1231); }); Value _t10756 = v_bindings_10728; Value _t10757[] = {_t10750, _t10753, _t10756}; k_apply(_t10749, _t10757, 3, NULL, NULL, 0, 1231); }), "and", 1231))); }); int _t10734 = k_need_bool(_t10733, "and", 1231); (_t10734 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10758 = k_bound(g_m1_match_pattern, "match_pattern", 1231); Value _t10759 = ({ Value _t10760 = v_pat_10726; Value _t10761 = k_string_n("b", 1); k_index(_t10760, _t10761, 0, 1231); }); Value _t10762 = ({ Value _t10763 = g_b_m1_slice; Value _t10764 = v_value_10727; Value _t10765 = k_int(1LL); Value _t10766 = ({ Value _t10767 = g_b_m1_len; Value _t10768 = v_value_10727; Value _t10769[] = {_t10768}; k_apply(_t10767, _t10769, 1, NULL, NULL, 0, 1231); }); Value _t10770[] = {_t10764, _t10765, _t10766}; k_apply(_t10763, _t10770, 3, NULL, NULL, 0, 1231); }); Value _t10771 = v_bindings_10728; Value _t10772[] = {_t10759, _t10762, _t10771}; k_apply(_t10758, _t10772, 3, NULL, NULL, 0, 1231); }), "and", 1231))); }); });
    }
    _next346: ;
    k_no_match("match_cons", args, 3, 1230);
    return k_nap();
}

static Value fn_m1_match_dict(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pat_10772 = k_nap();
        Value v_value_10773 = k_nap();
        Value v_bindings_10774 = k_nap();
        Value _t10776 = args[0];
        v_pat_10772 = _t10776;
        Value _t10777 = args[1];
        v_value_10773 = _t10777;
        Value _t10778 = args[2];
        v_bindings_10774 = _t10778;
        return ({  ({ Value _t10779 = ({ Value _t10781 = ({ Value _t10783 = k_bound(g_m1_kind_of, "kind_of", 1234); Value _t10784 = v_value_10773; Value _t10785[] = {_t10784}; k_apply(_t10783, _t10785, 1, NULL, NULL, 0, 1234); }); Value _t10782 = k_string_n("dict", 4); k_binary(KOP_EQ, _t10781, _t10782, 1234); }); int _t10780 = k_need_bool(_t10779, "and", 1234); (_t10780 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10786 = k_bound(g_m1_match_dict_loop, "match_dict_loop", 1234); Value _t10787 = ({ Value _t10788 = v_pat_10772; Value _t10789 = k_string_n("a", 1); k_index(_t10788, _t10789, 0, 1234); }); Value _t10790 = v_value_10773; Value _t10791 = v_bindings_10774; Value _t10792 = k_int(0LL); Value _t10793[] = {_t10787, _t10790, _t10791, _t10792}; k_apply(_t10786, _t10793, 4, NULL, NULL, 0, 1234); }), "and", 1234))); }); });
    }
    _next347: ;
    k_no_match("match_dict", args, 3, 1233);
    return k_nap();
}

static Value fn_m1_match_dict_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pairs_10793 = k_nap();
        Value v_value_10794 = k_nap();
        Value v_bindings_10795 = k_nap();
        Value v_i_10796 = k_nap();
        Value _t10798 = args[0];
        v_pairs_10793 = _t10798;
        Value _t10799 = args[1];
        v_value_10794 = _t10799;
        Value _t10800 = args[2];
        v_bindings_10795 = _t10800;
        Value _t10801 = args[3];
        v_i_10796 = _t10801;
        return ({  ({ Value _t10802 = ({ Value _t10803 = v_i_10796; Value _t10804 = ({ Value _t10805 = g_b_m1_len; Value _t10806 = v_pairs_10793; Value _t10807[] = {_t10806}; k_apply(_t10805, _t10807, 1, NULL, NULL, 0, 1237); }); k_binary(KOP_GE, _t10803, _t10804, 1237); }); if (_t10802.kind != K_BOOL) k_error(1237, "if condition must be true or false"); (_t10802.i ? k_bool(1) : ({ Value _t10808 = ({ Value _t10810 = ({ Value _t10812 = g_b_m1_has; Value _t10813 = v_value_10794; Value _t10814 = ({ Value _t10815 = ({ Value _t10817 = v_pairs_10793; Value _t10818 = v_i_10796; k_index(_t10817, _t10818, 0, 1237); }); Value _t10816 = k_int(0LL); k_index(_t10815, _t10816, 0, 1237); }); Value _t10819[] = {_t10813, _t10814}; k_apply(_t10812, _t10819, 2, NULL, NULL, 0, 1237); }); int _t10811 = k_need_bool(_t10810, "and", 1237); (_t10811 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10820 = k_bound(g_m1_match_pattern, "match_pattern", 1237); Value _t10821 = ({ Value _t10822 = ({ Value _t10824 = v_pairs_10793; Value _t10825 = v_i_10796; k_index(_t10824, _t10825, 0, 1237); }); Value _t10823 = k_int(1LL); k_index(_t10822, _t10823, 0, 1237); }); Value _t10826 = ({ Value _t10827 = v_value_10794; Value _t10828 = ({ Value _t10829 = ({ Value _t10831 = v_pairs_10793; Value _t10832 = v_i_10796; k_index(_t10831, _t10832, 0, 1237); }); Value _t10830 = k_int(0LL); k_index(_t10829, _t10830, 0, 1237); }); k_index(_t10827, _t10828, 0, 1237); }); Value _t10833 = v_bindings_10795; Value _t10834[] = {_t10821, _t10826, _t10833}; k_apply(_t10820, _t10834, 3, NULL, NULL, 0, 1237); }), "and", 1237))); }); int _t10809 = k_need_bool(_t10808, "and", 1237); (_t10809 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10835 = k_bound(g_m1_match_dict_loop, "match_dict_loop", 1237); Value _t10836 = v_pairs_10793; Value _t10837 = v_value_10794; Value _t10838 = v_bindings_10795; Value _t10839 = ({ Value _t10840 = v_i_10796; Value _t10841 = k_int(1LL); k_binary(KOP_ADD, _t10840, _t10841, 1237); }); Value _t10842[] = {_t10836, _t10837, _t10838, _t10839}; k_apply(_t10835, _t10842, 4, NULL, NULL, 0, 1237); }), "and", 1237))); })); }); });
    }
    _next348: ;
    k_no_match("match_dict_loop", args, 4, 1236);
    return k_nap();
}

static Value fn_m1_match_strhead(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pat_10842 = k_nap();
        Value v_value_10843 = k_nap();
        Value v_bindings_10844 = k_nap();
        Value _t10846 = args[0];
        v_pat_10842 = _t10846;
        Value _t10847 = args[1];
        v_value_10843 = _t10847;
        Value _t10848 = args[2];
        v_bindings_10844 = _t10848;
        return ({ Value _t10849 = ({ Value _t10850 = ({ Value _t10852 = v_pat_10842; Value _t10853 = k_string_n("a", 1); k_index(_t10852, _t10853, 0, 1240); }); Value _t10851 = k_string_n("a", 1); k_index(_t10850, _t10851, 0, 1240); }); Value v_prefix_10853 = k_nap(); Value _t10855 = _t10849; v_prefix_10853 = _t10855; ({ Value _t10856 = ({ Value _t10858 = ({ Value _t10860 = ({ Value _t10862 = k_bound(g_m1_kind_of, "kind_of", 1241); Value _t10863 = v_value_10843; Value _t10864[] = {_t10863}; k_apply(_t10862, _t10864, 1, NULL, NULL, 0, 1241); }); Value _t10861 = k_string_n("string", 6); k_binary(KOP_EQ, _t10860, _t10861, 1241); }); int _t10859 = k_need_bool(_t10858, "and", 1241); (_t10859 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10865 = ({ Value _t10867 = g_b_m1_slice; Value _t10868 = v_value_10843; Value _t10869 = k_int(0LL); Value _t10870 = ({ Value _t10871 = g_b_m1_len; Value _t10872 = v_prefix_10853; Value _t10873[] = {_t10872}; k_apply(_t10871, _t10873, 1, NULL, NULL, 0, 1241); }); Value _t10874[] = {_t10868, _t10869, _t10870}; k_apply(_t10867, _t10874, 3, NULL, NULL, 0, 1241); }); Value _t10866 = v_prefix_10853; k_binary(KOP_EQ, _t10865, _t10866, 1241); }), "and", 1241))); }); int _t10857 = k_need_bool(_t10856, "and", 1241); (_t10857 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10875 = k_bound(g_m1_match_pattern, "match_pattern", 1241); Value _t10876 = ({ Value _t10877 = v_pat_10842; Value _t10878 = k_string_n("b", 1); k_index(_t10877, _t10878, 0, 1241); }); Value _t10879 = ({ Value _t10880 = g_b_m1_slice; Value _t10881 = v_value_10843; Value _t10882 = ({ Value _t10883 = g_b_m1_len; Value _t10884 = v_prefix_10853; Value _t10885[] = {_t10884}; k_apply(_t10883, _t10885, 1, NULL, NULL, 0, 1241); }); Value _t10886 = ({ Value _t10887 = g_b_m1_len; Value _t10888 = v_value_10843; Value _t10889[] = {_t10888}; k_apply(_t10887, _t10889, 1, NULL, NULL, 0, 1241); }); Value _t10890[] = {_t10881, _t10882, _t10886}; k_apply(_t10880, _t10890, 3, NULL, NULL, 0, 1241); }); Value _t10891 = v_bindings_10844; Value _t10892[] = {_t10876, _t10879, _t10891}; k_apply(_t10875, _t10892, 3, NULL, NULL, 0, 1241); }), "and", 1241))); }); });
    }
    _next349: ;
    k_no_match("match_strhead", args, 3, 1239);
    return k_nap();
}

static Value fn_m1_match_tag(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pat_10892 = k_nap();
        Value v_value_10893 = k_nap();
        Value v_bindings_10894 = k_nap();
        Value _t10896 = args[0];
        v_pat_10892 = _t10896;
        Value _t10897 = args[1];
        v_value_10893 = _t10897;
        Value _t10898 = args[2];
        v_bindings_10894 = _t10898;
        return ({  ({ Value _t10899 = ({ Value _t10901 = k_bound(g_m1_is_tagged, "is_tagged", 1244); Value _t10902 = v_value_10893; Value _t10903 = ({ Value _t10904 = v_pat_10892; Value _t10905 = k_string_n("a", 1); k_index(_t10904, _t10905, 0, 1244); }); Value _t10906[] = {_t10902, _t10903}; k_apply(_t10901, _t10906, 2, NULL, NULL, 0, 1244); }); int _t10900 = k_need_bool(_t10899, "and", 1244); (_t10900 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t10907 = k_bound(g_m1_match_pattern, "match_pattern", 1244); Value _t10908 = ({ Value _t10909 = v_pat_10892; Value _t10910 = k_string_n("b", 1); k_index(_t10909, _t10910, 0, 1244); }); Value _t10911 = ({ Value _t10912 = k_bound(g_m1_tagged_value, "tagged_value", 1244); Value _t10913 = v_value_10893; Value _t10914[] = {_t10913}; k_apply(_t10912, _t10914, 1, NULL, NULL, 0, 1244); }); Value _t10915 = v_bindings_10894; Value _t10916[] = {_t10908, _t10911, _t10915}; k_apply(_t10907, _t10916, 3, NULL, NULL, 0, 1244); }), "and", 1244))); }); });
    }
    _next350: ;
    k_no_match("match_tag", args, 3, 1243);
    return k_nap();
}

static Value fn_m1_apply_function(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_10916 = k_nap();
        Value v_args_10917 = k_nap();
        Value v_kwargs_10918 = k_nap();
        Value v_env_10919 = k_nap();
        Value v_module_10920 = k_nap();
        Value v_line_10921 = k_nap();
        Value _t10923 = args[0];
        v_func_10916 = _t10923;
        Value _t10924 = args[1];
        v_args_10917 = _t10924;
        Value _t10925 = args[2];
        v_kwargs_10918 = _t10925;
        Value _t10926 = args[3];
        v_env_10919 = _t10926;
        Value _t10927 = args[4];
        v_module_10920 = _t10927;
        Value _t10928 = args[5];
        v_line_10921 = _t10928;
        return ({  ({ Value _t10929 = ({ Value _t10930 = ({ Value _t10932 = k_bound(g_m1_kind_of, "kind_of", 1248); Value _t10933 = v_func_10916; Value _t10934[] = {_t10933}; k_apply(_t10932, _t10934, 1, NULL, NULL, 0, 1248); }); Value _t10931 = k_string_n("builtin", 7); k_binary(KOP_EQ, _t10930, _t10931, 1248); }); if (_t10929.kind != K_BOOL) k_error(1248, "if condition must be true or false"); (_t10929.i ? ({ Value _t10935 = k_bound(g_m1_apply_builtin, "apply_builtin", 1248); Value _t10936 = ({ Value _t10937 = v_func_10916; Value _t10938 = k_string_n("name", 4); k_index(_t10937, _t10938, 0, 1248); }); Value _t10939 = v_args_10917; Value _t10940 = v_kwargs_10918; Value _t10941 = v_env_10919; Value _t10942 = v_module_10920; Value _t10943 = v_line_10921; Value _t10944[] = {_t10936, _t10939, _t10940, _t10941, _t10942, _t10943}; k_tailcall(_t10935, _t10944, 6, NULL, NULL, 0, 1248); }) : ({ Value _t10945 = k_bound(g_m1_apply_user, "apply_user", 1248); Value _t10946 = v_func_10916; Value _t10947 = v_args_10917; Value _t10948 = v_kwargs_10918; Value _t10949 = v_env_10919; Value _t10950 = v_module_10920; Value _t10951 = v_line_10921; Value _t10952[] = {_t10946, _t10947, _t10948, _t10949, _t10950, _t10951}; k_tailcall(_t10945, _t10952, 6, NULL, NULL, 0, 1248); })); }); });
    }
    _next351: ;
    k_no_match("apply_function", args, 6, 1247);
    return k_nap();
}

static Value fn_m1_unique_names(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_names_10952 = k_nap();
        Value v_i_10953 = k_nap();
        Value v_seen_10954 = k_nap();
        Value _t10956 = args[0];
        v_names_10952 = _t10956;
        Value _t10957 = args[1];
        v_i_10953 = _t10957;
        Value _t10958 = args[2];
        v_seen_10954 = _t10958;
        return ({  ({ Value _t10959 = ({ Value _t10960 = v_i_10953; Value _t10961 = ({ Value _t10962 = g_b_m1_len; Value _t10963 = v_names_10952; Value _t10964[] = {_t10963}; k_apply(_t10962, _t10964, 1, NULL, NULL, 0, 1251); }); k_binary(KOP_GE, _t10960, _t10961, 1251); }); if (_t10959.kind != K_BOOL) k_error(1251, "if condition must be true or false"); (_t10959.i ? k_bool(1) : ({ Value _t10965 = ({ Value _t10966 = ({ Value _t10968 = k_bound(g_m1_is_nap, "is_nap", 1251); Value _t10969 = ({ Value _t10970 = v_names_10952; Value _t10971 = v_i_10953; k_index(_t10970, _t10971, 0, 1251); }); Value _t10972[] = {_t10969}; k_apply(_t10968, _t10972, 1, NULL, NULL, 0, 1251); }); int _t10967 = k_need_bool(_t10966, "or", 1251); (_t10967 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t10973 = ({ Value _t10975 = v_names_10952; Value _t10976 = v_i_10953; k_index(_t10975, _t10976, 0, 1251); }); Value _t10974 = k_string_n("_", 1); k_binary(KOP_EQ, _t10973, _t10974, 1251); }), "or", 1251))); }); if (_t10965.kind != K_BOOL) k_error(1251, "if condition must be true or false"); (_t10965.i ? ({ Value _t10977 = k_bound(g_m1_unique_names, "unique_names", 1251); Value _t10978 = v_names_10952; Value _t10979 = ({ Value _t10980 = v_i_10953; Value _t10981 = k_int(1LL); k_binary(KOP_ADD, _t10980, _t10981, 1251); }); Value _t10982 = v_seen_10954; Value _t10983[] = {_t10978, _t10979, _t10982}; k_tailcall(_t10977, _t10983, 3, NULL, NULL, 0, 1251); }) : ({ Value _t10984 = ({ Value _t10985 = g_b_m1_has; Value _t10986 = v_seen_10954; Value _t10987 = ({ Value _t10988 = v_names_10952; Value _t10989 = v_i_10953; k_index(_t10988, _t10989, 0, 1251); }); Value _t10990[] = {_t10986, _t10987}; k_apply(_t10985, _t10990, 2, NULL, NULL, 0, 1251); }); if (_t10984.kind != K_BOOL) k_error(1251, "if condition must be true or false"); (_t10984.i ? k_bool(0) : ({ Value _t10991 = k_bound(g_m1_mark_name, "mark_name", 1251); Value _t10992 = v_names_10952; Value _t10993 = v_i_10953; Value _t10994 = v_seen_10954; Value _t10995[] = {_t10992, _t10993, _t10994}; k_tailcall(_t10991, _t10995, 3, NULL, NULL, 0, 1251); })); })); })); }); });
    }
    _next352: ;
    k_no_match("unique_names", args, 3, 1250);
    return k_nap();
}

static Value fn_m1_mark_name(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_names_10995 = k_nap();
        Value v_i_10996 = k_nap();
        Value v_seen_10997 = k_nap();
        Value _t10999 = args[0];
        v_names_10995 = _t10999;
        Value _t11000 = args[1];
        v_i_10996 = _t11000;
        Value _t11001 = args[2];
        v_seen_10997 = _t11001;
        return ({ Value _t11002 = v_seen_10997; Value _t11003 = ({ Value _t11005 = v_names_10995; Value _t11006 = v_i_10996; k_index(_t11005, _t11006, 0, 1254); }); Value _t11004 = k_bool(1); k_mutate(_t11002, _t11003, _t11004, 1254); ({ Value _t11007 = k_bound(g_m1_unique_names, "unique_names", 1255); Value _t11008 = v_names_10995; Value _t11009 = ({ Value _t11010 = v_i_10996; Value _t11011 = k_int(1LL); k_binary(KOP_ADD, _t11010, _t11011, 1255); }); Value _t11012 = v_seen_10997; Value _t11013[] = {_t11008, _t11009, _t11012}; k_tailcall(_t11007, _t11013, 3, NULL, NULL, 0, 1255); }); });
    }
    _next353: ;
    k_no_match("mark_name", args, 3, 1253);
    return k_nap();
}

static Value fn_m1_apply_simple(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11013 = k_nap();
        Value v_args_11014 = k_nap();
        Value v_line_11015 = k_nap();
        Value _t11017 = args[0];
        v_func_11013 = _t11017;
        Value _t11018 = args[1];
        v_args_11014 = _t11018;
        Value _t11019 = args[2];
        v_line_11015 = _t11019;
        return ({ Value _t11020 = ({ Value _t11021[] = {k_nap()}; Value _t11022[] = {k_nap()}; k_dict_from(_t11021, _t11022, 0, 1258); }); Value v_bindings_11022 = k_nap(); Value _t11024 = _t11020; v_bindings_11022 = _t11024; (void)(({ Value _t11025 = k_bound(g_m1_bind_simple, "bind_simple", 1259); Value _t11026 = ({ Value _t11027 = v_func_11013; Value _t11028 = k_string_n("param_names", 11); k_index(_t11027, _t11028, 0, 1259); }); Value _t11029 = v_args_11014; Value _t11030 = v_bindings_11022; Value _t11031 = k_int(0LL); Value _t11032[] = {_t11026, _t11029, _t11030, _t11031}; k_apply(_t11025, _t11032, 4, NULL, NULL, 0, 1259); })); ({ Value _t11033 = k_bound(g_m1_finish_apply, "finish_apply", 1260); Value _t11034 = v_func_11013; Value _t11035 = ({ Value _t11036 = k_bound(g_m1_eval_node, "eval_node", 1260); Value _t11037 = ({ Value _t11038 = ({ Value _t11040 = ({ Value _t11042 = v_func_11013; Value _t11043 = k_string_n("rules", 5); k_index(_t11042, _t11043, 0, 1260); }); Value _t11041 = k_int(0LL); k_index(_t11040, _t11041, 0, 1260); }); Value _t11039 = k_string_n("c", 1); k_index(_t11038, _t11039, 0, 1260); }); Value _t11044 = ({ Value _t11045 = ({ Value _t11047 = v_bindings_11022; Value _t11048[] = {_t11047}; k_list_from(_t11048, 1); }); Value _t11046 = ({ Value _t11049 = v_func_11013; Value _t11050 = k_string_n("env", 3); k_index(_t11049, _t11050, 0, 1260); }); k_binary(KOP_CONCAT, _t11045, _t11046, 1260); }); Value _t11051 = ({ Value _t11052 = v_func_11013; Value _t11053 = k_string_n("module", 6); k_index(_t11052, _t11053, 0, 1260); }); Value _t11054 = k_bool(1); Value _t11055[] = {_t11037, _t11044, _t11051, _t11054}; k_apply(_t11036, _t11055, 4, NULL, NULL, 0, 1260); }); Value _t11056 = v_line_11015; Value _t11057[] = {_t11034, _t11035, _t11056}; k_tailcall(_t11033, _t11057, 3, NULL, NULL, 0, 1260); }); });
    }
    _next354: ;
    k_no_match("apply_simple", args, 3, 1257);
    return k_nap();
}

static Value fn_m1_bind_simple(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_names_11057 = k_nap();
        Value v_args_11058 = k_nap();
        Value v_bindings_11059 = k_nap();
        Value v_i_11060 = k_nap();
        Value _t11062 = args[0];
        v_names_11057 = _t11062;
        Value _t11063 = args[1];
        v_args_11058 = _t11063;
        Value _t11064 = args[2];
        v_bindings_11059 = _t11064;
        Value _t11065 = args[3];
        v_i_11060 = _t11065;
        return ({  ({ Value _t11066 = ({ Value _t11067 = v_i_11060; Value _t11068 = ({ Value _t11069 = g_b_m1_len; Value _t11070 = v_names_11057; Value _t11071[] = {_t11070}; k_apply(_t11069, _t11071, 1, NULL, NULL, 0, 1263); }); k_binary(KOP_GE, _t11067, _t11068, 1263); }); if (_t11066.kind != K_BOOL) k_error(1263, "if condition must be true or false"); (_t11066.i ? k_bound(g_m1_nap_value, "nap_value", 1263) : ({ Value _t11072 = k_bound(g_m1_bind_simple_one, "bind_simple_one", 1263); Value _t11073 = v_names_11057; Value _t11074 = v_args_11058; Value _t11075 = v_bindings_11059; Value _t11076 = v_i_11060; Value _t11077[] = {_t11073, _t11074, _t11075, _t11076}; k_tailcall(_t11072, _t11077, 4, NULL, NULL, 0, 1263); })); }); });
    }
    _next355: ;
    k_no_match("bind_simple", args, 4, 1262);
    return k_nap();
}

static Value fn_m1_bind_simple_one(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_names_11077 = k_nap();
        Value v_args_11078 = k_nap();
        Value v_bindings_11079 = k_nap();
        Value v_i_11080 = k_nap();
        Value _t11082 = args[0];
        v_names_11077 = _t11082;
        Value _t11083 = args[1];
        v_args_11078 = _t11083;
        Value _t11084 = args[2];
        v_bindings_11079 = _t11084;
        Value _t11085 = args[3];
        v_i_11080 = _t11085;
        return ({  ({ Value _t11086 = ({ Value _t11087 = ({ Value _t11089 = k_bound(g_m1_is_nap, "is_nap", 1266); Value _t11090 = ({ Value _t11091 = v_names_11077; Value _t11092 = v_i_11080; k_index(_t11091, _t11092, 0, 1266); }); Value _t11093[] = {_t11090}; k_apply(_t11089, _t11093, 1, NULL, NULL, 0, 1266); }); int _t11088 = k_need_bool(_t11087, "or", 1266); (_t11088 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t11094 = ({ Value _t11096 = v_names_11077; Value _t11097 = v_i_11080; k_index(_t11096, _t11097, 0, 1266); }); Value _t11095 = k_string_n("_", 1); k_binary(KOP_EQ, _t11094, _t11095, 1266); }), "or", 1266))); }); if (_t11086.kind != K_BOOL) k_error(1266, "if condition must be true or false"); (_t11086.i ? ({ Value _t11098 = k_bound(g_m1_bind_simple, "bind_simple", 1266); Value _t11099 = v_names_11077; Value _t11100 = v_args_11078; Value _t11101 = v_bindings_11079; Value _t11102 = ({ Value _t11103 = v_i_11080; Value _t11104 = k_int(1LL); k_binary(KOP_ADD, _t11103, _t11104, 1266); }); Value _t11105[] = {_t11099, _t11100, _t11101, _t11102}; k_tailcall(_t11098, _t11105, 4, NULL, NULL, 0, 1266); }) : ({ Value _t11106 = k_bound(g_m1_store_simple, "store_simple", 1266); Value _t11107 = v_names_11077; Value _t11108 = v_args_11078; Value _t11109 = v_bindings_11079; Value _t11110 = v_i_11080; Value _t11111[] = {_t11107, _t11108, _t11109, _t11110}; k_tailcall(_t11106, _t11111, 4, NULL, NULL, 0, 1266); })); }); });
    }
    _next356: ;
    k_no_match("bind_simple_one", args, 4, 1265);
    return k_nap();
}

static Value fn_m1_store_simple(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_names_11111 = k_nap();
        Value v_args_11112 = k_nap();
        Value v_bindings_11113 = k_nap();
        Value v_i_11114 = k_nap();
        Value _t11116 = args[0];
        v_names_11111 = _t11116;
        Value _t11117 = args[1];
        v_args_11112 = _t11117;
        Value _t11118 = args[2];
        v_bindings_11113 = _t11118;
        Value _t11119 = args[3];
        v_i_11114 = _t11119;
        return ({ Value _t11120 = v_bindings_11113; Value _t11121 = ({ Value _t11123 = v_names_11111; Value _t11124 = v_i_11114; k_index(_t11123, _t11124, 0, 1269); }); Value _t11122 = ({ Value _t11125 = v_args_11112; Value _t11126 = v_i_11114; k_index(_t11125, _t11126, 0, 1269); }); k_mutate(_t11120, _t11121, _t11122, 1269); ({ Value _t11127 = k_bound(g_m1_bind_simple, "bind_simple", 1270); Value _t11128 = v_names_11111; Value _t11129 = v_args_11112; Value _t11130 = v_bindings_11113; Value _t11131 = ({ Value _t11132 = v_i_11114; Value _t11133 = k_int(1LL); k_binary(KOP_ADD, _t11132, _t11133, 1270); }); Value _t11134[] = {_t11128, _t11129, _t11130, _t11131}; k_tailcall(_t11127, _t11134, 4, NULL, NULL, 0, 1270); }); });
    }
    _next357: ;
    k_no_match("store_simple", args, 4, 1268);
    return k_nap();
}

static Value fn_m1_apply_user(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11134 = k_nap();
        Value v_args_11135 = k_nap();
        Value v_kwargs_11136 = k_nap();
        Value v_env_11137 = k_nap();
        Value v_module_11138 = k_nap();
        Value v_line_11139 = k_nap();
        Value _t11141 = args[0];
        v_func_11134 = _t11141;
        Value _t11142 = args[1];
        v_args_11135 = _t11142;
        Value _t11143 = args[2];
        v_kwargs_11136 = _t11143;
        Value _t11144 = args[3];
        v_env_11137 = _t11144;
        Value _t11145 = args[4];
        v_module_11138 = _t11145;
        Value _t11146 = args[5];
        v_line_11139 = _t11146;
        return ({ Value _t11147 = ({ Value _t11148 = ({ Value _t11149 = k_bound(g_m1_fill_args, "fill_args", 1273); Value _t11150 = v_func_11134; Value _t11151 = v_args_11135; Value _t11152 = v_kwargs_11136; Value _t11153 = v_env_11137; Value _t11154 = v_module_11138; Value _t11155 = v_line_11139; Value _t11156[] = {_t11150, _t11151, _t11152, _t11153, _t11154, _t11155}; k_apply(_t11149, _t11156, 6, NULL, NULL, 0, 1273); }); k_propagate(_t11148, 1273); }); Value v_filled_11156 = k_nap(); Value _t11158 = _t11147; v_filled_11156 = _t11158; (void)(({ Value _t11159 = ({ Value _t11160 = k_bound(g_m1_is_nap, "is_nap", 1274); Value _t11161 = ({ Value _t11162 = v_func_11134; Value _t11163 = k_string_n("annotation", 10); k_index(_t11162, _t11163, 0, 1274); }); Value _t11164[] = {_t11161}; k_apply(_t11160, _t11164, 1, NULL, NULL, 0, 1274); }); if (_t11159.kind != K_BOOL) k_error(1274, "if condition must be true or false"); (_t11159.i ? k_bound(g_m1_nap_value, "nap_value", 1274) : ({ Value _t11165 = ({ Value _t11166 = k_bound(g_m1_check_annotation_args, "check_annotation_args", 1274); Value _t11167 = v_func_11134; Value _t11168 = v_filled_11156; Value _t11169 = v_line_11139; Value _t11170[] = {_t11167, _t11168, _t11169}; k_apply(_t11166, _t11170, 3, NULL, NULL, 0, 1274); }); k_propagate(_t11165, 1274); })); })); ({ Value _t11171 = ({ Value _t11172 = v_func_11134; Value _t11173 = k_string_n("simple", 6); k_index(_t11172, _t11173, 0, 1275); }); if (_t11171.kind != K_BOOL) k_error(1275, "if condition must be true or false"); (_t11171.i ? ({ Value _t11174 = k_bound(g_m1_apply_simple, "apply_simple", 1275); Value _t11175 = v_func_11134; Value _t11176 = v_filled_11156; Value _t11177 = v_line_11139; Value _t11178[] = {_t11175, _t11176, _t11177}; k_tailcall(_t11174, _t11178, 3, NULL, NULL, 0, 1275); }) : ({ Value _t11179 = k_bound(g_m1_finish_apply, "finish_apply", 1275); Value _t11180 = v_func_11134; Value _t11181 = ({ Value _t11182 = k_bound(g_m1_try_rules, "try_rules", 1275); Value _t11183 = v_func_11134; Value _t11184 = v_filled_11156; Value _t11185 = k_int(0LL); Value _t11186 = v_line_11139; Value _t11187[] = {_t11183, _t11184, _t11185, _t11186}; k_apply(_t11182, _t11187, 4, NULL, NULL, 0, 1275); }); Value _t11188 = v_line_11139; Value _t11189[] = {_t11180, _t11181, _t11188}; k_tailcall(_t11179, _t11189, 3, NULL, NULL, 0, 1275); })); }); });
    }
    _next358: ;
    k_no_match("apply_user", args, 6, 1272);
    return k_nap();
}

static Value fn_m1_finish_apply(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11189 = k_nap();
        Value v_result_11190 = k_nap();
        Value v_line_11191 = k_nap();
        Value _t11193 = args[0];
        v_func_11189 = _t11193;
        Value _t11194 = args[1];
        v_result_11190 = _t11194;
        Value _t11195 = args[2];
        v_line_11191 = _t11195;
        return ({  ({ Value _t11196 = ({ Value _t11197 = ({ Value _t11199 = k_bound(g_m1_is_tagged, "is_tagged", 1278); Value _t11200 = v_result_11190; Value _t11201 = k_string_n("err", 3); Value _t11202[] = {_t11200, _t11201}; k_apply(_t11199, _t11202, 2, NULL, NULL, 0, 1278); }); int _t11198 = k_need_bool(_t11197, "and", 1278); (_t11198 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t11203 = ({ Value _t11205 = k_bound(g_m1_kind_of, "kind_of", 1278); Value _t11206 = ({ Value _t11207 = k_bound(g_m1_tagged_value, "tagged_value", 1278); Value _t11208 = v_result_11190; Value _t11209[] = {_t11208}; k_apply(_t11207, _t11209, 1, NULL, NULL, 0, 1278); }); Value _t11210[] = {_t11206}; k_apply(_t11205, _t11210, 1, NULL, NULL, 0, 1278); }); Value _t11204 = k_string_n("propagate", 9); k_binary(KOP_EQ, _t11203, _t11204, 1278); }), "and", 1278))); }); if (_t11196.kind != K_BOOL) k_error(1278, "if condition must be true or false"); (_t11196.i ? ({ Value _t11211 = k_bound(g_m1_make_tag, "make_tag", 1278); Value _t11212 = k_string_n("ok", 2); Value _t11213 = ({ Value _t11214 = k_bound(g_m1_make_tag, "make_tag", 1278); Value _t11215 = k_string_n("err", 3); Value _t11216 = ({ Value _t11217 = ({ Value _t11219 = k_bound(g_m1_tagged_value, "tagged_value", 1278); Value _t11220 = v_result_11190; Value _t11221[] = {_t11220}; k_apply(_t11219, _t11221, 1, NULL, NULL, 0, 1278); }); Value _t11218 = k_string_n("value", 5); k_index(_t11217, _t11218, 0, 1278); }); Value _t11222[] = {_t11215, _t11216}; k_apply(_t11214, _t11222, 2, NULL, NULL, 0, 1278); }); Value _t11223[] = {_t11212, _t11213}; k_tailcall(_t11211, _t11223, 2, NULL, NULL, 0, 1278); }) : ({ Value _t11224 = ({ Value _t11225 = k_bound(g_m1_is_tagged, "is_tagged", 1278); Value _t11226 = v_result_11190; Value _t11227 = k_string_n("err", 3); Value _t11228[] = {_t11226, _t11227}; k_apply(_t11225, _t11228, 2, NULL, NULL, 0, 1278); }); if (_t11224.kind != K_BOOL) k_error(1278, "if condition must be true or false"); (_t11224.i ? v_result_11190 : ({ Value _t11229 = k_bound(g_m1_finish_apply_ok, "finish_apply_ok", 1278); Value _t11230 = v_func_11189; Value _t11231 = ({ Value _t11232 = k_bound(g_m1_tagged_value, "tagged_value", 1278); Value _t11233 = v_result_11190; Value _t11234[] = {_t11233}; k_apply(_t11232, _t11234, 1, NULL, NULL, 0, 1278); }); Value _t11235 = v_line_11191; Value _t11236[] = {_t11230, _t11231, _t11235}; k_tailcall(_t11229, _t11236, 3, NULL, NULL, 0, 1278); })); })); }); });
    }
    _next359: ;
    k_no_match("finish_apply", args, 3, 1277);
    return k_nap();
}

static Value fn_m1_finish_apply_ok(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11236 = k_nap();
        Value v_result_11237 = k_nap();
        Value v_line_11238 = k_nap();
        Value _t11240 = args[0];
        v_func_11236 = _t11240;
        Value _t11241 = args[1];
        v_result_11237 = _t11241;
        Value _t11242 = args[2];
        v_line_11238 = _t11242;
        return ({  ({ Value _t11243 = ({ Value _t11244 = ({ Value _t11246 = k_bound(g_m1_kind_of, "kind_of", 1281); Value _t11247 = v_result_11237; Value _t11248[] = {_t11247}; k_apply(_t11246, _t11248, 1, NULL, NULL, 0, 1281); }); Value _t11245 = k_string_n("tailcall", 8); k_binary(KOP_EQ, _t11244, _t11245, 1281); }); if (_t11243.kind != K_BOOL) k_error(1281, "if condition must be true or false"); (_t11243.i ? ({ Value _t11249 = k_bound(g_m1_apply_user, "apply_user", 1281); Value _t11250 = ({ Value _t11251 = v_result_11237; Value _t11252 = k_string_n("func", 4); k_index(_t11251, _t11252, 0, 1281); }); Value _t11253 = ({ Value _t11254 = v_result_11237; Value _t11255 = k_string_n("args", 4); k_index(_t11254, _t11255, 0, 1281); }); Value _t11256 = ({ Value _t11257 = v_result_11237; Value _t11258 = k_string_n("kwargs", 6); k_index(_t11257, _t11258, 0, 1281); }); Value _t11259 = ({ Value _t11260 = v_result_11237; Value _t11261 = k_string_n("env", 3); k_index(_t11260, _t11261, 0, 1281); }); Value _t11262 = ({ Value _t11263 = v_result_11237; Value _t11264 = k_string_n("module", 6); k_index(_t11263, _t11264, 0, 1281); }); Value _t11265 = ({ Value _t11266 = v_result_11237; Value _t11267 = k_string_n("line", 4); k_index(_t11266, _t11267, 0, 1281); }); Value _t11268[] = {_t11250, _t11253, _t11256, _t11259, _t11262, _t11265}; k_tailcall(_t11249, _t11268, 6, NULL, NULL, 0, 1281); }) : ({ Value _t11269 = k_bound(g_m1_check_annotation_ret, "check_annotation_ret", 1281); Value _t11270 = v_func_11236; Value _t11271 = v_result_11237; Value _t11272 = v_line_11238; Value _t11273[] = {_t11270, _t11271, _t11272}; k_tailcall(_t11269, _t11273, 3, NULL, NULL, 0, 1281); })); }); });
    }
    _next360: ;
    k_no_match("finish_apply_ok", args, 3, 1280);
    return k_nap();
}

static Value fn_m1_check_annotation_args(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11273 = k_nap();
        Value v_args_11274 = k_nap();
        Value v_line_11275 = k_nap();
        Value _t11277 = args[0];
        v_func_11273 = _t11277;
        Value _t11278 = args[1];
        v_args_11274 = _t11278;
        Value _t11279 = args[2];
        v_line_11275 = _t11279;
        return ({ Value _t11280 = ({ Value _t11281 = v_func_11273; Value _t11282 = k_string_n("annotation", 10); k_index(_t11281, _t11282, 0, 1284); }); Value v_ann_11282 = k_nap(); Value _t11284 = _t11280; v_ann_11282 = _t11284; ({ Value _t11285 = ({ Value _t11286 = k_bound(g_m1_is_nap, "is_nap", 1285); Value _t11287 = v_ann_11282; Value _t11288[] = {_t11287}; k_apply(_t11286, _t11288, 1, NULL, NULL, 0, 1285); }); if (_t11285.kind != K_BOOL) k_error(1285, "if condition must be true or false"); (_t11285.i ? ({ Value _t11289 = k_bound(g_m1_make_tag, "make_tag", 1285); Value _t11290 = k_string_n("ok", 2); Value _t11291 = k_bound(g_m1_nap_value, "nap_value", 1285); Value _t11292[] = {_t11290, _t11291}; k_tailcall(_t11289, _t11292, 2, NULL, NULL, 0, 1285); }) : ({ Value _t11293 = k_bound(g_m1_check_arg_types, "check_arg_types", 1285); Value _t11294 = ({ Value _t11295 = v_ann_11282; Value _t11296 = k_int(1LL); k_index(_t11295, _t11296, 0, 1285); }); Value _t11297 = v_args_11274; Value _t11298 = k_int(0LL); Value _t11299 = ({ Value _t11300 = v_func_11273; Value _t11301 = k_string_n("name", 4); k_index(_t11300, _t11301, 0, 1285); }); Value _t11302 = v_line_11275; Value _t11303[] = {_t11294, _t11297, _t11298, _t11299, _t11302}; k_tailcall(_t11293, _t11303, 5, NULL, NULL, 0, 1285); })); }); });
    }
    _next361: ;
    k_no_match("check_annotation_args", args, 3, 1283);
    return k_nap();
}

static Value fn_m1_check_arg_types(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_types_11303 = k_nap();
        Value v_args_11304 = k_nap();
        Value v_i_11305 = k_nap();
        Value v_name_11306 = k_nap();
        Value v_line_11307 = k_nap();
        Value _t11309 = args[0];
        v_types_11303 = _t11309;
        Value _t11310 = args[1];
        v_args_11304 = _t11310;
        Value _t11311 = args[2];
        v_i_11305 = _t11311;
        Value _t11312 = args[3];
        v_name_11306 = _t11312;
        Value _t11313 = args[4];
        v_line_11307 = _t11313;
        return ({  ({ Value _t11314 = ({ Value _t11315 = v_i_11305; Value _t11316 = ({ Value _t11317 = g_b_m1_len; Value _t11318 = v_types_11303; Value _t11319[] = {_t11318}; k_apply(_t11317, _t11319, 1, NULL, NULL, 0, 1288); }); k_binary(KOP_GE, _t11315, _t11316, 1288); }); if (_t11314.kind != K_BOOL) k_error(1288, "if condition must be true or false"); (_t11314.i ? ({ Value _t11320 = k_bound(g_m1_make_tag, "make_tag", 1288); Value _t11321 = k_string_n("ok", 2); Value _t11322 = k_bound(g_m1_nap_value, "nap_value", 1288); Value _t11323[] = {_t11321, _t11322}; k_tailcall(_t11320, _t11323, 2, NULL, NULL, 0, 1288); }) : ({ Value _t11324 = ({ Value _t11325 = ({ Value _t11327 = ({ Value _t11329 = k_bound(g_m1_kind_of, "kind_of", 1288); Value _t11330 = ({ Value _t11331 = v_args_11304; Value _t11332 = v_i_11305; k_index(_t11331, _t11332, 0, 1288); }); Value _t11333[] = {_t11330}; k_apply(_t11329, _t11333, 1, NULL, NULL, 0, 1288); }); Value _t11328 = ({ Value _t11334 = v_types_11303; Value _t11335 = v_i_11305; k_index(_t11334, _t11335, 0, 1288); }); k_binary(KOP_EQ, _t11327, _t11328, 1288); }); int _t11326 = k_need_bool(_t11325, "or", 1288); (_t11326 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t11336 = ({ Value _t11338 = v_types_11303; Value _t11339 = v_i_11305; k_index(_t11338, _t11339, 0, 1288); }); Value _t11337 = k_string_n("any", 3); k_binary(KOP_EQ, _t11336, _t11337, 1288); }), "or", 1288))); }); if (_t11324.kind != K_BOOL) k_error(1288, "if condition must be true or false"); (_t11324.i ? ({ Value _t11340 = k_bound(g_m1_check_arg_types, "check_arg_types", 1288); Value _t11341 = v_types_11303; Value _t11342 = v_args_11304; Value _t11343 = ({ Value _t11344 = v_i_11305; Value _t11345 = k_int(1LL); k_binary(KOP_ADD, _t11344, _t11345, 1288); }); Value _t11346 = v_name_11306; Value _t11347 = v_line_11307; Value _t11348[] = {_t11341, _t11342, _t11343, _t11346, _t11347}; k_tailcall(_t11340, _t11348, 5, NULL, NULL, 0, 1288); }) : ({ Value _t11349 = k_bound(g_m1_make_tag, "make_tag", 1288); Value _t11350 = k_string_n("err", 3); Value _t11351 = ({ Value _t11352 = ({ Value _t11354 = ({ Value _t11356 = ({ Value _t11358 = ({ Value _t11360 = ({ Value _t11362 = ({ Value _t11364 = k_string_n("type mismatch for ", 18); Value _t11365 = v_name_11306; k_binary(KOP_CONCAT, _t11364, _t11365, 1288); }); Value _t11363 = k_string_n(": expected ", 11); k_binary(KOP_CONCAT, _t11362, _t11363, 1288); }); Value _t11361 = ({ Value _t11366 = v_types_11303; Value _t11367 = v_i_11305; k_index(_t11366, _t11367, 0, 1288); }); k_binary(KOP_CONCAT, _t11360, _t11361, 1288); }); Value _t11359 = k_string_n(", got ", 6); k_binary(KOP_CONCAT, _t11358, _t11359, 1288); }); Value _t11357 = ({ Value _t11368 = k_bound(g_m1_kind_of, "kind_of", 1288); Value _t11369 = ({ Value _t11370 = v_args_11304; Value _t11371 = v_i_11305; k_index(_t11370, _t11371, 0, 1288); }); Value _t11372[] = {_t11369}; k_apply(_t11368, _t11372, 1, NULL, NULL, 0, 1288); }); k_binary(KOP_CONCAT, _t11356, _t11357, 1288); }); Value _t11355 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t11354, _t11355, 1288); }); Value _t11353 = ({ Value _t11373 = g_b_m1_text; Value _t11374 = v_line_11307; Value _t11375[] = {_t11374}; k_apply(_t11373, _t11375, 1, NULL, NULL, 0, 1288); }); k_binary(KOP_CONCAT, _t11352, _t11353, 1288); }); Value _t11376[] = {_t11350, _t11351}; k_tailcall(_t11349, _t11376, 2, NULL, NULL, 0, 1288); })); })); }); });
    }
    _next362: ;
    k_no_match("check_arg_types", args, 5, 1287);
    return k_nap();
}

static Value fn_m1_check_annotation_ret(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11376 = k_nap();
        Value v_result_11377 = k_nap();
        Value v_line_11378 = k_nap();
        Value _t11380 = args[0];
        v_func_11376 = _t11380;
        Value _t11381 = args[1];
        v_result_11377 = _t11381;
        Value _t11382 = args[2];
        v_line_11378 = _t11382;
        return ({ Value _t11383 = ({ Value _t11384 = v_func_11376; Value _t11385 = k_string_n("annotation", 10); k_index(_t11384, _t11385, 0, 1291); }); Value v_ann_11385 = k_nap(); Value _t11387 = _t11383; v_ann_11385 = _t11387; ({ Value _t11388 = ({ Value _t11389 = ({ Value _t11391 = ({ Value _t11393 = k_bound(g_m1_is_nap, "is_nap", 1292); Value _t11394 = v_ann_11385; Value _t11395[] = {_t11394}; k_apply(_t11393, _t11395, 1, NULL, NULL, 0, 1292); }); int _t11392 = k_need_bool(_t11391, "or", 1292); (_t11392 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t11396 = ({ Value _t11398 = v_ann_11385; Value _t11399 = k_int(2LL); k_index(_t11398, _t11399, 0, 1292); }); Value _t11397 = k_string_n("any", 3); k_binary(KOP_EQ, _t11396, _t11397, 1292); }), "or", 1292))); }); int _t11390 = k_need_bool(_t11389, "or", 1292); (_t11390 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t11400 = ({ Value _t11402 = k_bound(g_m1_kind_of, "kind_of", 1292); Value _t11403 = v_result_11377; Value _t11404[] = {_t11403}; k_apply(_t11402, _t11404, 1, NULL, NULL, 0, 1292); }); Value _t11401 = ({ Value _t11405 = v_ann_11385; Value _t11406 = k_int(2LL); k_index(_t11405, _t11406, 0, 1292); }); k_binary(KOP_EQ, _t11400, _t11401, 1292); }), "or", 1292))); }); if (_t11388.kind != K_BOOL) k_error(1292, "if condition must be true or false"); (_t11388.i ? ({ Value _t11407 = k_bound(g_m1_make_tag, "make_tag", 1292); Value _t11408 = k_string_n("ok", 2); Value _t11409 = v_result_11377; Value _t11410[] = {_t11408, _t11409}; k_tailcall(_t11407, _t11410, 2, NULL, NULL, 0, 1292); }) : ({ Value _t11411 = k_bound(g_m1_make_tag, "make_tag", 1292); Value _t11412 = k_string_n("err", 3); Value _t11413 = ({ Value _t11414 = ({ Value _t11416 = ({ Value _t11418 = ({ Value _t11420 = ({ Value _t11422 = ({ Value _t11424 = ({ Value _t11426 = k_string_n("type mismatch for ", 18); Value _t11427 = ({ Value _t11428 = v_func_11376; Value _t11429 = k_string_n("name", 4); k_index(_t11428, _t11429, 0, 1292); }); k_binary(KOP_CONCAT, _t11426, _t11427, 1292); }); Value _t11425 = k_string_n(": expected ", 11); k_binary(KOP_CONCAT, _t11424, _t11425, 1292); }); Value _t11423 = ({ Value _t11430 = v_ann_11385; Value _t11431 = k_int(2LL); k_index(_t11430, _t11431, 0, 1292); }); k_binary(KOP_CONCAT, _t11422, _t11423, 1292); }); Value _t11421 = k_string_n(", got ", 6); k_binary(KOP_CONCAT, _t11420, _t11421, 1292); }); Value _t11419 = ({ Value _t11432 = k_bound(g_m1_kind_of, "kind_of", 1292); Value _t11433 = v_result_11377; Value _t11434[] = {_t11433}; k_apply(_t11432, _t11434, 1, NULL, NULL, 0, 1292); }); k_binary(KOP_CONCAT, _t11418, _t11419, 1292); }); Value _t11417 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t11416, _t11417, 1292); }); Value _t11415 = ({ Value _t11435 = g_b_m1_text; Value _t11436 = v_line_11378; Value _t11437[] = {_t11436}; k_apply(_t11435, _t11437, 1, NULL, NULL, 0, 1292); }); k_binary(KOP_CONCAT, _t11414, _t11415, 1292); }); Value _t11438[] = {_t11412, _t11413}; k_tailcall(_t11411, _t11438, 2, NULL, NULL, 0, 1292); })); }); });
    }
    _next363: ;
    k_no_match("check_annotation_ret", args, 3, 1290);
    return k_nap();
}

static Value fn_m1_fill_args(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11438 = k_nap();
        Value v_args_11439 = k_nap();
        Value v_kwargs_11440 = k_nap();
        Value v_env_11441 = k_nap();
        Value v_module_11442 = k_nap();
        Value v_line_11443 = k_nap();
        Value _t11445 = args[0];
        v_func_11438 = _t11445;
        Value _t11446 = args[1];
        v_args_11439 = _t11446;
        Value _t11447 = args[2];
        v_kwargs_11440 = _t11447;
        Value _t11448 = args[3];
        v_env_11441 = _t11448;
        Value _t11449 = args[4];
        v_module_11442 = _t11449;
        Value _t11450 = args[5];
        v_line_11443 = _t11450;
        return ({ Value _t11451 = ({ Value _t11452 = v_func_11438; Value _t11453 = k_string_n("arity", 5); k_index(_t11452, _t11453, 0, 1295); }); Value v_arity_11453 = k_nap(); Value _t11455 = _t11451; v_arity_11453 = _t11455; ({ Value _t11456 = ({ Value _t11457 = ({ Value _t11459 = ({ Value _t11461 = g_b_m1_len; Value _t11462 = v_args_11439; Value _t11463[] = {_t11462}; k_apply(_t11461, _t11463, 1, NULL, NULL, 0, 1296); }); Value _t11460 = v_arity_11453; k_binary(KOP_EQ, _t11459, _t11460, 1296); }); int _t11458 = k_need_bool(_t11457, "and", 1296); (_t11458 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t11464 = ({ Value _t11466 = g_b_m1_keys; Value _t11467 = v_kwargs_11440; Value _t11468[] = {_t11467}; k_apply(_t11466, _t11468, 1, NULL, NULL, 0, 1296); }); Value _t11465 = ({ Value _t11469[] = {k_nap()}; k_list_from(_t11469, 0); }); k_binary(KOP_EQ, _t11464, _t11465, 1296); }), "and", 1296))); }); if (_t11456.kind != K_BOOL) k_error(1296, "if condition must be true or false"); (_t11456.i ? ({ Value _t11470 = k_bound(g_m1_make_tag, "make_tag", 1296); Value _t11471 = k_string_n("ok", 2); Value _t11472 = v_args_11439; Value _t11473[] = {_t11471, _t11472}; k_tailcall(_t11470, _t11473, 2, NULL, NULL, 0, 1296); }) : ({ Value _t11474 = ({ Value _t11475 = ({ Value _t11477 = g_b_m1_len; Value _t11478 = v_args_11439; Value _t11479[] = {_t11478}; k_apply(_t11477, _t11479, 1, NULL, NULL, 0, 1296); }); Value _t11476 = v_arity_11453; k_binary(KOP_GT, _t11475, _t11476, 1296); }); if (_t11474.kind != K_BOOL) k_error(1296, "if condition must be true or false"); (_t11474.i ? ({ Value _t11480 = k_bound(g_m1_make_tag, "make_tag", 1296); Value _t11481 = k_string_n("err", 3); Value _t11482 = ({ Value _t11483 = ({ Value _t11485 = ({ Value _t11487 = ({ Value _t11489 = ({ Value _t11491 = ({ Value _t11493 = ({ Value _t11495 = v_func_11438; Value _t11496 = k_string_n("name", 4); k_index(_t11495, _t11496, 0, 1296); }); Value _t11494 = k_string_n(" takes ", 7); k_binary(KOP_CONCAT, _t11493, _t11494, 1296); }); Value _t11492 = ({ Value _t11497 = g_b_m1_text; Value _t11498 = v_arity_11453; Value _t11499[] = {_t11498}; k_apply(_t11497, _t11499, 1, NULL, NULL, 0, 1296); }); k_binary(KOP_CONCAT, _t11491, _t11492, 1296); }); Value _t11490 = k_string_n(" arguments, got ", 16); k_binary(KOP_CONCAT, _t11489, _t11490, 1296); }); Value _t11488 = ({ Value _t11500 = g_b_m1_text; Value _t11501 = g_b_m1_len; Value _t11502 = v_args_11439; Value _t11503[] = {_t11501, _t11502}; k_apply(_t11500, _t11503, 2, NULL, NULL, 0, 1296); }); k_binary(KOP_CONCAT, _t11487, _t11488, 1296); }); Value _t11486 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t11485, _t11486, 1296); }); Value _t11484 = ({ Value _t11504 = g_b_m1_text; Value _t11505 = v_line_11443; Value _t11506[] = {_t11505}; k_apply(_t11504, _t11506, 1, NULL, NULL, 0, 1296); }); k_binary(KOP_CONCAT, _t11483, _t11484, 1296); }); Value _t11507[] = {_t11481, _t11482}; k_tailcall(_t11480, _t11507, 2, NULL, NULL, 0, 1296); }) : ({ Value _t11508 = k_bound(g_m1_fill_slots, "fill_slots", 1296); Value _t11509 = v_func_11438; Value _t11510 = v_args_11439; Value _t11511 = v_kwargs_11440; Value _t11512 = v_env_11441; Value _t11513 = v_module_11442; Value _t11514 = v_line_11443; Value _t11515 = ({ Value _t11516 = k_bound(g_m1_make_slots, "make_slots", 1296); Value _t11517 = v_arity_11453; Value _t11518[] = {_t11517}; k_apply(_t11516, _t11518, 1, NULL, NULL, 0, 1296); }); Value _t11519 = ({ Value _t11520 = k_bound(g_m1_make_filled, "make_filled", 1296); Value _t11521 = v_arity_11453; Value _t11522[] = {_t11521}; k_apply(_t11520, _t11522, 1, NULL, NULL, 0, 1296); }); Value _t11523[] = {_t11509, _t11510, _t11511, _t11512, _t11513, _t11514, _t11515, _t11519}; k_tailcall(_t11508, _t11523, 8, NULL, NULL, 0, 1296); })); })); }); });
    }
    _next364: ;
    k_no_match("fill_args", args, 6, 1294);
    return k_nap();
}

static Value fn_m1_make_slots(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_arity_11523 = k_nap();
        Value _t11525 = args[0];
        v_arity_11523 = _t11525;
        return ({ Value _t11526 = ({ Value _t11527[] = {k_nap()}; k_list_from(_t11527, 0); }); Value v_acc_11527 = k_nap(); Value _t11529 = _t11526; v_acc_11527 = _t11529; (void)(({ Value _t11530 = k_bound(g_m1_fill_list, "fill_list", 1300); Value _t11531 = v_acc_11527; Value _t11532 = v_arity_11523; Value _t11533 = k_bound(g_m1_nap_value, "nap_value", 1300); Value _t11534[] = {_t11531, _t11532, _t11533}; k_apply(_t11530, _t11534, 3, NULL, NULL, 0, 1300); })); v_acc_11527; });
    }
    _next365: ;
    k_no_match("make_slots", args, 1, 1298);
    return k_nap();
}

static Value fn_m1_make_filled(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_arity_11534 = k_nap();
        Value _t11536 = args[0];
        v_arity_11534 = _t11536;
        return ({ Value _t11537 = ({ Value _t11538[] = {k_nap()}; k_list_from(_t11538, 0); }); Value v_acc_11538 = k_nap(); Value _t11540 = _t11537; v_acc_11538 = _t11540; (void)(({ Value _t11541 = k_bound(g_m1_fill_list, "fill_list", 1305); Value _t11542 = v_acc_11538; Value _t11543 = v_arity_11534; Value _t11544 = k_bool(0); Value _t11545[] = {_t11542, _t11543, _t11544}; k_apply(_t11541, _t11545, 3, NULL, NULL, 0, 1305); })); v_acc_11538; });
    }
    _next366: ;
    k_no_match("make_filled", args, 1, 1303);
    return k_nap();
}

static Value fn_m1_fill_list(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_acc_11545 = k_nap();
        Value v_n_11546 = k_nap();
        Value v_value_11547 = k_nap();
        Value _t11549 = args[0];
        v_acc_11545 = _t11549;
        Value _t11550 = args[1];
        v_n_11546 = _t11550;
        Value _t11551 = args[2];
        v_value_11547 = _t11551;
        return ({  ({ Value _t11552 = ({ Value _t11553 = ({ Value _t11555 = g_b_m1_len; Value _t11556 = v_acc_11545; Value _t11557[] = {_t11556}; k_apply(_t11555, _t11557, 1, NULL, NULL, 0, 1309); }); Value _t11554 = v_n_11546; k_binary(KOP_GE, _t11553, _t11554, 1309); }); if (_t11552.kind != K_BOOL) k_error(1309, "if condition must be true or false"); (_t11552.i ? v_acc_11545 : ({ Value _t11558 = k_bound(g_m1_push_fill, "push_fill", 1309); Value _t11559 = v_acc_11545; Value _t11560 = v_n_11546; Value _t11561 = v_value_11547; Value _t11562[] = {_t11559, _t11560, _t11561}; k_tailcall(_t11558, _t11562, 3, NULL, NULL, 0, 1309); })); }); });
    }
    _next367: ;
    k_no_match("fill_list", args, 3, 1308);
    return k_nap();
}

static Value fn_m1_push_fill(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_acc_11562 = k_nap();
        Value v_n_11563 = k_nap();
        Value v_value_11564 = k_nap();
        Value _t11566 = args[0];
        v_acc_11562 = _t11566;
        Value _t11567 = args[1];
        v_n_11563 = _t11567;
        Value _t11568 = args[2];
        v_value_11564 = _t11568;
        return ({ (void)(({ Value _t11569 = g_b_m1_push; Value _t11570 = v_acc_11562; Value _t11571 = v_value_11564; Value _t11572[] = {_t11570, _t11571}; k_apply(_t11569, _t11572, 2, NULL, NULL, 0, 1312); })); ({ Value _t11573 = k_bound(g_m1_fill_list, "fill_list", 1313); Value _t11574 = v_acc_11562; Value _t11575 = v_n_11563; Value _t11576 = v_value_11564; Value _t11577[] = {_t11574, _t11575, _t11576}; k_tailcall(_t11573, _t11577, 3, NULL, NULL, 0, 1313); }); });
    }
    _next368: ;
    k_no_match("push_fill", args, 3, 1311);
    return k_nap();
}

static Value fn_lambda_29(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_f_11620 = k_nap();
        Value _t11622 = args[0];
        v_f_11620 = _t11622;
        return v_f_11620;
    }
    _next370: ;
    k_no_match("<lambda>", args, 1, 1319);
    return k_nap();
}

static Value fn_m1_fill_slots(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11577 = k_nap();
        Value v_args_11578 = k_nap();
        Value v_kwargs_11579 = k_nap();
        Value v_env_11580 = k_nap();
        Value v_module_11581 = k_nap();
        Value v_line_11582 = k_nap();
        Value v_slots_11583 = k_nap();
        Value v_filled_11584 = k_nap();
        Value _t11586 = args[0];
        v_func_11577 = _t11586;
        Value _t11587 = args[1];
        v_args_11578 = _t11587;
        Value _t11588 = args[2];
        v_kwargs_11579 = _t11588;
        Value _t11589 = args[3];
        v_env_11580 = _t11589;
        Value _t11590 = args[4];
        v_module_11581 = _t11590;
        Value _t11591 = args[5];
        v_line_11582 = _t11591;
        Value _t11592 = args[6];
        v_slots_11583 = _t11592;
        Value _t11593 = args[7];
        v_filled_11584 = _t11593;
        return ({ (void)(({ Value _t11594 = k_bound(g_m1_place_positional, "place_positional", 1316); Value _t11595 = v_args_11578; Value _t11596 = v_slots_11583; Value _t11597 = v_filled_11584; Value _t11598 = k_int(0LL); Value _t11599[] = {_t11595, _t11596, _t11597, _t11598}; k_apply(_t11594, _t11599, 4, NULL, NULL, 0, 1316); })); (void)(({ Value _t11600 = ({ Value _t11601 = k_bound(g_m1_place_kwargs, "place_kwargs", 1317); Value _t11602 = v_func_11577; Value _t11603 = v_kwargs_11579; Value _t11604 = v_slots_11583; Value _t11605 = v_filled_11584; Value _t11606 = v_line_11582; Value _t11607[] = {_t11602, _t11603, _t11604, _t11605, _t11606}; k_apply(_t11601, _t11607, 5, NULL, NULL, 0, 1317); }); k_propagate(_t11600, 1317); })); (void)(({ Value _t11608 = ({ Value _t11609 = k_bound(g_m1_fill_defaults, "fill_defaults", 1318); Value _t11610 = v_func_11577; Value _t11611 = v_slots_11583; Value _t11612 = v_filled_11584; Value _t11613 = v_env_11580; Value _t11614 = v_module_11581; Value _t11615 = v_line_11582; Value _t11616 = k_int(0LL); Value _t11617[] = {_t11610, _t11611, _t11612, _t11613, _t11614, _t11615, _t11616}; k_apply(_t11609, _t11617, 7, NULL, NULL, 0, 1318); }); k_propagate(_t11608, 1318); })); ({ Value _t11618 = ({ Value _t11619 = k_bound(g_m0_all, "all", 1319); Value _t11620 = k_make_func(fn_lambda_29, k_capture(0), 0, "<lambda>", 1, fn_lambda_29_params, NULL, NULL, NULL, 0, NULL, 0); Value _t11623 = v_filled_11584; Value _t11624[] = {_t11620, _t11623}; k_apply(_t11619, _t11624, 2, NULL, NULL, 0, 1319); }); if (_t11618.kind != K_BOOL) k_error(1319, "if condition must be true or false"); (_t11618.i ? ({ Value _t11625 = k_bound(g_m1_make_tag, "make_tag", 1319); Value _t11626 = k_string_n("ok", 2); Value _t11627 = v_slots_11583; Value _t11628[] = {_t11626, _t11627}; k_tailcall(_t11625, _t11628, 2, NULL, NULL, 0, 1319); }) : ({ Value _t11629 = k_bound(g_m1_missing_arg, "missing_arg", 1319); Value _t11630 = v_func_11577; Value _t11631 = v_filled_11584; Value _t11632 = k_int(0LL); Value _t11633 = v_line_11582; Value _t11634[] = {_t11630, _t11631, _t11632, _t11633}; k_tailcall(_t11629, _t11634, 4, NULL, NULL, 0, 1319); })); }); });
    }
    _next369: ;
    k_no_match("fill_slots", args, 8, 1315);
    return k_nap();
}

static Value fn_m1_place_positional(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_args_11634 = k_nap();
        Value v_slots_11635 = k_nap();
        Value v_filled_11636 = k_nap();
        Value v_i_11637 = k_nap();
        Value _t11639 = args[0];
        v_args_11634 = _t11639;
        Value _t11640 = args[1];
        v_slots_11635 = _t11640;
        Value _t11641 = args[2];
        v_filled_11636 = _t11641;
        Value _t11642 = args[3];
        v_i_11637 = _t11642;
        return ({  ({ Value _t11643 = ({ Value _t11644 = v_i_11637; Value _t11645 = ({ Value _t11646 = g_b_m1_len; Value _t11647 = v_args_11634; Value _t11648[] = {_t11647}; k_apply(_t11646, _t11648, 1, NULL, NULL, 0, 1322); }); k_binary(KOP_GE, _t11644, _t11645, 1322); }); if (_t11643.kind != K_BOOL) k_error(1322, "if condition must be true or false"); (_t11643.i ? k_bound(g_m1_nap_value, "nap_value", 1322) : ({ Value _t11649 = k_bound(g_m1_place_one, "place_one", 1322); Value _t11650 = v_args_11634; Value _t11651 = v_slots_11635; Value _t11652 = v_filled_11636; Value _t11653 = v_i_11637; Value _t11654[] = {_t11650, _t11651, _t11652, _t11653}; k_tailcall(_t11649, _t11654, 4, NULL, NULL, 0, 1322); })); }); });
    }
    _next371: ;
    k_no_match("place_positional", args, 4, 1321);
    return k_nap();
}

static Value fn_m1_place_one(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_args_11654 = k_nap();
        Value v_slots_11655 = k_nap();
        Value v_filled_11656 = k_nap();
        Value v_i_11657 = k_nap();
        Value _t11659 = args[0];
        v_args_11654 = _t11659;
        Value _t11660 = args[1];
        v_slots_11655 = _t11660;
        Value _t11661 = args[2];
        v_filled_11656 = _t11661;
        Value _t11662 = args[3];
        v_i_11657 = _t11662;
        return ({ Value _t11663 = v_slots_11655; Value _t11664 = v_i_11657; Value _t11665 = ({ Value _t11666 = v_args_11654; Value _t11667 = v_i_11657; k_index(_t11666, _t11667, 0, 1325); }); k_mutate(_t11663, _t11664, _t11665, 1325); Value _t11668 = v_filled_11656; Value _t11669 = v_i_11657; Value _t11670 = k_bool(1); k_mutate(_t11668, _t11669, _t11670, 1326); ({ Value _t11671 = k_bound(g_m1_place_positional, "place_positional", 1327); Value _t11672 = v_args_11654; Value _t11673 = v_slots_11655; Value _t11674 = v_filled_11656; Value _t11675 = ({ Value _t11676 = v_i_11657; Value _t11677 = k_int(1LL); k_binary(KOP_ADD, _t11676, _t11677, 1327); }); Value _t11678[] = {_t11672, _t11673, _t11674, _t11675}; k_tailcall(_t11671, _t11678, 4, NULL, NULL, 0, 1327); }); });
    }
    _next372: ;
    k_no_match("place_one", args, 4, 1324);
    return k_nap();
}

static Value fn_m1_place_kwargs(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11678 = k_nap();
        Value v_kwargs_11679 = k_nap();
        Value v_slots_11680 = k_nap();
        Value v_filled_11681 = k_nap();
        Value v_line_11682 = k_nap();
        Value _t11684 = args[0];
        v_func_11678 = _t11684;
        Value _t11685 = args[1];
        v_kwargs_11679 = _t11685;
        Value _t11686 = args[2];
        v_slots_11680 = _t11686;
        Value _t11687 = args[3];
        v_filled_11681 = _t11687;
        Value _t11688 = args[4];
        v_line_11682 = _t11688;
        return ({  ({ Value _t11689 = k_bound(g_m1_place_kwargs_loop, "place_kwargs_loop", 1330); Value _t11690 = v_func_11678; Value _t11691 = ({ Value _t11692 = g_b_m1_keys; Value _t11693 = v_kwargs_11679; Value _t11694[] = {_t11693}; k_apply(_t11692, _t11694, 1, NULL, NULL, 0, 1330); }); Value _t11695 = v_kwargs_11679; Value _t11696 = v_slots_11680; Value _t11697 = v_filled_11681; Value _t11698 = v_line_11682; Value _t11699 = k_int(0LL); Value _t11700[] = {_t11690, _t11691, _t11695, _t11696, _t11697, _t11698, _t11699}; k_tailcall(_t11689, _t11700, 7, NULL, NULL, 0, 1330); }); });
    }
    _next373: ;
    k_no_match("place_kwargs", args, 5, 1329);
    return k_nap();
}

static Value fn_m1_place_kwargs_loop(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11700 = k_nap();
        Value v_names_11701 = k_nap();
        Value v_kwargs_11702 = k_nap();
        Value v_slots_11703 = k_nap();
        Value v_filled_11704 = k_nap();
        Value v_line_11705 = k_nap();
        Value v_i_11706 = k_nap();
        Value _t11708 = args[0];
        v_func_11700 = _t11708;
        Value _t11709 = args[1];
        v_names_11701 = _t11709;
        Value _t11710 = args[2];
        v_kwargs_11702 = _t11710;
        Value _t11711 = args[3];
        v_slots_11703 = _t11711;
        Value _t11712 = args[4];
        v_filled_11704 = _t11712;
        Value _t11713 = args[5];
        v_line_11705 = _t11713;
        Value _t11714 = args[6];
        v_i_11706 = _t11714;
        return ({  ({ Value _t11715 = ({ Value _t11716 = v_i_11706; Value _t11717 = ({ Value _t11718 = g_b_m1_len; Value _t11719 = v_names_11701; Value _t11720[] = {_t11719}; k_apply(_t11718, _t11720, 1, NULL, NULL, 0, 1333); }); k_binary(KOP_GE, _t11716, _t11717, 1333); }); if (_t11715.kind != K_BOOL) k_error(1333, "if condition must be true or false"); (_t11715.i ? ({ Value _t11721 = k_bound(g_m1_make_tag, "make_tag", 1333); Value _t11722 = k_string_n("ok", 2); Value _t11723 = k_bound(g_m1_nap_value, "nap_value", 1333); Value _t11724[] = {_t11722, _t11723}; k_tailcall(_t11721, _t11724, 2, NULL, NULL, 0, 1333); }) : ({ Value _t11725 = k_bound(g_m1_place_kwarg, "place_kwarg", 1333); Value _t11726 = v_func_11700; Value _t11727 = v_names_11701; Value _t11728 = v_kwargs_11702; Value _t11729 = v_slots_11703; Value _t11730 = v_filled_11704; Value _t11731 = v_line_11705; Value _t11732 = v_i_11706; Value _t11733[] = {_t11726, _t11727, _t11728, _t11729, _t11730, _t11731, _t11732}; k_tailcall(_t11725, _t11733, 7, NULL, NULL, 0, 1333); })); }); });
    }
    _next374: ;
    k_no_match("place_kwargs_loop", args, 7, 1332);
    return k_nap();
}

static Value fn_m1_place_kwarg(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11733 = k_nap();
        Value v_names_11734 = k_nap();
        Value v_kwargs_11735 = k_nap();
        Value v_slots_11736 = k_nap();
        Value v_filled_11737 = k_nap();
        Value v_line_11738 = k_nap();
        Value v_i_11739 = k_nap();
        Value _t11741 = args[0];
        v_func_11733 = _t11741;
        Value _t11742 = args[1];
        v_names_11734 = _t11742;
        Value _t11743 = args[2];
        v_kwargs_11735 = _t11743;
        Value _t11744 = args[3];
        v_slots_11736 = _t11744;
        Value _t11745 = args[4];
        v_filled_11737 = _t11745;
        Value _t11746 = args[5];
        v_line_11738 = _t11746;
        Value _t11747 = args[6];
        v_i_11739 = _t11747;
        return ({ Value _t11748 = ({ Value _t11749 = k_bound(g_m1_index_of, "index_of", 1336); Value _t11750 = ({ Value _t11751 = v_func_11733; Value _t11752 = k_string_n("param_names", 11); k_index(_t11751, _t11752, 0, 1336); }); Value _t11753 = ({ Value _t11754 = v_names_11734; Value _t11755 = v_i_11739; k_index(_t11754, _t11755, 0, 1336); }); Value _t11756 = k_int(0LL); Value _t11757[] = {_t11750, _t11753, _t11756}; k_apply(_t11749, _t11757, 3, NULL, NULL, 0, 1336); }); Value v_idx_11757 = k_nap(); Value _t11759 = _t11748; v_idx_11757 = _t11759; ({ Value _t11760 = ({ Value _t11761 = v_idx_11757; Value _t11762 = k_int(0LL); k_binary(KOP_LT, _t11761, _t11762, 1337); }); if (_t11760.kind != K_BOOL) k_error(1337, "if condition must be true or false"); (_t11760.i ? ({ Value _t11763 = k_bound(g_m1_make_tag, "make_tag", 1337); Value _t11764 = k_string_n("err", 3); Value _t11765 = ({ Value _t11766 = ({ Value _t11768 = ({ Value _t11770 = v_func_11733; Value _t11771 = k_string_n("name", 4); k_index(_t11770, _t11771, 0, 1337); }); Value _t11769 = k_string_n(" has no parameter named ", 24); k_binary(KOP_CONCAT, _t11768, _t11769, 1337); }); Value _t11767 = ({ Value _t11772 = v_names_11734; Value _t11773 = v_i_11739; k_index(_t11772, _t11773, 0, 1337); }); k_binary(KOP_CONCAT, _t11766, _t11767, 1337); }); Value _t11774[] = {_t11764, _t11765}; k_tailcall(_t11763, _t11774, 2, NULL, NULL, 0, 1337); }) : ({ Value _t11775 = ({ Value _t11776 = v_filled_11737; Value _t11777 = v_idx_11757; k_index(_t11776, _t11777, 0, 1337); }); if (_t11775.kind != K_BOOL) k_error(1337, "if condition must be true or false"); (_t11775.i ? ({ Value _t11778 = k_bound(g_m1_make_tag, "make_tag", 1337); Value _t11779 = k_string_n("err", 3); Value _t11780 = ({ Value _t11781 = ({ Value _t11783 = ({ Value _t11785 = ({ Value _t11787 = v_func_11733; Value _t11788 = k_string_n("name", 4); k_index(_t11787, _t11788, 0, 1337); }); Value _t11786 = k_string_n(" got ", 5); k_binary(KOP_CONCAT, _t11785, _t11786, 1337); }); Value _t11784 = ({ Value _t11789 = v_names_11734; Value _t11790 = v_i_11739; k_index(_t11789, _t11790, 0, 1337); }); k_binary(KOP_CONCAT, _t11783, _t11784, 1337); }); Value _t11782 = k_string_n(" twice", 6); k_binary(KOP_CONCAT, _t11781, _t11782, 1337); }); Value _t11791[] = {_t11779, _t11780}; k_tailcall(_t11778, _t11791, 2, NULL, NULL, 0, 1337); }) : ({ Value _t11792 = k_bound(g_m1_store_kwarg, "store_kwarg", 1337); Value _t11793 = v_func_11733; Value _t11794 = v_names_11734; Value _t11795 = v_kwargs_11735; Value _t11796 = v_slots_11736; Value _t11797 = v_filled_11737; Value _t11798 = v_line_11738; Value _t11799 = v_i_11739; Value _t11800 = v_idx_11757; Value _t11801[] = {_t11793, _t11794, _t11795, _t11796, _t11797, _t11798, _t11799, _t11800}; k_tailcall(_t11792, _t11801, 8, NULL, NULL, 0, 1337); })); })); }); });
    }
    _next375: ;
    k_no_match("place_kwarg", args, 7, 1335);
    return k_nap();
}

static Value fn_m1_store_kwarg(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11801 = k_nap();
        Value v_names_11802 = k_nap();
        Value v_kwargs_11803 = k_nap();
        Value v_slots_11804 = k_nap();
        Value v_filled_11805 = k_nap();
        Value v_line_11806 = k_nap();
        Value v_i_11807 = k_nap();
        Value v_idx_11808 = k_nap();
        Value _t11810 = args[0];
        v_func_11801 = _t11810;
        Value _t11811 = args[1];
        v_names_11802 = _t11811;
        Value _t11812 = args[2];
        v_kwargs_11803 = _t11812;
        Value _t11813 = args[3];
        v_slots_11804 = _t11813;
        Value _t11814 = args[4];
        v_filled_11805 = _t11814;
        Value _t11815 = args[5];
        v_line_11806 = _t11815;
        Value _t11816 = args[6];
        v_i_11807 = _t11816;
        Value _t11817 = args[7];
        v_idx_11808 = _t11817;
        return ({ Value _t11818 = v_slots_11804; Value _t11819 = v_idx_11808; Value _t11820 = ({ Value _t11821 = v_kwargs_11803; Value _t11822 = ({ Value _t11823 = v_names_11802; Value _t11824 = v_i_11807; k_index(_t11823, _t11824, 0, 1340); }); k_index(_t11821, _t11822, 0, 1340); }); k_mutate(_t11818, _t11819, _t11820, 1340); Value _t11825 = v_filled_11805; Value _t11826 = v_idx_11808; Value _t11827 = k_bool(1); k_mutate(_t11825, _t11826, _t11827, 1341); ({ Value _t11828 = k_bound(g_m1_place_kwargs_loop, "place_kwargs_loop", 1342); Value _t11829 = v_func_11801; Value _t11830 = v_names_11802; Value _t11831 = v_kwargs_11803; Value _t11832 = v_slots_11804; Value _t11833 = v_filled_11805; Value _t11834 = v_line_11806; Value _t11835 = ({ Value _t11836 = v_i_11807; Value _t11837 = k_int(1LL); k_binary(KOP_ADD, _t11836, _t11837, 1342); }); Value _t11838[] = {_t11829, _t11830, _t11831, _t11832, _t11833, _t11834, _t11835}; k_tailcall(_t11828, _t11838, 7, NULL, NULL, 0, 1342); }); });
    }
    _next376: ;
    k_no_match("store_kwarg", args, 8, 1339);
    return k_nap();
}

static Value fn_m1_index_of(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_xs_11838 = k_nap();
        Value v_value_11839 = k_nap();
        Value v_i_11840 = k_nap();
        Value _t11842 = args[0];
        v_xs_11838 = _t11842;
        Value _t11843 = args[1];
        v_value_11839 = _t11843;
        Value _t11844 = args[2];
        v_i_11840 = _t11844;
        return ({  ({ Value _t11845 = ({ Value _t11846 = v_i_11840; Value _t11847 = ({ Value _t11848 = g_b_m1_len; Value _t11849 = v_xs_11838; Value _t11850[] = {_t11849}; k_apply(_t11848, _t11850, 1, NULL, NULL, 0, 1345); }); k_binary(KOP_GE, _t11846, _t11847, 1345); }); if (_t11845.kind != K_BOOL) k_error(1345, "if condition must be true or false"); (_t11845.i ? ({ Value _t11851 = k_int(0LL); Value _t11852 = k_int(1LL); k_binary(KOP_SUB, _t11851, _t11852, 1345); }) : ({ Value _t11853 = ({ Value _t11854 = ({ Value _t11856 = v_xs_11838; Value _t11857 = v_i_11840; k_index(_t11856, _t11857, 0, 1345); }); Value _t11855 = v_value_11839; k_binary(KOP_EQ, _t11854, _t11855, 1345); }); if (_t11853.kind != K_BOOL) k_error(1345, "if condition must be true or false"); (_t11853.i ? v_i_11840 : ({ Value _t11858 = k_bound(g_m1_index_of, "index_of", 1345); Value _t11859 = v_xs_11838; Value _t11860 = v_value_11839; Value _t11861 = ({ Value _t11862 = v_i_11840; Value _t11863 = k_int(1LL); k_binary(KOP_ADD, _t11862, _t11863, 1345); }); Value _t11864[] = {_t11859, _t11860, _t11861}; k_tailcall(_t11858, _t11864, 3, NULL, NULL, 0, 1345); })); })); }); });
    }
    _next377: ;
    k_no_match("index_of", args, 3, 1344);
    return k_nap();
}

static Value fn_m1_fill_defaults(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11864 = k_nap();
        Value v_slots_11865 = k_nap();
        Value v_filled_11866 = k_nap();
        Value v_env_11867 = k_nap();
        Value v_module_11868 = k_nap();
        Value v_line_11869 = k_nap();
        Value v_i_11870 = k_nap();
        Value _t11872 = args[0];
        v_func_11864 = _t11872;
        Value _t11873 = args[1];
        v_slots_11865 = _t11873;
        Value _t11874 = args[2];
        v_filled_11866 = _t11874;
        Value _t11875 = args[3];
        v_env_11867 = _t11875;
        Value _t11876 = args[4];
        v_module_11868 = _t11876;
        Value _t11877 = args[5];
        v_line_11869 = _t11877;
        Value _t11878 = args[6];
        v_i_11870 = _t11878;
        return ({  ({ Value _t11879 = ({ Value _t11880 = v_i_11870; Value _t11881 = ({ Value _t11882 = v_func_11864; Value _t11883 = k_string_n("arity", 5); k_index(_t11882, _t11883, 0, 1348); }); k_binary(KOP_GE, _t11880, _t11881, 1348); }); if (_t11879.kind != K_BOOL) k_error(1348, "if condition must be true or false"); (_t11879.i ? ({ Value _t11884 = k_bound(g_m1_make_tag, "make_tag", 1348); Value _t11885 = k_string_n("ok", 2); Value _t11886 = k_bound(g_m1_nap_value, "nap_value", 1348); Value _t11887[] = {_t11885, _t11886}; k_tailcall(_t11884, _t11887, 2, NULL, NULL, 0, 1348); }) : ({ Value _t11888 = k_bound(g_m1_fill_default, "fill_default", 1348); Value _t11889 = v_func_11864; Value _t11890 = v_slots_11865; Value _t11891 = v_filled_11866; Value _t11892 = v_env_11867; Value _t11893 = v_module_11868; Value _t11894 = v_line_11869; Value _t11895 = v_i_11870; Value _t11896[] = {_t11889, _t11890, _t11891, _t11892, _t11893, _t11894, _t11895}; k_tailcall(_t11888, _t11896, 7, NULL, NULL, 0, 1348); })); }); });
    }
    _next378: ;
    k_no_match("fill_defaults", args, 7, 1347);
    return k_nap();
}

static Value fn_m1_fill_default(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11896 = k_nap();
        Value v_slots_11897 = k_nap();
        Value v_filled_11898 = k_nap();
        Value v_env_11899 = k_nap();
        Value v_module_11900 = k_nap();
        Value v_line_11901 = k_nap();
        Value v_i_11902 = k_nap();
        Value _t11904 = args[0];
        v_func_11896 = _t11904;
        Value _t11905 = args[1];
        v_slots_11897 = _t11905;
        Value _t11906 = args[2];
        v_filled_11898 = _t11906;
        Value _t11907 = args[3];
        v_env_11899 = _t11907;
        Value _t11908 = args[4];
        v_module_11900 = _t11908;
        Value _t11909 = args[5];
        v_line_11901 = _t11909;
        Value _t11910 = args[6];
        v_i_11902 = _t11910;
        return ({  ({ Value _t11911 = ({ Value _t11912 = ({ Value _t11914 = v_filled_11898; Value _t11915 = v_i_11902; k_index(_t11914, _t11915, 0, 1351); }); int _t11913 = k_need_bool(_t11912, "or", 1351); (_t11913 == 1 ? k_bool(1) : k_bool(k_need_bool(({ Value _t11916 = ({ Value _t11917 = g_b_m1_has; Value _t11918 = ({ Value _t11919 = v_func_11896; Value _t11920 = k_string_n("defaults", 8); k_index(_t11919, _t11920, 0, 1351); }); Value _t11921 = ({ Value _t11922 = g_b_m1_text; Value _t11923 = v_i_11902; Value _t11924[] = {_t11923}; k_apply(_t11922, _t11924, 1, NULL, NULL, 0, 1351); }); Value _t11925[] = {_t11918, _t11921}; k_apply(_t11917, _t11925, 2, NULL, NULL, 0, 1351); }); k_bool(!k_need_bool(_t11916, "not", 1351)); }), "or", 1351))); }); if (_t11911.kind != K_BOOL) k_error(1351, "if condition must be true or false"); (_t11911.i ? ({ Value _t11926 = k_bound(g_m1_fill_defaults, "fill_defaults", 1351); Value _t11927 = v_func_11896; Value _t11928 = v_slots_11897; Value _t11929 = v_filled_11898; Value _t11930 = v_env_11899; Value _t11931 = v_module_11900; Value _t11932 = v_line_11901; Value _t11933 = ({ Value _t11934 = v_i_11902; Value _t11935 = k_int(1LL); k_binary(KOP_ADD, _t11934, _t11935, 1351); }); Value _t11936[] = {_t11927, _t11928, _t11929, _t11930, _t11931, _t11932, _t11933}; k_tailcall(_t11926, _t11936, 7, NULL, NULL, 0, 1351); }) : ({ Value _t11937 = k_bound(g_m1_store_default_value, "store_default_value", 1351); Value _t11938 = v_func_11896; Value _t11939 = v_slots_11897; Value _t11940 = v_filled_11898; Value _t11941 = v_env_11899; Value _t11942 = v_module_11900; Value _t11943 = v_line_11901; Value _t11944 = v_i_11902; Value _t11945[] = {_t11938, _t11939, _t11940, _t11941, _t11942, _t11943, _t11944}; k_tailcall(_t11937, _t11945, 7, NULL, NULL, 0, 1351); })); }); });
    }
    _next379: ;
    k_no_match("fill_default", args, 7, 1350);
    return k_nap();
}

static Value fn_m1_store_default_value(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11945 = k_nap();
        Value v_slots_11946 = k_nap();
        Value v_filled_11947 = k_nap();
        Value v_env_11948 = k_nap();
        Value v_module_11949 = k_nap();
        Value v_line_11950 = k_nap();
        Value v_i_11951 = k_nap();
        Value _t11953 = args[0];
        v_func_11945 = _t11953;
        Value _t11954 = args[1];
        v_slots_11946 = _t11954;
        Value _t11955 = args[2];
        v_filled_11947 = _t11955;
        Value _t11956 = args[3];
        v_env_11948 = _t11956;
        Value _t11957 = args[4];
        v_module_11949 = _t11957;
        Value _t11958 = args[5];
        v_line_11950 = _t11958;
        Value _t11959 = args[6];
        v_i_11951 = _t11959;
        return ({ Value _t11960 = v_slots_11946; Value _t11961 = v_i_11951; Value _t11962 = ({ Value _t11963 = ({ Value _t11964 = k_bound(g_m1_eval_node, "eval_node", 1354); Value _t11965 = ({ Value _t11966 = ({ Value _t11968 = v_func_11945; Value _t11969 = k_string_n("defaults", 8); k_index(_t11968, _t11969, 0, 1354); }); Value _t11967 = ({ Value _t11970 = g_b_m1_text; Value _t11971 = v_i_11951; Value _t11972[] = {_t11971}; k_apply(_t11970, _t11972, 1, NULL, NULL, 0, 1354); }); k_index(_t11966, _t11967, 0, 1354); }); Value _t11973 = v_env_11948; Value _t11974 = v_module_11949; Value _t11975 = k_bool(0); Value _t11976[] = {_t11965, _t11973, _t11974, _t11975}; k_apply(_t11964, _t11976, 4, NULL, NULL, 0, 1354); }); k_propagate(_t11963, 1354); }); k_mutate(_t11960, _t11961, _t11962, 1354); Value _t11977 = v_filled_11947; Value _t11978 = v_i_11951; Value _t11979 = k_bool(1); k_mutate(_t11977, _t11978, _t11979, 1355); ({ Value _t11980 = k_bound(g_m1_fill_defaults, "fill_defaults", 1356); Value _t11981 = v_func_11945; Value _t11982 = v_slots_11946; Value _t11983 = v_filled_11947; Value _t11984 = v_env_11948; Value _t11985 = v_module_11949; Value _t11986 = v_line_11950; Value _t11987 = ({ Value _t11988 = v_i_11951; Value _t11989 = k_int(1LL); k_binary(KOP_ADD, _t11988, _t11989, 1356); }); Value _t11990[] = {_t11981, _t11982, _t11983, _t11984, _t11985, _t11986, _t11987}; k_tailcall(_t11980, _t11990, 7, NULL, NULL, 0, 1356); }); });
    }
    _next380: ;
    k_no_match("store_default_value", args, 7, 1353);
    return k_nap();
}

static Value fn_m1_missing_arg(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_11990 = k_nap();
        Value v_filled_11991 = k_nap();
        Value v_i_11992 = k_nap();
        Value v_line_11993 = k_nap();
        Value _t11995 = args[0];
        v_func_11990 = _t11995;
        Value _t11996 = args[1];
        v_filled_11991 = _t11996;
        Value _t11997 = args[2];
        v_i_11992 = _t11997;
        Value _t11998 = args[3];
        v_line_11993 = _t11998;
        return ({  ({ Value _t11999 = ({ Value _t12000 = v_filled_11991; Value _t12001 = v_i_11992; k_index(_t12000, _t12001, 0, 1359); }); if (_t11999.kind != K_BOOL) k_error(1359, "if condition must be true or false"); (_t11999.i ? ({ Value _t12002 = k_bound(g_m1_missing_arg, "missing_arg", 1359); Value _t12003 = v_func_11990; Value _t12004 = v_filled_11991; Value _t12005 = ({ Value _t12006 = v_i_11992; Value _t12007 = k_int(1LL); k_binary(KOP_ADD, _t12006, _t12007, 1359); }); Value _t12008 = v_line_11993; Value _t12009[] = {_t12003, _t12004, _t12005, _t12008}; k_tailcall(_t12002, _t12009, 4, NULL, NULL, 0, 1359); }) : ({ Value _t12010 = k_bound(g_m1_make_tag, "make_tag", 1359); Value _t12011 = k_string_n("err", 3); Value _t12012 = ({ Value _t12013 = ({ Value _t12015 = ({ Value _t12017 = k_string_n("missing argument: ", 18); Value _t12018 = ({ Value _t12019 = g_b_m1_text; Value _t12020 = ({ Value _t12021 = ({ Value _t12023 = v_func_11990; Value _t12024 = k_string_n("param_names", 11); k_index(_t12023, _t12024, 0, 1359); }); Value _t12022 = v_i_11992; k_index(_t12021, _t12022, 0, 1359); }); Value _t12025[] = {_t12020}; k_apply(_t12019, _t12025, 1, NULL, NULL, 0, 1359); }); k_binary(KOP_CONCAT, _t12017, _t12018, 1359); }); Value _t12016 = k_string_n(" at line ", 9); k_binary(KOP_CONCAT, _t12015, _t12016, 1359); }); Value _t12014 = ({ Value _t12026 = g_b_m1_text; Value _t12027 = v_line_11993; Value _t12028[] = {_t12027}; k_apply(_t12026, _t12028, 1, NULL, NULL, 0, 1359); }); k_binary(KOP_CONCAT, _t12013, _t12014, 1359); }); Value _t12029[] = {_t12011, _t12012}; k_tailcall(_t12010, _t12029, 2, NULL, NULL, 0, 1359); })); }); });
    }
    _next381: ;
    k_no_match("missing_arg", args, 4, 1358);
    return k_nap();
}

static Value fn_m1_try_rules(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_12029 = k_nap();
        Value v_args_12030 = k_nap();
        Value v_i_12031 = k_nap();
        Value v_line_12032 = k_nap();
        Value _t12034 = args[0];
        v_func_12029 = _t12034;
        Value _t12035 = args[1];
        v_args_12030 = _t12035;
        Value _t12036 = args[2];
        v_i_12031 = _t12036;
        Value _t12037 = args[3];
        v_line_12032 = _t12037;
        return ({  ({ Value _t12038 = ({ Value _t12039 = v_i_12031; Value _t12040 = ({ Value _t12041 = g_b_m1_len; Value _t12042 = ({ Value _t12043 = v_func_12029; Value _t12044 = k_string_n("rules", 5); k_index(_t12043, _t12044, 0, 1362); }); Value _t12045[] = {_t12042}; k_apply(_t12041, _t12045, 1, NULL, NULL, 0, 1362); }); k_binary(KOP_GE, _t12039, _t12040, 1362); }); if (_t12038.kind != K_BOOL) k_error(1362, "if condition must be true or false"); (_t12038.i ? ({ Value _t12046 = k_bound(g_m1_make_tag, "make_tag", 1362); Value _t12047 = k_string_n("err", 3); Value _t12048 = ({ Value _t12049 = ({ Value _t12051 = ({ Value _t12053 = ({ Value _t12055 = ({ Value _t12057 = k_string_n("no matching rule for ", 21); Value _t12058 = ({ Value _t12059 = v_func_12029; Value _t12060 = k_string_n("name", 4); k_index(_t12059, _t12060, 0, 1362); }); k_binary(KOP_CONCAT, _t12057, _t12058, 1362); }); Value _t12056 = k_string_n("(", 1); k_binary(KOP_CONCAT, _t12055, _t12056, 1362); }); Value _t12054 = ({ Value _t12061 = g_b_m1_join; Value _t12062 = k_string_n(" ", 1); Value _t12063 = ({ Value _t12064 = k_bound(g_m0_map, "map", 1362); Value _t12065 = k_bound(g_m1_show_quoted, "show_quoted", 1362); Value _t12066 = v_args_12030; Value _t12067[] = {_t12065, _t12066}; k_apply(_t12064, _t12067, 2, NULL, NULL, 0, 1362); }); Value _t12068[] = {_t12062, _t12063}; k_apply(_t12061, _t12068, 2, NULL, NULL, 0, 1362); }); k_binary(KOP_CONCAT, _t12053, _t12054, 1362); }); Value _t12052 = k_string_n(") at line ", 10); k_binary(KOP_CONCAT, _t12051, _t12052, 1362); }); Value _t12050 = ({ Value _t12069 = g_b_m1_text; Value _t12070 = v_line_12032; Value _t12071[] = {_t12070}; k_apply(_t12069, _t12071, 1, NULL, NULL, 0, 1362); }); k_binary(KOP_CONCAT, _t12049, _t12050, 1362); }); Value _t12072[] = {_t12047, _t12048}; k_tailcall(_t12046, _t12072, 2, NULL, NULL, 0, 1362); }) : ({ Value _t12073 = k_bound(g_m1_try_rule, "try_rule", 1362); Value _t12074 = v_func_12029; Value _t12075 = v_args_12030; Value _t12076 = v_i_12031; Value _t12077 = v_line_12032; Value _t12078[] = {_t12074, _t12075, _t12076, _t12077}; k_tailcall(_t12073, _t12078, 4, NULL, NULL, 0, 1362); })); }); });
    }
    _next382: ;
    k_no_match("try_rules", args, 4, 1361);
    return k_nap();
}

static Value fn_m1_try_rule(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_12078 = k_nap();
        Value v_args_12079 = k_nap();
        Value v_i_12080 = k_nap();
        Value v_line_12081 = k_nap();
        Value _t12083 = args[0];
        v_func_12078 = _t12083;
        Value _t12084 = args[1];
        v_args_12079 = _t12084;
        Value _t12085 = args[2];
        v_i_12080 = _t12085;
        Value _t12086 = args[3];
        v_line_12081 = _t12086;
        return ({ Value _t12087 = ({ Value _t12088 = ({ Value _t12090 = v_func_12078; Value _t12091 = k_string_n("rules", 5); k_index(_t12090, _t12091, 0, 1365); }); Value _t12089 = v_i_12080; k_index(_t12088, _t12089, 0, 1365); }); Value v_rule_12091 = k_nap(); Value _t12093 = _t12087; v_rule_12091 = _t12093; Value _t12094 = ({ Value _t12095[] = {k_nap()}; Value _t12096[] = {k_nap()}; k_dict_from(_t12095, _t12096, 0, 1366); }); Value v_bindings_12096 = k_nap(); Value _t12098 = _t12094; v_bindings_12096 = _t12098; ({ Value _t12099 = ({ Value _t12100 = k_bound(g_m1_match_params, "match_params", 1367); Value _t12101 = ({ Value _t12102 = v_rule_12091; Value _t12103 = k_string_n("a", 1); k_index(_t12102, _t12103, 0, 1367); }); Value _t12104 = v_args_12079; Value _t12105 = v_bindings_12096; Value _t12106 = k_int(0LL); Value _t12107[] = {_t12101, _t12104, _t12105, _t12106}; k_apply(_t12100, _t12107, 4, NULL, NULL, 0, 1367); }); if (_t12099.kind != K_BOOL) k_error(1367, "if condition must be true or false"); (_t12099.i ? ({ Value _t12108 = k_bound(g_m1_try_guard, "try_guard", 1367); Value _t12109 = v_func_12078; Value _t12110 = v_args_12079; Value _t12111 = v_i_12080; Value _t12112 = v_line_12081; Value _t12113 = v_rule_12091; Value _t12114 = v_bindings_12096; Value _t12115[] = {_t12109, _t12110, _t12111, _t12112, _t12113, _t12114}; k_tailcall(_t12108, _t12115, 6, NULL, NULL, 0, 1367); }) : ({ Value _t12116 = k_bound(g_m1_try_rules, "try_rules", 1367); Value _t12117 = v_func_12078; Value _t12118 = v_args_12079; Value _t12119 = ({ Value _t12120 = v_i_12080; Value _t12121 = k_int(1LL); k_binary(KOP_ADD, _t12120, _t12121, 1367); }); Value _t12122 = v_line_12081; Value _t12123[] = {_t12117, _t12118, _t12119, _t12122}; k_tailcall(_t12116, _t12123, 4, NULL, NULL, 0, 1367); })); }); });
    }
    _next383: ;
    k_no_match("try_rule", args, 4, 1364);
    return k_nap();
}

static Value fn_m1_match_params(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_params_12123 = k_nap();
        Value v_args_12124 = k_nap();
        Value v_bindings_12125 = k_nap();
        Value v_i_12126 = k_nap();
        Value _t12128 = args[0];
        v_params_12123 = _t12128;
        Value _t12129 = args[1];
        v_args_12124 = _t12129;
        Value _t12130 = args[2];
        v_bindings_12125 = _t12130;
        Value _t12131 = args[3];
        v_i_12126 = _t12131;
        return ({  ({ Value _t12132 = ({ Value _t12133 = v_i_12126; Value _t12134 = ({ Value _t12135 = g_b_m1_len; Value _t12136 = v_params_12123; Value _t12137[] = {_t12136}; k_apply(_t12135, _t12137, 1, NULL, NULL, 0, 1370); }); k_binary(KOP_GE, _t12133, _t12134, 1370); }); if (_t12132.kind != K_BOOL) k_error(1370, "if condition must be true or false"); (_t12132.i ? k_bool(1) : ({ Value _t12138 = ({ Value _t12140 = k_bound(g_m1_match_pattern, "match_pattern", 1370); Value _t12141 = ({ Value _t12142 = ({ Value _t12144 = v_params_12123; Value _t12145 = v_i_12126; k_index(_t12144, _t12145, 0, 1370); }); Value _t12143 = k_int(0LL); k_index(_t12142, _t12143, 0, 1370); }); Value _t12146 = ({ Value _t12147 = v_args_12124; Value _t12148 = v_i_12126; k_index(_t12147, _t12148, 0, 1370); }); Value _t12149 = v_bindings_12125; Value _t12150[] = {_t12141, _t12146, _t12149}; k_apply(_t12140, _t12150, 3, NULL, NULL, 0, 1370); }); int _t12139 = k_need_bool(_t12138, "and", 1370); (_t12139 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t12151 = k_bound(g_m1_match_params, "match_params", 1370); Value _t12152 = v_params_12123; Value _t12153 = v_args_12124; Value _t12154 = v_bindings_12125; Value _t12155 = ({ Value _t12156 = v_i_12126; Value _t12157 = k_int(1LL); k_binary(KOP_ADD, _t12156, _t12157, 1370); }); Value _t12158[] = {_t12152, _t12153, _t12154, _t12155}; k_apply(_t12151, _t12158, 4, NULL, NULL, 0, 1370); }), "and", 1370))); })); }); });
    }
    _next384: ;
    k_no_match("match_params", args, 4, 1369);
    return k_nap();
}

static Value fn_m1_try_guard(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_12158 = k_nap();
        Value v_args_12159 = k_nap();
        Value v_i_12160 = k_nap();
        Value v_line_12161 = k_nap();
        Value v_rule_12162 = k_nap();
        Value v_bindings_12163 = k_nap();
        Value _t12165 = args[0];
        v_func_12158 = _t12165;
        Value _t12166 = args[1];
        v_args_12159 = _t12166;
        Value _t12167 = args[2];
        v_i_12160 = _t12167;
        Value _t12168 = args[3];
        v_line_12161 = _t12168;
        Value _t12169 = args[4];
        v_rule_12162 = _t12169;
        Value _t12170 = args[5];
        v_bindings_12163 = _t12170;
        return ({ Value _t12171 = ({ Value _t12172 = ({ Value _t12174 = v_bindings_12163; Value _t12175[] = {_t12174}; k_list_from(_t12175, 1); }); Value _t12173 = ({ Value _t12176 = v_func_12158; Value _t12177 = k_string_n("env", 3); k_index(_t12176, _t12177, 0, 1373); }); k_binary(KOP_CONCAT, _t12172, _t12173, 1373); }); Value v_local_env_12177 = k_nap(); Value _t12179 = _t12171; v_local_env_12177 = _t12179; ({ Value _t12180 = ({ Value _t12181 = k_bound(g_m1_is_nap, "is_nap", 1374); Value _t12182 = ({ Value _t12183 = v_rule_12162; Value _t12184 = k_string_n("b", 1); k_index(_t12183, _t12184, 0, 1374); }); Value _t12185[] = {_t12182}; k_apply(_t12181, _t12185, 1, NULL, NULL, 0, 1374); }); if (_t12180.kind != K_BOOL) k_error(1374, "if condition must be true or false"); (_t12180.i ? ({ Value _t12186 = k_bound(g_m1_eval_node, "eval_node", 1374); Value _t12187 = ({ Value _t12188 = v_rule_12162; Value _t12189 = k_string_n("c", 1); k_index(_t12188, _t12189, 0, 1374); }); Value _t12190 = v_local_env_12177; Value _t12191 = ({ Value _t12192 = v_func_12158; Value _t12193 = k_string_n("module", 6); k_index(_t12192, _t12193, 0, 1374); }); Value _t12194 = k_bool(1); Value _t12195[] = {_t12187, _t12190, _t12191, _t12194}; k_tailcall(_t12186, _t12195, 4, NULL, NULL, 0, 1374); }) : ({ Value _t12196 = k_bound(g_m1_guard_then, "guard_then", 1374); Value _t12197 = v_func_12158; Value _t12198 = v_args_12159; Value _t12199 = v_i_12160; Value _t12200 = v_line_12161; Value _t12201 = v_rule_12162; Value _t12202 = v_local_env_12177; Value _t12203[] = {_t12197, _t12198, _t12199, _t12200, _t12201, _t12202}; k_tailcall(_t12196, _t12203, 6, NULL, NULL, 0, 1374); })); }); });
    }
    _next385: ;
    k_no_match("try_guard", args, 6, 1372);
    return k_nap();
}

static Value fn_m1_guard_then(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_func_12203 = k_nap();
        Value v_args_12204 = k_nap();
        Value v_i_12205 = k_nap();
        Value v_line_12206 = k_nap();
        Value v_rule_12207 = k_nap();
        Value v_local_env_12208 = k_nap();
        Value _t12210 = args[0];
        v_func_12203 = _t12210;
        Value _t12211 = args[1];
        v_args_12204 = _t12211;
        Value _t12212 = args[2];
        v_i_12205 = _t12212;
        Value _t12213 = args[3];
        v_line_12206 = _t12213;
        Value _t12214 = args[4];
        v_rule_12207 = _t12214;
        Value _t12215 = args[5];
        v_local_env_12208 = _t12215;
        return ({ Value _t12216 = ({ Value _t12217 = ({ Value _t12218 = k_bound(g_m1_eval_node, "eval_node", 1377); Value _t12219 = ({ Value _t12220 = v_rule_12207; Value _t12221 = k_string_n("b", 1); k_index(_t12220, _t12221, 0, 1377); }); Value _t12222 = v_local_env_12208; Value _t12223 = ({ Value _t12224 = v_func_12203; Value _t12225 = k_string_n("module", 6); k_index(_t12224, _t12225, 0, 1377); }); Value _t12226 = k_bool(0); Value _t12227[] = {_t12219, _t12222, _t12223, _t12226}; k_apply(_t12218, _t12227, 4, NULL, NULL, 0, 1377); }); k_propagate(_t12217, 1377); }); Value v_g_12227 = k_nap(); Value _t12229 = _t12216; v_g_12227 = _t12229; ({ Value _t12230 = ({ Value _t12231 = v_g_12227; Value _t12232 = k_bool(1); k_binary(KOP_EQ, _t12231, _t12232, 1378); }); if (_t12230.kind != K_BOOL) k_error(1378, "if condition must be true or false"); (_t12230.i ? ({ Value _t12233 = k_bound(g_m1_eval_node, "eval_node", 1378); Value _t12234 = ({ Value _t12235 = v_rule_12207; Value _t12236 = k_string_n("c", 1); k_index(_t12235, _t12236, 0, 1378); }); Value _t12237 = v_local_env_12208; Value _t12238 = ({ Value _t12239 = v_func_12203; Value _t12240 = k_string_n("module", 6); k_index(_t12239, _t12240, 0, 1378); }); Value _t12241 = k_bool(1); Value _t12242[] = {_t12234, _t12237, _t12238, _t12241}; k_tailcall(_t12233, _t12242, 4, NULL, NULL, 0, 1378); }) : ({ Value _t12243 = ({ Value _t12244 = v_g_12227; Value _t12245 = k_bool(0); k_binary(KOP_EQ, _t12244, _t12245, 1378); }); if (_t12243.kind != K_BOOL) k_error(1378, "if condition must be true or false"); (_t12243.i ? ({ Value _t12246 = k_bound(g_m1_try_rules, "try_rules", 1378); Value _t12247 = v_func_12203; Value _t12248 = v_args_12204; Value _t12249 = ({ Value _t12250 = v_i_12205; Value _t12251 = k_int(1LL); k_binary(KOP_ADD, _t12250, _t12251, 1378); }); Value _t12252 = v_line_12206; Value _t12253[] = {_t12247, _t12248, _t12249, _t12252}; k_tailcall(_t12246, _t12253, 4, NULL, NULL, 0, 1378); }) : ({ Value _t12254 = k_bound(g_m1_make_tag, "make_tag", 1378); Value _t12255 = k_string_n("err", 3); Value _t12256 = ({ Value _t12257 = k_string_n("guard must be true or false at line ", 36); Value _t12258 = ({ Value _t12259 = g_b_m1_text; Value _t12260 = ({ Value _t12261 = v_rule_12207; Value _t12262 = k_string_n("line", 4); k_index(_t12261, _t12262, 0, 1378); }); Value _t12263[] = {_t12260}; k_apply(_t12259, _t12263, 1, NULL, NULL, 0, 1378); }); k_binary(KOP_CONCAT, _t12257, _t12258, 1378); }); Value _t12264[] = {_t12255, _t12256}; k_tailcall(_t12254, _t12264, 2, NULL, NULL, 0, 1378); })); })); }); });
    }
    _next386: ;
    k_no_match("guard_then", args, 6, 1376);
    return k_nap();
}

static Value fn_m1_apply_builtin(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_name_12264 = k_nap();
        Value v_args_12265 = k_nap();
        Value v_kwargs_12266 = k_nap();
        Value v_env_12267 = k_nap();
        Value v_module_12268 = k_nap();
        Value v_line_12269 = k_nap();
        Value _t12271 = args[0];
        v_name_12264 = _t12271;
        Value _t12272 = args[1];
        v_args_12265 = _t12272;
        Value _t12273 = args[2];
        v_kwargs_12266 = _t12273;
        Value _t12274 = args[3];
        v_env_12267 = _t12274;
        Value _t12275 = args[4];
        v_module_12268 = _t12275;
        Value _t12276 = args[5];
        v_line_12269 = _t12276;
        return ({ Value _t12277 = ({ Value _t12278 = k_bound(g_m1_builtin_params, "builtin_params", 1384); Value _t12279 = v_name_12264; k_index(_t12278, _t12279, 0, 1384); }); Value v_params_12279 = k_nap(); Value _t12281 = _t12277; v_params_12279 = _t12281; Value _t12282 = ({ Value _t12283[] = {k_nap()}; Value _t12284[] = {k_nap()}; k_dict_from(_t12283, _t12284, 0, 1385); }); Value v_fake_12284 = k_nap(); Value _t12286 = _t12282; v_fake_12284 = _t12286; Value _t12287 = v_fake_12284; Value _t12288 = k_string_n("name", 4); Value _t12289 = v_name_12264; k_mutate(_t12287, _t12288, _t12289, 1386); Value _t12290 = v_fake_12284; Value _t12291 = k_string_n("arity", 5); Value _t12292 = ({ Value _t12293 = g_b_m1_len; Value _t12294 = v_params_12279; Value _t12295[] = {_t12294}; k_apply(_t12293, _t12295, 1, NULL, NULL, 0, 1387); }); k_mutate(_t12290, _t12291, _t12292, 1387); Value _t12296 = v_fake_12284; Value _t12297 = k_string_n("param_names", 11); Value _t12298 = v_params_12279; k_mutate(_t12296, _t12297, _t12298, 1388); Value _t12299 = v_fake_12284; Value _t12300 = k_string_n("defaults", 8); Value _t12301 = ({ Value _t12302[] = {k_nap()}; Value _t12303[] = {k_nap()}; k_dict_from(_t12302, _t12303, 0, 1389); }); k_mutate(_t12299, _t12300, _t12301, 1389); Value _t12304 = ({ Value _t12305 = ({ Value _t12306 = k_bound(g_m1_fill_args, "fill_args", 1390); Value _t12307 = v_fake_12284; Value _t12308 = v_args_12265; Value _t12309 = v_kwargs_12266; Value _t12310 = v_env_12267; Value _t12311 = v_module_12268; Value _t12312 = v_line_12269; Value _t12313[] = {_t12307, _t12308, _t12309, _t12310, _t12311, _t12312}; k_apply(_t12306, _t12313, 6, NULL, NULL, 0, 1390); }); k_propagate(_t12305, 1390); }); Value v_filled_12313 = k_nap(); Value _t12315 = _t12304; v_filled_12313 = _t12315; ({ Value _t12316 = k_bound(g_m1_dispatch_builtin, "dispatch_builtin", 1391); Value _t12317 = v_name_12264; Value _t12318 = v_filled_12313; Value _t12319 = v_env_12267; Value _t12320 = v_module_12268; Value _t12321 = v_line_12269; Value _t12322[] = {_t12317, _t12318, _t12319, _t12320, _t12321}; k_tailcall(_t12316, _t12322, 5, NULL, NULL, 0, 1391); }); });
    }
    _next387: ;
    k_no_match("apply_builtin", args, 6, 1383);
    return k_nap();
}

static Value fn_m1_dispatch_builtin(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_name_12322 = k_nap();
        Value v_args_12323 = k_nap();
        Value v_env_12324 = k_nap();
        Value v_module_12325 = k_nap();
        Value v_line_12326 = k_nap();
        Value _t12328 = args[0];
        v_name_12322 = _t12328;
        Value _t12329 = args[1];
        v_args_12323 = _t12329;
        Value _t12330 = args[2];
        v_env_12324 = _t12330;
        Value _t12331 = args[3];
        v_module_12325 = _t12331;
        Value _t12332 = args[4];
        v_line_12326 = _t12332;
        return ({  ({ Value _t12333 = ({ Value _t12334 = v_name_12322; Value _t12335 = k_string_n("kana", 4); k_binary(KOP_EQ, _t12334, _t12335, 1394); }); if (_t12333.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12333.i ? ({ Value _t12336 = k_bound(g_m1_builtin_kana, "builtin_kana", 1394); Value _t12337 = v_args_12323; Value _t12338[] = {_t12337}; k_tailcall(_t12336, _t12338, 1, NULL, NULL, 0, 1394); }) : ({ Value _t12339 = ({ Value _t12340 = v_name_12322; Value _t12341 = k_string_n("ask", 3); k_binary(KOP_EQ, _t12340, _t12341, 1394); }); if (_t12339.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12339.i ? ({ Value _t12342 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12343 = k_string_n("ok", 2); Value _t12344 = ({ Value _t12345 = g_b_m1_ask; Value _t12346 = ({ Value _t12347 = v_args_12323; Value _t12348 = k_int(0LL); k_index(_t12347, _t12348, 0, 1394); }); Value _t12349[] = {_t12346}; k_apply(_t12345, _t12349, 1, NULL, NULL, 0, 1394); }); Value _t12350[] = {_t12343, _t12344}; k_tailcall(_t12342, _t12350, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12351 = ({ Value _t12352 = v_name_12322; Value _t12353 = k_string_n("read", 4); k_binary(KOP_EQ, _t12352, _t12353, 1394); }); if (_t12351.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12351.i ? ({ Value _t12354 = k_bound(g_m1_wrap_tagged, "wrap_tagged", 1394); Value _t12355 = ({ Value _t12356 = g_b_m1_read; Value _t12357 = ({ Value _t12358 = v_args_12323; Value _t12359 = k_int(0LL); k_index(_t12358, _t12359, 0, 1394); }); Value _t12360[] = {_t12357}; k_apply(_t12356, _t12360, 1, NULL, NULL, 0, 1394); }); Value _t12361[] = {_t12355}; k_tailcall(_t12354, _t12361, 1, NULL, NULL, 0, 1394); }) : ({ Value _t12362 = ({ Value _t12363 = v_name_12322; Value _t12364 = k_string_n("write", 5); k_binary(KOP_EQ, _t12363, _t12364, 1394); }); if (_t12362.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12362.i ? ({ Value _t12365 = k_bound(g_m1_wrap_tagged, "wrap_tagged", 1394); Value _t12366 = ({ Value _t12367 = g_b_m1_write; Value _t12368 = ({ Value _t12369 = v_args_12323; Value _t12370 = k_int(0LL); k_index(_t12369, _t12370, 0, 1394); }); Value _t12371 = ({ Value _t12372 = v_args_12323; Value _t12373 = k_int(1LL); k_index(_t12372, _t12373, 0, 1394); }); Value _t12374[] = {_t12368, _t12371}; k_apply(_t12367, _t12374, 2, NULL, NULL, 0, 1394); }); Value _t12375[] = {_t12366}; k_tailcall(_t12365, _t12375, 1, NULL, NULL, 0, 1394); }) : ({ Value _t12376 = ({ Value _t12377 = v_name_12322; Value _t12378 = k_string_n("env", 3); k_binary(KOP_EQ, _t12377, _t12378, 1394); }); if (_t12376.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12376.i ? ({ Value _t12379 = k_bound(g_m1_wrap_tagged, "wrap_tagged", 1394); Value _t12380 = ({ Value _t12381 = v_env_12324; Value _t12382 = ({ Value _t12383 = v_args_12323; Value _t12384 = k_int(0LL); k_index(_t12383, _t12384, 0, 1394); }); Value _t12385[] = {_t12382}; k_apply(_t12381, _t12385, 1, NULL, NULL, 0, 1394); }); Value _t12386[] = {_t12380}; k_tailcall(_t12379, _t12386, 1, NULL, NULL, 0, 1394); }) : ({ Value _t12387 = ({ Value _t12388 = v_name_12322; Value _t12389 = k_string_n("now", 3); k_binary(KOP_EQ, _t12388, _t12389, 1394); }); if (_t12387.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12387.i ? ({ Value _t12390 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12391 = k_string_n("ok", 2); Value _t12392 = g_b_m1_now; Value _t12393[] = {_t12391, _t12392}; k_tailcall(_t12390, _t12393, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12394 = ({ Value _t12395 = v_name_12322; Value _t12396 = k_string_n("rand", 4); k_binary(KOP_EQ, _t12395, _t12396, 1394); }); if (_t12394.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12394.i ? ({ Value _t12397 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12398 = k_string_n("ok", 2); Value _t12399 = ({ Value _t12400 = g_b_m1_rand; Value _t12401 = ({ Value _t12402 = v_args_12323; Value _t12403 = k_int(0LL); k_index(_t12402, _t12403, 0, 1394); }); Value _t12404[] = {_t12401}; k_apply(_t12400, _t12404, 1, NULL, NULL, 0, 1394); }); Value _t12405[] = {_t12398, _t12399}; k_tailcall(_t12397, _t12405, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12406 = ({ Value _t12407 = v_name_12322; Value _t12408 = k_string_n("sleep", 5); k_binary(KOP_EQ, _t12407, _t12408, 1394); }); if (_t12406.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12406.i ? ({ Value _t12409 = k_bound(g_m1_builtin_sleep, "builtin_sleep", 1394); Value _t12410 = v_args_12323; Value _t12411[] = {_t12410}; k_tailcall(_t12409, _t12411, 1, NULL, NULL, 0, 1394); }) : ({ Value _t12412 = ({ Value _t12413 = v_name_12322; Value _t12414 = k_string_n("chars", 5); k_binary(KOP_EQ, _t12413, _t12414, 1394); }); if (_t12412.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12412.i ? ({ Value _t12415 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12416 = k_string_n("ok", 2); Value _t12417 = ({ Value _t12418 = g_b_m1_chars; Value _t12419 = ({ Value _t12420 = v_args_12323; Value _t12421 = k_int(0LL); k_index(_t12420, _t12421, 0, 1394); }); Value _t12422[] = {_t12419}; k_apply(_t12418, _t12422, 1, NULL, NULL, 0, 1394); }); Value _t12423[] = {_t12416, _t12417}; k_tailcall(_t12415, _t12423, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12424 = ({ Value _t12425 = v_name_12322; Value _t12426 = k_string_n("bytes", 5); k_binary(KOP_EQ, _t12425, _t12426, 1394); }); if (_t12424.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12424.i ? ({ Value _t12427 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12428 = k_string_n("ok", 2); Value _t12429 = ({ Value _t12430 = g_b_m1_bytes; Value _t12431 = ({ Value _t12432 = v_args_12323; Value _t12433 = k_int(0LL); k_index(_t12432, _t12433, 0, 1394); }); Value _t12434[] = {_t12431}; k_apply(_t12430, _t12434, 1, NULL, NULL, 0, 1394); }); Value _t12435[] = {_t12428, _t12429}; k_tailcall(_t12427, _t12435, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12436 = ({ Value _t12437 = v_name_12322; Value _t12438 = k_string_n("contains", 8); k_binary(KOP_EQ, _t12437, _t12438, 1394); }); if (_t12436.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12436.i ? ({ Value _t12439 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12440 = k_string_n("ok", 2); Value _t12441 = ({ Value _t12442 = g_b_m1_contains; Value _t12443 = ({ Value _t12444 = v_args_12323; Value _t12445 = k_int(0LL); k_index(_t12444, _t12445, 0, 1394); }); Value _t12446 = ({ Value _t12447 = v_args_12323; Value _t12448 = k_int(1LL); k_index(_t12447, _t12448, 0, 1394); }); Value _t12449[] = {_t12443, _t12446}; k_apply(_t12442, _t12449, 2, NULL, NULL, 0, 1394); }); Value _t12450[] = {_t12440, _t12441}; k_tailcall(_t12439, _t12450, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12451 = ({ Value _t12452 = v_name_12322; Value _t12453 = k_string_n("split", 5); k_binary(KOP_EQ, _t12452, _t12453, 1394); }); if (_t12451.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12451.i ? ({ Value _t12454 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12455 = k_string_n("ok", 2); Value _t12456 = ({ Value _t12457 = g_b_m1_split; Value _t12458 = ({ Value _t12459 = v_args_12323; Value _t12460 = k_int(0LL); k_index(_t12459, _t12460, 0, 1394); }); Value _t12461 = ({ Value _t12462 = v_args_12323; Value _t12463 = k_int(1LL); k_index(_t12462, _t12463, 0, 1394); }); Value _t12464[] = {_t12458, _t12461}; k_apply(_t12457, _t12464, 2, NULL, NULL, 0, 1394); }); Value _t12465[] = {_t12455, _t12456}; k_tailcall(_t12454, _t12465, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12466 = ({ Value _t12467 = v_name_12322; Value _t12468 = k_string_n("trim", 4); k_binary(KOP_EQ, _t12467, _t12468, 1394); }); if (_t12466.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12466.i ? ({ Value _t12469 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12470 = k_string_n("ok", 2); Value _t12471 = ({ Value _t12472 = g_b_m1_trim; Value _t12473 = ({ Value _t12474 = v_args_12323; Value _t12475 = k_int(0LL); k_index(_t12474, _t12475, 0, 1394); }); Value _t12476[] = {_t12473}; k_apply(_t12472, _t12476, 1, NULL, NULL, 0, 1394); }); Value _t12477[] = {_t12470, _t12471}; k_tailcall(_t12469, _t12477, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12478 = ({ Value _t12479 = v_name_12322; Value _t12480 = k_string_n("join", 4); k_binary(KOP_EQ, _t12479, _t12480, 1394); }); if (_t12478.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12478.i ? ({ Value _t12481 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12482 = k_string_n("ok", 2); Value _t12483 = ({ Value _t12484 = g_b_m1_join; Value _t12485 = ({ Value _t12486 = v_args_12323; Value _t12487 = k_int(0LL); k_index(_t12486, _t12487, 0, 1394); }); Value _t12488 = ({ Value _t12489 = v_args_12323; Value _t12490 = k_int(1LL); k_index(_t12489, _t12490, 0, 1394); }); Value _t12491[] = {_t12485, _t12488}; k_apply(_t12484, _t12491, 2, NULL, NULL, 0, 1394); }); Value _t12492[] = {_t12482, _t12483}; k_tailcall(_t12481, _t12492, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12493 = ({ Value _t12494 = v_name_12322; Value _t12495 = k_string_n("len", 3); k_binary(KOP_EQ, _t12494, _t12495, 1394); }); if (_t12493.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12493.i ? ({ Value _t12496 = k_bound(g_m1_builtin_len, "builtin_len", 1394); Value _t12497 = v_args_12323; Value _t12498 = v_module_12325; Value _t12499[] = {_t12497, _t12498}; k_tailcall(_t12496, _t12499, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12500 = ({ Value _t12501 = v_name_12322; Value _t12502 = k_string_n("num", 3); k_binary(KOP_EQ, _t12501, _t12502, 1394); }); if (_t12500.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12500.i ? ({ Value _t12503 = k_bound(g_m1_wrap_tagged, "wrap_tagged", 1394); Value _t12504 = ({ Value _t12505 = g_b_m1_num; Value _t12506 = ({ Value _t12507 = v_args_12323; Value _t12508 = k_int(0LL); k_index(_t12507, _t12508, 0, 1394); }); Value _t12509[] = {_t12506}; k_apply(_t12505, _t12509, 1, NULL, NULL, 0, 1394); }); Value _t12510[] = {_t12504}; k_tailcall(_t12503, _t12510, 1, NULL, NULL, 0, 1394); }) : ({ Value _t12511 = ({ Value _t12512 = v_name_12322; Value _t12513 = k_string_n("text", 4); k_binary(KOP_EQ, _t12512, _t12513, 1394); }); if (_t12511.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12511.i ? ({ Value _t12514 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12515 = k_string_n("ok", 2); Value _t12516 = ({ Value _t12517 = k_bound(g_m1_show_value, "show_value", 1394); Value _t12518 = ({ Value _t12519 = v_args_12323; Value _t12520 = k_int(0LL); k_index(_t12519, _t12520, 0, 1394); }); Value _t12521[] = {_t12518}; k_apply(_t12517, _t12521, 1, NULL, NULL, 0, 1394); }); Value _t12522[] = {_t12515, _t12516}; k_tailcall(_t12514, _t12522, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12523 = ({ Value _t12524 = v_name_12322; Value _t12525 = k_string_n("kind", 4); k_binary(KOP_EQ, _t12524, _t12525, 1394); }); if (_t12523.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12523.i ? ({ Value _t12526 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12527 = k_string_n("ok", 2); Value _t12528 = ({ Value _t12529 = k_bound(g_m1_kind_of, "kind_of", 1394); Value _t12530 = ({ Value _t12531 = v_args_12323; Value _t12532 = k_int(0LL); k_index(_t12531, _t12532, 0, 1394); }); Value _t12533[] = {_t12530}; k_apply(_t12529, _t12533, 1, NULL, NULL, 0, 1394); }); Value _t12534[] = {_t12527, _t12528}; k_tailcall(_t12526, _t12534, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12535 = ({ Value _t12536 = v_name_12322; Value _t12537 = k_string_n("keys", 4); k_binary(KOP_EQ, _t12536, _t12537, 1394); }); if (_t12535.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12535.i ? ({ Value _t12538 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12539 = k_string_n("ok", 2); Value _t12540 = ({ Value _t12541 = g_b_m1_keys; Value _t12542 = ({ Value _t12543 = v_args_12323; Value _t12544 = k_int(0LL); k_index(_t12543, _t12544, 0, 1394); }); Value _t12545[] = {_t12542}; k_apply(_t12541, _t12545, 1, NULL, NULL, 0, 1394); }); Value _t12546[] = {_t12539, _t12540}; k_tailcall(_t12538, _t12546, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12547 = ({ Value _t12548 = v_name_12322; Value _t12549 = k_string_n("has", 3); k_binary(KOP_EQ, _t12548, _t12549, 1394); }); if (_t12547.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12547.i ? ({ Value _t12550 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12551 = k_string_n("ok", 2); Value _t12552 = ({ Value _t12553 = g_b_m1_has; Value _t12554 = ({ Value _t12555 = v_args_12323; Value _t12556 = k_int(0LL); k_index(_t12555, _t12556, 0, 1394); }); Value _t12557 = ({ Value _t12558 = v_args_12323; Value _t12559 = k_int(1LL); k_index(_t12558, _t12559, 0, 1394); }); Value _t12560[] = {_t12554, _t12557}; k_apply(_t12553, _t12560, 2, NULL, NULL, 0, 1394); }); Value _t12561[] = {_t12551, _t12552}; k_tailcall(_t12550, _t12561, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12562 = ({ Value _t12563 = v_name_12322; Value _t12564 = k_string_n("push", 4); k_binary(KOP_EQ, _t12563, _t12564, 1394); }); if (_t12562.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12562.i ? ({ Value _t12565 = k_bound(g_m1_builtin_push, "builtin_push", 1394); Value _t12566 = v_args_12323; Value _t12567[] = {_t12566}; k_tailcall(_t12565, _t12567, 1, NULL, NULL, 0, 1394); }) : ({ Value _t12568 = ({ Value _t12569 = v_name_12322; Value _t12570 = k_string_n("slice", 5); k_binary(KOP_EQ, _t12569, _t12570, 1394); }); if (_t12568.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12568.i ? ({ Value _t12571 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12572 = k_string_n("ok", 2); Value _t12573 = ({ Value _t12574 = g_b_m1_slice; Value _t12575 = ({ Value _t12576 = v_args_12323; Value _t12577 = k_int(0LL); k_index(_t12576, _t12577, 0, 1394); }); Value _t12578 = ({ Value _t12579 = v_args_12323; Value _t12580 = k_int(1LL); k_index(_t12579, _t12580, 0, 1394); }); Value _t12581 = ({ Value _t12582 = v_args_12323; Value _t12583 = k_int(2LL); k_index(_t12582, _t12583, 0, 1394); }); Value _t12584[] = {_t12575, _t12578, _t12581}; k_apply(_t12574, _t12584, 3, NULL, NULL, 0, 1394); }); Value _t12585[] = {_t12572, _t12573}; k_tailcall(_t12571, _t12585, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12586 = ({ Value _t12587 = v_name_12322; Value _t12588 = k_string_n("sort", 4); k_binary(KOP_EQ, _t12587, _t12588, 1394); }); if (_t12586.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12586.i ? ({ Value _t12589 = k_bound(g_m1_builtin_sort, "builtin_sort", 1394); Value _t12590 = v_args_12323; Value _t12591 = v_line_12326; Value _t12592[] = {_t12590, _t12591}; k_tailcall(_t12589, _t12592, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12593 = ({ Value _t12594 = v_name_12322; Value _t12595 = k_string_n("sort_by", 7); k_binary(KOP_EQ, _t12594, _t12595, 1394); }); if (_t12593.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12593.i ? ({ Value _t12596 = k_bound(g_m1_builtin_sort_by, "builtin_sort_by", 1394); Value _t12597 = v_args_12323; Value _t12598 = v_env_12324; Value _t12599 = v_module_12325; Value _t12600 = v_line_12326; Value _t12601[] = {_t12597, _t12598, _t12599, _t12600}; k_tailcall(_t12596, _t12601, 4, NULL, NULL, 0, 1394); }) : ({ Value _t12602 = ({ Value _t12603 = v_name_12322; Value _t12604 = k_string_n("ok", 2); k_binary(KOP_EQ, _t12603, _t12604, 1394); }); if (_t12602.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12602.i ? ({ Value _t12605 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12606 = k_string_n("ok", 2); Value _t12607 = ({ Value _t12608 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12609 = k_string_n("ok", 2); Value _t12610 = ({ Value _t12611 = v_args_12323; Value _t12612 = k_int(0LL); k_index(_t12611, _t12612, 0, 1394); }); Value _t12613[] = {_t12609, _t12610}; k_apply(_t12608, _t12613, 2, NULL, NULL, 0, 1394); }); Value _t12614[] = {_t12606, _t12607}; k_tailcall(_t12605, _t12614, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12615 = ({ Value _t12616 = v_name_12322; Value _t12617 = k_string_n("err", 3); k_binary(KOP_EQ, _t12616, _t12617, 1394); }); if (_t12615.kind != K_BOOL) k_error(1394, "if condition must be true or false"); (_t12615.i ? ({ Value _t12618 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12619 = k_string_n("ok", 2); Value _t12620 = ({ Value _t12621 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12622 = k_string_n("err", 3); Value _t12623 = ({ Value _t12624 = v_args_12323; Value _t12625 = k_int(0LL); k_index(_t12624, _t12625, 0, 1394); }); Value _t12626[] = {_t12622, _t12623}; k_apply(_t12621, _t12626, 2, NULL, NULL, 0, 1394); }); Value _t12627[] = {_t12619, _t12620}; k_tailcall(_t12618, _t12627, 2, NULL, NULL, 0, 1394); }) : ({ Value _t12628 = k_bound(g_m1_make_tag, "make_tag", 1394); Value _t12629 = k_string_n("err", 3); Value _t12630 = ({ Value _t12631 = k_string_n("unknown built-in ", 17); Value _t12632 = v_name_12322; k_binary(KOP_CONCAT, _t12631, _t12632, 1394); }); Value _t12633[] = {_t12629, _t12630}; k_tailcall(_t12628, _t12633, 2, NULL, NULL, 0, 1394); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); })); }); });
    }
    _next388: ;
    k_no_match("dispatch_builtin", args, 5, 1393);
    return k_nap();
}

static Value fn_m1_wrap_tagged(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_result_12633 = k_nap();
        Value _t12635 = args[0];
        v_result_12633 = _t12635;
        return ({ Value _t12636 = k_bound(g_m1_make_tag, "make_tag", 1396); Value _t12637 = k_string_n("ok", 2); Value _t12638 = v_result_12633; Value _t12639[] = {_t12637, _t12638}; k_tailcall(_t12636, _t12639, 2, NULL, NULL, 0, 1396); });
    }
    _next389: ;
    k_no_match("wrap_tagged", args, 1, 1396);
    return k_nap();
}

static Value fn_m1_builtin_kana(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_args_12639 = k_nap();
        Value _t12641 = args[0];
        v_args_12639 = _t12641;
        return ({ (void)(({ Value _t12642 = ({ Value _t12643 = k_bound(g_m1_show_value, "show_value", 1399); Value _t12644 = ({ Value _t12645 = v_args_12639; Value _t12646 = k_int(0LL); k_index(_t12645, _t12646, 0, 1399); }); Value _t12647[] = {_t12644}; k_apply(_t12643, _t12647, 1, NULL, NULL, 0, 1399); }); Value _t12648 = g_b_m1_kana; Value _t12649[] = {_t12642}; k_apply(_t12648, _t12649, 1, NULL, NULL, 0, 1399); })); ({ Value _t12650 = k_bound(g_m1_make_tag, "make_tag", 1400); Value _t12651 = k_string_n("ok", 2); Value _t12652 = k_bound(g_m1_nap_value, "nap_value", 1400); Value _t12653[] = {_t12651, _t12652}; k_tailcall(_t12650, _t12653, 2, NULL, NULL, 0, 1400); }); });
    }
    _next390: ;
    k_no_match("builtin_kana", args, 1, 1398);
    return k_nap();
}

static Value fn_m1_builtin_sleep(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_args_12653 = k_nap();
        Value _t12655 = args[0];
        v_args_12653 = _t12655;
        return ({ (void)(({ Value _t12656 = ({ Value _t12657 = k_bound(g_m1_is_tagged, "is_tagged", 1403); Value _t12658 = ({ Value _t12659 = v_args_12653; Value _t12660 = k_int(0LL); k_index(_t12659, _t12660, 0, 1403); }); Value _t12661 = k_string_n("duration", 8); Value _t12662[] = {_t12658, _t12661}; k_apply(_t12657, _t12662, 2, NULL, NULL, 0, 1403); }); if (_t12656.kind != K_BOOL) k_error(1403, "if condition must be true or false"); (_t12656.i ? ({ Value _t12663 = g_b_m1_sleep; Value _t12664 = ({ Value _t12665 = ({ Value _t12667 = v_args_12653; Value _t12668 = k_int(0LL); k_index(_t12667, _t12668, 0, 1403); }); Value _t12666 = k_string_n("seconds", 7); k_index(_t12665, _t12666, 0, 1403); }); Value _t12669[] = {_t12664}; k_apply(_t12663, _t12669, 1, NULL, NULL, 0, 1403); }) : ({ Value _t12670 = g_b_m1_sleep; Value _t12671 = ({ Value _t12672 = v_args_12653; Value _t12673 = k_int(0LL); k_index(_t12672, _t12673, 0, 1403); }); Value _t12674[] = {_t12671}; k_apply(_t12670, _t12674, 1, NULL, NULL, 0, 1403); })); })); ({ Value _t12675 = k_bound(g_m1_make_tag, "make_tag", 1404); Value _t12676 = k_string_n("ok", 2); Value _t12677 = k_bound(g_m1_nap_value, "nap_value", 1404); Value _t12678[] = {_t12676, _t12677}; k_tailcall(_t12675, _t12678, 2, NULL, NULL, 0, 1404); }); });
    }
    _next391: ;
    k_no_match("builtin_sleep", args, 1, 1402);
    return k_nap();
}

static Value fn_m1_builtin_len(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_args_12678 = k_nap();
        Value v_module_12679 = k_nap();
        Value _t12681 = args[0];
        v_args_12678 = _t12681;
        Value _t12682 = args[1];
        v_module_12679 = _t12682;
        return ({  ({ Value _t12683 = ({ Value _t12684 = ({ Value _t12686 = ({ Value _t12688 = ({ Value _t12690 = k_bound(g_m1_kind_of, "kind_of", 1407); Value _t12691 = ({ Value _t12692 = v_args_12678; Value _t12693 = k_int(0LL); k_index(_t12692, _t12693, 0, 1407); }); Value _t12694[] = {_t12691}; k_apply(_t12690, _t12694, 1, NULL, NULL, 0, 1407); }); Value _t12689 = k_string_n("string", 6); k_binary(KOP_EQ, _t12688, _t12689, 1407); }); int _t12687 = k_need_bool(_t12686, "and", 1407); (_t12687 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t12695 = g_b_m1_has; Value _t12696 = ({ Value _t12697 = v_module_12679; Value _t12698 = k_string_n("presets", 7); k_index(_t12697, _t12698, 0, 1407); }); Value _t12699 = k_string_n("string_index", 12); Value _t12700[] = {_t12696, _t12699}; k_apply(_t12695, _t12700, 2, NULL, NULL, 0, 1407); }), "and", 1407))); }); int _t12685 = k_need_bool(_t12684, "and", 1407); (_t12685 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t12701 = ({ Value _t12703 = ({ Value _t12705 = v_module_12679; Value _t12706 = k_string_n("presets", 7); k_index(_t12705, _t12706, 0, 1407); }); Value _t12704 = k_string_n("string_index", 12); k_index(_t12703, _t12704, 0, 1407); }); Value _t12702 = k_string_n("byte", 4); k_binary(KOP_EQ, _t12701, _t12702, 1407); }), "and", 1407))); }); if (_t12683.kind != K_BOOL) k_error(1407, "if condition must be true or false"); (_t12683.i ? ({ Value _t12707 = k_bound(g_m1_make_tag, "make_tag", 1407); Value _t12708 = k_string_n("ok", 2); Value _t12709 = ({ Value _t12710 = g_b_m1_len; Value _t12711 = ({ Value _t12712 = g_b_m1_bytes; Value _t12713 = ({ Value _t12714 = v_args_12678; Value _t12715 = k_int(0LL); k_index(_t12714, _t12715, 0, 1407); }); Value _t12716[] = {_t12713}; k_apply(_t12712, _t12716, 1, NULL, NULL, 0, 1407); }); Value _t12717[] = {_t12711}; k_apply(_t12710, _t12717, 1, NULL, NULL, 0, 1407); }); Value _t12718[] = {_t12708, _t12709}; k_tailcall(_t12707, _t12718, 2, NULL, NULL, 0, 1407); }) : ({ Value _t12719 = k_bound(g_m1_make_tag, "make_tag", 1407); Value _t12720 = k_string_n("ok", 2); Value _t12721 = ({ Value _t12722 = g_b_m1_len; Value _t12723 = ({ Value _t12724 = v_args_12678; Value _t12725 = k_int(0LL); k_index(_t12724, _t12725, 0, 1407); }); Value _t12726[] = {_t12723}; k_apply(_t12722, _t12726, 1, NULL, NULL, 0, 1407); }); Value _t12727[] = {_t12720, _t12721}; k_tailcall(_t12719, _t12727, 2, NULL, NULL, 0, 1407); })); }); });
    }
    _next392: ;
    k_no_match("builtin_len", args, 2, 1406);
    return k_nap();
}

static Value fn_m1_builtin_push(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_args_12727 = k_nap();
        Value _t12729 = args[0];
        v_args_12727 = _t12729;
        return ({ (void)(({ Value _t12730 = g_b_m1_push; Value _t12731 = ({ Value _t12732 = v_args_12727; Value _t12733 = k_int(0LL); k_index(_t12732, _t12733, 0, 1410); }); Value _t12734 = ({ Value _t12735 = v_args_12727; Value _t12736 = k_int(1LL); k_index(_t12735, _t12736, 0, 1410); }); Value _t12737[] = {_t12731, _t12734}; k_apply(_t12730, _t12737, 2, NULL, NULL, 0, 1410); })); ({ Value _t12738 = k_bound(g_m1_make_tag, "make_tag", 1411); Value _t12739 = k_string_n("ok", 2); Value _t12740 = k_bound(g_m1_nap_value, "nap_value", 1411); Value _t12741[] = {_t12739, _t12740}; k_tailcall(_t12738, _t12741, 2, NULL, NULL, 0, 1411); }); });
    }
    _next393: ;
    k_no_match("builtin_push", args, 1, 1409);
    return k_nap();
}

static Value fn_m1_compare_values(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_a_12741 = k_nap();
        Value v_b_12742 = k_nap();
        Value _t12744 = args[0];
        v_a_12741 = _t12744;
        Value _t12745 = args[1];
        v_b_12742 = _t12745;
        return ({  ({ Value _t12746 = ({ Value _t12747 = k_bound(g_m1_strict_eq, "strict_eq", 1414); Value _t12748 = v_a_12741; Value _t12749 = v_b_12742; Value _t12750[] = {_t12748, _t12749}; k_apply(_t12747, _t12750, 2, NULL, NULL, 0, 1414); }); if (_t12746.kind != K_BOOL) k_error(1414, "if condition must be true or false"); (_t12746.i ? k_int(0LL) : ({ Value _t12751 = ({ Value _t12752 = ({ Value _t12754 = k_bound(g_m1_kind_of, "kind_of", 1414); Value _t12755 = v_a_12741; Value _t12756[] = {_t12755}; k_apply(_t12754, _t12756, 1, NULL, NULL, 0, 1414); }); Value _t12753 = k_string_n("bool", 4); k_binary(KOP_EQ, _t12752, _t12753, 1414); }); if (_t12751.kind != K_BOOL) k_error(1414, "if condition must be true or false"); (_t12751.i ? ({ Value _t12757 = k_bound(g_m1_compare_bools, "compare_bools", 1414); Value _t12758 = v_a_12741; Value _t12759 = v_b_12742; Value _t12760[] = {_t12758, _t12759}; k_tailcall(_t12757, _t12760, 2, NULL, NULL, 0, 1414); }) : ({ Value _t12761 = ({ Value _t12762 = v_a_12741; Value _t12763 = v_b_12742; k_binary(KOP_LT, _t12762, _t12763, 1414); }); if (_t12761.kind != K_BOOL) k_error(1414, "if condition must be true or false"); (_t12761.i ? ({ Value _t12764 = k_int(0LL); Value _t12765 = k_int(1LL); k_binary(KOP_SUB, _t12764, _t12765, 1414); }) : k_int(1LL)); })); })); }); });
    }
    _next394: ;
    k_no_match("compare_values", args, 2, 1413);
    return k_nap();
}

static Value fn_m1_compare_bools(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_a_12765 = k_nap();
        Value v_b_12766 = k_nap();
        Value _t12768 = args[0];
        v_a_12765 = _t12768;
        Value _t12769 = args[1];
        v_b_12766 = _t12769;
        return ({ Value _t12770 = ({ Value _t12771 = v_a_12765; Value _t12772 = k_bool(0); k_binary(KOP_EQ, _t12771, _t12772, 1416); }); if (_t12770.kind != K_BOOL) k_error(1416, "if condition must be true or false"); (_t12770.i ? ({ Value _t12773 = k_int(0LL); Value _t12774 = k_int(1LL); k_binary(KOP_SUB, _t12773, _t12774, 1416); }) : k_int(1LL)); });
    }
    _next395: ;
    k_no_match("compare_bools", args, 2, 1416);
    return k_nap();
}

static Value fn_m1_insert_sorted(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_xs_12774 = k_nap();
        Value v_value_12775 = k_nap();
        Value _t12777 = args[0];
        v_xs_12774 = _t12777;
        Value _t12778 = args[1];
        v_value_12775 = _t12778;
        return ({  ({ Value _t12779 = ({ Value _t12780 = v_xs_12774; Value _t12781 = ({ Value _t12782[] = {k_nap()}; k_list_from(_t12782, 0); }); k_binary(KOP_EQ, _t12780, _t12781, 1419); }); if (_t12779.kind != K_BOOL) k_error(1419, "if condition must be true or false"); (_t12779.i ? ({ Value _t12783 = v_value_12775; Value _t12784[] = {_t12783}; k_list_from(_t12784, 1); }) : ({ Value _t12785 = ({ Value _t12786 = ({ Value _t12788 = k_bound(g_m1_compare_values, "compare_values", 1419); Value _t12789 = v_value_12775; Value _t12790 = ({ Value _t12791 = v_xs_12774; Value _t12792 = k_int(0LL); k_index(_t12791, _t12792, 0, 1419); }); Value _t12793[] = {_t12789, _t12790}; k_apply(_t12788, _t12793, 2, NULL, NULL, 0, 1419); }); Value _t12787 = k_int(0LL); k_binary(KOP_LE, _t12786, _t12787, 1419); }); if (_t12785.kind != K_BOOL) k_error(1419, "if condition must be true or false"); (_t12785.i ? ({ Value _t12794 = ({ Value _t12796 = v_value_12775; Value _t12797[] = {_t12796}; k_list_from(_t12797, 1); }); Value _t12795 = v_xs_12774; k_binary(KOP_CONCAT, _t12794, _t12795, 1419); }) : ({ Value _t12798 = ({ Value _t12800 = ({ Value _t12801 = v_xs_12774; Value _t12802 = k_int(0LL); k_index(_t12801, _t12802, 0, 1419); }); Value _t12803[] = {_t12800}; k_list_from(_t12803, 1); }); Value _t12799 = ({ Value _t12804 = k_bound(g_m1_insert_sorted, "insert_sorted", 1419); Value _t12805 = ({ Value _t12806 = g_b_m1_slice; Value _t12807 = v_xs_12774; Value _t12808 = k_int(1LL); Value _t12809 = ({ Value _t12810 = g_b_m1_len; Value _t12811 = v_xs_12774; Value _t12812[] = {_t12811}; k_apply(_t12810, _t12812, 1, NULL, NULL, 0, 1419); }); Value _t12813[] = {_t12807, _t12808, _t12809}; k_apply(_t12806, _t12813, 3, NULL, NULL, 0, 1419); }); Value _t12814 = v_value_12775; Value _t12815[] = {_t12805, _t12814}; k_apply(_t12804, _t12815, 2, NULL, NULL, 0, 1419); }); k_binary(KOP_CONCAT, _t12798, _t12799, 1419); })); })); }); });
    }
    _next396: ;
    k_no_match("insert_sorted", args, 2, 1418);
    return k_nap();
}

static Value fn_m1_builtin_sort(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_args_12815 = k_nap();
        Value v_line_12816 = k_nap();
        Value _t12818 = args[0];
        v_args_12815 = _t12818;
        Value _t12819 = args[1];
        v_line_12816 = _t12819;
        return ({ Value _t12820 = ({ Value _t12821 = v_args_12815; Value _t12822 = k_int(0LL); k_index(_t12821, _t12822, 0, 1422); }); Value v_xs_12822 = k_nap(); Value _t12824 = _t12820; v_xs_12822 = _t12824; ({ Value _t12825 = ({ Value _t12826 = ({ Value _t12828 = k_bound(g_m1_kind_of, "kind_of", 1423); Value _t12829 = v_xs_12822; Value _t12830[] = {_t12829}; k_apply(_t12828, _t12830, 1, NULL, NULL, 0, 1423); }); Value _t12827 = k_string_n("list", 4); k_binary(KOP_EQ, _t12826, _t12827, 1423); }); if (_t12825.kind != K_BOOL) k_error(1423, "if condition must be true or false"); (_t12825.i ? ({ Value _t12831 = k_bound(g_m1_make_tag, "make_tag", 1423); Value _t12832 = k_string_n("ok", 2); Value _t12833 = ({ Value _t12834 = k_bound(g_m0_fold, "fold", 1423); Value _t12835 = k_bound(g_m1_insert_sorted, "insert_sorted", 1423); Value _t12836 = ({ Value _t12837[] = {k_nap()}; k_list_from(_t12837, 0); }); Value _t12838 = v_xs_12822; Value _t12839[] = {_t12835, _t12836, _t12838}; k_apply(_t12834, _t12839, 3, NULL, NULL, 0, 1423); }); Value _t12840[] = {_t12832, _t12833}; k_tailcall(_t12831, _t12840, 2, NULL, NULL, 0, 1423); }) : ({ Value _t12841 = k_bound(g_m1_make_tag, "make_tag", 1423); Value _t12842 = k_string_n("err", 3); Value _t12843 = k_string_n("sort needs a list", 17); Value _t12844[] = {_t12842, _t12843}; k_tailcall(_t12841, _t12844, 2, NULL, NULL, 0, 1423); })); }); });
    }
    _next397: ;
    k_no_match("builtin_sort", args, 2, 1421);
    return k_nap();
}

static Value fn_lambda_30(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_pair_12884 = k_nap();
        Value _t12886 = args[0];
        v_pair_12884 = _t12886;
        return ({ Value _t12887 = v_pair_12884; Value _t12888 = k_int(1LL); k_index(_t12887, _t12888, 0, 1428); });
    }
    _next399: ;
    k_no_match("<lambda>", args, 1, 1428);
    return k_nap();
}

static Value fn_m1_builtin_sort_by(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_args_12844 = k_nap();
        Value v_env_12845 = k_nap();
        Value v_module_12846 = k_nap();
        Value v_line_12847 = k_nap();
        Value _t12849 = args[0];
        v_args_12844 = _t12849;
        Value _t12850 = args[1];
        v_env_12845 = _t12850;
        Value _t12851 = args[2];
        v_module_12846 = _t12851;
        Value _t12852 = args[3];
        v_line_12847 = _t12852;
        return ({ Value _t12853 = ({ Value _t12854 = ({ Value _t12855 = k_bound(g_m1_sort_pairs, "sort_pairs", 1426); Value _t12856 = ({ Value _t12857 = v_args_12844; Value _t12858 = k_int(0LL); k_index(_t12857, _t12858, 0, 1426); }); Value _t12859 = ({ Value _t12860 = v_args_12844; Value _t12861 = k_int(1LL); k_index(_t12860, _t12861, 0, 1426); }); Value _t12862 = v_env_12845; Value _t12863 = v_module_12846; Value _t12864 = v_line_12847; Value _t12865 = k_int(0LL); Value _t12866 = ({ Value _t12867[] = {k_nap()}; k_list_from(_t12867, 0); }); Value _t12868[] = {_t12856, _t12859, _t12862, _t12863, _t12864, _t12865, _t12866}; k_apply(_t12855, _t12868, 7, NULL, NULL, 0, 1426); }); k_propagate(_t12854, 1426); }); Value v_pairs_12868 = k_nap(); Value _t12870 = _t12853; v_pairs_12868 = _t12870; Value _t12871 = ({ Value _t12872 = k_bound(g_m0_fold, "fold", 1427); Value _t12873 = k_bound(g_m1_insert_pair, "insert_pair", 1427); Value _t12874 = ({ Value _t12875[] = {k_nap()}; k_list_from(_t12875, 0); }); Value _t12876 = v_pairs_12868; Value _t12877[] = {_t12873, _t12874, _t12876}; k_apply(_t12872, _t12877, 3, NULL, NULL, 0, 1427); }); Value v_sorted_12877 = k_nap(); Value _t12879 = _t12871; v_sorted_12877 = _t12879; ({ Value _t12880 = k_bound(g_m1_make_tag, "make_tag", 1428); Value _t12881 = k_string_n("ok", 2); Value _t12882 = ({ Value _t12883 = k_bound(g_m0_map, "map", 1428); Value _t12884 = k_make_func(fn_lambda_30, k_capture(0), 0, "<lambda>", 1, fn_lambda_30_params, NULL, NULL, NULL, 0, NULL, 0); Value _t12889 = v_sorted_12877; Value _t12890[] = {_t12884, _t12889}; k_apply(_t12883, _t12890, 2, NULL, NULL, 0, 1428); }); Value _t12891[] = {_t12881, _t12882}; k_tailcall(_t12880, _t12891, 2, NULL, NULL, 0, 1428); }); });
    }
    _next398: ;
    k_no_match("builtin_sort_by", args, 4, 1425);
    return k_nap();
}

static Value fn_m1_sort_pairs(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_f_12891 = k_nap();
        Value v_xs_12892 = k_nap();
        Value v_env_12893 = k_nap();
        Value v_module_12894 = k_nap();
        Value v_line_12895 = k_nap();
        Value v_i_12896 = k_nap();
        Value v_acc_12897 = k_nap();
        Value _t12899 = args[0];
        v_f_12891 = _t12899;
        Value _t12900 = args[1];
        v_xs_12892 = _t12900;
        Value _t12901 = args[2];
        v_env_12893 = _t12901;
        Value _t12902 = args[3];
        v_module_12894 = _t12902;
        Value _t12903 = args[4];
        v_line_12895 = _t12903;
        Value _t12904 = args[5];
        v_i_12896 = _t12904;
        Value _t12905 = args[6];
        v_acc_12897 = _t12905;
        return ({  ({ Value _t12906 = ({ Value _t12907 = v_i_12896; Value _t12908 = ({ Value _t12909 = g_b_m1_len; Value _t12910 = v_xs_12892; Value _t12911[] = {_t12910}; k_apply(_t12909, _t12911, 1, NULL, NULL, 0, 1431); }); k_binary(KOP_GE, _t12907, _t12908, 1431); }); if (_t12906.kind != K_BOOL) k_error(1431, "if condition must be true or false"); (_t12906.i ? ({ Value _t12912 = k_bound(g_m1_make_tag, "make_tag", 1431); Value _t12913 = k_string_n("ok", 2); Value _t12914 = v_acc_12897; Value _t12915[] = {_t12913, _t12914}; k_tailcall(_t12912, _t12915, 2, NULL, NULL, 0, 1431); }) : ({ Value _t12916 = k_bound(g_m1_sort_pair_more, "sort_pair_more", 1431); Value _t12917 = v_f_12891; Value _t12918 = v_xs_12892; Value _t12919 = v_env_12893; Value _t12920 = v_module_12894; Value _t12921 = v_line_12895; Value _t12922 = v_i_12896; Value _t12923 = v_acc_12897; Value _t12924[] = {_t12917, _t12918, _t12919, _t12920, _t12921, _t12922, _t12923}; k_tailcall(_t12916, _t12924, 7, NULL, NULL, 0, 1431); })); }); });
    }
    _next400: ;
    k_no_match("sort_pairs", args, 7, 1430);
    return k_nap();
}

static Value fn_m1_sort_pair_more(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_f_12924 = k_nap();
        Value v_xs_12925 = k_nap();
        Value v_env_12926 = k_nap();
        Value v_module_12927 = k_nap();
        Value v_line_12928 = k_nap();
        Value v_i_12929 = k_nap();
        Value v_acc_12930 = k_nap();
        Value _t12932 = args[0];
        v_f_12924 = _t12932;
        Value _t12933 = args[1];
        v_xs_12925 = _t12933;
        Value _t12934 = args[2];
        v_env_12926 = _t12934;
        Value _t12935 = args[3];
        v_module_12927 = _t12935;
        Value _t12936 = args[4];
        v_line_12928 = _t12936;
        Value _t12937 = args[5];
        v_i_12929 = _t12937;
        Value _t12938 = args[6];
        v_acc_12930 = _t12938;
        return ({ Value _t12939 = ({ Value _t12940 = ({ Value _t12941 = k_bound(g_m1_apply_function, "apply_function", 1434); Value _t12942 = v_f_12924; Value _t12943 = ({ Value _t12944 = ({ Value _t12945 = v_xs_12925; Value _t12946 = v_i_12929; k_index(_t12945, _t12946, 0, 1434); }); Value _t12947[] = {_t12944}; k_list_from(_t12947, 1); }); Value _t12948 = ({ Value _t12949[] = {k_nap()}; Value _t12950[] = {k_nap()}; k_dict_from(_t12949, _t12950, 0, 1434); }); Value _t12951 = v_env_12926; Value _t12952 = v_module_12927; Value _t12953 = v_line_12928; Value _t12954[] = {_t12942, _t12943, _t12948, _t12951, _t12952, _t12953}; k_apply(_t12941, _t12954, 6, NULL, NULL, 0, 1434); }); k_propagate(_t12940, 1434); }); Value v_key_12954 = k_nap(); Value _t12956 = _t12939; v_key_12954 = _t12956; (void)(({ Value _t12957 = g_b_m1_push; Value _t12958 = v_acc_12930; Value _t12959 = ({ Value _t12960 = ({ Value _t12962 = v_key_12954; Value _t12963[] = {_t12962}; k_list_from(_t12963, 1); }); Value _t12961 = ({ Value _t12964 = ({ Value _t12965 = v_xs_12925; Value _t12966 = v_i_12929; k_index(_t12965, _t12966, 0, 1435); }); Value _t12967[] = {_t12964}; k_list_from(_t12967, 1); }); k_binary(KOP_CONCAT, _t12960, _t12961, 1435); }); Value _t12968[] = {_t12958, _t12959}; k_apply(_t12957, _t12968, 2, NULL, NULL, 0, 1435); })); ({ Value _t12969 = k_bound(g_m1_sort_pairs, "sort_pairs", 1436); Value _t12970 = v_f_12924; Value _t12971 = v_xs_12925; Value _t12972 = v_env_12926; Value _t12973 = v_module_12927; Value _t12974 = v_line_12928; Value _t12975 = ({ Value _t12976 = v_i_12929; Value _t12977 = k_int(1LL); k_binary(KOP_ADD, _t12976, _t12977, 1436); }); Value _t12978 = v_acc_12930; Value _t12979[] = {_t12970, _t12971, _t12972, _t12973, _t12974, _t12975, _t12978}; k_tailcall(_t12969, _t12979, 7, NULL, NULL, 0, 1436); }); });
    }
    _next401: ;
    k_no_match("sort_pair_more", args, 7, 1433);
    return k_nap();
}

static Value fn_m1_insert_pair(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_acc_12979 = k_nap();
        Value v_pair_12980 = k_nap();
        Value _t12982 = args[0];
        v_acc_12979 = _t12982;
        Value _t12983 = args[1];
        v_pair_12980 = _t12983;
        return ({  ({ Value _t12984 = ({ Value _t12985 = v_acc_12979; Value _t12986 = ({ Value _t12987[] = {k_nap()}; k_list_from(_t12987, 0); }); k_binary(KOP_EQ, _t12985, _t12986, 1439); }); if (_t12984.kind != K_BOOL) k_error(1439, "if condition must be true or false"); (_t12984.i ? ({ Value _t12988 = v_pair_12980; Value _t12989[] = {_t12988}; k_list_from(_t12989, 1); }) : ({ Value _t12990 = ({ Value _t12991 = ({ Value _t12993 = k_bound(g_m1_compare_values, "compare_values", 1439); Value _t12994 = ({ Value _t12995 = v_pair_12980; Value _t12996 = k_int(0LL); k_index(_t12995, _t12996, 0, 1439); }); Value _t12997 = ({ Value _t12998 = ({ Value _t13000 = v_acc_12979; Value _t13001 = k_int(0LL); k_index(_t13000, _t13001, 0, 1439); }); Value _t12999 = k_int(0LL); k_index(_t12998, _t12999, 0, 1439); }); Value _t13002[] = {_t12994, _t12997}; k_apply(_t12993, _t13002, 2, NULL, NULL, 0, 1439); }); Value _t12992 = k_int(0LL); k_binary(KOP_LE, _t12991, _t12992, 1439); }); if (_t12990.kind != K_BOOL) k_error(1439, "if condition must be true or false"); (_t12990.i ? ({ Value _t13003 = ({ Value _t13005 = v_pair_12980; Value _t13006[] = {_t13005}; k_list_from(_t13006, 1); }); Value _t13004 = v_acc_12979; k_binary(KOP_CONCAT, _t13003, _t13004, 1439); }) : ({ Value _t13007 = ({ Value _t13009 = ({ Value _t13010 = v_acc_12979; Value _t13011 = k_int(0LL); k_index(_t13010, _t13011, 0, 1439); }); Value _t13012[] = {_t13009}; k_list_from(_t13012, 1); }); Value _t13008 = ({ Value _t13013 = k_bound(g_m1_insert_pair, "insert_pair", 1439); Value _t13014 = ({ Value _t13015 = g_b_m1_slice; Value _t13016 = v_acc_12979; Value _t13017 = k_int(1LL); Value _t13018 = ({ Value _t13019 = g_b_m1_len; Value _t13020 = v_acc_12979; Value _t13021[] = {_t13020}; k_apply(_t13019, _t13021, 1, NULL, NULL, 0, 1439); }); Value _t13022[] = {_t13016, _t13017, _t13018}; k_apply(_t13015, _t13022, 3, NULL, NULL, 0, 1439); }); Value _t13023 = v_pair_12980; Value _t13024[] = {_t13014, _t13023}; k_apply(_t13013, _t13024, 2, NULL, NULL, 0, 1439); }); k_binary(KOP_CONCAT, _t13007, _t13008, 1439); })); })); }); });
    }
    _next402: ;
    k_no_match("insert_pair", args, 2, 1438);
    return k_nap();
}

static Value fn_m1_make_interp(Value *captured, Value *args) {
    (void)captured;
    {
        Value _t13025 = args[0];
        return ({ Value _t13026 = ({ Value _t13027[] = {k_nap()}; Value _t13028[] = {k_nap()}; k_dict_from(_t13027, _t13028, 0, 1479); }); Value v_d_13028 = k_nap(); Value _t13030 = _t13026; v_d_13028 = _t13030; Value _t13031 = v_d_13028; Value _t13032 = k_string_n("cache", 5); Value _t13033 = ({ Value _t13034[] = {k_nap()}; Value _t13035[] = {k_nap()}; k_dict_from(_t13034, _t13035, 0, 1480); }); k_mutate(_t13031, _t13032, _t13033, 1480); Value _t13036 = v_d_13028; Value _t13037 = k_string_n("loading", 7); Value _t13038 = ({ Value _t13039[] = {k_nap()}; k_list_from(_t13039, 0); }); k_mutate(_t13036, _t13037, _t13038, 1481); Value _t13040 = v_d_13028; Value _t13041 = k_string_n("stdlib", 6); Value _t13042 = k_bound(g_m1_nap_value, "nap_value", 1482); k_mutate(_t13040, _t13041, _t13042, 1482); v_d_13028; });
    }
    _next403: ;
    k_no_match("make_interp", args, 1, 1478);
    return k_nap();
}

static Value fn_m1_stdlib_globals(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_13042 = k_nap();
        Value _t13044 = args[0];
        v_state_13042 = _t13044;
        return ({  ({ Value _t13045 = ({ Value _t13046 = k_bound(g_m1_is_nap, "is_nap", 1486); Value _t13047 = ({ Value _t13048 = v_state_13042; Value _t13049 = k_string_n("stdlib", 6); k_index(_t13048, _t13049, 0, 1486); }); Value _t13050[] = {_t13047}; k_apply(_t13046, _t13050, 1, NULL, NULL, 0, 1486); }); if (_t13045.kind != K_BOOL) k_error(1486, "if condition must be true or false"); (_t13045.i ? ({ Value _t13051 = k_bound(g_m1_load_stdlib, "load_stdlib", 1486); Value _t13052 = v_state_13042; Value _t13053[] = {_t13052}; k_tailcall(_t13051, _t13053, 1, NULL, NULL, 0, 1486); }) : ({ Value _t13054 = k_bound(g_m1_make_tag, "make_tag", 1486); Value _t13055 = k_string_n("ok", 2); Value _t13056 = ({ Value _t13057 = v_state_13042; Value _t13058 = k_string_n("stdlib", 6); k_index(_t13057, _t13058, 0, 1486); }); Value _t13059[] = {_t13055, _t13056}; k_tailcall(_t13054, _t13059, 2, NULL, NULL, 0, 1486); })); }); });
    }
    _next404: ;
    k_no_match("stdlib_globals", args, 1, 1485);
    return k_nap();
}

static Value fn_m1_load_stdlib(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_13059 = k_nap();
        Value _t13061 = args[0];
        v_state_13059 = _t13061;
        return ({ Value _t13062 = ({ Value _t13063 = k_bound(g_m1_make_module, "make_module", 1489); Value _t13064 = k_string_n("_stdlib", 7); Value _t13065 = k_string_n("", 0); Value _t13066[] = {_t13064, _t13065}; k_apply(_t13063, _t13066, 2, NULL, NULL, 0, 1489); }); Value v_module_13066 = k_nap(); Value _t13068 = _t13062; v_module_13066 = _t13068; Value _t13069 = ({ Value _t13070 = ({ Value _t13071 = k_bound(g_m1_parse_program, "parse_program", 1490); Value _t13072 = k_bound(g_m1_stdlib_source, "stdlib_source", 1490); Value _t13073[] = {_t13072}; k_apply(_t13071, _t13073, 1, NULL, NULL, 0, 1490); }); k_propagate(_t13070, 1490); }); Value v_items_13073 = k_nap(); Value _t13075 = _t13069; v_items_13073 = _t13075; (void)(({ Value _t13076 = ({ Value _t13077 = k_bound(g_m1_process_items, "process_items", 1491); Value _t13078 = v_state_13059; Value _t13079 = v_module_13066; Value _t13080 = v_items_13073; Value _t13081 = k_bool(0); Value _t13082[] = {_t13078, _t13079, _t13080, _t13081}; k_apply(_t13077, _t13082, 4, NULL, NULL, 0, 1491); }); k_propagate(_t13076, 1491); })); Value _t13083 = v_state_13059; Value _t13084 = k_string_n("stdlib", 6); Value _t13085 = ({ Value _t13086 = v_module_13066; Value _t13087 = k_string_n("globals", 7); k_index(_t13086, _t13087, 0, 1492); }); k_mutate(_t13083, _t13084, _t13085, 1492); ({ Value _t13088 = k_bound(g_m1_make_tag, "make_tag", 1493); Value _t13089 = k_string_n("ok", 2); Value _t13090 = ({ Value _t13091 = v_module_13066; Value _t13092 = k_string_n("globals", 7); k_index(_t13091, _t13092, 0, 1493); }); Value _t13093[] = {_t13089, _t13090}; k_tailcall(_t13088, _t13093, 2, NULL, NULL, 0, 1493); }); });
    }
    _next405: ;
    k_no_match("load_stdlib", args, 1, 1488);
    return k_nap();
}

static Value fn_m1_dirname(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_path_13093 = k_nap();
        Value _t13095 = args[0];
        v_path_13093 = _t13095;
        return ({ Value _t13096 = ({ Value _t13097 = k_bound(g_m1_last_slash, "last_slash", 1496); Value _t13098 = v_path_13093; Value _t13099 = ({ Value _t13100 = ({ Value _t13102 = g_b_m1_len; Value _t13103 = v_path_13093; Value _t13104[] = {_t13103}; k_apply(_t13102, _t13104, 1, NULL, NULL, 0, 1496); }); Value _t13101 = k_int(1LL); k_binary(KOP_SUB, _t13100, _t13101, 1496); }); Value _t13105[] = {_t13098, _t13099}; k_apply(_t13097, _t13105, 2, NULL, NULL, 0, 1496); }); Value v_idx_13105 = k_nap(); Value _t13107 = _t13096; v_idx_13105 = _t13107; ({ Value _t13108 = ({ Value _t13109 = v_idx_13105; Value _t13110 = k_int(0LL); k_binary(KOP_LT, _t13109, _t13110, 1497); }); if (_t13108.kind != K_BOOL) k_error(1497, "if condition must be true or false"); (_t13108.i ? k_string_n(".", 1) : ({ Value _t13111 = ({ Value _t13112 = v_idx_13105; Value _t13113 = k_int(0LL); k_binary(KOP_EQ, _t13112, _t13113, 1497); }); if (_t13111.kind != K_BOOL) k_error(1497, "if condition must be true or false"); (_t13111.i ? k_string_n("/", 1) : ({ Value _t13114 = g_b_m1_slice; Value _t13115 = v_path_13093; Value _t13116 = k_int(0LL); Value _t13117 = v_idx_13105; Value _t13118[] = {_t13115, _t13116, _t13117}; k_tailcall(_t13114, _t13118, 3, NULL, NULL, 0, 1497); })); })); }); });
    }
    _next406: ;
    k_no_match("dirname", args, 1, 1495);
    return k_nap();
}

static Value fn_m1_last_slash(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_path_13118 = k_nap();
        Value v_i_13119 = k_nap();
        Value _t13121 = args[0];
        v_path_13118 = _t13121;
        Value _t13122 = args[1];
        v_i_13119 = _t13122;
        return ({  ({ Value _t13123 = ({ Value _t13124 = v_i_13119; Value _t13125 = k_int(0LL); k_binary(KOP_LT, _t13124, _t13125, 1500); }); if (_t13123.kind != K_BOOL) k_error(1500, "if condition must be true or false"); (_t13123.i ? ({ Value _t13126 = k_int(0LL); Value _t13127 = k_int(1LL); k_binary(KOP_SUB, _t13126, _t13127, 1500); }) : ({ Value _t13128 = ({ Value _t13129 = ({ Value _t13131 = v_path_13118; Value _t13132 = v_i_13119; k_index(_t13131, _t13132, 0, 1500); }); Value _t13130 = k_string_n("/", 1); k_binary(KOP_EQ, _t13129, _t13130, 1500); }); if (_t13128.kind != K_BOOL) k_error(1500, "if condition must be true or false"); (_t13128.i ? v_i_13119 : ({ Value _t13133 = k_bound(g_m1_last_slash, "last_slash", 1500); Value _t13134 = v_path_13118; Value _t13135 = ({ Value _t13136 = v_i_13119; Value _t13137 = k_int(1LL); k_binary(KOP_SUB, _t13136, _t13137, 1500); }); Value _t13138[] = {_t13134, _t13135}; k_tailcall(_t13133, _t13138, 2, NULL, NULL, 0, 1500); })); })); }); });
    }
    _next407: ;
    k_no_match("last_slash", args, 2, 1499);
    return k_nap();
}

static Value fn_m1_basename_noext(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_path_13138 = k_nap();
        Value _t13140 = args[0];
        v_path_13138 = _t13140;
        return ({ Value _t13141 = ({ Value _t13142 = g_b_m1_slice; Value _t13143 = v_path_13138; Value _t13144 = ({ Value _t13145 = ({ Value _t13147 = k_bound(g_m1_last_slash, "last_slash", 1503); Value _t13148 = v_path_13138; Value _t13149 = ({ Value _t13150 = ({ Value _t13152 = g_b_m1_len; Value _t13153 = v_path_13138; Value _t13154[] = {_t13153}; k_apply(_t13152, _t13154, 1, NULL, NULL, 0, 1503); }); Value _t13151 = k_int(1LL); k_binary(KOP_SUB, _t13150, _t13151, 1503); }); Value _t13155[] = {_t13148, _t13149}; k_apply(_t13147, _t13155, 2, NULL, NULL, 0, 1503); }); Value _t13146 = k_int(1LL); k_binary(KOP_ADD, _t13145, _t13146, 1503); }); Value _t13156 = ({ Value _t13157 = g_b_m1_len; Value _t13158 = v_path_13138; Value _t13159[] = {_t13158}; k_apply(_t13157, _t13159, 1, NULL, NULL, 0, 1503); }); Value _t13160[] = {_t13143, _t13144, _t13156}; k_apply(_t13142, _t13160, 3, NULL, NULL, 0, 1503); }); Value v_base_13160 = k_nap(); Value _t13162 = _t13141; v_base_13160 = _t13162; Value _t13163 = ({ Value _t13164 = k_bound(g_m1_last_dot, "last_dot", 1504); Value _t13165 = v_base_13160; Value _t13166 = ({ Value _t13167 = ({ Value _t13169 = g_b_m1_len; Value _t13170 = v_base_13160; Value _t13171[] = {_t13170}; k_apply(_t13169, _t13171, 1, NULL, NULL, 0, 1504); }); Value _t13168 = k_int(1LL); k_binary(KOP_SUB, _t13167, _t13168, 1504); }); Value _t13172[] = {_t13165, _t13166}; k_apply(_t13164, _t13172, 2, NULL, NULL, 0, 1504); }); Value v_dot_13172 = k_nap(); Value _t13174 = _t13163; v_dot_13172 = _t13174; ({ Value _t13175 = ({ Value _t13176 = v_dot_13172; Value _t13177 = k_int(0LL); k_binary(KOP_GT, _t13176, _t13177, 1505); }); if (_t13175.kind != K_BOOL) k_error(1505, "if condition must be true or false"); (_t13175.i ? ({ Value _t13178 = g_b_m1_slice; Value _t13179 = v_base_13160; Value _t13180 = k_int(0LL); Value _t13181 = v_dot_13172; Value _t13182[] = {_t13179, _t13180, _t13181}; k_tailcall(_t13178, _t13182, 3, NULL, NULL, 0, 1505); }) : v_base_13160); }); });
    }
    _next408: ;
    k_no_match("basename_noext", args, 1, 1502);
    return k_nap();
}

static Value fn_m1_last_dot(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_s_13182 = k_nap();
        Value v_i_13183 = k_nap();
        Value _t13185 = args[0];
        v_s_13182 = _t13185;
        Value _t13186 = args[1];
        v_i_13183 = _t13186;
        return ({  ({ Value _t13187 = ({ Value _t13188 = v_i_13183; Value _t13189 = k_int(0LL); k_binary(KOP_LT, _t13188, _t13189, 1508); }); if (_t13187.kind != K_BOOL) k_error(1508, "if condition must be true or false"); (_t13187.i ? ({ Value _t13190 = k_int(0LL); Value _t13191 = k_int(1LL); k_binary(KOP_SUB, _t13190, _t13191, 1508); }) : ({ Value _t13192 = ({ Value _t13193 = ({ Value _t13195 = v_s_13182; Value _t13196 = v_i_13183; k_index(_t13195, _t13196, 0, 1508); }); Value _t13194 = k_string_n(".", 1); k_binary(KOP_EQ, _t13193, _t13194, 1508); }); if (_t13192.kind != K_BOOL) k_error(1508, "if condition must be true or false"); (_t13192.i ? v_i_13183 : ({ Value _t13197 = k_bound(g_m1_last_dot, "last_dot", 1508); Value _t13198 = v_s_13182; Value _t13199 = ({ Value _t13200 = v_i_13183; Value _t13201 = k_int(1LL); k_binary(KOP_SUB, _t13200, _t13201, 1508); }); Value _t13202[] = {_t13198, _t13199}; k_tailcall(_t13197, _t13202, 2, NULL, NULL, 0, 1508); })); })); }); });
    }
    _next409: ;
    k_no_match("last_dot", args, 2, 1507);
    return k_nap();
}

static Value fn_m1_join_path(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_dir_13202 = k_nap();
        Value v_file_13203 = k_nap();
        Value _t13205 = args[0];
        v_dir_13202 = _t13205;
        Value _t13206 = args[1];
        v_file_13203 = _t13206;
        return ({  ({ Value _t13207 = ({ Value _t13208 = k_bound(g_m1_starts_at, "starts_at", 1511); Value _t13209 = v_file_13203; Value _t13210 = k_int(0LL); Value _t13211 = k_string_n("/", 1); Value _t13212[] = {_t13209, _t13210, _t13211}; k_apply(_t13208, _t13212, 3, NULL, NULL, 0, 1511); }); if (_t13207.kind != K_BOOL) k_error(1511, "if condition must be true or false"); (_t13207.i ? v_file_13203 : ({ Value _t13213 = ({ Value _t13215 = v_dir_13202; Value _t13216 = k_string_n("/", 1); k_binary(KOP_CONCAT, _t13215, _t13216, 1511); }); Value _t13214 = v_file_13203; k_binary(KOP_CONCAT, _t13213, _t13214, 1511); })); }); });
    }
    _next410: ;
    k_no_match("join_path", args, 2, 1510);
    return k_nap();
}

static Value fn_m1_load_file(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_13216 = k_nap();
        Value v_path_13217 = k_nap();
        Value _t13219 = args[0];
        v_state_13216 = _t13219;
        Value _t13220 = args[1];
        v_path_13217 = _t13220;
        return ({  ({ Value _t13221 = ({ Value _t13222 = g_b_m1_has; Value _t13223 = ({ Value _t13224 = v_state_13216; Value _t13225 = k_string_n("cache", 5); k_index(_t13224, _t13225, 0, 1514); }); Value _t13226 = v_path_13217; Value _t13227[] = {_t13223, _t13226}; k_apply(_t13222, _t13227, 2, NULL, NULL, 0, 1514); }); if (_t13221.kind != K_BOOL) k_error(1514, "if condition must be true or false"); (_t13221.i ? ({ Value _t13228 = k_bound(g_m1_make_tag, "make_tag", 1514); Value _t13229 = k_string_n("ok", 2); Value _t13230 = ({ Value _t13231 = ({ Value _t13233 = v_state_13216; Value _t13234 = k_string_n("cache", 5); k_index(_t13233, _t13234, 0, 1514); }); Value _t13232 = v_path_13217; k_index(_t13231, _t13232, 0, 1514); }); Value _t13235[] = {_t13229, _t13230}; k_tailcall(_t13228, _t13235, 2, NULL, NULL, 0, 1514); }) : ({ Value _t13236 = k_bound(g_m1_load_file_fresh, "load_file_fresh", 1514); Value _t13237 = v_state_13216; Value _t13238 = v_path_13217; Value _t13239[] = {_t13237, _t13238}; k_tailcall(_t13236, _t13239, 2, NULL, NULL, 0, 1514); })); }); });
    }
    _next411: ;
    k_no_match("load_file", args, 2, 1513);
    return k_nap();
}

static Value fn_m1_load_file_fresh(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_13239 = k_nap();
        Value v_path_13240 = k_nap();
        Value _t13242 = args[0];
        v_state_13239 = _t13242;
        Value _t13243 = args[1];
        v_path_13240 = _t13243;
        return ({ Value _t13244 = ({ Value _t13245 = g_b_m1_read; Value _t13246 = v_path_13240; Value _t13247[] = {_t13246}; k_apply(_t13245, _t13247, 1, NULL, NULL, 0, 1517); }); Value v_content_13247 = k_nap(); Value _t13249 = _t13244; v_content_13247 = _t13249; ({ Value _t13250 = ({ Value _t13251 = k_bound(g_m1_is_tagged, "is_tagged", 1518); Value _t13252 = v_content_13247; Value _t13253 = k_string_n("err", 3); Value _t13254[] = {_t13252, _t13253}; k_apply(_t13251, _t13254, 2, NULL, NULL, 0, 1518); }); if (_t13250.kind != K_BOOL) k_error(1518, "if condition must be true or false"); (_t13250.i ? ({ Value _t13255 = k_bound(g_m1_make_tag, "make_tag", 1518); Value _t13256 = k_string_n("err", 3); Value _t13257 = ({ Value _t13258 = k_string_n("no such file: ", 14); Value _t13259 = v_path_13240; k_binary(KOP_CONCAT, _t13258, _t13259, 1518); }); Value _t13260[] = {_t13256, _t13257}; k_tailcall(_t13255, _t13260, 2, NULL, NULL, 0, 1518); }) : ({ Value _t13261 = k_bound(g_m1_load_source, "load_source", 1518); Value _t13262 = v_state_13239; Value _t13263 = v_path_13240; Value _t13264 = ({ Value _t13265 = k_bound(g_m1_tagged_value, "tagged_value", 1518); Value _t13266 = v_content_13247; Value _t13267[] = {_t13266}; k_apply(_t13265, _t13267, 1, NULL, NULL, 0, 1518); }); Value _t13268[] = {_t13262, _t13263, _t13264}; k_tailcall(_t13261, _t13268, 3, NULL, NULL, 0, 1518); })); }); });
    }
    _next412: ;
    k_no_match("load_file_fresh", args, 2, 1516);
    return k_nap();
}

static Value fn_m1_load_source(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_13268 = k_nap();
        Value v_path_13269 = k_nap();
        Value v_src_13270 = k_nap();
        Value _t13272 = args[0];
        v_state_13268 = _t13272;
        Value _t13273 = args[1];
        v_path_13269 = _t13273;
        Value _t13274 = args[2];
        v_src_13270 = _t13274;
        return ({ Value _t13275 = ({ Value _t13276 = k_bound(g_m1_make_module, "make_module", 1521); Value _t13277 = ({ Value _t13278 = k_bound(g_m1_basename_noext, "basename_noext", 1521); Value _t13279 = v_path_13269; Value _t13280[] = {_t13279}; k_apply(_t13278, _t13280, 1, NULL, NULL, 0, 1521); }); Value _t13281 = v_path_13269; Value _t13282[] = {_t13277, _t13281}; k_apply(_t13276, _t13282, 2, NULL, NULL, 0, 1521); }); Value v_module_13282 = k_nap(); Value _t13284 = _t13275; v_module_13282 = _t13284; Value _t13285 = ({ Value _t13288 = v_state_13268; Value _t13289 = k_string_n("cache", 5); k_index(_t13288, _t13289, 0, 1522); }); Value _t13286 = v_path_13269; Value _t13287 = v_module_13282; k_mutate(_t13285, _t13286, _t13287, 1522); Value _t13290 = ({ Value _t13291 = ({ Value _t13292 = k_bound(g_m1_parse_program, "parse_program", 1523); Value _t13293 = v_src_13270; Value _t13294[] = {_t13293}; k_apply(_t13292, _t13294, 1, NULL, NULL, 0, 1523); }); k_propagate(_t13291, 1523); }); Value v_items_13294 = k_nap(); Value _t13296 = _t13290; v_items_13294 = _t13296; (void)(({ Value _t13297 = ({ Value _t13298 = k_bound(g_m1_process_items, "process_items", 1524); Value _t13299 = v_state_13268; Value _t13300 = v_module_13282; Value _t13301 = v_items_13294; Value _t13302 = k_bool(1); Value _t13303[] = {_t13299, _t13300, _t13301, _t13302}; k_apply(_t13298, _t13303, 4, NULL, NULL, 0, 1524); }); k_propagate(_t13297, 1524); })); ({ Value _t13304 = k_bound(g_m1_make_tag, "make_tag", 1525); Value _t13305 = k_string_n("ok", 2); Value _t13306 = v_module_13282; Value _t13307[] = {_t13305, _t13306}; k_tailcall(_t13304, _t13307, 2, NULL, NULL, 0, 1525); }); });
    }
    _next413: ;
    k_no_match("load_source", args, 3, 1520);
    return k_nap();
}

static Value fn_m1_process_items(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_13307 = k_nap();
        Value v_module_13308 = k_nap();
        Value v_items_13309 = k_nap();
        Value v_include_stdlib_13310 = k_nap();
        Value _t13312 = args[0];
        v_state_13307 = _t13312;
        Value _t13313 = args[1];
        v_module_13308 = _t13313;
        Value _t13314 = args[2];
        v_items_13309 = _t13314;
        Value _t13315 = args[3];
        v_include_stdlib_13310 = _t13315;
        return ({ (void)(({ Value _t13316 = v_include_stdlib_13310; if (_t13316.kind != K_BOOL) k_error(1528, "if condition must be true or false"); (_t13316.i ? ({ Value _t13317 = ({ Value _t13318 = k_bound(g_m1_copy_stdlib, "copy_stdlib", 1528); Value _t13319 = v_state_13307; Value _t13320 = v_module_13308; Value _t13321[] = {_t13319, _t13320}; k_apply(_t13318, _t13321, 2, NULL, NULL, 0, 1528); }); k_propagate(_t13317, 1528); }) : k_bound(g_m1_nap_value, "nap_value", 1528)); })); (void)(({ Value _t13322 = ({ Value _t13323 = k_bound(g_m1_process_presets_uses, "process_presets_uses", 1529); Value _t13324 = v_state_13307; Value _t13325 = v_module_13308; Value _t13326 = v_items_13309; Value _t13327 = k_int(0LL); Value _t13328[] = {_t13324, _t13325, _t13326, _t13327}; k_apply(_t13323, _t13328, 4, NULL, NULL, 0, 1529); }); k_propagate(_t13322, 1529); })); (void)(({ Value _t13329 = ({ Value _t13330 = k_bound(g_m1_process_defs, "process_defs", 1530); Value _t13331 = v_module_13308; Value _t13332 = v_items_13309; Value _t13333 = k_int(0LL); Value _t13334[] = {_t13331, _t13332, _t13333}; k_apply(_t13330, _t13334, 3, NULL, NULL, 0, 1530); }); k_propagate(_t13329, 1530); })); ({ Value _t13335 = k_bound(g_m1_process_consts_tests, "process_consts_tests", 1531); Value _t13336 = v_module_13308; Value _t13337 = v_items_13309; Value _t13338 = k_int(0LL); Value _t13339[] = {_t13336, _t13337, _t13338}; k_tailcall(_t13335, _t13339, 3, NULL, NULL, 0, 1531); }); });
    }
    _next414: ;
    k_no_match("process_items", args, 4, 1527);
    return k_nap();
}

static Value fn_m1_copy_stdlib(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_13339 = k_nap();
        Value v_module_13340 = k_nap();
        Value _t13342 = args[0];
        v_state_13339 = _t13342;
        Value _t13343 = args[1];
        v_module_13340 = _t13343;
        return ({ Value _t13344 = ({ Value _t13345 = ({ Value _t13346 = k_bound(g_m1_stdlib_globals, "stdlib_globals", 1534); Value _t13347 = v_state_13339; Value _t13348[] = {_t13347}; k_apply(_t13346, _t13348, 1, NULL, NULL, 0, 1534); }); k_propagate(_t13345, 1534); }); Value v_globals_13348 = k_nap(); Value _t13350 = _t13344; v_globals_13348 = _t13350; ({ Value _t13351 = k_bound(g_m1_copy_globals, "copy_globals", 1535); Value _t13352 = v_globals_13348; Value _t13353 = v_module_13340; Value _t13354 = ({ Value _t13355 = g_b_m1_keys; Value _t13356 = v_globals_13348; Value _t13357[] = {_t13356}; k_apply(_t13355, _t13357, 1, NULL, NULL, 0, 1535); }); Value _t13358 = k_int(0LL); Value _t13359[] = {_t13352, _t13353, _t13354, _t13358}; k_tailcall(_t13351, _t13359, 4, NULL, NULL, 0, 1535); }); });
    }
    _next415: ;
    k_no_match("copy_stdlib", args, 2, 1533);
    return k_nap();
}

static Value fn_m1_copy_globals(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_globals_13359 = k_nap();
        Value v_module_13360 = k_nap();
        Value v_names_13361 = k_nap();
        Value v_i_13362 = k_nap();
        Value _t13364 = args[0];
        v_globals_13359 = _t13364;
        Value _t13365 = args[1];
        v_module_13360 = _t13365;
        Value _t13366 = args[2];
        v_names_13361 = _t13366;
        Value _t13367 = args[3];
        v_i_13362 = _t13367;
        return ({  ({ Value _t13368 = ({ Value _t13369 = v_i_13362; Value _t13370 = ({ Value _t13371 = g_b_m1_len; Value _t13372 = v_names_13361; Value _t13373[] = {_t13372}; k_apply(_t13371, _t13373, 1, NULL, NULL, 0, 1538); }); k_binary(KOP_GE, _t13369, _t13370, 1538); }); if (_t13368.kind != K_BOOL) k_error(1538, "if condition must be true or false"); (_t13368.i ? ({ Value _t13374 = k_bound(g_m1_make_tag, "make_tag", 1538); Value _t13375 = k_string_n("ok", 2); Value _t13376 = k_bound(g_m1_nap_value, "nap_value", 1538); Value _t13377[] = {_t13375, _t13376}; k_tailcall(_t13374, _t13377, 2, NULL, NULL, 0, 1538); }) : ({ Value _t13378 = k_bound(g_m1_copy_global, "copy_global", 1538); Value _t13379 = v_globals_13359; Value _t13380 = v_module_13360; Value _t13381 = v_names_13361; Value _t13382 = v_i_13362; Value _t13383[] = {_t13379, _t13380, _t13381, _t13382}; k_tailcall(_t13378, _t13383, 4, NULL, NULL, 0, 1538); })); }); });
    }
    _next416: ;
    k_no_match("copy_globals", args, 4, 1537);
    return k_nap();
}

static Value fn_m1_copy_global(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_globals_13383 = k_nap();
        Value v_module_13384 = k_nap();
        Value v_names_13385 = k_nap();
        Value v_i_13386 = k_nap();
        Value _t13388 = args[0];
        v_globals_13383 = _t13388;
        Value _t13389 = args[1];
        v_module_13384 = _t13389;
        Value _t13390 = args[2];
        v_names_13385 = _t13390;
        Value _t13391 = args[3];
        v_i_13386 = _t13391;
        return ({  ({ Value _t13392 = ({ Value _t13393 = g_b_m1_has; Value _t13394 = ({ Value _t13395 = v_module_13384; Value _t13396 = k_string_n("globals", 7); k_index(_t13395, _t13396, 0, 1541); }); Value _t13397 = ({ Value _t13398 = v_names_13385; Value _t13399 = v_i_13386; k_index(_t13398, _t13399, 0, 1541); }); Value _t13400[] = {_t13394, _t13397}; k_apply(_t13393, _t13400, 2, NULL, NULL, 0, 1541); }); if (_t13392.kind != K_BOOL) k_error(1541, "if condition must be true or false"); (_t13392.i ? ({ Value _t13401 = k_bound(g_m1_copy_globals, "copy_globals", 1541); Value _t13402 = v_globals_13383; Value _t13403 = v_module_13384; Value _t13404 = v_names_13385; Value _t13405 = ({ Value _t13406 = v_i_13386; Value _t13407 = k_int(1LL); k_binary(KOP_ADD, _t13406, _t13407, 1541); }); Value _t13408[] = {_t13402, _t13403, _t13404, _t13405}; k_tailcall(_t13401, _t13408, 4, NULL, NULL, 0, 1541); }) : ({ Value _t13409 = k_bound(g_m1_store_global, "store_global", 1541); Value _t13410 = v_globals_13383; Value _t13411 = v_module_13384; Value _t13412 = v_names_13385; Value _t13413 = v_i_13386; Value _t13414[] = {_t13410, _t13411, _t13412, _t13413}; k_tailcall(_t13409, _t13414, 4, NULL, NULL, 0, 1541); })); }); });
    }
    _next417: ;
    k_no_match("copy_global", args, 4, 1540);
    return k_nap();
}

static Value fn_m1_store_global(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_globals_13414 = k_nap();
        Value v_module_13415 = k_nap();
        Value v_names_13416 = k_nap();
        Value v_i_13417 = k_nap();
        Value _t13419 = args[0];
        v_globals_13414 = _t13419;
        Value _t13420 = args[1];
        v_module_13415 = _t13420;
        Value _t13421 = args[2];
        v_names_13416 = _t13421;
        Value _t13422 = args[3];
        v_i_13417 = _t13422;
        return ({ Value _t13423 = ({ Value _t13426 = v_module_13415; Value _t13427 = k_string_n("globals", 7); k_index(_t13426, _t13427, 0, 1544); }); Value _t13424 = ({ Value _t13428 = v_names_13416; Value _t13429 = v_i_13417; k_index(_t13428, _t13429, 0, 1544); }); Value _t13425 = ({ Value _t13430 = v_globals_13414; Value _t13431 = ({ Value _t13432 = v_names_13416; Value _t13433 = v_i_13417; k_index(_t13432, _t13433, 0, 1544); }); k_index(_t13430, _t13431, 0, 1544); }); k_mutate(_t13423, _t13424, _t13425, 1544); ({ Value _t13434 = k_bound(g_m1_copy_globals, "copy_globals", 1545); Value _t13435 = v_globals_13414; Value _t13436 = v_module_13415; Value _t13437 = v_names_13416; Value _t13438 = ({ Value _t13439 = v_i_13417; Value _t13440 = k_int(1LL); k_binary(KOP_ADD, _t13439, _t13440, 1545); }); Value _t13441[] = {_t13435, _t13436, _t13437, _t13438}; k_tailcall(_t13434, _t13441, 4, NULL, NULL, 0, 1545); }); });
    }
    _next418: ;
    k_no_match("store_global", args, 4, 1543);
    return k_nap();
}

static Value fn_m1_process_presets_uses(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_13441 = k_nap();
        Value v_module_13442 = k_nap();
        Value v_items_13443 = k_nap();
        Value v_i_13444 = k_nap();
        Value _t13446 = args[0];
        v_state_13441 = _t13446;
        Value _t13447 = args[1];
        v_module_13442 = _t13447;
        Value _t13448 = args[2];
        v_items_13443 = _t13448;
        Value _t13449 = args[3];
        v_i_13444 = _t13449;
        return ({  ({ Value _t13450 = ({ Value _t13451 = v_i_13444; Value _t13452 = ({ Value _t13453 = g_b_m1_len; Value _t13454 = v_items_13443; Value _t13455[] = {_t13454}; k_apply(_t13453, _t13455, 1, NULL, NULL, 0, 1548); }); k_binary(KOP_GE, _t13451, _t13452, 1548); }); if (_t13450.kind != K_BOOL) k_error(1548, "if condition must be true or false"); (_t13450.i ? ({ Value _t13456 = k_bound(g_m1_make_tag, "make_tag", 1548); Value _t13457 = k_string_n("ok", 2); Value _t13458 = k_bound(g_m1_nap_value, "nap_value", 1548); Value _t13459[] = {_t13457, _t13458}; k_tailcall(_t13456, _t13459, 2, NULL, NULL, 0, 1548); }) : ({ Value _t13460 = k_bound(g_m1_process_preset_use, "process_preset_use", 1548); Value _t13461 = v_state_13441; Value _t13462 = v_module_13442; Value _t13463 = v_items_13443; Value _t13464 = v_i_13444; Value _t13465[] = {_t13461, _t13462, _t13463, _t13464}; k_tailcall(_t13460, _t13465, 4, NULL, NULL, 0, 1548); })); }); });
    }
    _next419: ;
    k_no_match("process_presets_uses", args, 4, 1547);
    return k_nap();
}

static Value fn_m1_process_preset_use(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_13465 = k_nap();
        Value v_module_13466 = k_nap();
        Value v_items_13467 = k_nap();
        Value v_i_13468 = k_nap();
        Value _t13470 = args[0];
        v_state_13465 = _t13470;
        Value _t13471 = args[1];
        v_module_13466 = _t13471;
        Value _t13472 = args[2];
        v_items_13467 = _t13472;
        Value _t13473 = args[3];
        v_i_13468 = _t13473;
        return ({ Value _t13474 = ({ Value _t13475 = v_items_13467; Value _t13476 = v_i_13468; k_index(_t13475, _t13476, 0, 1551); }); Value v_item_13476 = k_nap(); Value _t13478 = _t13474; v_item_13476 = _t13478; ({ Value _t13479 = ({ Value _t13480 = ({ Value _t13482 = v_item_13476; Value _t13483 = k_string_n("kind", 4); k_index(_t13482, _t13483, 0, 1552); }); Value _t13481 = k_string_n("preset", 6); k_binary(KOP_EQ, _t13480, _t13481, 1552); }); if (_t13479.kind != K_BOOL) k_error(1552, "if condition must be true or false"); (_t13479.i ? ({ Value _t13484 = k_bound(g_m1_store_preset, "store_preset", 1552); Value _t13485 = v_state_13465; Value _t13486 = v_module_13466; Value _t13487 = v_items_13467; Value _t13488 = v_i_13468; Value _t13489 = v_item_13476; Value _t13490[] = {_t13485, _t13486, _t13487, _t13488, _t13489}; k_tailcall(_t13484, _t13490, 5, NULL, NULL, 0, 1552); }) : ({ Value _t13491 = ({ Value _t13492 = ({ Value _t13494 = v_item_13476; Value _t13495 = k_string_n("kind", 4); k_index(_t13494, _t13495, 0, 1552); }); Value _t13493 = k_string_n("use", 3); k_binary(KOP_EQ, _t13492, _t13493, 1552); }); if (_t13491.kind != K_BOOL) k_error(1552, "if condition must be true or false"); (_t13491.i ? ({ Value _t13496 = k_bound(g_m1_load_use, "load_use", 1552); Value _t13497 = v_state_13465; Value _t13498 = v_module_13466; Value _t13499 = v_items_13467; Value _t13500 = v_i_13468; Value _t13501 = v_item_13476; Value _t13502[] = {_t13497, _t13498, _t13499, _t13500, _t13501}; k_tailcall(_t13496, _t13502, 5, NULL, NULL, 0, 1552); }) : ({ Value _t13503 = k_bound(g_m1_process_presets_uses, "process_presets_uses", 1552); Value _t13504 = v_state_13465; Value _t13505 = v_module_13466; Value _t13506 = v_items_13467; Value _t13507 = ({ Value _t13508 = v_i_13468; Value _t13509 = k_int(1LL); k_binary(KOP_ADD, _t13508, _t13509, 1552); }); Value _t13510[] = {_t13504, _t13505, _t13506, _t13507}; k_tailcall(_t13503, _t13510, 4, NULL, NULL, 0, 1552); })); })); }); });
    }
    _next420: ;
    k_no_match("process_preset_use", args, 4, 1550);
    return k_nap();
}

static Value fn_m1_store_preset(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_13510 = k_nap();
        Value v_module_13511 = k_nap();
        Value v_items_13512 = k_nap();
        Value v_i_13513 = k_nap();
        Value v_item_13514 = k_nap();
        Value _t13516 = args[0];
        v_state_13510 = _t13516;
        Value _t13517 = args[1];
        v_module_13511 = _t13517;
        Value _t13518 = args[2];
        v_items_13512 = _t13518;
        Value _t13519 = args[3];
        v_i_13513 = _t13519;
        Value _t13520 = args[4];
        v_item_13514 = _t13520;
        return ({ Value _t13521 = ({ Value _t13524 = v_module_13511; Value _t13525 = k_string_n("presets", 7); k_index(_t13524, _t13525, 0, 1555); }); Value _t13522 = ({ Value _t13526 = v_item_13514; Value _t13527 = k_string_n("a", 1); k_index(_t13526, _t13527, 0, 1555); }); Value _t13523 = ({ Value _t13528 = v_item_13514; Value _t13529 = k_string_n("b", 1); k_index(_t13528, _t13529, 0, 1555); }); k_mutate(_t13521, _t13522, _t13523, 1555); ({ Value _t13530 = k_bound(g_m1_process_presets_uses, "process_presets_uses", 1556); Value _t13531 = v_state_13510; Value _t13532 = v_module_13511; Value _t13533 = v_items_13512; Value _t13534 = ({ Value _t13535 = v_i_13513; Value _t13536 = k_int(1LL); k_binary(KOP_ADD, _t13535, _t13536, 1556); }); Value _t13537[] = {_t13531, _t13532, _t13533, _t13534}; k_tailcall(_t13530, _t13537, 4, NULL, NULL, 0, 1556); }); });
    }
    _next421: ;
    k_no_match("store_preset", args, 5, 1554);
    return k_nap();
}

static Value fn_m1_load_use(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_state_13537 = k_nap();
        Value v_module_13538 = k_nap();
        Value v_items_13539 = k_nap();
        Value v_i_13540 = k_nap();
        Value v_item_13541 = k_nap();
        Value _t13543 = args[0];
        v_state_13537 = _t13543;
        Value _t13544 = args[1];
        v_module_13538 = _t13544;
        Value _t13545 = args[2];
        v_items_13539 = _t13545;
        Value _t13546 = args[3];
        v_i_13540 = _t13546;
        Value _t13547 = args[4];
        v_item_13541 = _t13547;
        return ({ Value _t13548 = ({ Value _t13549 = ({ Value _t13550 = k_bound(g_m1_load_file, "load_file", 1559); Value _t13551 = v_state_13537; Value _t13552 = ({ Value _t13553 = k_bound(g_m1_join_path, "join_path", 1559); Value _t13554 = ({ Value _t13555 = k_bound(g_m1_dirname, "dirname", 1559); Value _t13556 = ({ Value _t13557 = v_module_13538; Value _t13558 = k_string_n("path", 4); k_index(_t13557, _t13558, 0, 1559); }); Value _t13559[] = {_t13556}; k_apply(_t13555, _t13559, 1, NULL, NULL, 0, 1559); }); Value _t13560 = ({ Value _t13561 = v_item_13541; Value _t13562 = k_string_n("a", 1); k_index(_t13561, _t13562, 0, 1559); }); Value _t13563[] = {_t13554, _t13560}; k_apply(_t13553, _t13563, 2, NULL, NULL, 0, 1559); }); Value _t13564[] = {_t13551, _t13552}; k_apply(_t13550, _t13564, 2, NULL, NULL, 0, 1559); }); k_propagate(_t13549, 1559); }); Value v_sub_13564 = k_nap(); Value _t13566 = _t13548; v_sub_13564 = _t13566; Value _t13567 = ({ Value _t13570 = v_module_13538; Value _t13571 = k_string_n("namespaces", 10); k_index(_t13570, _t13571, 0, 1560); }); Value _t13568 = ({ Value _t13572 = v_sub_13564; Value _t13573 = k_string_n("name", 4); k_index(_t13572, _t13573, 0, 1560); }); Value _t13569 = v_sub_13564; k_mutate(_t13567, _t13568, _t13569, 1560); ({ Value _t13574 = k_bound(g_m1_process_presets_uses, "process_presets_uses", 1561); Value _t13575 = v_state_13537; Value _t13576 = v_module_13538; Value _t13577 = v_items_13539; Value _t13578 = ({ Value _t13579 = v_i_13540; Value _t13580 = k_int(1LL); k_binary(KOP_ADD, _t13579, _t13580, 1561); }); Value _t13581[] = {_t13575, _t13576, _t13577, _t13578}; k_tailcall(_t13574, _t13581, 4, NULL, NULL, 0, 1561); }); });
    }
    _next422: ;
    k_no_match("load_use", args, 5, 1558);
    return k_nap();
}

static Value fn_m1_process_defs(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_13581 = k_nap();
        Value v_items_13582 = k_nap();
        Value v_i_13583 = k_nap();
        Value _t13585 = args[0];
        v_module_13581 = _t13585;
        Value _t13586 = args[1];
        v_items_13582 = _t13586;
        Value _t13587 = args[2];
        v_i_13583 = _t13587;
        return ({  ({ Value _t13588 = ({ Value _t13589 = v_i_13583; Value _t13590 = ({ Value _t13591 = g_b_m1_len; Value _t13592 = v_items_13582; Value _t13593[] = {_t13592}; k_apply(_t13591, _t13593, 1, NULL, NULL, 0, 1564); }); k_binary(KOP_GE, _t13589, _t13590, 1564); }); if (_t13588.kind != K_BOOL) k_error(1564, "if condition must be true or false"); (_t13588.i ? ({ Value _t13594 = k_bound(g_m1_make_tag, "make_tag", 1564); Value _t13595 = k_string_n("ok", 2); Value _t13596 = k_bound(g_m1_nap_value, "nap_value", 1564); Value _t13597[] = {_t13595, _t13596}; k_tailcall(_t13594, _t13597, 2, NULL, NULL, 0, 1564); }) : ({ Value _t13598 = k_bound(g_m1_process_def, "process_def", 1564); Value _t13599 = v_module_13581; Value _t13600 = v_items_13582; Value _t13601 = v_i_13583; Value _t13602[] = {_t13599, _t13600, _t13601}; k_tailcall(_t13598, _t13602, 3, NULL, NULL, 0, 1564); })); }); });
    }
    _next423: ;
    k_no_match("process_defs", args, 3, 1563);
    return k_nap();
}

static Value fn_m1_process_def(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_13602 = k_nap();
        Value v_items_13603 = k_nap();
        Value v_i_13604 = k_nap();
        Value _t13606 = args[0];
        v_module_13602 = _t13606;
        Value _t13607 = args[1];
        v_items_13603 = _t13607;
        Value _t13608 = args[2];
        v_i_13604 = _t13608;
        return ({ Value _t13609 = ({ Value _t13610 = v_items_13603; Value _t13611 = v_i_13604; k_index(_t13610, _t13611, 0, 1567); }); Value v_item_13611 = k_nap(); Value _t13613 = _t13609; v_item_13611 = _t13613; ({ Value _t13614 = ({ Value _t13615 = ({ Value _t13617 = v_item_13611; Value _t13618 = k_string_n("kind", 4); k_index(_t13617, _t13618, 0, 1568); }); Value _t13616 = k_string_n("def", 3); k_binary(KOP_EQ, _t13615, _t13616, 1568); }); if (_t13614.kind != K_BOOL) k_error(1568, "if condition must be true or false"); (_t13614.i ? ({ Value _t13619 = k_bound(g_m1_register_def, "register_def", 1568); Value _t13620 = v_module_13602; Value _t13621 = v_items_13603; Value _t13622 = v_i_13604; Value _t13623 = v_item_13611; Value _t13624[] = {_t13620, _t13621, _t13622, _t13623}; k_tailcall(_t13619, _t13624, 4, NULL, NULL, 0, 1568); }) : ({ Value _t13625 = k_bound(g_m1_process_defs, "process_defs", 1568); Value _t13626 = v_module_13602; Value _t13627 = v_items_13603; Value _t13628 = ({ Value _t13629 = v_i_13604; Value _t13630 = k_int(1LL); k_binary(KOP_ADD, _t13629, _t13630, 1568); }); Value _t13631[] = {_t13626, _t13627, _t13628}; k_tailcall(_t13625, _t13631, 3, NULL, NULL, 0, 1568); })); }); });
    }
    _next424: ;
    k_no_match("process_def", args, 3, 1566);
    return k_nap();
}

static Value fn_lambda_31(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_rule_13647 = k_nap();
        Value _t13649 = args[0];
        v_rule_13647 = _t13649;
        return ({ Value _t13650 = ({ Value _t13652 = g_b_m1_len; Value _t13653 = ({ Value _t13654 = v_rule_13647; Value _t13655 = k_string_n("a", 1); k_index(_t13654, _t13655, 0, 1572); }); Value _t13656[] = {_t13653}; k_apply(_t13652, _t13656, 1, NULL, NULL, 0, 1572); }); Value _t13651 = ({ Value _t13657 = g_b_m1_len; Value _t13658 = ({ Value _t13659 = ({ Value _t13661 = captured[0]; Value _t13662 = k_int(0LL); k_index(_t13661, _t13662, 0, 1572); }); Value _t13660 = k_string_n("a", 1); k_index(_t13659, _t13660, 0, 1572); }); Value _t13663[] = {_t13658}; k_apply(_t13657, _t13663, 1, NULL, NULL, 0, 1572); }); k_binary(KOP_EQ, _t13650, _t13651, 1572); });
    }
    _next426: ;
    k_no_match("<lambda>", args, 1, 1572);
    return k_nap();
}

static Value fn_m1_register_def(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_13631 = k_nap();
        Value v_items_13632 = k_nap();
        Value v_i_13633 = k_nap();
        Value v_item_13634 = k_nap();
        Value _t13636 = args[0];
        v_module_13631 = _t13636;
        Value _t13637 = args[1];
        v_items_13632 = _t13637;
        Value _t13638 = args[2];
        v_i_13633 = _t13638;
        Value _t13639 = args[3];
        v_item_13634 = _t13639;
        return ({ Value _t13640 = ({ Value _t13641 = v_item_13634; Value _t13642 = k_string_n("b", 1); k_index(_t13641, _t13642, 0, 1571); }); Value v_rules_13642 = k_nap(); Value _t13644 = _t13640; v_rules_13642 = _t13644; ({ Value _t13645 = ({ Value _t13646 = k_bound(g_m0_all, "all", 1572); Value _t13647 = k_make_func(fn_lambda_31, k_capture(1, v_rules_13642), 1, "<lambda>", 1, fn_lambda_31_params, NULL, NULL, NULL, 0, NULL, 0); Value _t13664 = v_rules_13642; Value _t13665[] = {_t13647, _t13664}; k_apply(_t13646, _t13665, 2, NULL, NULL, 0, 1572); }); if (_t13645.kind != K_BOOL) k_error(1572, "if condition must be true or false"); (_t13645.i ? ({ Value _t13666 = k_bound(g_m1_store_def, "store_def", 1572); Value _t13667 = v_module_13631; Value _t13668 = v_items_13632; Value _t13669 = v_i_13633; Value _t13670 = v_item_13634; Value _t13671[] = {_t13667, _t13668, _t13669, _t13670}; k_tailcall(_t13666, _t13671, 4, NULL, NULL, 0, 1572); }) : ({ Value _t13672 = k_bound(g_m1_make_tag, "make_tag", 1572); Value _t13673 = k_string_n("err", 3); Value _t13674 = ({ Value _t13675 = ({ Value _t13677 = v_item_13634; Value _t13678 = k_string_n("a", 1); k_index(_t13677, _t13678, 0, 1572); }); Value _t13676 = k_string_n(" has rules with different numbers of parameters", 47); k_binary(KOP_CONCAT, _t13675, _t13676, 1572); }); Value _t13679[] = {_t13673, _t13674}; k_tailcall(_t13672, _t13679, 2, NULL, NULL, 0, 1572); })); }); });
    }
    _next425: ;
    k_no_match("register_def", args, 4, 1570);
    return k_nap();
}

static Value fn_m1_store_def(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_13679 = k_nap();
        Value v_items_13680 = k_nap();
        Value v_i_13681 = k_nap();
        Value v_item_13682 = k_nap();
        Value _t13684 = args[0];
        v_module_13679 = _t13684;
        Value _t13685 = args[1];
        v_items_13680 = _t13685;
        Value _t13686 = args[2];
        v_i_13681 = _t13686;
        Value _t13687 = args[3];
        v_item_13682 = _t13687;
        return ({ Value _t13688 = ({ Value _t13691 = v_module_13679; Value _t13692 = k_string_n("globals", 7); k_index(_t13691, _t13692, 0, 1575); }); Value _t13689 = ({ Value _t13693 = v_item_13682; Value _t13694 = k_string_n("a", 1); k_index(_t13693, _t13694, 0, 1575); }); Value _t13690 = ({ Value _t13695 = k_bound(g_m1_make_function, "make_function", 1575); Value _t13696 = ({ Value _t13697 = v_item_13682; Value _t13698 = k_string_n("a", 1); k_index(_t13697, _t13698, 0, 1575); }); Value _t13699 = ({ Value _t13700 = v_item_13682; Value _t13701 = k_string_n("b", 1); k_index(_t13700, _t13701, 0, 1575); }); Value _t13702 = v_module_13679; Value _t13703 = ({ Value _t13704 = v_item_13682; Value _t13705 = k_string_n("c", 1); k_index(_t13704, _t13705, 0, 1575); }); Value _t13706 = ({ Value _t13707[] = {k_nap()}; k_list_from(_t13707, 0); }); Value _t13708[] = {_t13696, _t13699, _t13702, _t13703, _t13706}; k_apply(_t13695, _t13708, 5, NULL, NULL, 0, 1575); }); k_mutate(_t13688, _t13689, _t13690, 1575); ({ Value _t13709 = k_bound(g_m1_process_defs, "process_defs", 1576); Value _t13710 = v_module_13679; Value _t13711 = v_items_13680; Value _t13712 = ({ Value _t13713 = v_i_13681; Value _t13714 = k_int(1LL); k_binary(KOP_ADD, _t13713, _t13714, 1576); }); Value _t13715[] = {_t13710, _t13711, _t13712}; k_tailcall(_t13709, _t13715, 3, NULL, NULL, 0, 1576); }); });
    }
    _next427: ;
    k_no_match("store_def", args, 4, 1574);
    return k_nap();
}

static Value fn_m1_process_consts_tests(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_13715 = k_nap();
        Value v_items_13716 = k_nap();
        Value v_i_13717 = k_nap();
        Value _t13719 = args[0];
        v_module_13715 = _t13719;
        Value _t13720 = args[1];
        v_items_13716 = _t13720;
        Value _t13721 = args[2];
        v_i_13717 = _t13721;
        return ({  ({ Value _t13722 = ({ Value _t13723 = v_i_13717; Value _t13724 = ({ Value _t13725 = g_b_m1_len; Value _t13726 = v_items_13716; Value _t13727[] = {_t13726}; k_apply(_t13725, _t13727, 1, NULL, NULL, 0, 1579); }); k_binary(KOP_GE, _t13723, _t13724, 1579); }); if (_t13722.kind != K_BOOL) k_error(1579, "if condition must be true or false"); (_t13722.i ? ({ Value _t13728 = k_bound(g_m1_make_tag, "make_tag", 1579); Value _t13729 = k_string_n("ok", 2); Value _t13730 = k_bound(g_m1_nap_value, "nap_value", 1579); Value _t13731[] = {_t13729, _t13730}; k_tailcall(_t13728, _t13731, 2, NULL, NULL, 0, 1579); }) : ({ Value _t13732 = k_bound(g_m1_process_const_test, "process_const_test", 1579); Value _t13733 = v_module_13715; Value _t13734 = v_items_13716; Value _t13735 = v_i_13717; Value _t13736[] = {_t13733, _t13734, _t13735}; k_tailcall(_t13732, _t13736, 3, NULL, NULL, 0, 1579); })); }); });
    }
    _next428: ;
    k_no_match("process_consts_tests", args, 3, 1578);
    return k_nap();
}

static Value fn_m1_process_const_test(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_13736 = k_nap();
        Value v_items_13737 = k_nap();
        Value v_i_13738 = k_nap();
        Value _t13740 = args[0];
        v_module_13736 = _t13740;
        Value _t13741 = args[1];
        v_items_13737 = _t13741;
        Value _t13742 = args[2];
        v_i_13738 = _t13742;
        return ({ Value _t13743 = ({ Value _t13744 = v_items_13737; Value _t13745 = v_i_13738; k_index(_t13744, _t13745, 0, 1582); }); Value v_item_13745 = k_nap(); Value _t13747 = _t13743; v_item_13745 = _t13747; ({ Value _t13748 = ({ Value _t13749 = ({ Value _t13751 = v_item_13745; Value _t13752 = k_string_n("kind", 4); k_index(_t13751, _t13752, 0, 1583); }); Value _t13750 = k_string_n("const", 5); k_binary(KOP_EQ, _t13749, _t13750, 1583); }); if (_t13748.kind != K_BOOL) k_error(1583, "if condition must be true or false"); (_t13748.i ? ({ Value _t13753 = k_bound(g_m1_eval_const, "eval_const", 1583); Value _t13754 = v_module_13736; Value _t13755 = v_items_13737; Value _t13756 = v_i_13738; Value _t13757 = v_item_13745; Value _t13758[] = {_t13754, _t13755, _t13756, _t13757}; k_tailcall(_t13753, _t13758, 4, NULL, NULL, 0, 1583); }) : ({ Value _t13759 = ({ Value _t13760 = ({ Value _t13762 = v_item_13745; Value _t13763 = k_string_n("kind", 4); k_index(_t13762, _t13763, 0, 1583); }); Value _t13761 = k_string_n("test", 4); k_binary(KOP_EQ, _t13760, _t13761, 1583); }); if (_t13759.kind != K_BOOL) k_error(1583, "if condition must be true or false"); (_t13759.i ? ({ Value _t13764 = k_bound(g_m1_collect_test, "collect_test", 1583); Value _t13765 = v_module_13736; Value _t13766 = v_items_13737; Value _t13767 = v_i_13738; Value _t13768 = v_item_13745; Value _t13769[] = {_t13765, _t13766, _t13767, _t13768}; k_tailcall(_t13764, _t13769, 4, NULL, NULL, 0, 1583); }) : ({ Value _t13770 = k_bound(g_m1_process_consts_tests, "process_consts_tests", 1583); Value _t13771 = v_module_13736; Value _t13772 = v_items_13737; Value _t13773 = ({ Value _t13774 = v_i_13738; Value _t13775 = k_int(1LL); k_binary(KOP_ADD, _t13774, _t13775, 1583); }); Value _t13776[] = {_t13771, _t13772, _t13773}; k_tailcall(_t13770, _t13776, 3, NULL, NULL, 0, 1583); })); })); }); });
    }
    _next429: ;
    k_no_match("process_const_test", args, 3, 1581);
    return k_nap();
}

static Value fn_m1_eval_const(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_13776 = k_nap();
        Value v_items_13777 = k_nap();
        Value v_i_13778 = k_nap();
        Value v_item_13779 = k_nap();
        Value _t13781 = args[0];
        v_module_13776 = _t13781;
        Value _t13782 = args[1];
        v_items_13777 = _t13782;
        Value _t13783 = args[2];
        v_i_13778 = _t13783;
        Value _t13784 = args[3];
        v_item_13779 = _t13784;
        return ({ Value _t13785 = ({ Value _t13786 = ({ Value _t13787 = k_bound(g_m1_eval_node, "eval_node", 1586); Value _t13788 = ({ Value _t13789 = v_item_13779; Value _t13790 = k_string_n("b", 1); k_index(_t13789, _t13790, 0, 1586); }); Value _t13791 = ({ Value _t13792[] = {k_nap()}; k_list_from(_t13792, 0); }); Value _t13793 = v_module_13776; Value _t13794 = k_bool(0); Value _t13795[] = {_t13788, _t13791, _t13793, _t13794}; k_apply(_t13787, _t13795, 4, NULL, NULL, 0, 1586); }); k_propagate(_t13786, 1586); }); Value v_value_13795 = k_nap(); Value _t13797 = _t13785; v_value_13795 = _t13797; Value _t13798 = ({ Value _t13799[] = {k_nap()}; Value _t13800[] = {k_nap()}; k_dict_from(_t13799, _t13800, 0, 1587); }); Value v_bindings_13800 = k_nap(); Value _t13802 = _t13798; v_bindings_13800 = _t13802; ({ Value _t13803 = ({ Value _t13804 = k_bound(g_m1_match_pattern, "match_pattern", 1588); Value _t13805 = ({ Value _t13806 = v_item_13779; Value _t13807 = k_string_n("a", 1); k_index(_t13806, _t13807, 0, 1588); }); Value _t13808 = v_value_13795; Value _t13809 = v_bindings_13800; Value _t13810[] = {_t13805, _t13808, _t13809}; k_apply(_t13804, _t13810, 3, NULL, NULL, 0, 1588); }); if (_t13803.kind != K_BOOL) k_error(1588, "if condition must be true or false"); (_t13803.i ? ({ Value _t13811 = k_bound(g_m1_store_consts, "store_consts", 1588); Value _t13812 = v_module_13776; Value _t13813 = v_items_13777; Value _t13814 = v_i_13778; Value _t13815 = v_bindings_13800; Value _t13816[] = {_t13812, _t13813, _t13814, _t13815}; k_tailcall(_t13811, _t13816, 4, NULL, NULL, 0, 1588); }) : ({ Value _t13817 = k_bound(g_m1_make_tag, "make_tag", 1588); Value _t13818 = k_string_n("err", 3); Value _t13819 = ({ Value _t13820 = k_string_n("pattern does not match ", 23); Value _t13821 = ({ Value _t13822 = k_bound(g_m1_show_quoted, "show_quoted", 1588); Value _t13823 = v_value_13795; Value _t13824[] = {_t13823}; k_apply(_t13822, _t13824, 1, NULL, NULL, 0, 1588); }); k_binary(KOP_CONCAT, _t13820, _t13821, 1588); }); Value _t13825[] = {_t13818, _t13819}; k_tailcall(_t13817, _t13825, 2, NULL, NULL, 0, 1588); })); }); });
    }
    _next430: ;
    k_no_match("eval_const", args, 4, 1585);
    return k_nap();
}

static Value fn_m1_store_consts(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_13825 = k_nap();
        Value v_items_13826 = k_nap();
        Value v_i_13827 = k_nap();
        Value v_bindings_13828 = k_nap();
        Value _t13830 = args[0];
        v_module_13825 = _t13830;
        Value _t13831 = args[1];
        v_items_13826 = _t13831;
        Value _t13832 = args[2];
        v_i_13827 = _t13832;
        Value _t13833 = args[3];
        v_bindings_13828 = _t13833;
        return ({ (void)(({ Value _t13834 = k_bound(g_m1_copy_bindings, "copy_bindings", 1591); Value _t13835 = v_module_13825; Value _t13836 = v_bindings_13828; Value _t13837 = ({ Value _t13838 = g_b_m1_keys; Value _t13839 = v_bindings_13828; Value _t13840[] = {_t13839}; k_apply(_t13838, _t13840, 1, NULL, NULL, 0, 1591); }); Value _t13841 = k_int(0LL); Value _t13842[] = {_t13835, _t13836, _t13837, _t13841}; k_apply(_t13834, _t13842, 4, NULL, NULL, 0, 1591); })); ({ Value _t13843 = k_bound(g_m1_process_consts_tests, "process_consts_tests", 1592); Value _t13844 = v_module_13825; Value _t13845 = v_items_13826; Value _t13846 = ({ Value _t13847 = v_i_13827; Value _t13848 = k_int(1LL); k_binary(KOP_ADD, _t13847, _t13848, 1592); }); Value _t13849[] = {_t13844, _t13845, _t13846}; k_tailcall(_t13843, _t13849, 3, NULL, NULL, 0, 1592); }); });
    }
    _next431: ;
    k_no_match("store_consts", args, 4, 1590);
    return k_nap();
}

static Value fn_m1_copy_bindings(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_13849 = k_nap();
        Value v_bindings_13850 = k_nap();
        Value v_names_13851 = k_nap();
        Value v_j_13852 = k_nap();
        Value _t13854 = args[0];
        v_module_13849 = _t13854;
        Value _t13855 = args[1];
        v_bindings_13850 = _t13855;
        Value _t13856 = args[2];
        v_names_13851 = _t13856;
        Value _t13857 = args[3];
        v_j_13852 = _t13857;
        return ({  ({ Value _t13858 = ({ Value _t13859 = v_j_13852; Value _t13860 = ({ Value _t13861 = g_b_m1_len; Value _t13862 = v_names_13851; Value _t13863[] = {_t13862}; k_apply(_t13861, _t13863, 1, NULL, NULL, 0, 1595); }); k_binary(KOP_GE, _t13859, _t13860, 1595); }); if (_t13858.kind != K_BOOL) k_error(1595, "if condition must be true or false"); (_t13858.i ? k_bound(g_m1_nap_value, "nap_value", 1595) : ({ Value _t13864 = k_bound(g_m1_copy_binding, "copy_binding", 1595); Value _t13865 = v_module_13849; Value _t13866 = v_bindings_13850; Value _t13867 = v_names_13851; Value _t13868 = v_j_13852; Value _t13869[] = {_t13865, _t13866, _t13867, _t13868}; k_tailcall(_t13864, _t13869, 4, NULL, NULL, 0, 1595); })); }); });
    }
    _next432: ;
    k_no_match("copy_bindings", args, 4, 1594);
    return k_nap();
}

static Value fn_m1_copy_binding(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_13869 = k_nap();
        Value v_bindings_13870 = k_nap();
        Value v_names_13871 = k_nap();
        Value v_j_13872 = k_nap();
        Value _t13874 = args[0];
        v_module_13869 = _t13874;
        Value _t13875 = args[1];
        v_bindings_13870 = _t13875;
        Value _t13876 = args[2];
        v_names_13871 = _t13876;
        Value _t13877 = args[3];
        v_j_13872 = _t13877;
        return ({ Value _t13878 = ({ Value _t13881 = v_module_13869; Value _t13882 = k_string_n("globals", 7); k_index(_t13881, _t13882, 0, 1598); }); Value _t13879 = ({ Value _t13883 = v_names_13871; Value _t13884 = v_j_13872; k_index(_t13883, _t13884, 0, 1598); }); Value _t13880 = ({ Value _t13885 = v_bindings_13870; Value _t13886 = ({ Value _t13887 = v_names_13871; Value _t13888 = v_j_13872; k_index(_t13887, _t13888, 0, 1598); }); k_index(_t13885, _t13886, 0, 1598); }); k_mutate(_t13878, _t13879, _t13880, 1598); ({ Value _t13889 = k_bound(g_m1_copy_bindings, "copy_bindings", 1599); Value _t13890 = v_module_13869; Value _t13891 = v_bindings_13870; Value _t13892 = v_names_13871; Value _t13893 = ({ Value _t13894 = v_j_13872; Value _t13895 = k_int(1LL); k_binary(KOP_ADD, _t13894, _t13895, 1599); }); Value _t13896[] = {_t13890, _t13891, _t13892, _t13893}; k_tailcall(_t13889, _t13896, 4, NULL, NULL, 0, 1599); }); });
    }
    _next433: ;
    k_no_match("copy_binding", args, 4, 1597);
    return k_nap();
}

static Value fn_m1_collect_test(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_13896 = k_nap();
        Value v_items_13897 = k_nap();
        Value v_i_13898 = k_nap();
        Value v_item_13899 = k_nap();
        Value _t13901 = args[0];
        v_module_13896 = _t13901;
        Value _t13902 = args[1];
        v_items_13897 = _t13902;
        Value _t13903 = args[2];
        v_i_13898 = _t13903;
        Value _t13904 = args[3];
        v_item_13899 = _t13904;
        return ({ (void)(({ Value _t13905 = g_b_m1_push; Value _t13906 = ({ Value _t13907 = v_module_13896; Value _t13908 = k_string_n("tests", 5); k_index(_t13907, _t13908, 0, 1602); }); Value _t13909 = v_item_13899; Value _t13910[] = {_t13906, _t13909}; k_apply(_t13905, _t13910, 2, NULL, NULL, 0, 1602); })); ({ Value _t13911 = k_bound(g_m1_process_consts_tests, "process_consts_tests", 1603); Value _t13912 = v_module_13896; Value _t13913 = v_items_13897; Value _t13914 = ({ Value _t13915 = v_i_13898; Value _t13916 = k_int(1LL); k_binary(KOP_ADD, _t13915, _t13916, 1603); }); Value _t13917[] = {_t13912, _t13913, _t13914}; k_tailcall(_t13911, _t13917, 3, NULL, NULL, 0, 1603); }); });
    }
    _next434: ;
    k_no_match("collect_test", args, 4, 1601);
    return k_nap();
}

static Value fn_m1_run_program(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_path_13917 = k_nap();
        Value v_args_13918 = k_nap();
        Value _t13920 = args[0];
        v_path_13917 = _t13920;
        Value _t13921 = args[1];
        v_args_13918 = _t13921;
        return ({ Value _t13922 = ({ Value _t13923 = k_bound(g_m1_make_interp, "make_interp", 1607); Value _t13924 = k_nap(); Value _t13925[] = {_t13924}; k_apply(_t13923, _t13925, 1, NULL, NULL, 0, 1607); }); Value v_state_13925 = k_nap(); Value _t13927 = _t13922; v_state_13925 = _t13927; Value _t13928 = ({ Value _t13929 = ({ Value _t13930 = k_bound(g_m1_load_file, "load_file", 1608); Value _t13931 = v_state_13925; Value _t13932 = v_path_13917; Value _t13933[] = {_t13931, _t13932}; k_apply(_t13930, _t13933, 2, NULL, NULL, 0, 1608); }); k_propagate(_t13929, 1608); }); Value v_module_13933 = k_nap(); Value _t13935 = _t13928; v_module_13933 = _t13935; ({ Value _t13936 = ({ Value _t13937 = ({ Value _t13938 = g_b_m1_has; Value _t13939 = ({ Value _t13940 = v_module_13933; Value _t13941 = k_string_n("globals", 7); k_index(_t13940, _t13941, 0, 1609); }); Value _t13942 = k_string_n("main", 4); Value _t13943[] = {_t13939, _t13942}; k_apply(_t13938, _t13943, 2, NULL, NULL, 0, 1609); }); k_bool(!k_need_bool(_t13937, "not", 1609)); }); if (_t13936.kind != K_BOOL) k_error(1609, "if condition must be true or false"); (_t13936.i ? ({ Value _t13944 = k_bound(g_m1_make_tag, "make_tag", 1609); Value _t13945 = k_string_n("err", 3); Value _t13946 = k_string_n("no main function", 16); Value _t13947[] = {_t13945, _t13946}; k_tailcall(_t13944, _t13947, 2, NULL, NULL, 0, 1609); }) : ({ Value _t13948 = k_bound(g_m1_apply_function, "apply_function", 1609); Value _t13949 = ({ Value _t13950 = ({ Value _t13952 = v_module_13933; Value _t13953 = k_string_n("globals", 7); k_index(_t13952, _t13953, 0, 1609); }); Value _t13951 = k_string_n("main", 4); k_index(_t13950, _t13951, 0, 1609); }); Value _t13954 = ({ Value _t13955 = v_args_13918; Value _t13956[] = {_t13955}; k_list_from(_t13956, 1); }); Value _t13957 = ({ Value _t13958[] = {k_nap()}; Value _t13959[] = {k_nap()}; k_dict_from(_t13958, _t13959, 0, 1609); }); Value _t13960 = ({ Value _t13961[] = {k_nap()}; k_list_from(_t13961, 0); }); Value _t13962 = v_module_13933; Value _t13963 = k_int(0LL); Value _t13964[] = {_t13949, _t13954, _t13957, _t13960, _t13962, _t13963}; k_tailcall(_t13948, _t13964, 6, NULL, NULL, 0, 1609); })); }); });
    }
    _next435: ;
    k_no_match("run_program", args, 2, 1606);
    return k_nap();
}

static Value fn_m1_run_tests(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_path_13964 = k_nap();
        Value _t13966 = args[0];
        v_path_13964 = _t13966;
        return ({ Value _t13967 = ({ Value _t13968 = k_bound(g_m1_make_interp, "make_interp", 1612); Value _t13969 = k_nap(); Value _t13970[] = {_t13969}; k_apply(_t13968, _t13970, 1, NULL, NULL, 0, 1612); }); Value v_state_13970 = k_nap(); Value _t13972 = _t13967; v_state_13970 = _t13972; Value _t13973 = ({ Value _t13974 = ({ Value _t13975 = k_bound(g_m1_load_file, "load_file", 1613); Value _t13976 = v_state_13970; Value _t13977 = v_path_13964; Value _t13978[] = {_t13976, _t13977}; k_apply(_t13975, _t13978, 2, NULL, NULL, 0, 1613); }); k_propagate(_t13974, 1613); }); Value v_module_13978 = k_nap(); Value _t13980 = _t13973; v_module_13978 = _t13980; Value _t13981 = ({ Value _t13982 = k_bound(g_m1_run_test_list, "run_test_list", 1614); Value _t13983 = v_module_13978; Value _t13984 = k_int(0LL); Value _t13985 = k_int(0LL); Value _t13986[] = {_t13983, _t13984, _t13985}; k_apply(_t13982, _t13986, 3, NULL, NULL, 0, 1614); }); Value v_failed_13986 = k_nap(); Value _t13988 = _t13981; v_failed_13986 = _t13988; (void)(({ Value _t13989 = ({ Value _t13990 = ({ Value _t13992 = ({ Value _t13994 = ({ Value _t13996 = g_b_m1_text; Value _t13997 = ({ Value _t13998 = ({ Value _t14000 = g_b_m1_len; Value _t14001 = ({ Value _t14002 = v_module_13978; Value _t14003 = k_string_n("tests", 5); k_index(_t14002, _t14003, 0, 1615); }); Value _t14004[] = {_t14001}; k_apply(_t14000, _t14004, 1, NULL, NULL, 0, 1615); }); Value _t13999 = v_failed_13986; k_binary(KOP_SUB, _t13998, _t13999, 1615); }); Value _t14005[] = {_t13997}; k_apply(_t13996, _t14005, 1, NULL, NULL, 0, 1615); }); Value _t13995 = k_string_n("/", 1); k_binary(KOP_CONCAT, _t13994, _t13995, 1615); }); Value _t13993 = ({ Value _t14006 = g_b_m1_text; Value _t14007 = ({ Value _t14008 = g_b_m1_len; Value _t14009 = ({ Value _t14010 = v_module_13978; Value _t14011 = k_string_n("tests", 5); k_index(_t14010, _t14011, 0, 1615); }); Value _t14012[] = {_t14009}; k_apply(_t14008, _t14012, 1, NULL, NULL, 0, 1615); }); Value _t14013[] = {_t14007}; k_apply(_t14006, _t14013, 1, NULL, NULL, 0, 1615); }); k_binary(KOP_CONCAT, _t13992, _t13993, 1615); }); Value _t13991 = k_string_n(" tests passed", 13); k_binary(KOP_CONCAT, _t13990, _t13991, 1615); }); Value _t14014 = g_b_m1_kana; Value _t14015[] = {_t13989}; k_apply(_t14014, _t14015, 1, NULL, NULL, 0, 1615); })); ({ Value _t14016 = k_bound(g_m1_make_tag, "make_tag", 1616); Value _t14017 = k_string_n("ok", 2); Value _t14018 = ({ Value _t14019 = ({ Value _t14020 = v_failed_13986; Value _t14021 = k_int(0LL); k_binary(KOP_GT, _t14020, _t14021, 1616); }); if (_t14019.kind != K_BOOL) k_error(1616, "if condition must be true or false"); (_t14019.i ? k_int(1LL) : k_int(0LL)); }); Value _t14022[] = {_t14017, _t14018}; k_tailcall(_t14016, _t14022, 2, NULL, NULL, 0, 1616); }); });
    }
    _next436: ;
    k_no_match("run_tests", args, 1, 1611);
    return k_nap();
}

static Value fn_m1_run_test_list(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_14022 = k_nap();
        Value v_i_14023 = k_nap();
        Value v_failed_14024 = k_nap();
        Value _t14026 = args[0];
        v_module_14022 = _t14026;
        Value _t14027 = args[1];
        v_i_14023 = _t14027;
        Value _t14028 = args[2];
        v_failed_14024 = _t14028;
        return ({  ({ Value _t14029 = ({ Value _t14030 = v_i_14023; Value _t14031 = ({ Value _t14032 = g_b_m1_len; Value _t14033 = ({ Value _t14034 = v_module_14022; Value _t14035 = k_string_n("tests", 5); k_index(_t14034, _t14035, 0, 1619); }); Value _t14036[] = {_t14033}; k_apply(_t14032, _t14036, 1, NULL, NULL, 0, 1619); }); k_binary(KOP_GE, _t14030, _t14031, 1619); }); if (_t14029.kind != K_BOOL) k_error(1619, "if condition must be true or false"); (_t14029.i ? v_failed_14024 : ({ Value _t14037 = k_bound(g_m1_run_one_test, "run_one_test", 1619); Value _t14038 = v_module_14022; Value _t14039 = v_i_14023; Value _t14040 = v_failed_14024; Value _t14041[] = {_t14038, _t14039, _t14040}; k_tailcall(_t14037, _t14041, 3, NULL, NULL, 0, 1619); })); }); });
    }
    _next437: ;
    k_no_match("run_test_list", args, 3, 1618);
    return k_nap();
}

static Value fn_m1_run_one_test(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_14041 = k_nap();
        Value v_i_14042 = k_nap();
        Value v_failed_14043 = k_nap();
        Value _t14045 = args[0];
        v_module_14041 = _t14045;
        Value _t14046 = args[1];
        v_i_14042 = _t14046;
        Value _t14047 = args[2];
        v_failed_14043 = _t14047;
        return ({ Value _t14048 = ({ Value _t14049 = ({ Value _t14051 = v_module_14041; Value _t14052 = k_string_n("tests", 5); k_index(_t14051, _t14052, 0, 1622); }); Value _t14050 = v_i_14042; k_index(_t14049, _t14050, 0, 1622); }); Value v_item_14052 = k_nap(); Value _t14054 = _t14048; v_item_14052 = _t14054; Value _t14055 = ({ Value _t14056 = k_bound(g_m1_eval_node, "eval_node", 1623); Value _t14057 = ({ Value _t14058 = v_item_14052; Value _t14059 = k_string_n("b", 1); k_index(_t14058, _t14059, 0, 1623); }); Value _t14060 = ({ Value _t14061[] = {k_nap()}; k_list_from(_t14061, 0); }); Value _t14062 = v_module_14041; Value _t14063 = k_bool(0); Value _t14064[] = {_t14057, _t14060, _t14062, _t14063}; k_apply(_t14056, _t14064, 4, NULL, NULL, 0, 1623); }); Value v_result_14064 = k_nap(); Value _t14066 = _t14055; v_result_14064 = _t14066; ({ Value _t14067 = ({ Value _t14068 = ({ Value _t14070 = k_bound(g_m1_is_tagged, "is_tagged", 1624); Value _t14071 = v_result_14064; Value _t14072 = k_string_n("ok", 2); Value _t14073[] = {_t14071, _t14072}; k_apply(_t14070, _t14073, 2, NULL, NULL, 0, 1624); }); int _t14069 = k_need_bool(_t14068, "and", 1624); (_t14069 == 0 ? k_bool(0) : k_bool(k_need_bool(({ Value _t14074 = ({ Value _t14076 = k_bound(g_m1_tagged_value, "tagged_value", 1624); Value _t14077 = v_result_14064; Value _t14078[] = {_t14077}; k_apply(_t14076, _t14078, 1, NULL, NULL, 0, 1624); }); Value _t14075 = k_bool(1); k_binary(KOP_EQ, _t14074, _t14075, 1624); }), "and", 1624))); }); if (_t14067.kind != K_BOOL) k_error(1624, "if condition must be true or false"); (_t14067.i ? ({ Value _t14079 = k_bound(g_m1_test_passed, "test_passed", 1624); Value _t14080 = v_module_14041; Value _t14081 = v_i_14042; Value _t14082 = v_failed_14043; Value _t14083 = v_item_14052; Value _t14084[] = {_t14080, _t14081, _t14082, _t14083}; k_tailcall(_t14079, _t14084, 4, NULL, NULL, 0, 1624); }) : ({ Value _t14085 = k_bound(g_m1_test_failed, "test_failed", 1624); Value _t14086 = v_module_14041; Value _t14087 = v_i_14042; Value _t14088 = v_failed_14043; Value _t14089 = v_item_14052; Value _t14090 = v_result_14064; Value _t14091[] = {_t14086, _t14087, _t14088, _t14089, _t14090}; k_tailcall(_t14085, _t14091, 5, NULL, NULL, 0, 1624); })); }); });
    }
    _next438: ;
    k_no_match("run_one_test", args, 3, 1621);
    return k_nap();
}

static Value fn_m1_test_passed(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_14091 = k_nap();
        Value v_i_14092 = k_nap();
        Value v_failed_14093 = k_nap();
        Value v_item_14094 = k_nap();
        Value _t14096 = args[0];
        v_module_14091 = _t14096;
        Value _t14097 = args[1];
        v_i_14092 = _t14097;
        Value _t14098 = args[2];
        v_failed_14093 = _t14098;
        Value _t14099 = args[3];
        v_item_14094 = _t14099;
        return ({ (void)(({ Value _t14100 = ({ Value _t14101 = k_string_n("ok ", 3); Value _t14102 = ({ Value _t14103 = v_item_14094; Value _t14104 = k_string_n("a", 1); k_index(_t14103, _t14104, 0, 1627); }); k_binary(KOP_CONCAT, _t14101, _t14102, 1627); }); Value _t14105 = g_b_m1_kana; Value _t14106[] = {_t14100}; k_apply(_t14105, _t14106, 1, NULL, NULL, 0, 1627); })); ({ Value _t14107 = k_bound(g_m1_run_test_list, "run_test_list", 1628); Value _t14108 = v_module_14091; Value _t14109 = ({ Value _t14110 = v_i_14092; Value _t14111 = k_int(1LL); k_binary(KOP_ADD, _t14110, _t14111, 1628); }); Value _t14112 = v_failed_14093; Value _t14113[] = {_t14108, _t14109, _t14112}; k_tailcall(_t14107, _t14113, 3, NULL, NULL, 0, 1628); }); });
    }
    _next439: ;
    k_no_match("test_passed", args, 4, 1626);
    return k_nap();
}

static Value fn_m1_test_failed(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_module_14113 = k_nap();
        Value v_i_14114 = k_nap();
        Value v_failed_14115 = k_nap();
        Value v_item_14116 = k_nap();
        Value v_result_14117 = k_nap();
        Value _t14119 = args[0];
        v_module_14113 = _t14119;
        Value _t14120 = args[1];
        v_i_14114 = _t14120;
        Value _t14121 = args[2];
        v_failed_14115 = _t14121;
        Value _t14122 = args[3];
        v_item_14116 = _t14122;
        Value _t14123 = args[4];
        v_result_14117 = _t14123;
        return ({ (void)(({ Value _t14124 = ({ Value _t14125 = k_string_n("FAIL ", 5); Value _t14126 = ({ Value _t14127 = v_item_14116; Value _t14128 = k_string_n("a", 1); k_index(_t14127, _t14128, 0, 1631); }); k_binary(KOP_CONCAT, _t14125, _t14126, 1631); }); Value _t14129 = g_b_m1_kana; Value _t14130[] = {_t14124}; k_apply(_t14129, _t14130, 1, NULL, NULL, 0, 1631); })); ({ Value _t14131 = k_bound(g_m1_run_test_list, "run_test_list", 1632); Value _t14132 = v_module_14113; Value _t14133 = ({ Value _t14134 = v_i_14114; Value _t14135 = k_int(1LL); k_binary(KOP_ADD, _t14134, _t14135, 1632); }); Value _t14136 = ({ Value _t14137 = v_failed_14115; Value _t14138 = k_int(1LL); k_binary(KOP_ADD, _t14137, _t14138, 1632); }); Value _t14139[] = {_t14132, _t14133, _t14136}; k_tailcall(_t14131, _t14139, 3, NULL, NULL, 0, 1632); }); });
    }
    _next440: ;
    k_no_match("test_failed", args, 5, 1630);
    return k_nap();
}

static Value fn_m1_main(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_args_14139 = k_nap();
        Value _t14141 = args[0];
        v_args_14139 = _t14141;
        return ({  ({ Value _t14142 = ({ Value _t14143 = v_args_14139; Value _t14144 = ({ Value _t14145[] = {k_nap()}; k_list_from(_t14145, 0); }); k_binary(KOP_EQ, _t14143, _t14144, 1635); }); if (_t14142.kind != K_BOOL) k_error(1635, "if condition must be true or false"); (_t14142.i ? ({ Value _t14146 = k_bound(g_m1_usage, "usage", 1635); Value _t14147 = k_nap(); Value _t14148[] = {_t14147}; k_tailcall(_t14146, _t14148, 1, NULL, NULL, 0, 1635); }) : ({ Value _t14149 = ({ Value _t14150 = ({ Value _t14152 = v_args_14139; Value _t14153 = k_int(0LL); k_index(_t14152, _t14153, 0, 1635); }); Value _t14151 = k_string_n("test", 4); k_binary(KOP_EQ, _t14150, _t14151, 1635); }); if (_t14149.kind != K_BOOL) k_error(1635, "if condition must be true or false"); (_t14149.i ? ({ Value _t14154 = k_bound(g_m1_finish, "finish", 1635); Value _t14155 = ({ Value _t14156 = k_bound(g_m1_run_tests, "run_tests", 1635); Value _t14157 = ({ Value _t14158 = v_args_14139; Value _t14159 = k_int(1LL); k_index(_t14158, _t14159, 0, 1635); }); Value _t14160[] = {_t14157}; k_apply(_t14156, _t14160, 1, NULL, NULL, 0, 1635); }); Value _t14161[] = {_t14155}; k_tailcall(_t14154, _t14161, 1, NULL, NULL, 0, 1635); }) : ({ Value _t14162 = k_bound(g_m1_finish, "finish", 1635); Value _t14163 = ({ Value _t14164 = k_bound(g_m1_run_program, "run_program", 1635); Value _t14165 = ({ Value _t14166 = v_args_14139; Value _t14167 = k_int(0LL); k_index(_t14166, _t14167, 0, 1635); }); Value _t14168 = ({ Value _t14169 = g_b_m1_slice; Value _t14170 = v_args_14139; Value _t14171 = k_int(1LL); Value _t14172 = ({ Value _t14173 = g_b_m1_len; Value _t14174 = v_args_14139; Value _t14175[] = {_t14174}; k_apply(_t14173, _t14175, 1, NULL, NULL, 0, 1635); }); Value _t14176[] = {_t14170, _t14171, _t14172}; k_apply(_t14169, _t14176, 3, NULL, NULL, 0, 1635); }); Value _t14177[] = {_t14165, _t14168}; k_apply(_t14164, _t14177, 2, NULL, NULL, 0, 1635); }); Value _t14178[] = {_t14163}; k_tailcall(_t14162, _t14178, 1, NULL, NULL, 0, 1635); })); })); }); });
    }
    _next441: ;
    k_no_match("main", args, 1, 1634);
    return k_nap();
}

static Value fn_m1_usage(Value *captured, Value *args) {
    (void)captured;
    {
        Value _t14179 = args[0];
        return ({ (void)(({ Value _t14180 = k_string_n("usage: kalang.kalang program.kalang [args...]", 45); Value _t14181 = g_b_m1_kana; Value _t14182[] = {_t14180}; k_apply(_t14181, _t14182, 1, NULL, NULL, 0, 1638); })); k_int(1LL); });
    }
    _next442: ;
    k_no_match("usage", args, 1, 1637);
    return k_nap();
}

static Value fn_m1_finish(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_result_14182 = k_nap();
        Value _t14184 = args[0];
        v_result_14182 = _t14184;
        return ({  ({ Value _t14185 = ({ Value _t14186 = k_bound(g_m1_is_tagged, "is_tagged", 1642); Value _t14187 = v_result_14182; Value _t14188 = k_string_n("ok", 2); Value _t14189[] = {_t14187, _t14188}; k_apply(_t14186, _t14189, 2, NULL, NULL, 0, 1642); }); if (_t14185.kind != K_BOOL) k_error(1642, "if condition must be true or false"); (_t14185.i ? ({ Value _t14190 = k_bound(g_m1_finish_ok, "finish_ok", 1642); Value _t14191 = ({ Value _t14192 = k_bound(g_m1_tagged_value, "tagged_value", 1642); Value _t14193 = v_result_14182; Value _t14194[] = {_t14193}; k_apply(_t14192, _t14194, 1, NULL, NULL, 0, 1642); }); Value _t14195[] = {_t14191}; k_tailcall(_t14190, _t14195, 1, NULL, NULL, 0, 1642); }) : ({ Value _t14196 = k_bound(g_m1_report_error, "report_error", 1642); Value _t14197 = ({ Value _t14198 = k_bound(g_m1_tagged_value, "tagged_value", 1642); Value _t14199 = v_result_14182; Value _t14200[] = {_t14199}; k_apply(_t14198, _t14200, 1, NULL, NULL, 0, 1642); }); Value _t14201[] = {_t14197}; k_tailcall(_t14196, _t14201, 1, NULL, NULL, 0, 1642); })); }); });
    }
    _next443: ;
    k_no_match("finish", args, 1, 1641);
    return k_nap();
}

static Value fn_m1_finish_ok(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_value_14201 = k_nap();
        Value _t14203 = args[0];
        v_value_14201 = _t14203;
        return ({ Value _t14204 = ({ Value _t14205 = ({ Value _t14207 = k_bound(g_m1_kind_of, "kind_of", 1644); Value _t14208 = v_value_14201; Value _t14209[] = {_t14208}; k_apply(_t14207, _t14209, 1, NULL, NULL, 0, 1644); }); Value _t14206 = k_string_n("int", 3); k_binary(KOP_EQ, _t14205, _t14206, 1644); }); if (_t14204.kind != K_BOOL) k_error(1644, "if condition must be true or false"); (_t14204.i ? v_value_14201 : k_int(0LL)); });
    }
    _next444: ;
    k_no_match("finish_ok", args, 1, 1644);
    return k_nap();
}

static Value fn_m1_report_error(Value *captured, Value *args) {
    (void)captured;
    {
        Value v_msg_14209 = k_nap();
        Value _t14211 = args[0];
        v_msg_14209 = _t14211;
        return ({ (void)(({ Value _t14212 = ({ Value _t14213 = k_string_n("kalang: ", 8); Value _t14214 = v_msg_14209; k_binary(KOP_CONCAT, _t14213, _t14214, 1647); }); Value _t14215 = g_b_m1_kana; Value _t14216[] = {_t14212}; k_apply(_t14215, _t14216, 1, NULL, NULL, 0, 1647); })); k_int(1LL); });
    }
    _next445: ;
    k_no_match("report_error", args, 1, 1646);
    return k_nap();
}

static void k_init(void) {

    g_b_m1_ask = k_builtin("ask", 0);
    g_b_m1_bytes = k_builtin("bytes", 0);
    g_b_m1_chars = k_builtin("chars", 0);
    g_b_m1_contains = k_builtin("contains", 0);
    g_b_m1_err = k_builtin("err", 0);
    g_b_m1_has = k_builtin("has", 0);
    g_b_m1_join = k_builtin("join", 0);
    g_b_m1_kana = k_builtin("kana", 0);
    g_b_m1_keys = k_builtin("keys", 0);
    g_b_m1_kind = k_builtin("kind", 0);
    g_b_m1_len = k_builtin("len", 0);
    g_b_m1_now = k_builtin("now", 0);
    g_b_m1_num = k_builtin("num", 0);
    g_b_m1_ok = k_builtin("ok", 0);
    g_b_m1_push = k_builtin("push", 0);
    g_b_m1_rand = k_builtin("rand", 0);
    g_b_m1_read = k_builtin("read", 0);
    g_b_m1_sleep = k_builtin("sleep", 0);
    g_b_m1_slice = k_builtin("slice", 0);
    g_b_m1_split = k_builtin("split", 0);
    g_b_m1_text = k_builtin("text", 0);
    g_b_m1_trim = k_builtin("trim", 0);
    g_b_m1_write = k_builtin("write", 0);
    g_m0_map = k_make_func(fn_m0_map, NULL, 0, "map", 2, fn_m0_map_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m0_filter = k_make_func(fn_m0_filter, NULL, 0, "filter", 2, fn_m0_filter_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m0_fold = k_make_func(fn_m0_fold, NULL, 0, "fold", 3, fn_m0_fold_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m0_sum = k_make_func(fn_m0_sum, NULL, 0, "sum", 1, fn_m0_sum_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m0_product = k_make_func(fn_m0_product, NULL, 0, "product", 1, fn_m0_product_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m0__reverse_acc = k_make_func(fn_m0__reverse_acc, NULL, 0, "_reverse_acc", 2, fn_m0__reverse_acc_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m0_reverse = k_make_func(fn_m0_reverse, NULL, 0, "reverse", 1, fn_m0_reverse_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m0_any = k_make_func(fn_m0_any, NULL, 0, "any", 2, fn_m0_any_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m0_all = k_make_func(fn_m0_all, NULL, 0, "all", 2, fn_m0_all_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_nap = k_make_func(fn_m1_make_nap, NULL, 0, "make_nap", 1, fn_m1_make_nap_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_tag = k_make_func(fn_m1_make_tag, NULL, 0, "make_tag", 2, fn_m1_make_tag_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_tag_of = k_make_func(fn_m1_tag_of, NULL, 0, "tag_of", 1, fn_m1_tag_of_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_tagged_value = k_make_func(fn_m1_tagged_value, NULL, 0, "tagged_value", 1, fn_m1_tagged_value_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_tok = k_make_func(fn_m1_make_tok, NULL, 0, "make_tok", 5, fn_m1_make_tok_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_node = k_make_func(fn_m1_make_node, NULL, 0, "make_node", 6, fn_m1_make_node_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_part = k_make_func(fn_m1_make_part, NULL, 0, "make_part", 2, fn_m1_make_part_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_is_tagged = k_make_func(fn_m1_is_tagged, NULL, 0, "is_tagged", 2, fn_m1_is_tagged_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_kind_of = k_make_func(fn_m1_kind_of, NULL, 0, "kind_of", 1, fn_m1_kind_of_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_is_nap = k_make_func(fn_m1_is_nap, NULL, 0, "is_nap", 1, fn_m1_is_nap_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_show_value = k_make_func(fn_m1_show_value, NULL, 0, "show_value", 1, fn_m1_show_value_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_show_quoted = k_make_func(fn_m1_show_quoted, NULL, 0, "show_quoted", 1, fn_m1_show_quoted_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_show_dict = k_make_func(fn_m1_show_dict, NULL, 0, "show_dict", 1, fn_m1_show_dict_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_strict_eq = k_make_func(fn_m1_strict_eq, NULL, 0, "strict_eq", 2, fn_m1_strict_eq_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_list_eq = k_make_func(fn_m1_list_eq, NULL, 0, "list_eq", 2, fn_m1_list_eq_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_zip_pairs = k_make_func(fn_m1_zip_pairs, NULL, 0, "zip_pairs", 2, fn_m1_zip_pairs_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_dict_eq = k_make_func(fn_m1_dict_eq, NULL, 0, "dict_eq", 2, fn_m1_dict_eq_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_is_digit = k_make_func(fn_m1_is_digit, NULL, 0, "is_digit", 1, fn_m1_is_digit_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_is_alpha = k_make_func(fn_m1_is_alpha, NULL, 0, "is_alpha", 1, fn_m1_is_alpha_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_is_ident_char = k_make_func(fn_m1_is_ident_char, NULL, 0, "is_ident_char", 1, fn_m1_is_ident_char_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_is_space = k_make_func(fn_m1_is_space, NULL, 0, "is_space", 1, fn_m1_is_space_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_starts_at = k_make_func(fn_m1_starts_at, NULL, 0, "starts_at", 3, fn_m1_starts_at_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_char_in = k_make_func(fn_m1_char_in, NULL, 0, "char_in", 2, fn_m1_char_in_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_all = k_make_func(fn_m1_lex_all, NULL, 0, "lex_all", 1, fn_m1_lex_all_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_loop = k_make_func(fn_m1_lex_loop, NULL, 0, "lex_loop", 4, fn_m1_lex_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_finish_lex = k_make_func(fn_m1_finish_lex, NULL, 0, "finish_lex", 4, fn_m1_finish_lex_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_more = k_make_func(fn_m1_lex_more, NULL, 0, "lex_more", 4, fn_m1_lex_more_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_step = k_make_func(fn_m1_lex_step, NULL, 0, "lex_step", 4, fn_m1_lex_step_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_eof = k_make_func(fn_m1_lex_eof, NULL, 0, "lex_eof", 4, fn_m1_lex_eof_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_dispatch = k_make_func(fn_m1_lex_dispatch, NULL, 0, "lex_dispatch", 5, fn_m1_lex_dispatch_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_skip_comment = k_make_func(fn_m1_skip_comment, NULL, 0, "skip_comment", 3, fn_m1_skip_comment_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_ident = k_make_func(fn_m1_scan_ident, NULL, 0, "scan_ident", 2, fn_m1_scan_ident_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_ident = k_make_func(fn_m1_lex_ident, NULL, 0, "lex_ident", 4, fn_m1_lex_ident_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_digits = k_make_func(fn_m1_scan_digits, NULL, 0, "scan_digits", 2, fn_m1_scan_digits_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_number = k_make_func(fn_m1_lex_number, NULL, 0, "lex_number", 4, fn_m1_lex_number_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_duration_unit = k_make_func(fn_m1_duration_unit, NULL, 0, "duration_unit", 2, fn_m1_duration_unit_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_ident_at = k_make_func(fn_m1_ident_at, NULL, 0, "ident_at", 2, fn_m1_ident_at_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_duration = k_make_func(fn_m1_lex_duration, NULL, 0, "lex_duration", 6, fn_m1_lex_duration_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_plain_number = k_make_func(fn_m1_lex_plain_number, NULL, 0, "lex_plain_number", 5, fn_m1_lex_plain_number_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_symbol = k_make_func(fn_m1_lex_symbol, NULL, 0, "lex_symbol", 4, fn_m1_lex_symbol_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_two_symbol = k_make_func(fn_m1_lex_two_symbol, NULL, 0, "lex_two_symbol", 5, fn_m1_lex_two_symbol_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_one_symbol = k_make_func(fn_m1_lex_one_symbol, NULL, 0, "lex_one_symbol", 4, fn_m1_lex_one_symbol_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_push_symbol = k_make_func(fn_m1_lex_push_symbol, NULL, 0, "lex_push_symbol", 5, fn_m1_lex_push_symbol_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_bad_char = k_make_func(fn_m1_lex_bad_char, NULL, 0, "lex_bad_char", 5, fn_m1_lex_bad_char_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_string = k_make_func(fn_m1_lex_string, NULL, 0, "lex_string", 4, fn_m1_lex_string_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_string = k_make_func(fn_m1_scan_string, NULL, 0, "scan_string", 6, fn_m1_scan_string_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_finish_string = k_make_func(fn_m1_finish_string, NULL, 0, "finish_string", 4, fn_m1_finish_string_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_flush_buf = k_make_func(fn_m1_flush_buf, NULL, 0, "flush_buf", 2, fn_m1_flush_buf_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_string_char = k_make_func(fn_m1_scan_string_char, NULL, 0, "scan_string_char", 7, fn_m1_scan_string_char_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_escape = k_make_func(fn_m1_scan_escape, NULL, 0, "scan_escape", 6, fn_m1_scan_escape_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_interp = k_make_func(fn_m1_scan_interp, NULL, 0, "scan_interp", 6, fn_m1_scan_interp_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_brace_escape = k_make_func(fn_m1_scan_brace_escape, NULL, 0, "scan_brace_escape", 7, fn_m1_scan_brace_escape_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_interp_expr = k_make_func(fn_m1_scan_interp_expr, NULL, 0, "scan_interp_expr", 6, fn_m1_scan_interp_expr_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_find_close_brace = k_make_func(fn_m1_find_close_brace, NULL, 0, "find_close_brace", 2, fn_m1_find_close_brace_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_plain_char = k_make_func(fn_m1_scan_plain_char, NULL, 0, "scan_plain_char", 7, fn_m1_scan_plain_char_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_line = k_make_func(fn_m1_make_line, NULL, 0, "make_line", 3, fn_m1_make_line_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_trim_left = k_make_func(fn_m1_trim_left, NULL, 0, "trim_left", 1, fn_m1_trim_left_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_spaces = k_make_func(fn_m1_scan_spaces, NULL, 0, "scan_spaces", 2, fn_m1_scan_spaces_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_trim_right = k_make_func(fn_m1_trim_right, NULL, 0, "trim_right", 1, fn_m1_trim_right_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_spaces_back = k_make_func(fn_m1_scan_spaces_back, NULL, 0, "scan_spaces_back", 2, fn_m1_scan_spaces_back_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_strip_text = k_make_func(fn_m1_strip_text, NULL, 0, "strip_text", 1, fn_m1_strip_text_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_expand_tabs = k_make_func(fn_m1_expand_tabs, NULL, 0, "expand_tabs", 1, fn_m1_expand_tabs_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_count_indent = k_make_func(fn_m1_count_indent, NULL, 0, "count_indent", 1, fn_m1_count_indent_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_split_physical = k_make_func(fn_m1_split_physical, NULL, 0, "split_physical", 1, fn_m1_split_physical_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_split_physical_loop = k_make_func(fn_m1_split_physical_loop, NULL, 0, "split_physical_loop", 4, fn_m1_split_physical_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_finish_physical = k_make_func(fn_m1_finish_physical, NULL, 0, "finish_physical", 3, fn_m1_finish_physical_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_split_at_newline = k_make_func(fn_m1_split_at_newline, NULL, 0, "split_at_newline", 4, fn_m1_split_at_newline_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_count_triple = k_make_func(fn_m1_count_triple, NULL, 0, "count_triple", 3, fn_m1_count_triple_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_bracket_depth = k_make_func(fn_m1_bracket_depth, NULL, 0, "bracket_depth", 1, fn_m1_bracket_depth_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_depth = k_make_func(fn_m1_scan_depth, NULL, 0, "scan_depth", 5, fn_m1_scan_depth_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_depth_char = k_make_func(fn_m1_scan_depth_char, NULL, 0, "scan_depth_char", 6, fn_m1_scan_depth_char_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_depth_bracket = k_make_func(fn_m1_scan_depth_bracket, NULL, 0, "scan_depth_bracket", 4, fn_m1_scan_depth_bracket_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_has_brackets = k_make_func(fn_m1_has_brackets, NULL, 0, "has_brackets", 1, fn_m1_has_brackets_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_logical_lines = k_make_func(fn_m1_logical_lines, NULL, 0, "logical_lines", 1, fn_m1_logical_lines_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_process_lines = k_make_func(fn_m1_process_lines, NULL, 0, "process_lines", 7, fn_m1_process_lines_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_finish_lines = k_make_func(fn_m1_finish_lines, NULL, 0, "finish_lines", 4, fn_m1_finish_lines_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_push_line = k_make_func(fn_m1_push_line, NULL, 0, "push_line", 4, fn_m1_push_line_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_process_one_line = k_make_func(fn_m1_process_one_line, NULL, 0, "process_one_line", 7, fn_m1_process_one_line_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_start_logical = k_make_func(fn_m1_start_logical, NULL, 0, "start_logical", 4, fn_m1_start_logical_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_emit_start = k_make_func(fn_m1_emit_start, NULL, 0, "emit_start", 5, fn_m1_emit_start_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_continue_logical = k_make_func(fn_m1_continue_logical, NULL, 0, "continue_logical", 8, fn_m1_continue_logical_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_emit_logical = k_make_func(fn_m1_emit_logical, NULL, 0, "emit_logical", 6, fn_m1_emit_logical_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_parser = k_make_func(fn_m1_make_parser, NULL, 0, "make_parser", 2, fn_m1_make_parser_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_min_int = k_make_func(fn_m1_min_int, NULL, 0, "min_int", 2, fn_m1_min_int_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_peek_at = k_make_func(fn_m1_peek_at, NULL, 0, "peek_at", 2, fn_m1_peek_at_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_peek_tok = k_make_func(fn_m1_peek_tok, NULL, 0, "peek_tok", 1, fn_m1_peek_tok_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_next_tok = k_make_func(fn_m1_next_tok, NULL, 0, "next_tok", 1, fn_m1_next_tok_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_at_sym = k_make_func(fn_m1_at_sym, NULL, 0, "at_sym", 2, fn_m1_at_sym_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_at_kw = k_make_func(fn_m1_at_kw, NULL, 0, "at_kw", 2, fn_m1_at_kw_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_set_error = k_make_func(fn_m1_set_error, NULL, 0, "set_error", 2, fn_m1_set_error_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_assign_error = k_make_func(fn_m1_assign_error, NULL, 0, "assign_error", 2, fn_m1_assign_error_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_expect_sym = k_make_func(fn_m1_expect_sym, NULL, 0, "expect_sym", 2, fn_m1_expect_sym_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_expect_kw = k_make_func(fn_m1_expect_kw, NULL, 0, "expect_kw", 2, fn_m1_expect_kw_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_expect_fail = k_make_func(fn_m1_expect_fail, NULL, 0, "expect_fail", 2, fn_m1_expect_fail_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lex_all_at = k_make_func(fn_m1_lex_all_at, NULL, 0, "lex_all_at", 2, fn_m1_lex_all_at_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_expr_text = k_make_func(fn_m1_parse_expr_text, NULL, 0, "parse_expr_text", 2, fn_m1_parse_expr_text_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_expr_toks = k_make_func(fn_m1_parse_expr_toks, NULL, 0, "parse_expr_toks", 2, fn_m1_parse_expr_toks_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_pipe = k_make_func(fn_m1_parse_pipe, NULL, 0, "parse_pipe", 1, fn_m1_parse_pipe_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_pipe_loop = k_make_func(fn_m1_pipe_loop, NULL, 0, "pipe_loop", 2, fn_m1_pipe_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_pipe_step = k_make_func(fn_m1_pipe_step, NULL, 0, "pipe_step", 2, fn_m1_pipe_step_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_binary = k_make_func(fn_m1_parse_binary, NULL, 0, "parse_binary", 3, fn_m1_parse_binary_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_binary_loop = k_make_func(fn_m1_binary_loop, NULL, 0, "binary_loop", 4, fn_m1_binary_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_binary_step = k_make_func(fn_m1_binary_step, NULL, 0, "binary_step", 5, fn_m1_binary_step_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_or = k_make_func(fn_m1_parse_or, NULL, 0, "parse_or", 1, fn_m1_parse_or_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_and = k_make_func(fn_m1_parse_and, NULL, 0, "parse_and", 1, fn_m1_parse_and_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_cmp = k_make_func(fn_m1_parse_cmp, NULL, 0, "parse_cmp", 1, fn_m1_parse_cmp_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_concat = k_make_func(fn_m1_parse_concat, NULL, 0, "parse_concat", 1, fn_m1_parse_concat_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_add = k_make_func(fn_m1_parse_add, NULL, 0, "parse_add", 1, fn_m1_parse_add_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_mul = k_make_func(fn_m1_parse_mul, NULL, 0, "parse_mul", 1, fn_m1_parse_mul_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_unary = k_make_func(fn_m1_parse_unary, NULL, 0, "parse_unary", 1, fn_m1_parse_unary_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_unary_node = k_make_func(fn_m1_unary_node, NULL, 0, "unary_node", 2, fn_m1_unary_node_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_postfix = k_make_func(fn_m1_parse_postfix, NULL, 0, "parse_postfix", 1, fn_m1_parse_postfix_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_postfix_loop = k_make_func(fn_m1_postfix_loop, NULL, 0, "postfix_loop", 2, fn_m1_postfix_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_postfix_index = k_make_func(fn_m1_postfix_index, NULL, 0, "postfix_index", 2, fn_m1_postfix_index_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_postfix_propagate = k_make_func(fn_m1_postfix_propagate, NULL, 0, "postfix_propagate", 2, fn_m1_postfix_propagate_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_postfix_range = k_make_func(fn_m1_postfix_range, NULL, 0, "postfix_range", 2, fn_m1_postfix_range_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_starts_argument = k_make_func(fn_m1_starts_argument, NULL, 0, "starts_argument", 1, fn_m1_starts_argument_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_call = k_make_func(fn_m1_parse_call, NULL, 0, "parse_call", 1, fn_m1_parse_call_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_call_loop = k_make_func(fn_m1_call_loop, NULL, 0, "call_loop", 4, fn_m1_call_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_glued_bracket = k_make_func(fn_m1_glued_bracket, NULL, 0, "glued_bracket", 2, fn_m1_glued_bracket_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_is_named_arg = k_make_func(fn_m1_is_named_arg, NULL, 0, "is_named_arg", 2, fn_m1_is_named_arg_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_call_named = k_make_func(fn_m1_call_named, NULL, 0, "call_named", 5, fn_m1_call_named_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_call_arg = k_make_func(fn_m1_call_arg, NULL, 0, "call_arg", 4, fn_m1_call_arg_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_finish_call = k_make_func(fn_m1_finish_call, NULL, 0, "finish_call", 4, fn_m1_finish_call_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_argument = k_make_func(fn_m1_parse_argument, NULL, 0, "parse_argument", 1, fn_m1_parse_argument_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_argument_loop = k_make_func(fn_m1_argument_loop, NULL, 0, "argument_loop", 2, fn_m1_argument_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_argument_index = k_make_func(fn_m1_argument_index, NULL, 0, "argument_index", 2, fn_m1_argument_index_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_argument_range = k_make_func(fn_m1_argument_range, NULL, 0, "argument_range", 2, fn_m1_argument_range_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_duration = k_make_func(fn_m1_make_duration, NULL, 0, "make_duration", 1, fn_m1_make_duration_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_primary = k_make_func(fn_m1_parse_primary, NULL, 0, "parse_primary", 1, fn_m1_parse_primary_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_bad_primary = k_make_func(fn_m1_bad_primary, NULL, 0, "bad_primary", 2, fn_m1_bad_primary_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_string_node = k_make_func(fn_m1_string_node, NULL, 0, "string_node", 2, fn_m1_string_node_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_convert_parts = k_make_func(fn_m1_convert_parts, NULL, 0, "convert_parts", 2, fn_m1_convert_parts_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_convert_part = k_make_func(fn_m1_convert_part, NULL, 0, "convert_part", 2, fn_m1_convert_part_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_convert_expr_part = k_make_func(fn_m1_convert_expr_part, NULL, 0, "convert_expr_part", 2, fn_m1_convert_expr_part_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_convert_expr_fail = k_make_func(fn_m1_convert_expr_fail, NULL, 0, "convert_expr_fail", 2, fn_m1_convert_expr_fail_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_ident_node = k_make_func(fn_m1_ident_node, NULL, 0, "ident_node", 2, fn_m1_ident_node_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_is_keyword = k_make_func(fn_m1_is_keyword, NULL, 0, "is_keyword", 1, fn_m1_is_keyword_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_member_or_var = k_make_func(fn_m1_member_or_var, NULL, 0, "member_or_var", 2, fn_m1_member_or_var_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_member_node = k_make_func(fn_m1_member_node, NULL, 0, "member_node", 2, fn_m1_member_node_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_if_node = k_make_func(fn_m1_if_node, NULL, 0, "if_node", 1, fn_m1_if_node_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_paren_node = k_make_func(fn_m1_paren_node, NULL, 0, "paren_node", 1, fn_m1_paren_node_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_lambda_params = k_make_func(fn_m1_scan_lambda_params, NULL, 0, "scan_lambda_params", 2, fn_m1_scan_lambda_params_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_scan_lambda_more = k_make_func(fn_m1_scan_lambda_more, NULL, 0, "scan_lambda_more", 3, fn_m1_scan_lambda_more_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lambda_node = k_make_func(fn_m1_lambda_node, NULL, 0, "lambda_node", 2, fn_m1_lambda_node_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_grouped_node = k_make_func(fn_m1_grouped_node, NULL, 0, "grouped_node", 2, fn_m1_grouped_node_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_list_node = k_make_func(fn_m1_list_node, NULL, 0, "list_node", 1, fn_m1_list_node_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_list_loop = k_make_func(fn_m1_list_loop, NULL, 0, "list_loop", 2, fn_m1_list_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_list_more = k_make_func(fn_m1_list_more, NULL, 0, "list_more", 2, fn_m1_list_more_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_dict_node = k_make_func(fn_m1_dict_node, NULL, 0, "dict_node", 1, fn_m1_dict_node_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_dict_loop = k_make_func(fn_m1_dict_loop, NULL, 0, "dict_loop", 2, fn_m1_dict_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_dict_more = k_make_func(fn_m1_dict_more, NULL, 0, "dict_more", 2, fn_m1_dict_more_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_params = k_make_func(fn_m1_parse_params, NULL, 0, "parse_params", 1, fn_m1_parse_params_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_params_loop = k_make_func(fn_m1_params_loop, NULL, 0, "params_loop", 2, fn_m1_params_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_params_more = k_make_func(fn_m1_params_more, NULL, 0, "params_more", 2, fn_m1_params_more_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_param_default = k_make_func(fn_m1_param_default, NULL, 0, "param_default", 2, fn_m1_param_default_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_read_default = k_make_func(fn_m1_read_default, NULL, 0, "read_default", 1, fn_m1_read_default_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_literal_expr = k_make_func(fn_m1_parse_literal_expr, NULL, 0, "parse_literal_expr", 1, fn_m1_parse_literal_expr_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_neg_literal = k_make_func(fn_m1_neg_literal, NULL, 0, "neg_literal", 1, fn_m1_neg_literal_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_bad_literal = k_make_func(fn_m1_bad_literal, NULL, 0, "bad_literal", 1, fn_m1_bad_literal_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_pattern = k_make_func(fn_m1_parse_pattern, NULL, 0, "parse_pattern", 1, fn_m1_parse_pattern_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_cons_pattern = k_make_func(fn_m1_cons_pattern, NULL, 0, "cons_pattern", 2, fn_m1_cons_pattern_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_strhead_pattern = k_make_func(fn_m1_strhead_pattern, NULL, 0, "strhead_pattern", 2, fn_m1_strhead_pattern_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_pattern_primary = k_make_func(fn_m1_parse_pattern_primary, NULL, 0, "parse_pattern_primary", 1, fn_m1_parse_pattern_primary_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_num_pattern = k_make_func(fn_m1_num_pattern, NULL, 0, "num_pattern", 2, fn_m1_num_pattern_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_range_pattern = k_make_func(fn_m1_range_pattern, NULL, 0, "range_pattern", 2, fn_m1_range_pattern_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_ident_pattern = k_make_func(fn_m1_ident_pattern, NULL, 0, "ident_pattern", 2, fn_m1_ident_pattern_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_neg_pattern = k_make_func(fn_m1_neg_pattern, NULL, 0, "neg_pattern", 1, fn_m1_neg_pattern_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_list_pattern = k_make_func(fn_m1_list_pattern, NULL, 0, "list_pattern", 1, fn_m1_list_pattern_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_list_pattern_loop = k_make_func(fn_m1_list_pattern_loop, NULL, 0, "list_pattern_loop", 2, fn_m1_list_pattern_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_list_pattern_more = k_make_func(fn_m1_list_pattern_more, NULL, 0, "list_pattern_more", 2, fn_m1_list_pattern_more_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_dict_pattern = k_make_func(fn_m1_dict_pattern, NULL, 0, "dict_pattern", 1, fn_m1_dict_pattern_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_dict_pattern_loop = k_make_func(fn_m1_dict_pattern_loop, NULL, 0, "dict_pattern_loop", 2, fn_m1_dict_pattern_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_dict_pattern_more = k_make_func(fn_m1_dict_pattern_more, NULL, 0, "dict_pattern_more", 2, fn_m1_dict_pattern_more_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_paren_pattern = k_make_func(fn_m1_paren_pattern, NULL, 0, "paren_pattern", 1, fn_m1_paren_pattern_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_bad_pattern = k_make_func(fn_m1_bad_pattern, NULL, 0, "bad_pattern", 2, fn_m1_bad_pattern_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_prog_state = k_make_func(fn_m1_make_prog_state, NULL, 0, "make_prog_state", 1, fn_m1_make_prog_state_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_prog_error = k_make_func(fn_m1_prog_error, NULL, 0, "prog_error", 3, fn_m1_prog_error_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_assign_prog_error = k_make_func(fn_m1_assign_prog_error, NULL, 0, "assign_prog_error", 3, fn_m1_assign_prog_error_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_unwrap = k_make_func(fn_m1_unwrap, NULL, 0, "unwrap", 3, fn_m1_unwrap_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_unwrap_fail = k_make_func(fn_m1_unwrap_fail, NULL, 0, "unwrap_fail", 3, fn_m1_unwrap_fail_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_find_top = k_make_func(fn_m1_find_top, NULL, 0, "find_top", 2, fn_m1_find_top_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_find_top_loop = k_make_func(fn_m1_find_top_loop, NULL, 0, "find_top_loop", 4, fn_m1_find_top_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_find_top_char = k_make_func(fn_m1_find_top_char, NULL, 0, "find_top_char", 5, fn_m1_find_top_char_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_program = k_make_func(fn_m1_parse_program, NULL, 0, "parse_program", 1, fn_m1_parse_program_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_program_loop = k_make_func(fn_m1_program_loop, NULL, 0, "program_loop", 2, fn_m1_program_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_program_step = k_make_func(fn_m1_program_step, NULL, 0, "program_step", 2, fn_m1_program_step_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_program_indent_error = k_make_func(fn_m1_program_indent_error, NULL, 0, "program_indent_error", 3, fn_m1_program_indent_error_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_program_dispatch = k_make_func(fn_m1_program_dispatch, NULL, 0, "program_dispatch", 3, fn_m1_program_dispatch_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_tokenize_line = k_make_func(fn_m1_tokenize_line, NULL, 0, "tokenize_line", 1, fn_m1_tokenize_line_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_preset_item = k_make_func(fn_m1_preset_item, NULL, 0, "preset_item", 4, fn_m1_preset_item_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_use_item = k_make_func(fn_m1_use_item, NULL, 0, "use_item", 4, fn_m1_use_item_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_test_item = k_make_func(fn_m1_test_item, NULL, 0, "test_item", 4, fn_m1_test_item_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_is_annotation = k_make_func(fn_m1_is_annotation, NULL, 0, "is_annotation", 1, fn_m1_is_annotation_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_annotation_item = k_make_func(fn_m1_annotation_item, NULL, 0, "annotation_item", 4, fn_m1_annotation_item_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_pending_annotation = k_make_func(fn_m1_pending_annotation, NULL, 0, "pending_annotation", 3, fn_m1_pending_annotation_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_annotated_group = k_make_func(fn_m1_annotated_group, NULL, 0, "annotated_group", 4, fn_m1_annotated_group_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_group_item = k_make_func(fn_m1_group_item, NULL, 0, "group_item", 4, fn_m1_group_item_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_take_pending = k_make_func(fn_m1_take_pending, NULL, 0, "take_pending", 2, fn_m1_take_pending_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_rules = k_make_func(fn_m1_parse_rules, NULL, 0, "parse_rules", 1, fn_m1_parse_rules_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_rules_loop = k_make_func(fn_m1_rules_loop, NULL, 0, "rules_loop", 2, fn_m1_rules_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_rules_more = k_make_func(fn_m1_rules_more, NULL, 0, "rules_more", 2, fn_m1_rules_more_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_rule = k_make_func(fn_m1_parse_rule, NULL, 0, "parse_rule", 2, fn_m1_parse_rule_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_params_from = k_make_func(fn_m1_parse_params_from, NULL, 0, "parse_params_from", 3, fn_m1_parse_params_from_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_params_fail = k_make_func(fn_m1_params_fail, NULL, 0, "params_fail", 4, fn_m1_params_fail_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_rule_body = k_make_func(fn_m1_rule_body, NULL, 0, "rule_body", 3, fn_m1_rule_body_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_def_or_const_item = k_make_func(fn_m1_def_or_const_item, NULL, 0, "def_or_const_item", 5, fn_m1_def_or_const_item_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_toplevel_error = k_make_func(fn_m1_toplevel_error, NULL, 0, "toplevel_error", 3, fn_m1_toplevel_error_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_oneline_def = k_make_func(fn_m1_oneline_def, NULL, 0, "oneline_def", 4, fn_m1_oneline_def_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_const_item = k_make_func(fn_m1_const_item, NULL, 0, "const_item", 5, fn_m1_const_item_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_block = k_make_func(fn_m1_parse_block, NULL, 0, "parse_block", 2, fn_m1_parse_block_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_block_loop = k_make_func(fn_m1_block_loop, NULL, 0, "block_loop", 3, fn_m1_block_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_block_more = k_make_func(fn_m1_block_more, NULL, 0, "block_more", 3, fn_m1_block_more_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_left_is_expr = k_make_func(fn_m1_left_is_expr, NULL, 0, "left_is_expr", 2, fn_m1_left_is_expr_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_parse_statement = k_make_func(fn_m1_parse_statement, NULL, 0, "parse_statement", 2, fn_m1_parse_statement_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_binding_or_mutate = k_make_func(fn_m1_binding_or_mutate, NULL, 0, "binding_or_mutate", 4, fn_m1_binding_or_mutate_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_mutate_statement = k_make_func(fn_m1_mutate_statement, NULL, 0, "mutate_statement", 4, fn_m1_mutate_statement_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_bind_statement = k_make_func(fn_m1_bind_statement, NULL, 0, "bind_statement", 5, fn_m1_bind_statement_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_bind_fallback = k_make_func(fn_m1_bind_fallback, NULL, 0, "bind_fallback", 4, fn_m1_bind_fallback_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_module = k_make_func(fn_m1_make_module, NULL, 0, "make_module", 2, fn_m1_make_module_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_function = k_make_func(fn_m1_make_function, NULL, 0, "make_function", 5, fn_m1_make_function_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_collect_defaults = k_make_func(fn_m1_collect_defaults, NULL, 0, "collect_defaults", 3, fn_m1_collect_defaults_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_collect_default = k_make_func(fn_m1_collect_default, NULL, 0, "collect_default", 3, fn_m1_collect_default_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_store_default = k_make_func(fn_m1_store_default, NULL, 0, "store_default", 3, fn_m1_store_default_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_builtin = k_make_func(fn_m1_make_builtin, NULL, 0, "make_builtin", 1, fn_m1_make_builtin_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lookup_name = k_make_func(fn_m1_lookup_name, NULL, 0, "lookup_name", 4, fn_m1_lookup_name_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_lookup_scopes = k_make_func(fn_m1_lookup_scopes, NULL, 0, "lookup_scopes", 3, fn_m1_lookup_scopes_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_node = k_make_func(fn_m1_eval_node, NULL, 0, "eval_node", 4, fn_m1_eval_node_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_interp = k_make_func(fn_m1_eval_interp, NULL, 0, "eval_interp", 3, fn_m1_eval_interp_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_interp_part = k_make_func(fn_m1_interp_part, NULL, 0, "interp_part", 3, fn_m1_interp_part_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_interp_expr_part = k_make_func(fn_m1_interp_expr_part, NULL, 0, "interp_expr_part", 3, fn_m1_interp_expr_part_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_first_err = k_make_func(fn_m1_first_err, NULL, 0, "first_err", 1, fn_m1_first_err_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_args = k_make_func(fn_m1_eval_args, NULL, 0, "eval_args", 3, fn_m1_eval_args_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_args_loop = k_make_func(fn_m1_eval_args_loop, NULL, 0, "eval_args_loop", 5, fn_m1_eval_args_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_arg_more = k_make_func(fn_m1_eval_arg_more, NULL, 0, "eval_arg_more", 5, fn_m1_eval_arg_more_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_list = k_make_func(fn_m1_eval_list, NULL, 0, "eval_list", 3, fn_m1_eval_list_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_dict = k_make_func(fn_m1_eval_dict, NULL, 0, "eval_dict", 3, fn_m1_eval_dict_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_dict_loop = k_make_func(fn_m1_eval_dict_loop, NULL, 0, "eval_dict_loop", 5, fn_m1_eval_dict_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_dict_more = k_make_func(fn_m1_eval_dict_more, NULL, 0, "eval_dict_more", 5, fn_m1_eval_dict_more_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_store_dict = k_make_func(fn_m1_store_dict, NULL, 0, "store_dict", 7, fn_m1_store_dict_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_range = k_make_func(fn_m1_eval_range, NULL, 0, "eval_range", 3, fn_m1_eval_range_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_build_range = k_make_func(fn_m1_build_range, NULL, 0, "build_range", 3, fn_m1_build_range_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_push_and_return = k_make_func(fn_m1_push_and_return, NULL, 0, "push_and_return", 2, fn_m1_push_and_return_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_build_range_step = k_make_func(fn_m1_build_range_step, NULL, 0, "build_range_step", 3, fn_m1_build_range_step_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_lambda = k_make_func(fn_m1_eval_lambda, NULL, 0, "eval_lambda", 3, fn_m1_eval_lambda_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_if = k_make_func(fn_m1_eval_if, NULL, 0, "eval_if", 4, fn_m1_eval_if_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_block = k_make_func(fn_m1_eval_block, NULL, 0, "eval_block", 4, fn_m1_eval_block_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_statements = k_make_func(fn_m1_eval_statements, NULL, 0, "eval_statements", 6, fn_m1_eval_statements_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_statement = k_make_func(fn_m1_eval_statement, NULL, 0, "eval_statement", 5, fn_m1_eval_statement_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_bind = k_make_func(fn_m1_eval_bind, NULL, 0, "eval_bind", 6, fn_m1_eval_bind_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_bind_locals = k_make_func(fn_m1_bind_locals, NULL, 0, "bind_locals", 6, fn_m1_bind_locals_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_store_locals = k_make_func(fn_m1_store_locals, NULL, 0, "store_locals", 8, fn_m1_store_locals_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_store_local = k_make_func(fn_m1_store_local, NULL, 0, "store_local", 8, fn_m1_store_local_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_mutate = k_make_func(fn_m1_eval_mutate, NULL, 0, "eval_mutate", 6, fn_m1_eval_mutate_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_mutate_dict = k_make_func(fn_m1_mutate_dict, NULL, 0, "mutate_dict", 8, fn_m1_mutate_dict_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_mutate_list = k_make_func(fn_m1_mutate_list, NULL, 0, "mutate_list", 8, fn_m1_mutate_list_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_expr_stmt = k_make_func(fn_m1_eval_expr_stmt, NULL, 0, "eval_expr_stmt", 7, fn_m1_eval_expr_stmt_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_call = k_make_func(fn_m1_eval_call, NULL, 0, "eval_call", 4, fn_m1_eval_call_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_kwargs = k_make_func(fn_m1_eval_kwargs, NULL, 0, "eval_kwargs", 3, fn_m1_eval_kwargs_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_kwargs_loop = k_make_func(fn_m1_eval_kwargs_loop, NULL, 0, "eval_kwargs_loop", 6, fn_m1_eval_kwargs_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_kwarg_more = k_make_func(fn_m1_eval_kwarg_more, NULL, 0, "eval_kwarg_more", 6, fn_m1_eval_kwarg_more_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_call_value = k_make_func(fn_m1_call_value, NULL, 0, "call_value", 7, fn_m1_call_value_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_tailcall = k_make_func(fn_m1_make_tailcall, NULL, 0, "make_tailcall", 6, fn_m1_make_tailcall_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_pipe = k_make_func(fn_m1_eval_pipe, NULL, 0, "eval_pipe", 4, fn_m1_eval_pipe_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_pipe_func = k_make_func(fn_m1_eval_pipe_func, NULL, 0, "eval_pipe_func", 5, fn_m1_eval_pipe_func_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_pipe_call = k_make_func(fn_m1_eval_pipe_call, NULL, 0, "eval_pipe_call", 5, fn_m1_eval_pipe_call_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_propagate = k_make_func(fn_m1_eval_propagate, NULL, 0, "eval_propagate", 3, fn_m1_eval_propagate_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_propagate = k_make_func(fn_m1_make_propagate, NULL, 0, "make_propagate", 1, fn_m1_make_propagate_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_member = k_make_func(fn_m1_eval_member, NULL, 0, "eval_member", 3, fn_m1_eval_member_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_member_value = k_make_func(fn_m1_member_value, NULL, 0, "member_value", 4, fn_m1_member_value_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_index = k_make_func(fn_m1_eval_index, NULL, 0, "eval_index", 3, fn_m1_eval_index_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_index_dict = k_make_func(fn_m1_index_dict, NULL, 0, "index_dict", 3, fn_m1_index_dict_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_index_seq = k_make_func(fn_m1_index_seq, NULL, 0, "index_seq", 4, fn_m1_index_seq_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_index_plain = k_make_func(fn_m1_index_plain, NULL, 0, "index_plain", 3, fn_m1_index_plain_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_index_bytes = k_make_func(fn_m1_index_bytes, NULL, 0, "index_bytes", 3, fn_m1_index_bytes_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_unary = k_make_func(fn_m1_eval_unary, NULL, 0, "eval_unary", 3, fn_m1_eval_unary_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_unary_not = k_make_func(fn_m1_unary_not, NULL, 0, "unary_not", 2, fn_m1_unary_not_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_unary_neg = k_make_func(fn_m1_unary_neg, NULL, 0, "unary_neg", 2, fn_m1_unary_neg_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_binary_node = k_make_func(fn_m1_eval_binary_node, NULL, 0, "eval_binary_node", 3, fn_m1_eval_binary_node_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_and = k_make_func(fn_m1_eval_and, NULL, 0, "eval_and", 3, fn_m1_eval_and_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_or = k_make_func(fn_m1_eval_or, NULL, 0, "eval_or", 3, fn_m1_eval_or_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_bool_right = k_make_func(fn_m1_eval_bool_right, NULL, 0, "eval_bool_right", 3, fn_m1_eval_bool_right_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_binary_values = k_make_func(fn_m1_eval_binary_values, NULL, 0, "eval_binary_values", 4, fn_m1_eval_binary_values_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_binary_op = k_make_func(fn_m1_binary_op, NULL, 0, "binary_op", 4, fn_m1_binary_op_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_concat_op = k_make_func(fn_m1_concat_op, NULL, 0, "concat_op", 3, fn_m1_concat_op_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_compare_op = k_make_func(fn_m1_compare_op, NULL, 0, "compare_op", 4, fn_m1_compare_op_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_apply_compare = k_make_func(fn_m1_apply_compare, NULL, 0, "apply_compare", 3, fn_m1_apply_compare_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_arith_op = k_make_func(fn_m1_arith_op, NULL, 0, "arith_op", 4, fn_m1_arith_op_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_arith_checked = k_make_func(fn_m1_arith_checked, NULL, 0, "arith_checked", 4, fn_m1_arith_checked_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_apply_arith = k_make_func(fn_m1_apply_arith, NULL, 0, "apply_arith", 3, fn_m1_apply_arith_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_match_pattern = k_make_func(fn_m1_match_pattern, NULL, 0, "match_pattern", 3, fn_m1_match_pattern_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_match_var = k_make_func(fn_m1_match_var, NULL, 0, "match_var", 3, fn_m1_match_var_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_bind_var = k_make_func(fn_m1_bind_var, NULL, 0, "bind_var", 3, fn_m1_bind_var_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_match_range = k_make_func(fn_m1_match_range, NULL, 0, "match_range", 2, fn_m1_match_range_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_match_list = k_make_func(fn_m1_match_list, NULL, 0, "match_list", 3, fn_m1_match_list_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_match_list_loop = k_make_func(fn_m1_match_list_loop, NULL, 0, "match_list_loop", 4, fn_m1_match_list_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_match_cons = k_make_func(fn_m1_match_cons, NULL, 0, "match_cons", 3, fn_m1_match_cons_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_match_dict = k_make_func(fn_m1_match_dict, NULL, 0, "match_dict", 3, fn_m1_match_dict_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_match_dict_loop = k_make_func(fn_m1_match_dict_loop, NULL, 0, "match_dict_loop", 4, fn_m1_match_dict_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_match_strhead = k_make_func(fn_m1_match_strhead, NULL, 0, "match_strhead", 3, fn_m1_match_strhead_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_match_tag = k_make_func(fn_m1_match_tag, NULL, 0, "match_tag", 3, fn_m1_match_tag_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_apply_function = k_make_func(fn_m1_apply_function, NULL, 0, "apply_function", 6, fn_m1_apply_function_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_unique_names = k_make_func(fn_m1_unique_names, NULL, 0, "unique_names", 3, fn_m1_unique_names_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_mark_name = k_make_func(fn_m1_mark_name, NULL, 0, "mark_name", 3, fn_m1_mark_name_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_apply_simple = k_make_func(fn_m1_apply_simple, NULL, 0, "apply_simple", 3, fn_m1_apply_simple_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_bind_simple = k_make_func(fn_m1_bind_simple, NULL, 0, "bind_simple", 4, fn_m1_bind_simple_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_bind_simple_one = k_make_func(fn_m1_bind_simple_one, NULL, 0, "bind_simple_one", 4, fn_m1_bind_simple_one_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_store_simple = k_make_func(fn_m1_store_simple, NULL, 0, "store_simple", 4, fn_m1_store_simple_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_apply_user = k_make_func(fn_m1_apply_user, NULL, 0, "apply_user", 6, fn_m1_apply_user_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_finish_apply = k_make_func(fn_m1_finish_apply, NULL, 0, "finish_apply", 3, fn_m1_finish_apply_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_finish_apply_ok = k_make_func(fn_m1_finish_apply_ok, NULL, 0, "finish_apply_ok", 3, fn_m1_finish_apply_ok_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_check_annotation_args = k_make_func(fn_m1_check_annotation_args, NULL, 0, "check_annotation_args", 3, fn_m1_check_annotation_args_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_check_arg_types = k_make_func(fn_m1_check_arg_types, NULL, 0, "check_arg_types", 5, fn_m1_check_arg_types_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_check_annotation_ret = k_make_func(fn_m1_check_annotation_ret, NULL, 0, "check_annotation_ret", 3, fn_m1_check_annotation_ret_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_fill_args = k_make_func(fn_m1_fill_args, NULL, 0, "fill_args", 6, fn_m1_fill_args_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_slots = k_make_func(fn_m1_make_slots, NULL, 0, "make_slots", 1, fn_m1_make_slots_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_filled = k_make_func(fn_m1_make_filled, NULL, 0, "make_filled", 1, fn_m1_make_filled_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_fill_list = k_make_func(fn_m1_fill_list, NULL, 0, "fill_list", 3, fn_m1_fill_list_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_push_fill = k_make_func(fn_m1_push_fill, NULL, 0, "push_fill", 3, fn_m1_push_fill_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_fill_slots = k_make_func(fn_m1_fill_slots, NULL, 0, "fill_slots", 8, fn_m1_fill_slots_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_place_positional = k_make_func(fn_m1_place_positional, NULL, 0, "place_positional", 4, fn_m1_place_positional_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_place_one = k_make_func(fn_m1_place_one, NULL, 0, "place_one", 4, fn_m1_place_one_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_place_kwargs = k_make_func(fn_m1_place_kwargs, NULL, 0, "place_kwargs", 5, fn_m1_place_kwargs_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_place_kwargs_loop = k_make_func(fn_m1_place_kwargs_loop, NULL, 0, "place_kwargs_loop", 7, fn_m1_place_kwargs_loop_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_place_kwarg = k_make_func(fn_m1_place_kwarg, NULL, 0, "place_kwarg", 7, fn_m1_place_kwarg_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_store_kwarg = k_make_func(fn_m1_store_kwarg, NULL, 0, "store_kwarg", 8, fn_m1_store_kwarg_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_index_of = k_make_func(fn_m1_index_of, NULL, 0, "index_of", 3, fn_m1_index_of_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_fill_defaults = k_make_func(fn_m1_fill_defaults, NULL, 0, "fill_defaults", 7, fn_m1_fill_defaults_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_fill_default = k_make_func(fn_m1_fill_default, NULL, 0, "fill_default", 7, fn_m1_fill_default_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_store_default_value = k_make_func(fn_m1_store_default_value, NULL, 0, "store_default_value", 7, fn_m1_store_default_value_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_missing_arg = k_make_func(fn_m1_missing_arg, NULL, 0, "missing_arg", 4, fn_m1_missing_arg_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_try_rules = k_make_func(fn_m1_try_rules, NULL, 0, "try_rules", 4, fn_m1_try_rules_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_try_rule = k_make_func(fn_m1_try_rule, NULL, 0, "try_rule", 4, fn_m1_try_rule_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_match_params = k_make_func(fn_m1_match_params, NULL, 0, "match_params", 4, fn_m1_match_params_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_try_guard = k_make_func(fn_m1_try_guard, NULL, 0, "try_guard", 6, fn_m1_try_guard_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_guard_then = k_make_func(fn_m1_guard_then, NULL, 0, "guard_then", 6, fn_m1_guard_then_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_apply_builtin = k_make_func(fn_m1_apply_builtin, NULL, 0, "apply_builtin", 6, fn_m1_apply_builtin_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_dispatch_builtin = k_make_func(fn_m1_dispatch_builtin, NULL, 0, "dispatch_builtin", 5, fn_m1_dispatch_builtin_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_wrap_tagged = k_make_func(fn_m1_wrap_tagged, NULL, 0, "wrap_tagged", 1, fn_m1_wrap_tagged_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_builtin_kana = k_make_func(fn_m1_builtin_kana, NULL, 0, "builtin_kana", 1, fn_m1_builtin_kana_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_builtin_sleep = k_make_func(fn_m1_builtin_sleep, NULL, 0, "builtin_sleep", 1, fn_m1_builtin_sleep_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_builtin_len = k_make_func(fn_m1_builtin_len, NULL, 0, "builtin_len", 2, fn_m1_builtin_len_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_builtin_push = k_make_func(fn_m1_builtin_push, NULL, 0, "builtin_push", 1, fn_m1_builtin_push_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_compare_values = k_make_func(fn_m1_compare_values, NULL, 0, "compare_values", 2, fn_m1_compare_values_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_compare_bools = k_make_func(fn_m1_compare_bools, NULL, 0, "compare_bools", 2, fn_m1_compare_bools_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_insert_sorted = k_make_func(fn_m1_insert_sorted, NULL, 0, "insert_sorted", 2, fn_m1_insert_sorted_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_builtin_sort = k_make_func(fn_m1_builtin_sort, NULL, 0, "builtin_sort", 2, fn_m1_builtin_sort_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_builtin_sort_by = k_make_func(fn_m1_builtin_sort_by, NULL, 0, "builtin_sort_by", 4, fn_m1_builtin_sort_by_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_sort_pairs = k_make_func(fn_m1_sort_pairs, NULL, 0, "sort_pairs", 7, fn_m1_sort_pairs_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_sort_pair_more = k_make_func(fn_m1_sort_pair_more, NULL, 0, "sort_pair_more", 7, fn_m1_sort_pair_more_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_insert_pair = k_make_func(fn_m1_insert_pair, NULL, 0, "insert_pair", 2, fn_m1_insert_pair_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_make_interp = k_make_func(fn_m1_make_interp, NULL, 0, "make_interp", 1, fn_m1_make_interp_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_stdlib_globals = k_make_func(fn_m1_stdlib_globals, NULL, 0, "stdlib_globals", 1, fn_m1_stdlib_globals_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_load_stdlib = k_make_func(fn_m1_load_stdlib, NULL, 0, "load_stdlib", 1, fn_m1_load_stdlib_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_dirname = k_make_func(fn_m1_dirname, NULL, 0, "dirname", 1, fn_m1_dirname_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_last_slash = k_make_func(fn_m1_last_slash, NULL, 0, "last_slash", 2, fn_m1_last_slash_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_basename_noext = k_make_func(fn_m1_basename_noext, NULL, 0, "basename_noext", 1, fn_m1_basename_noext_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_last_dot = k_make_func(fn_m1_last_dot, NULL, 0, "last_dot", 2, fn_m1_last_dot_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_join_path = k_make_func(fn_m1_join_path, NULL, 0, "join_path", 2, fn_m1_join_path_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_load_file = k_make_func(fn_m1_load_file, NULL, 0, "load_file", 2, fn_m1_load_file_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_load_file_fresh = k_make_func(fn_m1_load_file_fresh, NULL, 0, "load_file_fresh", 2, fn_m1_load_file_fresh_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_load_source = k_make_func(fn_m1_load_source, NULL, 0, "load_source", 3, fn_m1_load_source_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_process_items = k_make_func(fn_m1_process_items, NULL, 0, "process_items", 4, fn_m1_process_items_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_copy_stdlib = k_make_func(fn_m1_copy_stdlib, NULL, 0, "copy_stdlib", 2, fn_m1_copy_stdlib_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_copy_globals = k_make_func(fn_m1_copy_globals, NULL, 0, "copy_globals", 4, fn_m1_copy_globals_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_copy_global = k_make_func(fn_m1_copy_global, NULL, 0, "copy_global", 4, fn_m1_copy_global_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_store_global = k_make_func(fn_m1_store_global, NULL, 0, "store_global", 4, fn_m1_store_global_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_process_presets_uses = k_make_func(fn_m1_process_presets_uses, NULL, 0, "process_presets_uses", 4, fn_m1_process_presets_uses_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_process_preset_use = k_make_func(fn_m1_process_preset_use, NULL, 0, "process_preset_use", 4, fn_m1_process_preset_use_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_store_preset = k_make_func(fn_m1_store_preset, NULL, 0, "store_preset", 5, fn_m1_store_preset_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_load_use = k_make_func(fn_m1_load_use, NULL, 0, "load_use", 5, fn_m1_load_use_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_process_defs = k_make_func(fn_m1_process_defs, NULL, 0, "process_defs", 3, fn_m1_process_defs_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_process_def = k_make_func(fn_m1_process_def, NULL, 0, "process_def", 3, fn_m1_process_def_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_register_def = k_make_func(fn_m1_register_def, NULL, 0, "register_def", 4, fn_m1_register_def_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_store_def = k_make_func(fn_m1_store_def, NULL, 0, "store_def", 4, fn_m1_store_def_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_process_consts_tests = k_make_func(fn_m1_process_consts_tests, NULL, 0, "process_consts_tests", 3, fn_m1_process_consts_tests_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_process_const_test = k_make_func(fn_m1_process_const_test, NULL, 0, "process_const_test", 3, fn_m1_process_const_test_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_eval_const = k_make_func(fn_m1_eval_const, NULL, 0, "eval_const", 4, fn_m1_eval_const_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_store_consts = k_make_func(fn_m1_store_consts, NULL, 0, "store_consts", 4, fn_m1_store_consts_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_copy_bindings = k_make_func(fn_m1_copy_bindings, NULL, 0, "copy_bindings", 4, fn_m1_copy_bindings_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_copy_binding = k_make_func(fn_m1_copy_binding, NULL, 0, "copy_binding", 4, fn_m1_copy_binding_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_collect_test = k_make_func(fn_m1_collect_test, NULL, 0, "collect_test", 4, fn_m1_collect_test_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_run_program = k_make_func(fn_m1_run_program, NULL, 0, "run_program", 2, fn_m1_run_program_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_run_tests = k_make_func(fn_m1_run_tests, NULL, 0, "run_tests", 1, fn_m1_run_tests_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_run_test_list = k_make_func(fn_m1_run_test_list, NULL, 0, "run_test_list", 3, fn_m1_run_test_list_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_run_one_test = k_make_func(fn_m1_run_one_test, NULL, 0, "run_one_test", 3, fn_m1_run_one_test_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_test_passed = k_make_func(fn_m1_test_passed, NULL, 0, "test_passed", 4, fn_m1_test_passed_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_test_failed = k_make_func(fn_m1_test_failed, NULL, 0, "test_failed", 5, fn_m1_test_failed_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_main = k_make_func(fn_m1_main, NULL, 0, "main", 1, fn_m1_main_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_usage = k_make_func(fn_m1_usage, NULL, 0, "usage", 1, fn_m1_usage_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_finish = k_make_func(fn_m1_finish, NULL, 0, "finish", 1, fn_m1_finish_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_finish_ok = k_make_func(fn_m1_finish_ok, NULL, 0, "finish_ok", 1, fn_m1_finish_ok_params, NULL, NULL, NULL, 0, NULL, 0);
    g_m1_report_error = k_make_func(fn_m1_report_error, NULL, 0, "report_error", 1, fn_m1_report_error_params, NULL, NULL, NULL, 0, NULL, 0);
    Value _t14217 = ({ Value _t14218 = k_bound(g_m1_make_nap, "make_nap", 12); Value _t14219 = k_nap(); Value _t14220[] = {_t14219}; k_apply(_t14218, _t14220, 1, NULL, NULL, 0, 12); });
    Value _t14221 = _t14217;
    g_m1_nap_value = _t14221;
    Value _t14222 = ({ Value _t14223 = k_string_n("kana", 4); Value _t14224 = k_string_n("ask", 3); Value _t14225 = k_string_n("read", 4); Value _t14226 = k_string_n("write", 5); Value _t14227 = k_string_n("env", 3); Value _t14228 = k_string_n("now", 3); Value _t14229 = k_string_n("rand", 4); Value _t14230 = k_string_n("sleep", 5); Value _t14231 = k_string_n("chars", 5); Value _t14232 = k_string_n("bytes", 5); Value _t14233 = k_string_n("contains", 8); Value _t14234 = k_string_n("split", 5); Value _t14235 = k_string_n("trim", 4); Value _t14236 = k_string_n("join", 4); Value _t14237 = k_string_n("len", 3); Value _t14238 = k_string_n("num", 3); Value _t14239 = k_string_n("text", 4); Value _t14240 = k_string_n("kind", 4); Value _t14241 = k_string_n("keys", 4); Value _t14242 = k_string_n("has", 3); Value _t14243 = k_string_n("push", 4); Value _t14244 = k_string_n("slice", 5); Value _t14245 = k_string_n("sort", 4); Value _t14246 = k_string_n("sort_by", 7); Value _t14247 = k_string_n("ok", 2); Value _t14248 = k_string_n("err", 3); Value _t14249[] = {_t14223, _t14224, _t14225, _t14226, _t14227, _t14228, _t14229, _t14230, _t14231, _t14232, _t14233, _t14234, _t14235, _t14236, _t14237, _t14238, _t14239, _t14240, _t14241, _t14242, _t14243, _t14244, _t14245, _t14246, _t14247, _t14248}; k_list_from(_t14249, 26); });
    Value _t14250 = _t14222;
    g_m1_builtin_names = _t14250;
    Value _t14251 = ({ Value _t14252 = k_string_n("kana", 4); Value _t14253 = k_bool(1); Value _t14254 = k_string_n("ask", 3); Value _t14255 = k_bool(1); Value _t14256 = k_string_n("read", 4); Value _t14257 = k_bool(1); Value _t14258 = k_string_n("write", 5); Value _t14259 = k_bool(1); Value _t14260 = k_string_n("env", 3); Value _t14261 = k_bool(1); Value _t14262 = k_string_n("now", 3); Value _t14263 = k_bool(1); Value _t14264 = k_string_n("rand", 4); Value _t14265 = k_bool(1); Value _t14266 = k_string_n("sleep", 5); Value _t14267 = k_bool(1); Value _t14268 = k_string_n("chars", 5); Value _t14269 = k_bool(1); Value _t14270 = k_string_n("bytes", 5); Value _t14271 = k_bool(1); Value _t14272 = k_string_n("contains", 8); Value _t14273 = k_bool(1); Value _t14274 = k_string_n("split", 5); Value _t14275 = k_bool(1); Value _t14276 = k_string_n("trim", 4); Value _t14277 = k_bool(1); Value _t14278 = k_string_n("join", 4); Value _t14279 = k_bool(1); Value _t14280 = k_string_n("len", 3); Value _t14281 = k_bool(1); Value _t14282 = k_string_n("num", 3); Value _t14283 = k_bool(1); Value _t14284 = k_string_n("text", 4); Value _t14285 = k_bool(1); Value _t14286 = k_string_n("kind", 4); Value _t14287 = k_bool(1); Value _t14288 = k_string_n("keys", 4); Value _t14289 = k_bool(1); Value _t14290 = k_string_n("has", 3); Value _t14291 = k_bool(1); Value _t14292 = k_string_n("push", 4); Value _t14293 = k_bool(1); Value _t14294 = k_string_n("slice", 5); Value _t14295 = k_bool(1); Value _t14296 = k_string_n("sort", 4); Value _t14297 = k_bool(1); Value _t14298 = k_string_n("sort_by", 7); Value _t14299 = k_bool(1); Value _t14300 = k_string_n("ok", 2); Value _t14301 = k_bool(1); Value _t14302 = k_string_n("err", 3); Value _t14303 = k_bool(1); Value _t14304[] = {_t14252, _t14254, _t14256, _t14258, _t14260, _t14262, _t14264, _t14266, _t14268, _t14270, _t14272, _t14274, _t14276, _t14278, _t14280, _t14282, _t14284, _t14286, _t14288, _t14290, _t14292, _t14294, _t14296, _t14298, _t14300, _t14302}; Value _t14305[] = {_t14253, _t14255, _t14257, _t14259, _t14261, _t14263, _t14265, _t14267, _t14269, _t14271, _t14273, _t14275, _t14277, _t14279, _t14281, _t14283, _t14285, _t14287, _t14289, _t14291, _t14293, _t14295, _t14297, _t14299, _t14301, _t14303}; k_dict_from(_t14304, _t14305, 26, 949); });
    Value _t14306 = _t14251;
    g_m1_builtin_set = _t14306;
    Value _t14307 = ({ Value _t14308 = k_string_n("kana", 4); Value _t14309 = ({ Value _t14310 = k_string_n("value", 5); Value _t14311[] = {_t14310}; k_list_from(_t14311, 1); }); Value _t14312 = k_string_n("ask", 3); Value _t14313 = ({ Value _t14314 = k_string_n("prompt", 6); Value _t14315[] = {_t14314}; k_list_from(_t14315, 1); }); Value _t14316 = k_string_n("read", 4); Value _t14317 = ({ Value _t14318 = k_string_n("path", 4); Value _t14319[] = {_t14318}; k_list_from(_t14319, 1); }); Value _t14320 = k_string_n("write", 5); Value _t14321 = ({ Value _t14322 = k_string_n("path", 4); Value _t14323 = k_string_n("text", 4); Value _t14324[] = {_t14322, _t14323}; k_list_from(_t14324, 2); }); Value _t14325 = k_string_n("env", 3); Value _t14326 = ({ Value _t14327 = k_string_n("name", 4); Value _t14328[] = {_t14327}; k_list_from(_t14328, 1); }); Value _t14329 = k_string_n("now", 3); Value _t14330 = ({ Value _t14331[] = {k_nap()}; k_list_from(_t14331, 0); }); Value _t14332 = k_string_n("rand", 4); Value _t14333 = ({ Value _t14334 = k_string_n("n", 1); Value _t14335[] = {_t14334}; k_list_from(_t14335, 1); }); Value _t14336 = k_string_n("sleep", 5); Value _t14337 = ({ Value _t14338 = k_string_n("duration", 8); Value _t14339[] = {_t14338}; k_list_from(_t14339, 1); }); Value _t14340 = k_string_n("chars", 5); Value _t14341 = ({ Value _t14342 = k_string_n("s", 1); Value _t14343[] = {_t14342}; k_list_from(_t14343, 1); }); Value _t14344 = k_string_n("bytes", 5); Value _t14345 = ({ Value _t14346 = k_string_n("s", 1); Value _t14347[] = {_t14346}; k_list_from(_t14347, 1); }); Value _t14348 = k_string_n("contains", 8); Value _t14349 = ({ Value _t14350 = k_string_n("s", 1); Value _t14351 = k_string_n("sub", 3); Value _t14352[] = {_t14350, _t14351}; k_list_from(_t14352, 2); }); Value _t14353 = k_string_n("split", 5); Value _t14354 = ({ Value _t14355 = k_string_n("s", 1); Value _t14356 = k_string_n("sep", 3); Value _t14357[] = {_t14355, _t14356}; k_list_from(_t14357, 2); }); Value _t14358 = k_string_n("trim", 4); Value _t14359 = ({ Value _t14360 = k_string_n("s", 1); Value _t14361[] = {_t14360}; k_list_from(_t14361, 1); }); Value _t14362 = k_string_n("join", 4); Value _t14363 = ({ Value _t14364 = k_string_n("sep", 3); Value _t14365 = k_string_n("xs", 2); Value _t14366[] = {_t14364, _t14365}; k_list_from(_t14366, 2); }); Value _t14367 = k_string_n("len", 3); Value _t14368 = ({ Value _t14369 = k_string_n("x", 1); Value _t14370[] = {_t14369}; k_list_from(_t14370, 1); }); Value _t14371 = k_string_n("num", 3); Value _t14372 = ({ Value _t14373 = k_string_n("s", 1); Value _t14374[] = {_t14373}; k_list_from(_t14374, 1); }); Value _t14375 = k_string_n("text", 4); Value _t14376 = ({ Value _t14377 = k_string_n("x", 1); Value _t14378[] = {_t14377}; k_list_from(_t14378, 1); }); Value _t14379 = k_string_n("kind", 4); Value _t14380 = ({ Value _t14381 = k_string_n("x", 1); Value _t14382[] = {_t14381}; k_list_from(_t14382, 1); }); Value _t14383 = k_string_n("keys", 4); Value _t14384 = ({ Value _t14385 = k_string_n("d", 1); Value _t14386[] = {_t14385}; k_list_from(_t14386, 1); }); Value _t14387 = k_string_n("has", 3); Value _t14388 = ({ Value _t14389 = k_string_n("d", 1); Value _t14390 = k_string_n("key", 3); Value _t14391[] = {_t14389, _t14390}; k_list_from(_t14391, 2); }); Value _t14392 = k_string_n("push", 4); Value _t14393 = ({ Value _t14394 = k_string_n("xs", 2); Value _t14395 = k_string_n("x", 1); Value _t14396[] = {_t14394, _t14395}; k_list_from(_t14396, 2); }); Value _t14397 = k_string_n("slice", 5); Value _t14398 = ({ Value _t14399 = k_string_n("x", 1); Value _t14400 = k_string_n("start", 5); Value _t14401 = k_string_n("end", 3); Value _t14402[] = {_t14399, _t14400, _t14401}; k_list_from(_t14402, 3); }); Value _t14403 = k_string_n("sort", 4); Value _t14404 = ({ Value _t14405 = k_string_n("xs", 2); Value _t14406[] = {_t14405}; k_list_from(_t14406, 1); }); Value _t14407 = k_string_n("sort_by", 7); Value _t14408 = ({ Value _t14409 = k_string_n("f", 1); Value _t14410 = k_string_n("xs", 2); Value _t14411[] = {_t14409, _t14410}; k_list_from(_t14411, 2); }); Value _t14412 = k_string_n("ok", 2); Value _t14413 = ({ Value _t14414 = k_string_n("value", 5); Value _t14415[] = {_t14414}; k_list_from(_t14415, 1); }); Value _t14416 = k_string_n("err", 3); Value _t14417 = ({ Value _t14418 = k_string_n("value", 5); Value _t14419[] = {_t14418}; k_list_from(_t14419, 1); }); Value _t14420[] = {_t14308, _t14312, _t14316, _t14320, _t14325, _t14329, _t14332, _t14336, _t14340, _t14344, _t14348, _t14353, _t14358, _t14362, _t14367, _t14371, _t14375, _t14379, _t14383, _t14387, _t14392, _t14397, _t14403, _t14407, _t14412, _t14416}; Value _t14421[] = {_t14309, _t14313, _t14317, _t14321, _t14326, _t14330, _t14333, _t14337, _t14341, _t14345, _t14349, _t14354, _t14359, _t14363, _t14368, _t14372, _t14376, _t14380, _t14384, _t14388, _t14393, _t14398, _t14404, _t14408, _t14413, _t14417}; k_dict_from(_t14420, _t14421, 26, 1381); });
    Value _t14422 = _t14307;
    g_m1_builtin_params = _t14422;
    Value _t14423 = k_string_n("\nmap\n  f [] ~> []\n  f x:xs ~> [f x] ++ map f xs\n\nfilter\n  f [] ~> []\n  f x:xs ~> if f x then [x] ++ filter f xs else filter f xs\n\nfold\n  f acc [] ~> acc\n  f acc x:xs ~> fold f (f acc x) xs\n\nsum\n  [] ~> 0\n  x:xs ~> x + sum xs\n\nproduct\n  [] ~> 1\n  x:xs ~> x * product xs\n\n_reverse_acc\n  acc [] ~> acc\n  acc x:xs ~> _reverse_acc ([x] ++ acc) xs\n\nreverse xs ~> _reverse_acc [] xs\n\nany\n  f [] ~> false\n  f x:xs ~> f x or any f xs\n\nall\n  f [] ~> true\n  f x:xs ~> f x and all f xs\n", 474);
    Value _t14424 = _t14423;
    g_m1_stdlib_source = _t14424;

}

static int k_run_tests(void) {
    int failed = 0;
    printf("%d/0 tests passed\n", 0 - failed);
    return failed ? 1 : 0;
}

int main(int argc, char **argv) {
    KHandler h; h.is_function = 0; h.active = 1;
    h.prev = NULL; k_handlers = &h;
    if (setjmp(h.buf)) {
        fprintf(stderr, "kalang: %s\n", k_error_msg);
        return 1;
    }
    k_init();
    if (argc > 1 && strcmp(argv[1], "--kalang-test") == 0)
        return k_run_tests();
    if (g_m1_main.kind != K_FUNC)
        k_error(0, "no main function");
    KList *arg_list = k_new_list();
    for (int i = 1; i < argc; i++)
        k_list_push_raw(arg_list, k_string(argv[i]));
    Value args_value = {K_LIST, 0, 0, arg_list};
    Value call_args[1] = {args_value};
    Value result = k_apply(g_m1_main, call_args, 1, NULL, NULL, 0, 0);
    if (result.kind == K_INT) return (int)result.i;
    return 0;
}
