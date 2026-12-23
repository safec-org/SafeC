// SAFEC-ARGS: --freestanding
// EXEC
// spawn_scoped's join belongs to the enclosing block: every started thread is
// joined exactly once, where control leaves that block or at join(h).
// --freestanding: threads go through the __safec_thread_* hooks, defined here
// to log each start (a letter) and join (its capital). A "thread" runs when it
// is joined, the latest it could.
struct Counter { int n; };
static char g_log[64];
static int g_len = 0;
static int g_n = 0;
static fn ?&Counter(?&Counter) g_fn[32];
static ?&Counter g_arg[32];

void put(int c) { g_log[g_len] = (char)c; g_len = g_len + 1; g_log[g_len] = (char)0; }

long long __safec_thread_create(fn ?&Counter(?&Counter) f, ?&Counter arg) {
    int id = g_n;
    unsafe { g_fn[id] = f; g_arg[id] = arg; }
    g_n = g_n + 1;
    put('a' + id);
    return (long long)id;      // 0 is a handle like any other
}
void __safec_thread_join(long long h) {
    if (h < 0LL || h >= (long long)g_n) { put('?'); return; }
    put('A' + (int)h);
    unsafe { g_fn[(int)h](g_arg[(int)h]); }
}

?&Counter work(?&Counter c) { match (c) { case some(p): p.n = p.n + 1; case null: {} } return null; }

// 1. A branch not taken starts nothing, so nothing is joined.
void branch(int go) {
    struct Counter c; c.n = 0;
    if (go) { long long h = spawn_scoped(work, &c); put('.'); }
    put(';');
}
void branch_no_braces(int go) {
    struct Counter c; c.n = 0;
    if (go) spawn_scoped(work, &c);    // the enclosing block's
    put(';');
}
void operand(int go) {
    struct Counter c; c.n = 0;
    bool b = go != 0 && spawn_scoped(work, &c) >= 0LL;
    put(';');
}

// 2. Each iteration joins its own thread, however it ends.
int loop() {
    struct Counter c; c.n = 0;
    for (int i = 0; i < 3; i = i + 1) { spawn_scoped(work, &c); put('.'); }
    for (int i = 0; i < 2; i = i + 1) spawn_scoped(work, &c);
    return c.n;
}
void loop_jumps() {
    struct Counter c; c.n = 0;
    int i = 0;
    outer: while (i < 9) {
        i = i + 1;
        spawn_scoped(work, &c);
        do {
            struct Counter d; d.n = 0;
            spawn_scoped(work, &d);
            if (i == 1) { continue outer; }
            if (i == 2) { break outer; }
        } while (false);
    }
    put(';');
}

// An instance first checked from inside a loop's condition.
generic<T> T in_head(T n) { { spawn_scoped(work, null); } return n; }
void generic_head() { int i = 1; while (in_head(i) > 0) { i = i - 1; } put(';'); }

// 3. Not joined again after join(h), through any copy of the handle.
int joined() {
    struct Counter c; c.n = 0;
    long long h = spawn_scoped(work, &c);
    join(h);
    put(';');
    return c.n;
}
void joined_copy() {
    struct Counter c; struct Counter d; c.n = 0; d.n = 0;
    long long h = spawn_scoped(work, &c);
    long long g = h;
    spawn_scoped(work, &d);
    join(g);
    put(';');
}
void joined_sometimes(int go) {
    struct Counter c; c.n = 0;
    long long h = spawn_scoped(work, &c);
    if (go) join(h);
    put(';');
}
void joined_in_defer() {
    struct Counter c; c.n = 0;
    long long h = spawn_scoped(work, &c);
    defer { join(h); put('!'); }
    put(';');
}

// Other ways out of a block.
int inner_locals() {
    int sum = 0;
    {
        struct Counter c; c.n = 4;
        spawn_scoped(work, &c);
    }
    struct Counter e; e.n = 1;
    { spawn_scoped(work, &e); }
    return sum + e.n;                  // the block's end gave it back
}
int early(int go) {
    struct Counter c; c.n = 0;
    spawn_scoped(work, &c);
    if (go) { spawn_scoped(work, null); return 1; }
    put(';');
    return 0;
}
void jumps(int n) {
    struct Counter c; c.n = 0;
    int i = 0;
again:
    i = i + 1;
    spawn_scoped(work, &c);
    if (i < n) goto again;             // back over the spawn: joined first
    { spawn_scoped(work, null); goto out; }
out:
    put(';');
}
void cases(int k) {
    struct Counter c; c.n = 0;
    switch (k) {
    case 0: spawn_scoped(work, &c);    // falls through
    case 1: put('1'); spawn_scoped(work, &c); break;
    default: put('d');
    }
    match (k) { case 0: spawn_scoped(work, &c); default: put('m'); }
    put(';');
}
?int none() { return null; }
?int fails() {
    struct Counter c; c.n = 0;
    spawn_scoped(work, &c);
    { spawn_scoped(work, null); int v = try none(); put('x'); }
    return 1;
}
// Joins and defers run newest first.
void order() {
    struct Counter c; c.n = 0;
    defer { c.n = 9; put('1'); }
    spawn_scoped(work, &c);
    defer put('2');
    spawn_scoped(work, null);
}

// ... in every block, and on every way out of it.
void order_inner() {
    struct Counter c; c.n = 0;
    for (int i = 0; i < 3; i = i + 1) {
        defer { c.n = 0; put('1'); }
        long long h = spawn_scoped(work, &c);
        defer { join(h); put('2'); }
        spawn_scoped(work, null);
        if (i == 0) { continue; }
        if (i == 1) { put('.'); break; }
    }
    { defer spawn_scoped(work, null); put(';'); }
    put(';');
}

int g_bad = 0;
void expect(const char* want) {
    int i = 0;
    unsafe { while (want[i] != (char)0 && want[i] == g_log[i]) { i = i + 1; } if (want[i] != g_log[i]) { g_bad = g_bad + 1; } }
    g_len = 0; g_n = 0; g_log[0] = (char)0;
}

int main() {
    branch(0); expect(";");
    branch(1); expect("a.A;");
    branch_no_braces(0); expect(";");
    branch_no_braces(1); expect("a;A");
    operand(0); expect(";");
    operand(1); expect("a;A");
    if (loop() != 5) { return 101; }
    expect("a.Ab.Bc.CdDeE");
    loop_jumps(); expect("abBAcdDC;");
    generic_head(); expect("aAbB;");
    if (joined() != 1) { return 102; }
    expect("aA;");
    joined_copy(); expect("abA;B");
    joined_sometimes(0); expect("a;A");
    joined_sometimes(1); expect("aA;");
    joined_in_defer(); expect("a;A!");
    if (inner_locals() != 2) { return 103; }
    expect("aAbB");
    early(0); expect("a;A");
    early(1); expect("abBA");
    jumps(3); expect("aAbBcdD;C");
    cases(0); expect("aA1bBcC;");
    cases(1); expect("1aAm;");
    cases(2); expect("dm;");
    match (fails()) { case some(v): { return 104; } case none: {} }
    expect("abBA");
    order(); expect("abB2A1");
    order_inner(); expect("abBA21cd.DC21;eE;");
    return g_bad;
}
