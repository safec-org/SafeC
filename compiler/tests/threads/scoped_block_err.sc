// spawn_scoped lends its argument until the enclosing block ends (or
// join(h)), and no longer; joining the thread after that is an error.
struct Counter { int n; };
struct Res { int n; void drop(); };
void Res::drop() { self.n = 0; }
?&Counter work(?&Counter c) { match (c) { case some(p): p.n = p.n + 1; case null: {} } return null; }
?&Res use_res(?&Res c) { return null; }

int block_end_gives_it_back(int go) {
    struct Counter c; c.n = 0;
    { spawn_scoped(work, &c); c.n = 1; }  // EXPECT-ERROR: 'c' is lent to the thread started here by spawn_scoped
    c.n = 2;
    while (go > 0) { spawn_scoped(work, &c); go = go - 1; }
    return c.n;
}

void inner_block_keeps_it(int go) {
    struct Counter c; c.n = 0;
    spawn_scoped(work, &c);
    { int x = 0; }
    c.n = 1;                              // EXPECT-ERROR: 'c' is lent to the thread started here by spawn_scoped
}

void no_braces(int go) {
    struct Counter c; c.n = 0;
    if (go) spawn_scoped(work, &c);
    c.n = 1;                              // EXPECT-ERROR: 'c' is lent to the thread started here by spawn_scoped
}

void match_value(int go) {
    struct Counter c; c.n = 0;
    long long h = match (go) { case 1: spawn_scoped(work, &c), default: 0LL };
    { int x = 0; }
    c.n = 1;                              // EXPECT-ERROR: 'c' is lent to the thread started here by spawn_scoped
}

void forward_goto(int go) {
    struct Counter c; c.n = 0;
    spawn_scoped(work, &c);
    if (go) goto out;
out:
    c.n = 1;                              // EXPECT-ERROR: 'c' is lent to the thread started here by spawn_scoped
}

void goto_out() {
    struct Counter c; c.n = 0;
    { spawn_scoped(work, &c); goto out; }
out:
    c.n = 1;
}

void overwritten_handle(int go) {
    struct Counter c; struct Counter d; c.n = 0; d.n = 0;
    long long h = spawn_scoped(work, &c);
    if (go) h = spawn_scoped(work, &d);
    join(h);
    c.n = 1;                              // EXPECT-ERROR: 'c' is lent to the thread started here by spawn_scoped
}

// The thread is joined before a defer written ahead of it runs, not before
// one written after it.
void defers() {
    struct Res r; r.n = 1;
    defer r.drop();
    spawn_scoped(use_res, &r);
}
void defer_after() {
    struct Counter c; c.n = 0;
    spawn_scoped(work, &c);
    defer c.n = 1;                        // EXPECT-ERROR: 'c' is lent to the thread started here by spawn_scoped
}
void inner_defers() {
    struct Res r; r.n = 1;
    {
        defer r.drop();
        spawn_scoped(use_res, &r);
    }
    struct Counter c; c.n = 0;
    {
        spawn_scoped(work, &c);
        defer c.n = 1;                    // EXPECT-ERROR: 'c' is lent to the thread started here by spawn_scoped
    }
    c.n = 2;
}

// Joined twice.
void join_loop() {
    long long hs[4];
    for (int i = 0; i < 4; i = i + 1) { hs[i] = spawn_scoped(work, null); }
    for (int i = 0; i < 4; i = i + 1) { join(hs[i]); }   // EXPECT-ERROR: this thread was already joined
}
void join_after_unsafe() {
    long long h = 0LL;
    unsafe { h = spawn_scoped(work, null); }
    join(h);                              // EXPECT-ERROR: this thread was already joined
}
void join_in_earlier_defer() {
    long long h = 0LL;
    defer join(h);                        // EXPECT-ERROR: this thread was already joined
    h = spawn_scoped(work, null);
}
void handle_reused() {
    long long h = 0LL;
    { h = spawn_scoped(work, null); }
    h = spawn(work, null);
    join(h);
    for (int i = 0; i < 2; i = i + 1) { h = spawn_scoped(work, null); join(h); }
}

// No block of its own to join in.
void loop_heads() {
    int n = 0;
    while (spawn_scoped(work, null) != 0LL && n < 3) { n = n + 1; }   // EXPECT-ERROR: spawn_scoped can't be used in a loop's condition or increment
    do { n = n + 1; } while (spawn_scoped(work, null) == 0LL);        // EXPECT-ERROR: spawn_scoped can't be used in a loop's condition or increment
    for (long long h = spawn_scoped(work, null); n < 9; h = spawn_scoped(work, null)) { n = n + 1; }   // EXPECT-ERROR: spawn_scoped can't be used in a loop's condition or increment
}

int main() { return 0; }
