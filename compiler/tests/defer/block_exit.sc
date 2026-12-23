// EXEC
// A 'defer' runs when control leaves the block it is in, on every way out.
// It used to run when the function returned: also from a branch that wasn't
// taken, and once however often a loop reached it.
extern int printf(const char* f, ...);
static long long g_log = 0LL;
void at(int d) { g_log = g_log * 10LL + (long long)d; }
long long take() { long long v = g_log; g_log = 0LL; return v; }

void branch(int on) {
    if (on) { defer at(1); at(2); } else { defer at(3); at(4); }
    at(5);
}
void loop() {
    for (int i = 1; i < 4; i = i + 1) { defer at(i); if (i == 2) continue; at(9); }
}
void leave(int n) {
    outer: for (int i = 0; i < 3; i = i + 1) {
        defer at(1);
        while (1) {
            defer at(2);
            { defer at(3); if (n == 0) break outer; if (n == 1) continue outer; if (n == 2) return; break; }
        }
        at(4);
        if (i == 1) break;
    }
    at(5);
}
void sw(int n) {
    for (int i = 0; i < 2; i = i + 1) {
        defer at(1);
        switch (n) {
        case 0: defer at(2); at(3);              // falls through, its defer run first
        case 1: at(4); break;
        case 2: defer at(5); continue;
        case 3: { defer at(6); break; }
        default: break;
        }
        at(7);
    }
}
void jumps(int n) {
    int i = 0;
again:
    i = i + 1;
    defer at(1);
    { defer at(2); if (i < n) goto again; if (n == 0) goto out; at(3); }
    at(4);
out:
    at(5);
}
void backwards() {
    for (int i = 0; i < 2; i = i + 1) {
        int k = 0;
    top:
        k = k + 1;
        if (k < 3) { defer at(k); goto top; }
    }
}
int value() { int x = 1; { defer x = 9; if (x == 1) return x; } return 0; }
int shadow() { int x = 1; { defer at(x); int x = 2; { int x = 3; at(x); return x; } } }
void nested() { { defer { defer at(1); at(2); for (int i = 0; i < 3; i = i + 1) { if (i == 1) break; at(3); } } at(4); } at(5); }
int counted(int a) { defer { static int n = 5; n = n + 1; at(n); } if (a) return 1; return 2; }
?int maybe(int a) { if (a) return null; return 1; }
?int tries(int a) {
    { errdefer at(1); defer at(2); int v = try maybe(0); at(v + 3); }
    { errdefer at(6); defer at(7); int v = try maybe(a); at(8); }
    return 0;
}
generic<T> int gen(T n) { int c = 0; for (T i = (T)0; i < n; i = i + (T)1) { defer c = c + 1; if (i == (T)1) continue; } return c; }
int fails = 0;
void want(const char* what, long long exp) {
    long long got = take();
    if (got != exp) { printf("%s: %lld, want %lld\n", what, got, exp); fails = fails + 1; }
}
int main() {
    branch(1); want("branch", 215LL);  branch(0); want("else", 435LL);
    loop(); want("loop", 91293LL);
    leave(0); want("break outer", 3215LL);
    leave(1); want("continue outer", 3213213215LL);
    leave(2); want("return", 321LL);
    leave(3); want("break", 324132415LL);
    sw(0); want("fallthrough", 3247132471LL);
    sw(2); want("continue in switch", 5151LL);
    sw(3); want("break in switch", 671671LL);
    jumps(1); want("no jump", 32451LL);
    jumps(0); want("goto out", 251LL);
    jumps(2); want("goto back", 2132451LL);
    backwards(); want("goto top", 1212LL);
    if (value() != 1) { fails = fails + 1; printf("value\n"); }
    take();
    if (shadow() != 3) { fails = fails + 1; }
    want("shadow", 31LL);
    nested(); want("nested", 42315LL);
    counted(1); counted(0); want("static", 67LL);
    tries(0); want("try", 4287LL);
    tries(1); want("failing try", 4276LL);
    if (gen(3) != 3) { fails = fails + 1; printf("gen\n"); }
    return fails;
}
