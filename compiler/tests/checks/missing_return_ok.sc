// EXEC
// Paths that never reach the end need no return.
extern void exit(int c);
union U { int i; float f; };
noreturn void die() { exit(3); }
int a(int x) { if (x) return 1; else return 2; }
int b() { while (1) { } }
int c(int x) { for (;;) { if (x) return 4; } }
int d(int x) { switch (x) { case 1: return 1; default: return 7; } }
int e() { die(); }
int f(int x) { do { return x; } while (0); }
int g(int x) { if (x) goto out; return 1; out: return 9; }
int h(union U u) { match (u) { case .i(v): return v; case .f(v): return 2; } }
int i(int x) { unsafe { { return x; } } }
int j(int x) { while (true) { while (x) { break; } if (x) return 5; x = 1; } }
int main() {
    if (a(1) + a(0) + c(1) + d(1) + d(2) + f(3) + g(1) + i(2) + j(0) != 34) return 1;
    return h(U.i(6)) == 6 ? 0 : 2;
}
