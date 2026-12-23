// EXEC
struct S { int x; };
int f(float g, double d, long l, int n, bool b, const char* p) {
    if (d) n = n + 1;
    if (!d) return 1;
    while (d) { d = 0.0; }
    if (!(g < 2.0) || l < n || !(b == true)) return 2;
    if (p == null || !p) return 3;
    int x = d ? 5 : 6;
    return x == 6 && n == 2 ? 0 : 4;
}
int main() { unsafe { return f(1.5f, 0.5, 9L, 1, true, (const char*)"x"); } }
