// SAFEC-ARGS: --lint
// 'safec --lint' (behind 'safeguard lint'): unused locals, dead statements.
struct Guard { int n; void drop(); };
void Guard::drop() { self.n = 0; }
generic<T> T first(T a) { T spare = a; return a; }   // EXPECT-WARNING: unused variable 'spare'
int f(int x) {
    int never = 3;   // EXPECT-WARNING: unused variable 'never'
    int _ignored = 4;
    int measured[4];
    struct Guard g = {1};
    defer g.drop();
    int used = (int)sizeof(measured);
    switch (x) { case 1: return 1; break; default: break; }
    while (true) {
        if (used > x) break;
        continue;
        used = 2;   // EXPECT-WARNING: this statement is never reached
    }
    goto end;
    used = 3;   // EXPECT-WARNING: this statement is never reached
    used = 4;
end:
    return used;
}
int main() { return f(1) + first(2) + (int)first(2.5); }
