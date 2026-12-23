// The memory checks run each 'defer' where it runs: at the end of its block.
extern int printf(const char* f, ...);
extern void* malloc(unsigned long n);
extern void free(void* p);
struct Buf { int* p; int n; void drop(); int len() const; };
void Buf::drop() { unsafe { free((void*)self.p); } }
int Buf::len() const { return self.n; }
struct Buf mk(int n) { struct Buf b; b.n = n; unsafe { b.p = (int*)malloc(4UL); } return b; }
void loops() {
    for (int i = 0; i < 3; i = i + 1) { struct Buf b = mk(i); defer b.drop(); if (b.len() == 1) continue; }
    while (1) { struct Buf b = mk(1); defer b.drop(); if (b.len() == 1) break; }
}
void jumped() {
    int n = 0;
top:
    struct Buf b = mk(n);
    defer b.drop();
    n = n + 1;
    if (n < 3) goto top;
}
void jumped_leak() {
    int n = 0;
top:
    struct Buf b = mk(n);                   // EXPECT-ERROR: 'b' is still live where a 'goto' jumps back over its declaration
    n = n + 1;
    if (n < 3) goto top;
    b.drop();
}
void too_early() {
    struct Buf b = mk(1);
    if (b.len() == 1) { defer b.drop(); printf("%d\n", b.len()); }
    printf("%d\n", b.len());                // EXPECT-ERROR: use of 'b' after it may have been dropped
}                                           // EXPECT-ERROR: 'b' is dropped or moved on some paths but not on others
void drop_twice() {
    struct Buf b = mk(1);
    { defer b.drop(); }
    b.drop();                               // EXPECT-ERROR: double drop: 'b' was dropped already
}
?int maybe(int a) { if (a) return null; return 1; }
?int err_only(int a) {
    struct Buf b = mk(1);
    { errdefer b.drop(); int v = try maybe(a); printf("%d\n", v); }
    int w = try maybe(a);                   // EXPECT-ERROR: 'b' is never dropped
    b.drop();
    return w;
}
int main() { return 0; }
