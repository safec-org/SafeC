// What the body of a 'defer' can't do, and a goto that would skip one.
extern int printf(const char* f, ...);
?int maybe(int a) { if (a) return null; return 1; }
void out(int a) {
    for (int i = 0; i < 3; i = i + 1) {
        defer { break; }                    // EXPECT-ERROR: 'break' can't leave the body of a 'defer'
        defer { switch (a) { case 1: break; default: continue; } }   // EXPECT-ERROR: 'continue' can't leave the body of a 'defer'
        errdefer { return; }                // EXPECT-ERROR: 'return' can't leave the body of an 'errdefer'
        defer { goto end; }                 // EXPECT-ERROR: 'goto' can't leave the body of a 'defer'
        defer { for (int k = 0; k < 3; k = k + 1) { if (k == 1) continue; break; } }
    }
end:
    printf("%d\n", a);
}
?int tries() {
    defer { int v = try maybe(1); }         // EXPECT-ERROR: 'try' can't be used in the body of a 'defer'
    return 1;
}
void skips(int a) {
    if (a) goto L;                          // EXPECT-ERROR: goto 'L' jumps over the 'defer' at line 21
    defer printf("f\n");
L:
    printf("%d\n", a);
}
int main() { return 0; }
