// A function that returns a value must do so on every path.
enum Color { RED, GREEN };
int a(int x) { if (x) return 1; }   // EXPECT-ERROR: 'a' can end without returning a 'int'
int b(int x) { while (x) { return 1; } }   // EXPECT-ERROR: 'b' can end without returning
int c(int x) { while (1) { if (x) break; } }   // EXPECT-ERROR: 'c' can end without returning
int d(int x) { switch (x) { case 1: return 1; default: break; } }   // EXPECT-ERROR: 'd' can end without returning
int e() { }   // EXPECT-ERROR: 'e' can end without returning
int f(int x) { for (;;) { switch (x) { case 1: break; default: return 2; } } }
int g(int x) { do { if (x) continue; return 1; } while (x); }   // EXPECT-ERROR: 'g' can end without returning
int h(int x) { outer: while (1) { while (1) { break outer; } } }   // EXPECT-ERROR: 'h' can end without returning
int main() { return 0; }
