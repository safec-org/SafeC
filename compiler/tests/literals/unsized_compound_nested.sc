// '(P[]){{...}, ...}' takes its size from the outer list.
// EXEC
struct P { int x; int y; };
// CHECK: @main(
int main() {
    unsafe {
        P* s = (P[]){{1, 2}, {3, 4}};
        if (s[1].y != 4) { return 1; }
        auto m = (int[][2]){{1, 2}, {3, 4}};
        if (m[1][1] != 4) { return 2; }
    }
    return 0;
}
