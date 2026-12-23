// EXEC
// Slices that stay valid: of a caller's array, of static storage, of a
// block's array used inside the block, reassigned each iteration, cleared
// before the function returns, and read by a defer.
struct Holder { []int s; };
static int g_data[4] = {5, 6, 7, 8};
static []int g_slice;

[]int tail([]int s) { return s[1..s.len]; }
[]int whole() { return g_data[0..4]; }

int sum([]int s) {
    int t = 0;
    for (unsigned long i = 0UL; i < s.len; i++) t += s[i];
    return t;
}

int per_iteration() {
    int t = 0;
    []int s;
    for (int i = 0; i < 3; i++) {
        int cur[2] = {i, i};
        s = cur[0..2];
        t += sum(s);
    }
    return t;
}

int cleared() {
    int a[2] = {3, 4};
    g_slice = a[0..2];
    int t = sum(g_slice);
    g_slice = whole();
    return t;
}

int fill(&Holder h) {
    h.s = whole();
    return 0;
}

static int g_seen = 0;
void deferred() {
    int a[2] = {20, 1};
    []int s = a[0..2];
    defer { g_seen = sum(s); }
    a[1] = 2;
}

int main() {
    int a[3] = {1, 2, 3};
    if (sum(tail(a[0..3])) != 5) return 1;
    if (sum(whole()) != 26) return 2;
    if (per_iteration() != 6) return 3;
    if (cleared() != 7) return 4;
    struct Holder h;
    h.s = a[0..3];
    fill(&h);
    if (sum(h.s) != 26) return 5;
    deferred();
    if (g_seen != 22) return 6;
    return 0;
}
