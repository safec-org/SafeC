// A variable-length array's variable holds a pointer to its storage: indexing
// it goes to that storage (it wrote over the pointer and past it), and it
// slices and converts like a pointer.
// EXEC
// CHECK: @main(
int sum(int n) {
    unsafe {
        char a[n];
        for (int i = 0; i < n; i = i + 1) { a[i] = (char)i; }
        int t = 0;
        for (int i = 0; i < n; i = i + 1) { t = t + (int)a[i]; }
        return t;
    }
}
int second(int a[]) { return a[1]; }
generic<T> T slice_generic(T a[]) { unsafe { []T s = a[0..2]; return s[1]; } }
int uses(int n) {
    unsafe {
        int a[n];
        for (int i = 0; i < n; i = i + 1) { a[i] = i + 1; }
        []int s = a[0..2];
        if (s[1] != 2 || s.len != 2UL) { return 1; }
        int* p = a;
        if (p[1] != 2 || ((int*)a)[2] != 3 || *(a + 3) != 4) { return 2; }
        if (second(a) != 2 || slice_generic(a) != 2) { return 3; }
        int m[n][2];
        m[n - 1][1] = 7;
        m[0][0] = 1;
        if (m[n - 1][1] != 7) { return 4; }
        int b[n];
        b[1] = 9;
        a = b;
        if (a[1] != 9) { return 5; }
    }
    return 0;
}
int main() {
    if (sum(16) != 120) { return 10; }
    return uses(100);
}
