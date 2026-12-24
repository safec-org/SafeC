// '(int[]){1, 2}' takes its size from its list (it crashed the compiler).
// EXEC
generic<T> T pick(T v) { unsafe { T* p = (T[]){v, v}; return p[1]; } }
int second(int a[]) { unsafe { return a[1]; } }
// CHECK: @main(
int main() {
    unsafe {
        int* p;
        p = (int[]){1, 2};
        if (p[1] != 2) { return 1; }
        int* d = (int[]){[3] = 2};
        if (d[3] != 2 || d[0] != 0) { return 2; }
        if (pick(5) != 5) { return 4; }
        if (((int[]){1, 2})[1] != 2) { return 5; }
        []int r = ((int[]){1, 2, 3})[0..];
        if (r.len != 3UL || r[2] != 3) { return 6; }
        if (second((int[]){1, 2}) != 2) { return 7; }
        auto a = (int[]){4, 5};
        if (a[1] != 5) { return 8; }
        int* z = (int[1 + 1]){6, 7};
        if (z[1] != 7) { return 10; }
    }
    return 0;
}
