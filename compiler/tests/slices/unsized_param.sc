// An array parameter with no size ('int a[]') is a pointer to its elements,
// so slicing it, or using it as a pointer, doesn't index an array type (it
// crashed the compiler). So is a 'typeof(a)' variable.
// EXEC
int slice_param(int a[]) { unsafe { []int s = a[0..2]; return s[1]; } }
// CHECK-LABEL: define {{.*}}@slice_len(
// CHECK: ret i32 2
int slice_len(int a[]) { unsafe { []int s = a[1..3]; return (int)s.len; } }
int slice_const(const int a[]) { unsafe { []const int s = a[0..2]; return s[1]; } }
int slice_rows(int a[][2]) { unsafe { auto s = a[0..2]; return s[1][1]; } }
int slice_typeof(int a[]) { unsafe { typeof(a) b = a; []int s = b[0..2]; return s[1]; } }

int to_pointer(int a[]) { unsafe { int* p = a; return p[1]; } }
int cast_pointer(int a[]) { unsafe { int* p = (int*)a; return p[1]; } }
int add_right(int a[]) { unsafe { return *(a + 1); } }
int add_left(int a[]) { unsafe { return *(1 + a); } }
int pass_on(int a[]) { return slice_param(a); }

// Assigning to the parameter repoints it; the caller's array is unchanged.
int repoint(int a[], int* p) { unsafe { a = p; return a[1]; } }
int typeof_sized(int a[]) {
    unsafe {
        int c[4] = {5, 6, 7, 8};
        typeof(a) b = c;
        int r = b[1];
        a = c;
        return r * 10 + a[3];
    }
}

int main() {
    int b[2] = {1, 2};
    int c[3] = {1, 2, 3};
    int m[2][2];
    m[1][1] = 2;
    if (slice_param(b) != 2) { return 1; }
    if (slice_len(c) != 2) { return 2; }
    if (slice_const(b) != 2) { return 3; }
    if (slice_rows(m) != 2) { return 4; }
    if (slice_typeof(b) != 2) { return 5; }
    if (to_pointer(b) != 2) { return 7; }
    if (cast_pointer(b) != 2) { return 8; }
    if (add_right(b) != 2) { return 9; }
    if (add_left(b) != 2) { return 10; }
    if (pass_on(b) != 2) { return 11; }
    int other[2] = {8, 9};
    unsafe { if (repoint(b, other) != 9) { return 12; } }
    if (typeof_sized(b) != 68) { return 13; }
    if (b[0] != 1 || b[1] != 2) { return 14; }
    return 0;
}
