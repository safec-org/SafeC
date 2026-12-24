// EXEC
// A variable-length array's elements live in its own storage: 'a[i]' wrote
// over the variable that holds their address instead, and slicing, casting
// or passing the array crashed the compiler.
int second(int* p) { unsafe { return p[1]; } }

// CHECK: define {{.*}}@main(
int main() {
    int n = 4;
    int guard = 9;
    unsafe {
        int a[n];
        int b[n];
        for (int i = 0; i < n; i++) { a[i] = i; b[i] = 10 * i; }
        int sum = 0;
        for (int i = 0; i < n; i++) sum += a[i] + b[i];
        if (sum != 66 || guard != 9 || n != 4) return 1;
        []int s = a[1..4];
        int* p = (int*)a;
        if (s.len != 3UL || s[2] != 3 || p[3] != 3 || second(b) != 10) return 2;
    }
    return 0;
}
