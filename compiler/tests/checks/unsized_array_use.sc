// EXEC
// An array of unknown size (a parameter, 'typeof' one, 'extern') is used
// through its address: slicing it, casting it to a pointer or passing it on
// crashed the compiler. An unsized compound literal takes its size from its
// list; it crashed the compiler too.
extern int table[];

int last([]const int s) { return s[s.len - 1UL]; }
int second(int* p) { unsafe { return p[1]; } }

int sliced(int a[]) {
    unsafe {
        []int s = a[1..3];
        s[0] = 5;
        return s[0] * 10 + s[1] + a[1];   // 5, 3, 5
    }
}
int again(int a[]) {
    typeof(a) b = a;
    unsafe { return last(b[0..2]); }
}
int decayed(int a[]) {
    unsafe {
        int* p = a;
        int* q = (int*)a;
        p = a;
        return second(a) + p[1] + q[1];
    }
}
int unlinked() {
    unsafe { return last(table[0..2]) + second(table); }
}

// CHECK: define {{.*}}@main(
int main() {
    int a[3] = {1, 2, 3};
    int b[2] = {1, 2};
    if (sliced(a) != 58 || a[1] != 5) return 1;
    if (again(b) != 2 || decayed(b) != 6) return 2;
    if (unlinked() != 40) return 3;
    unsafe {
        int* p = (int[]){1, 2};
        int* q;
        q = (int[]){[4] = 7};
        if (p[0] != 1 || p[1] != 2 || q[0] != 0 || q[4] != 7) return 4;
    }
    if (second((int[]){3, 4}) != 4) return 5;
    if (sizeof((int[]){1, 2, 3}) != 12UL) return 6;
    return 0;
}

int table[] = {10, 20};
