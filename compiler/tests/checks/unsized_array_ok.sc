// EXEC
// Where 'T a[]' needs no size of its own: sized by its initializer, declared
// 'extern', a parameter, or a flexible array member. (Strings, as in
// 'char s[] = "ab"': c_superset/locals.sc.)
typedef int Ints[];
struct Packet { int len; char data[]; };
extern int elsewhere[];

int gi[] = {1, 2, 3};
static char gs[] = {'a', 'b', 'c', 'd'};
Ints gt = {4, 5};

int sum(int a[], int n) {
    typeof(a) p = a;       // a pointer, as 'a' is
    int t = 0;
    unsafe { for (int i = 0; i < n; i++) t += p[i]; }
    return t;
}

// CHECK: define {{.*}}@main(
int main() {
    int a[] = {1, 2};
    static int st[] = {1, 2, 3, 4};
    int d[] = {[3] = 7};
    Ints t = {8, 9};
    struct Packet p;
    p.len = 0;
    if (sizeof(gi) != 12UL || sizeof(gs) != 4UL || sizeof(gt) != 8UL) return 1;
    if (sizeof(a) != 8UL || sizeof(st) != 16UL) return 2;
    if (sizeof(d) != 16UL || sizeof(t) != 8UL || sizeof(struct Packet) != 4UL) return 3;
    if (sum(a, 2) != 3 || st[3] != 4 || d[3] != 7 || t[1] != 9) return 4;
    return p.len;
}
