// EXEC
// Compound assignment converts its right side to the left's type; 'n + p'
// is 'p + n'.
static int seven() { return 7; }
int main() {
    fn int() f1 = seven;
    fn int() f2 = *f1;   // a function's value is itself, as in C
    if ((*f1)() != 7 || f2() != 7) return 6;
    double d = 1.5;
    float f = 2.0f;
    int n = 3;
    unsigned int big = 4000000000u;
    d += n;
    if (d != 4.5) return 1;
    d *= 2;
    f -= n;
    if (d != 9.0 || f != -1.0f) return 2;
    d = 0.0;
    d += big;
    if (d != 4000000000.0) return 3;
    int a[4] = {10, 20, 30, 40};
    unsafe {
        int* p = (int*)&a[0];
        if (*(n + p) != 40 || *(2 + a) != 30) return 4;
    }
    return 0;
}
