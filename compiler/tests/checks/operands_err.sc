// Operand types a comparison, condition or cast can't take. Each reached
// LLVM as invalid IR before (reported at 1:1).
struct S { int x; };
generic<T> struct Box { T v; int n; };
struct Box<Nope> g_box;   // EXPECT-ERROR: variable 'g_box' has unknown type 'Nope'
int f(int n, double d, struct S s, []int sl, ?int o, int* p) {
    int a[3];
    bool b = d > 0;   // EXPECT-ERROR: implicit type conversion not allowed in SafeC: 'double' and 'int' differ
    b = n < .5;   // EXPECT-ERROR: 'int' and 'double' differ
    b = s == s;   // EXPECT-ERROR: 'S' values can't be compared directly; compare its fields, or define the operator
    b = sl == sl;   // EXPECT-ERROR: values can't be compared directly; compare its elements
    b = o == n;   // EXPECT-ERROR: values can't be compared directly; take its value with 'match' first
    b = a == a;   // EXPECT-ERROR: values can't be compared directly; compare its elements
    b = o && b;   // EXPECT-ERROR: condition must be boolean or numeric
    b = !s;   // EXPECT-ERROR: condition must be boolean or numeric, not 'S'
    n = s ? 1 : 2;   // EXPECT-ERROR: condition must be boolean or numeric
    for (; s;) { }   // EXPECT-ERROR: condition must be boolean or numeric
    p = (int[])0;   // EXPECT-ERROR: cannot cast to the array type
    p = (int[3])a;   // EXPECT-ERROR: cannot cast to the array type
    n = (int)s;   // EXPECT-ERROR: cannot cast 'S' to 'int'
    s = (struct S)n;   // EXPECT-ERROR: cannot cast 'int' to 'S'
    n = (int)o;   // EXPECT-ERROR: cannot cast
    long k = (long)a;   // EXPECT-ERROR: cannot cast 'int[3]' to 'long'
    return 0;
}
union U { int i; long l; };
int h(union U u) { return 0; }
int k() { return h(U); }   // EXPECT-ERROR: 'U' is a type, not a value
int g(int n, double d, float x, struct S s, int* p, int* q, fn void() cb, ?int o, vec<float, 4> v, vec<int, 4> w) {
    unsafe {
        p &= q;   // EXPECT-ERROR: compound assignment requires numeric types, not 'int*'
        p += q;   // EXPECT-ERROR: compound assignment requires numeric types, not 'int*'
        p *= 2;   // EXPECT-ERROR: cannot convert 'int' to 'int*'
        cb /= cb;   // EXPECT-ERROR: compound assignment requires numeric types
        o += n;   // EXPECT-ERROR: compound assignment requires numeric types
        s += s;   // EXPECT-ERROR: write 'a = a + b' to use an overloaded operator
        d %= d;   // EXPECT-ERROR: this operator requires integer types, not 'double'
        x <<= n;   // EXPECT-ERROR: this operator requires integer types, not 'float'
        v |= v;   // EXPECT-ERROR: this operator requires integer types
        v = v % v;   // EXPECT-ERROR: this operator requires integer elements
        d = d % d;   // EXPECT-ERROR: '%' requires integer types, not 'double'
        q = p * n;   // EXPECT-ERROR: invalid pointer arithmetic on 'int*' and 'int'
        q = p + q;   // EXPECT-ERROR: invalid pointer arithmetic on 'int*' and 'int*'
        q = p + d;   // EXPECT-ERROR: invalid pointer arithmetic on 'int*' and 'double'
        q = n - p;   // EXPECT-ERROR: invalid pointer arithmetic on 'int' and 'int*'
    }
    return 0;
}
void lanes(vec<int, 4> v, vec<float, 4> f, vec<int, 8> w) {
    auto a = v <= 2;   // EXPECT-ERROR: vector comparison requires matching vector types: 'vec<int, 4>' and 'int'
    auto b = 2.0 < f;   // EXPECT-ERROR: vector comparison requires matching vector types
    auto c = v == f;   // EXPECT-ERROR: vector comparison requires matching vector types
    auto d = v < w;   // EXPECT-ERROR: vector comparison requires matching vector types
    auto e = v == v;
}
int main() { return 0; }
