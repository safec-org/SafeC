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
    n = (int)s;   // EXPECT-ERROR: cannot cast 'S' to 'int'
    s = (struct S)n;   // EXPECT-ERROR: cannot cast 'int' to 'S'
    n = (int)o;   // EXPECT-ERROR: cannot cast
    long k = (long)a;   // EXPECT-ERROR: cannot cast 'int[3]' to 'long'
    return 0;
}
int main() { return 0; }
