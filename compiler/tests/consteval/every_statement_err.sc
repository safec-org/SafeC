// What only the const evaluator can decide: checked in every kind of
// statement and expression, not just the common ones.
consteval int two() { return 2; }
const int three() { return 3; }
int main() {
    int x = 1;
    static_assert(three() == 3);
    static_assert(three() == 4, "const fn");   // EXPECT-ERROR: static_assert failed: const fn
    static_assert(x == 1);   // EXPECT-ERROR: 'x' is not a compile-time constant
    match (x) { case 1: { x = two(); } default: { } }   // EXPECT-ERROR: consteval function 'two' cannot be called in a runtime
    defer { x = two(); }   // EXPECT-ERROR: consteval function 'two' cannot be called in a runtime
    unsafe { x = two(); }   // EXPECT-ERROR: consteval function 'two' cannot be called in a runtime
    x = (int)two();   // EXPECT-ERROR: consteval function 'two' cannot be called in a runtime
    if const (two() == 2) { x = 1; }
    return x;
}
