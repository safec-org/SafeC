// static_assert inside a function is evaluated, in generic instances too;
// it was ignored. 'consteval' calls are found in every kind of statement.
consteval int two() { return 2; }
const int three() { return 3; }
generic<T> int fits(T v) {
    static_assert(sizeof(T) <= 4, "T is too big");   // EXPECT-ERROR: static_assert failed: T is too big
    return 1;
}
generic<T> int unused(T v) { static_assert(sizeof(T) == 1); return 1; }
int main() {
    int x = 1;
    static_assert(1 + 1 == 2);
    static_assert(sizeof(int) == 5, "size");   // EXPECT-ERROR: static_assert failed: size
    match (x) {
        case 1: { static_assert(0); }   // EXPECT-ERROR: static_assert failed
        default: { }
    }
    defer { static_assert(0, "in defer"); }   // EXPECT-ERROR: static_assert failed: in defer
    if const (sizeof(int) == 4) { static_assert(1); } else { static_assert(0); }
    float f = 1.0f;
    unsafe { int* p = (int*)f; }   // EXPECT-ERROR: cannot cast 'float' to 'int*'
    return fits(x) + fits(1L);
}
