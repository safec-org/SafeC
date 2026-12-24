// A floating-point constant cast to an integer: exact where C defines it,
// from 2^63 up as an unsigned long, and no undefined behavior in the compiler
// (the sanitizer build) where C doesn't.
newtype Big = long;
consteval unsigned long above_signed() { return (unsigned long)1e19; }
static_assert(above_signed() == 10000000000000000000UL, "fits in unsigned long");
static_assert((long)-1.5 == -1L, "truncates toward zero");
// CHECK-LABEL: define {{.*}}@main(
// CHECK: ret i32 11
int main() {
    int a = 0; int b = 0;
    if const ((long)1e20 > 0L) { a = 1; }
    if const ((Big)-1e20 != (Big)0) { b = 1; }
    return a * 10 + b;
}
