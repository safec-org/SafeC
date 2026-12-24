// REQUIRES-HOST: Linux
// A C header imported through clang whose declarations use SIMD vector types
// (glibc's <math.h> on arm64: '__f32x4_t _ZGVnN4v_acosf(__f32x4_t)'; the
// SSE intrinsics on x86-64). SafeC has no such types, so the typedefs and
// what uses them are left out. They used to be imported as a plain 'float'
// (__m128) or, for Arm's scalable vectors, as C the parser rejects.
#include <math.h>
#if defined(__x86_64__)
#include <xmmintrin.h>
typedef int* __m128;      // free to declare: not imported
#endif

// CHECK-LABEL: define {{.*}}@main(
int main() {
    double r = 0.0;
    unsafe { r = floor(2.5); }
    return r == 2.0 ? 0 : 1;
}
