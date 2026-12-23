// SAFEC-ARGS: -I %root/std -I %root --compat-preprocessor -O0
// malloc_defer() frees at the end of its block: each iteration's memory, and
// in a 'case'.
#include <std/mem.h>

// CHECK-LABEL: define {{.*}}@in_loop(
// CHECK: for.body:
// CHECK: call ptr @__safec_std_alloc_int(
// CHECK: call void @__safec_std_dealloc_int(
// CHECK: br label %for.incr
int in_loop() {
    int sum = 0;
    for (int i = 0; i < 100; i = i + 1) {
        ?&heap int p = malloc_defer(4UL);
        match (p) { case some(q): { *q = i; sum = sum + *q; } case null: {} }
    }
    return sum;
}

// CHECK-LABEL: define {{.*}}@in_case(
// CHECK: switch.case:
// CHECK: call ptr @__safec_std_alloc_int(
// CHECK: call void @__safec_std_dealloc_int(
// CHECK: br label %switch.end
int in_case(int n) {
    switch (n) { case 1: ?&heap int p = malloc_defer(4UL); n = 2; break; default: break; }
    return n;
}
int main() { return 0; }
