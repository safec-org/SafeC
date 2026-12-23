// A slice of a local must not outlive it: not returned (directly, through a
// variable, a struct field or a call), not left in memory that outlives the
// function, and not used after the block that declared the array.
struct Holder { []int s; int n; };
struct RefHolder { &stack int r; };
static []int g_slice;

[]int ret_direct() {
    int a[4] = {1, 2, 3, 4};
    return a[0..4];                        // EXPECT-ERROR: cannot return a slice of 'a', whose storage ends when this function returns
}

[]int ret_var() {
    int a[4] = {1, 2, 3, 4};
    []int s = a[1..3];
    return s[0..1];                        // EXPECT-ERROR: cannot return a slice of 'a'
}

struct Holder ret_field() {
    int a[4] = {1, 2, 3, 4};
    struct Holder h;
    h.s = a[0..4];
    h.n = 4;
    return h;                              // EXPECT-ERROR: cannot return a slice of 'a'
}

struct RefHolder ret_ref_field() {
    int x = 1;
    struct RefHolder h;
    h.r = &x;
    return h;                              // EXPECT-ERROR: cannot return a reference to 'x'
}

[]int id([]int s) { return s; }

[]int ret_call() {
    int a[4] = {1, 2, 3, 4};
    return id(a[0..4]);                    // EXPECT-ERROR: cannot return a slice of 'a'
}

struct Arr { int v[4]; };
[]int ret_param(struct Arr p) {
    return p.v[0..4];                      // EXPECT-ERROR: cannot return a slice of parameter 'p'
}

void keep_global() {
    int a[4] = {1, 2, 3, 4};
    g_slice = a[0..4];
}                                          // EXPECT-ERROR: a slice of 'a' is still stored in a global or static variable when this function returns

void keep_out(&Holder out) {
    int a[4] = {1, 2, 3, 4};
    out.s = a[0..4];
    return;                                // EXPECT-ERROR: a slice of 'a' is still stored in memory the caller can see when this function returns
}

int scope_use() {
    []int s;
    { int b[4] = {1, 2, 3, 4}; s = b[0..4]; }
    return s[0];                           // EXPECT-ERROR: use of 's' (a slice of 'b') after 'b' went out of scope
}

int loop_use() {
    int first[1] = {0};
    []int prev = first[0..1];
    int sum = 0;
    for (int i = 0; i < 3; i++) {
        int cur[2] = {i, i};
        sum += prev[0];                    // EXPECT-ERROR: use of 'prev' (a slice of 'cur') after 'cur' went out of scope
        prev = cur[0..2];
    }
    return sum;
}

int main() { return 0; }
