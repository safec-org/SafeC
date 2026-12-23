// Nothing reached through a const object, or through a 'const &T', can be
// written: not directly, not through a reference or slice taken from it,
// and not by a method that isn't const.
struct P {
    int x;
    int a[3];
    void bump();
    int get() const;
};
void P::bump() { self.x = self.x + 1; }
int P::get() const { return self.x; }
void set(&stack int p) { *p = 9; }
void set_any(&int p) { *p = 9; }
static const int K = 5;
static const int KA[2] = {1, 2};

void f1() { const int x = 1; set(&x); }                    // EXPECT-ERROR: argument 1: cannot convert '&stack const int' to '&stack int'
void f2() { set_any(&K); }                                 // EXPECT-ERROR: argument 1: cannot convert '&static const int' to '&int'
void f3() { const int x = 1; &stack int r = &x; }          // EXPECT-ERROR: cannot convert '&stack const int' to '&stack int'
void f4() { const int a[2] = {1, 2}; a[0] = 5; }           // EXPECT-ERROR: cannot assign to part of const variable 'a'
void f5() { const int a[2] = {1, 2}; []int s = a[0..2]; }  // EXPECT-ERROR: cannot convert '[]const int' to '[]int'
void f6() { KA[1] = 3; }                                   // EXPECT-ERROR: cannot assign to part of const variable 'KA'
void f7() { const struct P p = {1}; p.x = 2; }             // EXPECT-ERROR: cannot assign to part of const variable 'p'
void f8() { const struct P p = {1}; p.bump(); }            // EXPECT-ERROR: cannot call 'bump' on a const 'P'
void f9(const &P p) { p.bump(); }                          // EXPECT-ERROR: cannot call 'bump' on a const 'P'
void f10() { const int x = 1; x++; }                       // EXPECT-ERROR: cannot modify const variable 'x'
void f11() { const int a[2] = {1, 2}; &stack int r = a; }  // EXPECT-ERROR: cannot convert const array 'a' to '&stack int'
void f12(const &P p) { p.x++; }                            // EXPECT-ERROR: ++ / -- requires an lvalue
void f13(const &P p) { &int r = p.a; }                     // EXPECT-ERROR: cannot convert const array to '&int'
void f14(const &P p) { p.a[1] = 2; }                       // EXPECT-ERROR: cannot assign to what a const reference
void f15(const &P p) { &int r = &p.a[1]; }                 // EXPECT-ERROR: cannot convert '&const int' to '&int'
void f16(const &P p) { []int s = p.a[0..2]; }              // EXPECT-ERROR: cannot convert '[]const int' to '[]int'
struct Q { struct P p; };
void f17(const &Q q) { q.p.bump(); }                       // EXPECT-ERROR: cannot call 'bump' on a const 'P'
int f18(const &Q q) { const &int r = &q.p.a[1]; return *r + q.p.get(); }
void f19(const &int p) { &int r = (&int)p; }                // EXPECT-ERROR: drops const and requires 'unsafe' block

int main() { return 0; }
