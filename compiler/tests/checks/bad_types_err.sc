// Types no object can have: each is an error at its own line (they crashed
// the compiler or failed LLVM's verifier at 1:1).
struct Self { int v; struct Self next; };   // EXPECT-ERROR: 'Self' would contain itself through field 'next'
struct A { struct B b; };
struct B { struct A a[2]; };   // EXPECT-ERROR: would contain itself through field 'a'
struct F { Nope n; };   // EXPECT-ERROR: field 'n' has unknown type 'Nope'
struct V { void v; };   // EXPECT-ERROR: field 'v' has type 'void'
struct D { int x; float x; };   // EXPECT-ERROR: duplicate field 'x' in 'D'
struct Fwd;
Missing g_m;   // EXPECT-ERROR: variable 'g_m' has unknown type 'Missing'
struct Fwd g_f;   // EXPECT-ERROR: variable 'g_f' has incomplete type 'Fwd'
int take(Nada n) { return 0; }   // EXPECT-ERROR: parameter 'n' has unknown type 'Nada'
Zilch give() { return 0; }   // EXPECT-ERROR: the result of 'give' has unknown type 'Zilch'
int dup(int a, int a) { return a; }   // EXPECT-ERROR: redefinition of 'a'
void f() {
    void v;   // EXPECT-ERROR: variable 'v' has type 'void'
    Foo x;    // EXPECT-ERROR: variable 'x' has unknown type 'Foo'
    int y = 1;
    int y = 2;   // EXPECT-ERROR: redefinition of 'y'
}
int main() { return 0; }
generic<E> struct Holder { Nope; E v; int tag; };   // EXPECT-ERROR: field 'Nope' has unknown type 'Nope'
Nope from_nowhere(int a);
int use_nope() {
    struct Holder<int> h;
    h.tag = 1;
    from_nowhere(1);   // EXPECT-ERROR: the result of this call has unknown type 'Nope'
    return h.tag;
}
