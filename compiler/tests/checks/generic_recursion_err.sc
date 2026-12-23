// A generic struct that holds itself by value, directly or through another
// template, or that needs ever deeper instances. Each crashed safec when the
// type was first used inside a function.
generic<T> struct R { T v; struct R<T> next; };   // EXPECT-ERROR: struct 'R' contains itself by value through field 'next'
generic<T> struct A { T v; struct B<T> next; };
generic<T> struct B { T v; ?struct A<T> next; };   // EXPECT-ERROR: struct 'A' contains itself by value through field 'next'
generic<T> struct D { T v; struct D<T*>* next; };   // EXPECT-ERROR: struct 'D' needs endlessly nested instances of itself
generic<T> struct Ok { T v; struct Ok<T>* next; };
struct C { int n; };
long C::two() const;
int C::two() const { return 2; }   // EXPECT-ERROR: definition of 'C_two' doesn't match its declaration: it is declared to return 'long'
int main() {
    struct R<int> r;
    struct A<int> a;
    struct D<int> d;
    struct Ok<struct Ok<int>> k;
    return 0;
}
