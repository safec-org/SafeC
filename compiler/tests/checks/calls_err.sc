// A generic call's arguments are counted and converted like any call's, and
// a definition has to agree with the prototype its callers were checked with.
generic<T> int put(&T s, int k) { return k; }
struct P {
    int x;
    generic<T> int m(&T a, int b);
    generic<T> static int st(&T a, int b);
};
generic<T> int P::m(&T a, int b) { return b; }
generic<T> int P::st(&T a, int b) { return b; }
int h(int a);
long h(int a) { return 1L; }   // EXPECT-ERROR: definition of 'h' doesn't match its declaration: it is declared to return 'int'
int j(int a);
int j(long a) { return 1; }   // EXPECT-ERROR: parameter 1 is declared 'int', defined 'long'
int k(int a, int b) { return 1; }
int k(int a);   // EXPECT-ERROR: it is declared with 1 parameter(s)
int ok(const int a, const char* s);
int ok(int a, const char* s) { return a; }
void nothing() { }
int main() {
    int s = 1;
    struct P p;
    p.x = 1;
    int n = put(&s);   // EXPECT-ERROR: wrong number of arguments: expected 2, got 1
    n = put(&s, 1, 2);   // EXPECT-ERROR: wrong number of arguments: expected 2, got 3
    n = p.m(&s);   // EXPECT-ERROR: wrong number of arguments: expected 2, got 1
    n = p.m(&s, 1.5);   // EXPECT-ERROR: argument 2: cannot convert 'double' to 'int'
    n = P::st(&s);   // EXPECT-ERROR: wrong number of arguments: expected 2, got 1
    bool b = n > nothing();   // EXPECT-ERROR: a 'void' expression has no value to compare
    return put(&s, 2) + p.m(&s, 2) + P::st(&s, 2);
}
