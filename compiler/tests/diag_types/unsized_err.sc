// Uses of a type whose size isn't known are errors here, not in LLVM's
// module verifier.
struct Nope;
typedef vec<floaty, 8> v8;

int step(struct Nope* p) {
    unsafe {
        struct Nope* q = p + 1;   // EXPECT-ERROR: what 'Nope*' points to has incomplete type 'Nope'
        q++;                      // EXPECT-ERROR: what 'Nope*' points to has incomplete type 'Nope'
        q += 2;                   // EXPECT-ERROR: what 'Nope*' points to has incomplete type 'Nope'
        return q == p;
    }
}
int at(floaty* p) {
    unsafe { p[1]; }              // EXPECT-ERROR: what 'floaty*' points to has unknown type 'floaty'
    return 0;
}
int first(v8 v) { return 1; }     // EXPECT-ERROR: parameter 'v' has unknown type 'floaty'

generic<T>
int count(T ...) { return 1; }    // EXPECT-ERROR: is not a parameter pack

int main() { return count(3); }
