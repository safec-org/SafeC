// A generic function's body refers to globals, also where its caller has a
// variable of the same name, and the caller's scope is as it was afterwards.
// EXEC
static double k = 5.5;
generic<T> double global(T a) { unsafe { return k; } }
generic<T> T nested(T a) { int inner = 1; return global(a) == 5.5 ? a + (T)inner : a; }
int main() {
    int k = 1;
    int inner = 7;
    unsafe {
        int* p = (int*)&k;
        double d = global(p[0]);
        if (d != 5.5) { return 1; }
        if (p[0] != 1) { return 2; }      // still unsafe here
    }
    return nested(k) == 2 && inner == 7 && k == 1 ? 0 : 3;
}
