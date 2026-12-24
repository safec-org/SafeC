// An instantiation is checked while its caller is: its body sees neither the
// caller's variables nor its 'unsafe'.
generic<T> T element(T* p, T x) {
    return p[1];     // EXPECT-ERROR: pointer subscript requires 'unsafe' block
}
generic<T> T local(T a) {
    return a + hidden;  // EXPECT-ERROR: use of undeclared identifier 'hidden'
}
generic<T> struct Box { T v; T* p; T first() const; };
generic<T> T Box::first() const {
    return self.p[0];  // EXPECT-ERROR: pointer subscript requires 'unsafe' block
}
int main() {
    int k[2];
    int hidden = 0;
    int r = 0;
    unsafe {
        int* q = (int*)&k[0];
        r = element(q, 1);
        struct Box<int> b;
        b.p = q;
        r = r + b.first();
    }
    return r + local(hidden);
}
