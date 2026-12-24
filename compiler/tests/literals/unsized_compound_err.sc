// A compound literal's array type needs a size: from its list or written.
int main() {
    int* p;
    unsafe {
        p = (int[]){};   // EXPECT-ERROR: compound literal has incomplete type 'int[]': give the array a size or a non-empty initializer list
        auto m = (int[2][]){{1, 2}, {3, 4}};   // EXPECT-ERROR: compound literal has incomplete type
    }
    return 0;
}
