// expect-error: compound literal has incomplete type 'int[]'
int main() {
    int* p;
    unsafe { p = (int[]){}; }
    return 0;
}
