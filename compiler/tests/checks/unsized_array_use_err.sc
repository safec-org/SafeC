extern int table[];

int f(int a[]) {
    []int s = a[0..2];         // EXPECT-ERROR: slicing 'int[]', an array of unknown size, requires 'unsafe' block
    return s[1];
}
int main() {
    []int t = table[0..2];     // EXPECT-ERROR: slicing 'int[]', an array of unknown size, requires 'unsafe' block
    int* p = (int[]){};        // EXPECT-ERROR: compound literal has incomplete type 'int[]': give the array a size or a non-empty initializer list
    return t[0];
}
