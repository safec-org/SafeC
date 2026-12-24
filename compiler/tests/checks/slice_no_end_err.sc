// A slice's end defaults to its base's length, which a pointer or an array
// of unknown size doesn't have ('p[1..]' got the length -1).
extern int table[];

int f(int* p, const int* c, int a[], int n) {
    unsafe {
        []int s = p[1..];        // EXPECT-ERROR: slicing 'int*' needs an end ('p[i..j]'): its length isn't known
        []int all = p[..];       // EXPECT-ERROR: needs an end ('p[i..j]'): its length isn't known
        []const int r = c[1..];  // EXPECT-ERROR: needs an end ('p[i..j]'): its length isn't known
        []int t = a[1..];        // EXPECT-ERROR: slicing 'int[]' needs an end ('p[i..j]'): its length isn't known
        []int e = table[..];     // EXPECT-ERROR: slicing 'int[]' needs an end ('p[i..j]'): its length isn't known
        []int ok = p[..n];
        []int rest = ok[1..];
        return ok[0] + rest[0];
    }
}
int main() {
    int a[3] = {1, 2, 3};
    []int tail = a[1..];
    return tail[0] + a[..][0];
}
