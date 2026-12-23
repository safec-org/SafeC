int main() {
    int x = 5;
    int a[3];
    int z = x / 0;   // EXPECT-ERROR: division by zero
    z = x % (2 - 2);   // EXPECT-ERROR: division by zero
    x /= 0;   // EXPECT-ERROR: division by zero
    z = x << 40;   // EXPECT-ERROR: shift by 40 is out of range for 'int'
    z = x >> -1;   // EXPECT-ERROR: shift by -1 is out of range for 'int'
    z = a[-1];   // EXPECT-ERROR: array index -1 out of bounds
    z = a[1 + 2];   // EXPECT-ERROR: array index 3 out of bounds
    return z;
}
