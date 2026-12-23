int g_neg[-3];   // EXPECT-ERROR: array size must not be negative
int g_neg2[2][1 - 2];   // EXPECT-ERROR: array size must not be negative
long g_max = 18446744073709551615;
int main() { return 0; }
