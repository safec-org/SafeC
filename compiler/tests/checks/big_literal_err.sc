int g_big = 99999999999999999999999;   // EXPECT-ERROR: is too large for any integer type
int main() { return 0; }
int g_nodigits = 0o;   // EXPECT-ERROR: '0o' has no digits
