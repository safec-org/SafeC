// A leading 0 is decimal, unlike C; the compiler says so when it matters.
int a = 017;   // EXPECT-WARNING: '017' is decimal 17 here, not octal as in C
int b = 07;
int c = 0o17;
int main() { return 0; }
