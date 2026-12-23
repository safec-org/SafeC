// EXEC
// A union is as large and as aligned as its largest variant: array and
// slice payloads counted as 8 bytes, so storing one overwrote what followed.
struct Big { char tag; long v[8]; };
union U { int a; struct Big b; []const char s; };
union Small { char c; };
static_assert(sizeof(union U) == 80);
static_assert(sizeof(union Small) == 8);
int main() {
    struct Big b;
    b.tag = 'x';
    for (int i = 0; i < 8; i++) b.v[i] = (long)i * 1000L;
    union U arr[2];
    arr[1] = U.a(77);
    arr[0] = U.b(b);
    match (arr[1]) { case .a(v): if (v != 77) return 1; default: return 2; }
    match (arr[0]) { case .b(v): if (v.v[7] != 7000L || v.tag != 'x') return 3; default: return 4; }
    if (sizeof(arr) != 160UL) return 5;
    return 0;
}
