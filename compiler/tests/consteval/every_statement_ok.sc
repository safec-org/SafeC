// EXEC
// 'if const' and constant array sizes inside match arms, defer, switch and
// labelled statements.
const int n() { return 3; }
static int g = 0;
void in_defer() { defer { if const (n() == 3) { unsafe { g = g + 1; } } } }
int main() {
    int x = 1;
    int r = 0;
    match (x) { case 1: { if const (n() == 3) { r = r + 1; } } default: { } }
    in_defer();
    unsafe { r = r + g; }
    if (r == 0) goto out;
lab: if const (n() == 3) { r = r + 1; } else { r = 100; }
    switch (x) { case 1: { int a[n()]; a[2] = 1; r = r + a[2]; } break; default: break; }
lab2: { int b[n()]; b[2] = 1; r = r + b[2]; }
out:
    return r == 5 ? 0 : r + 1;
}
