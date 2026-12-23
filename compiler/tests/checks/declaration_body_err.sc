// A declaration isn't a statement: as a body it leaked, unset, into the
// code after it.
int main() {
    int a = 1;
    if (a) int b = 2;   // EXPECT-ERROR: a declaration can't be the whole body of 'if'
    else int c = 3;   // EXPECT-ERROR: a declaration can't be the whole body of 'else'
    while (a) int d = 4;   // EXPECT-ERROR: a declaration can't be the whole body of a loop
    for (; a;) int e = 1, f = 2;   // EXPECT-ERROR: a declaration can't be the whole body of a loop
    defer int g = 5;   // EXPECT-ERROR: a declaration can't be the whole body of 'defer'
    if (a) { int h = 6; }
    return 0;
}
