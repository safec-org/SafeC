// EXEC
// Statements after a 'break' in a case body, with a goto among them, used to
// be emitted behind the block's terminator (invalid IR).
int step(int s) {
    int n = 0;
    switch (s) {
    case 0: break; goto again;
    default: return -1;
    }
again:
    n = n + 1;
    if (n < 3) goto again;
    return n;
}
int main() { return step(0) == 3 && step(1) == -1 ? 0 : 1; }
