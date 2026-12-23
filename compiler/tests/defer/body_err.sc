// A 'defer' as the only statement of its block would run right away.
extern int printf(const char* f, ...);
?int maybe(int a) { if (a) return null; return 1; }
void right_away(int a) {
    if (a) defer printf("a\n");             // EXPECT-ERROR: a 'defer' can't be the whole body of 'if'
    else errdefer printf("b\n");            // EXPECT-ERROR: a 'defer' can't be the whole body of 'else'
    while (a) defer printf("c\n");          // EXPECT-ERROR: a 'defer' can't be the whole body of a loop
    if const (1) defer printf("d\n");       // EXPECT-ERROR: a 'defer' can't be the whole body of 'if const'
    match (maybe(a)) { case some(v): defer printf("e\n"); case null: {} }   // EXPECT-ERROR: a 'defer' can't be the whole body of a match arm
}
int main() { return 0; }
