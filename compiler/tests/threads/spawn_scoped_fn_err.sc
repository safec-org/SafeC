// spawn_scoped starts its first argument as a thread, so it must be a
// function: anything else used to compile, and the thread jumped into it.
int main() {
    int x = 7;
    int y = 1;
    int z = 1;
    long long a = spawn_scoped(&x, &y);  // EXPECT-ERROR: spawn_scoped requires &static function reference, got '&stack int'
    long long b = spawn_scoped(-1, &z);  // EXPECT-ERROR: spawn_scoped requires &static function reference, got 'int'
    return 0;
}
