// A cast can't turn a reference to a local into one that claims to outlive it.
static ?&static int g_ref;
void a() { int x = 3; g_ref = (&static int)&x; }   // EXPECT-ERROR: claims a longer lifetime and requires 'unsafe' block
void b() { int x = 3; &heap int h = (&heap int)&x; }   // EXPECT-ERROR: claims a longer lifetime and requires 'unsafe' block
int main() { return 0; }
