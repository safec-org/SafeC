// An array variable needs a size, given or counted from its initializer:
// without one there is no storage to index or slice (slicing it crashed the
// compiler). It is one error per variable: its uses report none. See unsized_array_ok.sc for where 'T a[]' is valid.
newtype Sample = int;
typedef int Ints[];

int g[];                   // EXPECT-ERROR: variable 'g' has incomplete type 'int[]': give the array a size or a non-empty initializer list
static Sample gs[];        // EXPECT-ERROR: variable 'gs' has incomplete type 'Sample[]'
int grid[2][];             // EXPECT-ERROR: variable 'grid' has incomplete type
int none[] = {};           // EXPECT-ERROR: variable 'none' has incomplete type 'int[]'

int first([]const Sample s) { return (int)s[0]; }

int sliced() {
    Sample a[];            // EXPECT-ERROR: variable 'a' has incomplete type 'Sample[]'
    a[0] = (Sample)3;
    return first(a[0..2]);
}

int main() {
    int a[];               // EXPECT-ERROR: variable 'a' has incomplete type 'int[]'
    static int s[];        // EXPECT-ERROR: variable 's' has incomplete type 'int[]'
    Ints t;                // EXPECT-ERROR: variable 't' has incomplete type 'int[]'
    int rows[][2];         // EXPECT-ERROR: variable 'rows' has incomplete type
    int empty[] = {};      // EXPECT-ERROR: variable 'empty' has incomplete type 'int[]'
    int two[2] = {1, 2};
    int copy[] = two;      // EXPECT-ERROR: variable 'copy' has incomplete type 'int[]'
    int scalar[] = 5;      // EXPECT-ERROR: variable 'scalar' has incomplete type 'int[]'
    int n[2], m[];         // EXPECT-ERROR: variable 'm' has incomplete type 'int[]'
    a[0] = 3;
    s[0] = 3;
    g[0] = 3;
    return a[0] + s[0] + g[0] + sliced();
}
