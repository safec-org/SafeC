// EXEC
// '.5' is a float, 't.0' a tuple access.
int main() {
    tuple(double, int) in = (1.5, 4);
    tuple(int, tuple(double, int)) t = (3, in);
    double h = .5;
    double q = h+.25;
    if (t.0 != 3 || t.1.0 != 1.5 || (t.1).1 != 4) return 1;
    return h == 0.5 && q == 0.75 ? 0 : 2;
}
