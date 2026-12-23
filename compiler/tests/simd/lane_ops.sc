// EXEC
// Every compound assignment works on a vector's lane.
int main() {
    vec<int, 4> v;
    for (int i = 0; i < 4; i++) v[i] = 17;
    v[1] %= 5;
    v[2] <<= 2;
    v[3] ^= 1;
    return v[0] == 17 && v[1] == 2 && v[2] == 68 && v[3] == 16 ? 0 : 1;
}
