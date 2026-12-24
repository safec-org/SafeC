// clear() of an in-place container forgets only what it surely emptied: not
// the rest of a shared array, nor one it may not have been over.
// SAFEC-ARGS: -I %root
#include <std/collections/static_vec.h>
int no_clear() { int r = 0; []int st[4]; struct StaticVec<[]int> y = std::StaticVec::over(st[..]);
    { int a0[2] = {1,2}; y.clear(); y.push(a0[0..2]); }
    match (y.get(0UL)) { case null: { } case some(s): { r += (*s)[0]; } }  // EXPECT-ERROR: use of a value read through a reference (a slice of 'a0') after 'a0' went out of scope
    return r; }
int parts() { int r = 0; []int st[4]; struct StaticVec<[]int> x = std::StaticVec::over(st[0..2]); struct StaticVec<[]int> y = std::StaticVec::over(st[2..4]);
    { int a1[2] = {1,2}; y.push(a1[0..2]); }
    x.clear();
    match (y.get(0UL)) { case null: { } case some(s): { r += (*s)[0]; } }  // EXPECT-ERROR: use of a value read through a reference (a slice of 'a1') after 'a1' went out of scope
    return r; }
struct Two { struct StaticVec<[]int> x; struct StaticVec<[]int> y; };
struct Two two([][]int st) { struct Two t; t.x = std::StaticVec::over(st[0..2]); t.y = std::StaticVec::over(st[2..4]); return t; }
int parts2() { int r = 0; []int st[4]; struct Two t = two(st[..]);
    { int a2[2] = {1,2}; t.y.push(a2[0..2]); }
    t.x.clear();
    match (t.y.get(0UL)) { case null: { } case some(s): { r += (*s)[0]; } }  // EXPECT-ERROR: use of a value read through a reference (a slice of 'a2') after 'a2' went out of scope
    return r; }
int either(int c) { int r = 0; []int s1[4]; []int s2[4]; struct StaticVec<[]int> y = std::StaticVec::over(s2[..]);
    struct StaticVec<[]int> x = c > 0 ? std::StaticVec::over(s1[..]) : std::StaticVec::over(s2[..]);
    { int a3[2] = {1,2}; y.push(a3[0..2]); }
    x.clear();
    match (y.get(0UL)) { case null: { } case some(s): { r += (*s)[0]; } }  // EXPECT-ERROR: use of a value read through a reference (a slice of 'a3') after 'a3' went out of scope
    return r; }
void maybe_clear(&StaticVec<[]int> v, int c) { if (c > 0) v.clear(); }
int maybe() { int r = 0; []int st[4]; struct StaticVec<[]int> y = std::StaticVec::over(st[..]);
    { int a4[2] = {1,2}; y.push(a4[0..2]); }
    maybe_clear(&y, 0);
    match (y.get(0UL)) { case null: { } case some(s): { r += (*s)[0]; } }  // EXPECT-ERROR: use of a value read through a reference (a slice of 'a4') after 'a4' went out of scope
    return r; }
int rows() { int r = 0; []int st[2][4]; struct StaticVec<[]int> x = std::StaticVec::over(st[0][..]); struct StaticVec<[]int> y = std::StaticVec::over(st[1][..]);
    { int a5[2] = {1,2}; y.push(a5[0..2]); }
    x.clear();
    match (y.get(0UL)) { case null: { } case some(s): { r += (*s)[0]; } }  // EXPECT-ERROR: use of a value read through a reference (a slice of 'a5') after 'a5' went out of scope
    return r; }
int main() { return 0; }
