// clear() of a container over in-place storage (an array of the caller's)
// forgets the slices in it, so it can be reused in a loop; it also zeroes them.
// SAFEC-ARGS: -I %root
// EXEC
#include <std/collections/static_vec.h>
#include <std/collections/btree.h>
int vec() { []int st[4]; struct StaticVec<[]int> c = std::StaticVec::over(st[..]); int r = 0;
    for (int i = 0; i < 3; i++) { int a[2] = {i,2}; c.clear(); c.push(a[0..2]);
        match (c.get(0UL)) { case null: { } case some(s): { r += (*s)[0]; } } }
    c.clear();
    return r + (int)st[0].len; }
int map() { int r = 0; struct StaticMapSlot<[]int> st[4]; struct StaticMap<[]int> c = std::StaticMap::over(st[..]);
    for (int i = 0; i < 3; i++) { int a[2] = {i,2}; c.clear(); c.insert(1UL, a[0..2]);
        match (c.get(1UL)) { case null: { } case some(s): { r += (*s)[0]; } } }
    return r; }
int tree() { int r = 0; struct BTree<[]int> c; c.init();
    for (int i = 0; i < 3; i++) { int a[2] = {i,2}; c.clear(); c.insert(1UL, a[0..2]);
        match (c.get(1UL)) { case null: { } case some(s): { r += (*s)[0]; } } }
    return r; }
// Through a wrapper's own method, over the array sliced by its exact bounds.
struct Wrap { struct StaticVec<[]int> v; void reset(); };
void Wrap::reset() { self.v.clear(); }
int wrap() { int r = 0; []int st[4]; struct Wrap w; w.v = std::StaticVec::over(st[0..4]);
    for (int i = 0; i < 3; i++) { int a[2] = {i,2}; w.reset(); w.v.push(a[0..2]);
        match (w.v.get(0UL)) { case null: { } case some(s): { r += (*s)[0]; } } }
    return r; }
// Elements that hold no slice or reference aren't zeroed.
int plain() { int st[2]; struct StaticVec<int> c = std::StaticVec::over(st[..]); c.push(7); c.clear(); return st[0]; }
int main() { return vec() == 3 && map() == 3 && tree() == 3 && wrap() == 3 && plain() == 7 ? 0 : 1; }
