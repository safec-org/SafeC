// Slices and references stored in a container are followed: reading one back,
// or letting it outlive this function, after what it points into is gone.
// SAFEC-ARGS: -I %root
#include <std/collections/vec.h>
#include <std/collections/static_vec.h>
#include <std/collections/map.h>
#include <std/collections/queue.h>
#include <std/collections/stack.h>
#include <std/collections/list.h>
struct Holder { int k; []int s; };
int one() {
    struct Vec<[]int> v = std::Vec::new();
    { int a[3] = {1,2,3}; v.push(a[0..3]); }
    int r = 0;
    match (v.get(0UL)) { case null: { } case some(s): { r = (*s)[1]; } }  // EXPECT-ERROR: use of a value read through a reference (a slice of 'a') after 'a' went out of scope
    v.drop();
    return r;
}
struct Vec<[]int> two() {
    struct Vec<[]int> v = std::Vec::new(); int a[3] = {1,2,3};
    v.push(a[0..3]);
    return v;  // EXPECT-ERROR: cannot return a slice of 'a', whose storage ends when this function returns
}
int four() { struct Vec<struct Holder> v = std::Vec::new(); { int b[3] = {1,2,3}; struct Holder h; h.k = 1; h.s = b[0..3]; v.push(h); v.push(h); }
    int r = 0;
    match (v.get(0UL)) { case null: { } case some(s): { r = s.k; r = s.s[1]; } }  // EXPECT-ERROR: use of a value read through a struct field/array element (a slice of 'b') after 'b' went out of scope
    v.drop(); return r; }
int five() { struct Vec<int> d = std::Vec::new(); d.push(1); struct Vec<[]int> v = std::Vec::new(); v.push(d.as_slice()); d.push(2);
    int r = 0;
    match (v.pop()) { case none: { } case some(s): { r = s[0]; } }  // EXPECT-ERROR: use of 's' (a slice of a &heap allocation) after its buffer may have been reallocated (a push/insert/reserve that grows the container)
    v.drop(); d.drop(); return r; }
void six(&struct Vec<[]int> out) { int c[3] = {1,2,3}; out.push(c[0..3]); }  // EXPECT-ERROR: a slice of 'c' is still stored in memory the caller can see when this function returns, but the storage of 'c' ends here
int seven() { struct HashMap<int, []int> m = std::HashMap::new(); { int d7[3] = {1,2,3}; m.insert(1, d7[0..3]); }
    int r = 0;
    match (m.get(1)) { case null: { } case some(s): { r = (*s)[0]; } }  // EXPECT-ERROR: use of a value read through a reference (a slice of 'd7') after 'd7' went out of scope
    m.drop(); return r; }
int eight() { struct Queue<[]int> m = std::Queue::new(); { int d8[3] = {1,2,3}; m.enqueue(d8[0..3]); }
    int r = 0;
    match (m.dequeue()) { case none: { } case some(s): { r = s[0]; } }  // EXPECT-ERROR: use of 's' (a slice of 'd8') after 'd8' went out of scope
    m.drop(); return r; }
int nine() { struct Stack<[]int> m = std::Stack::new(); { int d9[3] = {1,2,3}; m.push(d9[0..3]); }
    int r = 0;
    match (m.pop()) { case none: { } case some(s): { r = s[0]; } }  // EXPECT-ERROR: use of 's' (a slice of 'd9') after 'd9' went out of scope
    m.drop(); return r; }
int ten() { struct List<[]int> m = std::List::new(); { int d10[3] = {1,2,3}; m.push_back(d10[0..3]); }
    int r = 0;
    match (m.front()) { case null: { } case some(s): { r = (*s)[0]; } }  // EXPECT-ERROR: use of a value read through a reference (a slice of 'd10') after 'd10' went out of scope
    m.drop(); return r; }
int sum(&struct Vec<[]int> v) { int r = 0; match (v.get(0UL)) { case null: { } case some(s): { r = (*s)[1]; } } return r; }
int eleven() {
    struct Vec<[]int> v = std::Vec::new();
    { int a11[3] = {1,2,3}; v.push(a11[0..3]); }
    int r = sum(&v);  // EXPECT-ERROR: call to 'sum' reads a slice of or reference to 'a11' after 'a11' went out of scope
    v.drop(); return r; }
int twelve() { struct Vec<int> d = std::Vec::new(); d.push(1); struct Vec<[]int> v = std::Vec::new(); v.push(d.as_slice()); d.drop();
    []int s = v.as_slice()[0];  // EXPECT-ERROR: use of a reference borrowed from 'd' after 'd' was dropped (it points into that value)
    int r = s[0];  // EXPECT-ERROR: use of a reference borrowed from 'd' after 'd' was dropped (it points into that value)
    v.drop(); return r; }
int thirteen() { struct Vec<&int> v = std::Vec::new(); { int x13 = 1; v.push(&x13); }
    int r = **v.at(0UL);  // EXPECT-ERROR: use of a value read through a reference (a reference to 'x13') after 'x13' went out of scope
    v.drop(); return r; }
struct Doc { int id; struct Vec<[]int> parts; };
int nested() { struct Vec<struct Vec<[]int>> vv = std::Vec::new();
    { int n1[3] = {1,2,3}; struct Vec<[]int> v = std::Vec::new(); v.push(n1[0..3]); vv.push(v); }
    int r = 0;
    match (vv.get(0UL)) { case null: { } case some(v): { match (v.get(0UL)) { case null: { } case some(s): { r = (*s)[0]; } } } }  // EXPECT-ERROR: use of a value read through a reference (a slice of 'n1') after 'n1' went out of scope
    vv.drop(); return r; }
int wrapped() { struct Doc d; d.id = 1; d.parts = std::Vec::new();
    { int n2[3] = {1,2,3}; d.parts.push(n2[0..3]); }
    int r = 0;
    match (d.parts.get(0UL)) { case null: { } case some(s): { r = (*s)[0]; } }  // EXPECT-ERROR: use of a value read through a reference (a slice of 'n2') after 'n2' went out of scope
    d.parts.drop(); return r; }
int sv() { []int store[4]; struct StaticVec<[]int> v = std::StaticVec::over(store[0..4]);
    { int n3[3] = {1,2,3}; v.push(n3[0..3]); }
    int r = 0;
    match (v.get(0UL)) { case null: { } case some(s): { r = (*s)[0]; } }  // EXPECT-ERROR: use of a value read through a reference (a slice of 'n3') after 'n3' went out of scope
    return r; }
int strmap() { struct StrMap<[]int> m = std::StrMap::new(); { int n4[3] = {1,2,3}; m.insert("k", n4[0..3]); }
    int r = 0;
    match (m.get("k")) { case null: { } case some(s): { r = (*s)[0]; } }  // EXPECT-ERROR: use of a value read through a reference (a slice of 'n4') after 'n4' went out of scope
    m.drop(); return r; }
generic<T> struct Mine { ?&heap T buf; int n; };
int mine() { struct Mine<[]int> m; m.buf = std::alloc(64UL); m.n = 0;
    { int n5[3] = {1,2,3}; unsafe { match (m.buf) { case null: { } case some(b): { b[0] = n5[0..3]; } } } }
    int r = 0;
    match (m.buf) { case null: { } case some(b): { []int s; unsafe { s = b[0]; } r = s[0]; } }  // EXPECT-ERROR: use of 's' (a slice of 'n5') after 'n5' went out of scope
    std::dealloc(m.buf); return r; }
static struct Vec<[]int> g_v;
void glob() { int n6[2] = {1,2}; g_v.push(n6[0..2]); }  // EXPECT-ERROR: a slice of 'n6' is still stored in a global or static variable when this function returns, but the storage of 'n6' ends here
int clone1() { struct Vec<[]int> w;
    { int c1[3] = {1,2,3}; struct Vec<[]int> v = std::Vec::new(); v.push(c1[0..3]); w = v.clone(); v.drop(); }
    int r = (*w.at(0UL))[0];  // EXPECT-ERROR: use of a value read through a reference (a slice of 'c1') after 'c1' went out of scope
    w.drop(); return r; }
int set1() { struct Vec<[]int> w = std::Vec::new(); int o[2] = {1,2}; w.push(o[0..2]);
    { int c2[3] = {1,2,3}; w.set(0UL, c2[0..3]); }
    int r = (*w.at(0UL))[0];  // EXPECT-ERROR: use of a value read through a reference (a slice of 'c2') after 'c2' went out of scope
    w.drop(); return r; }
int iter1() { struct Vec<[]int> w = std::Vec::new(); { int c3[3] = {1,2,3}; w.push(c3[0..3]); }
    int r = 0; [][]int all = w.as_slice();
    for (unsigned long i = 0UL; i < all.len; i++) { r += all[i][0]; }  // EXPECT-ERROR: use of a value read through a struct field/array element (a slice of 'c3') after 'c3' went out of scope
    w.drop(); return r; }
int main() { return 0; }
