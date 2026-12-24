// Valid uses of containers that hold slices: clear() between rounds, slices
// of a caller's memory or of an outer block, containers of recursive types,
// and dropping a container after what its slices pointed into.
// SAFEC-ARGS: -I %root
#include <std/collections/vec.h>
#include <std/collections/map.h>
extern int printf(const char* f, ...);
struct Holder { int k; []int s; };
int reuse() {
    struct Vec<[]int> v = std::Vec::new();
    int r = 0;
    for (int i = 0; i < 3; i++) {
        int a[3] = {i,2,3};
        v.clear();
        v.push(a[0..3]); v.push(a[1..3]);
        match (v.get(0UL)) { case null: { } case some(s): { r += (*s)[0]; } }
    }
    v.drop();
    return r;
}
int growing() {
    struct Vec<int> d = std::Vec::new(); struct Vec<[]int> v = std::Vec::new(); int r = 0;
    for (int i = 0; i < 9; i++) {
        d.push(i); v.clear(); v.push(d.as_slice());
        match (v.pop()) { case none: { } case some(s): { r += s[0] + (int)s.len; } }
    }
    v.drop(); d.drop(); return r;
}
struct Vec<[]int> split([]int s) { struct Vec<[]int> v = std::Vec::new(); v.push(s[0..1]); v.push(s[1..s.len]); return v; }
int inner() { int a[4] = {1,2,3,4}; struct Vec<[]int> v = split(a[0..4]); int r = 0;
    for (unsigned long i = 0UL; i < v.length(); i++) r += (*v.at(i))[0];
    { struct HashMap<int, struct Holder> m = std::HashMap::new(); struct Holder h; h.k = 5; h.s = a[0..2]; m.insert(1, h); m.insert(2, h);
      match (m.get(2)) { case null: { } case some(x): { r += x.k + x.s[1]; } } m.drop(); }
    v.drop(); return r; }
// Heap slices the caller owns: popped and freed one after the other.
int owned() { struct Vec<[]int> q = std::Vec::new(); int r = 0;
    for (int i = 0; i < 3; i++) { ?&heap int p = std::alloc(8UL); match (p) { case null: { } case some(b): { unsafe { b[0] = i; q.push(((int*)b)[0..2]); } } } }
    while (!q.is_empty()) { match (q.pop()) { case none: { } case some(s): { r += s[0]; unsafe { std::dealloc((&heap int)s.ptr); } } } }
    q.drop(); return r; }
// Each node owns its children: freeing one frees none of the others.
struct Tree { ?&heap char name; struct Vec<struct Tree> kids; void drop(); };
void Tree::drop() {
    unsafe { std::dealloc(self.name); }
    for (unsigned long i = 0UL; i < self.kids.length(); i++) { &Tree k; unsafe { k = self.kids.at(i); } k.drop(); }
    self.kids.free();
}
int late() { struct Vec<[]int> v = std::Vec::new(); { int a[2] = {1,2}; v.push(a[0..2]); } v.drop(); return 0; }
// CHECK: define{{.*}} @main
int main() { printf("%d %d %d %d %d\n", reuse(), growing(), inner(), owned(), late()); return 0; }
