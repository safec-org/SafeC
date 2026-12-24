// clear() of a container over in-place storage ends the references its get()
// handed out, as container_clear_err.sc has it for the ones with a buffer.
// SAFEC-ARGS: -I %root
#include <std/collections/static_vec.h>
#include <std/collections/btree.h>
int vec() { int st[4]; struct StaticVec<int> c = std::StaticVec::over(st[..]); c.push(1); int r = 0;
    match (c.get(0UL)) { case null: { } case some(p): { c.clear();
        r = *p; } }  // EXPECT-ERROR: use of 'p' (a reference to a container's element) after clear() emptied the container
    return r; }
int map() { struct StaticMapSlot<int> st[4]; struct StaticMap<int> c = std::StaticMap::over(st[..]); c.insert(1UL, 1); int r = 0;
    match (c.get(1UL)) { case null: { } case some(p): { c.clear();
        r = *p; } }  // EXPECT-ERROR: use of 'p' (a reference to a container's element) after clear() emptied the container
    return r; }
int tree(&BTree<int> t) { t.insert(1UL, 2); int r = 0;
    match (t.get(1UL)) { case null: { } case some(p): { t.clear();
        r = *p; } }  // EXPECT-ERROR: use of 'p' (a reference to a container's element) after clear() emptied the container
    return r; }
// Part of an element.
struct P { int x; int cells[3]; };
int part() { struct P st[4]; struct StaticVec<struct P> c = std::StaticVec::over(st[..]); struct P q; q.x = 1; c.push(q); int r = 0;
    match (c.top()) { case null: { } case some(p): { &int f = &p.x; []int s = p.cells[..]; c.clear();
        r = *f;  // EXPECT-ERROR: use of 'f' (a reference to a container's element) after clear() emptied the container
        r = s[0]; } }  // EXPECT-ERROR: use of 's' (a slice of a container's element) after clear() emptied the container
    return r; }
// Through a wrapper that may clear it, a global one, and a call that reads it.
struct Wrap { struct StaticVec<int> v; void reset(int c); };
void Wrap::reset(int c) { if (c > 0) self.v.clear(); }
int wrap() { int st[4]; struct Wrap w; w.v = std::StaticVec::over(st[..]); w.v.push(1); int r = 0;
    match (w.v.get(0UL)) { case null: { } case some(p): { w.reset(0);
        r = *p; } }  // EXPECT-ERROR: use of 'p' (a reference to a container's element) after clear() emptied the container
    return r; }
static struct BTree<int> g_tree;
void clear_global() { g_tree.clear(); }
int global() { int r = 0;
    match (g_tree.get(1UL)) { case null: { } case some(p): { clear_global();
        r = *p; } }  // EXPECT-ERROR: use of 'p' (a reference to a container's element) after clear() emptied the container
    return r; }
int main() { return 0; }
