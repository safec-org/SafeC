// clear() of an in-place container leaves alone the storage's own references
// and slices, other containers' elements and references taken after it.
// SAFEC-ARGS: -I %root
// EXEC
#include <std/collections/static_vec.h>
#include <std/collections/btree.h>
int storage() { int st[4]; []int all = st[..]; &int own = &st[1]; st[1] = 5; struct StaticVec<int> c = std::StaticVec::over(all); int r = 0;
    for (int i = 0; i < 3; i++) { c.clear(); c.push(i); match (c.get(0UL)) { case null: { } case some(p): { r += *p; } } }
    c.clear();
    return r + all[1] + *own; }                                    // 3 + 5 + 5
int parts() { int st[4]; struct StaticVec<int> x = std::StaticVec::over(st[0..2]); struct StaticVec<int> y = std::StaticVec::over(st[2..4]); y.push(1); int r = 0;
    match (y.get(0UL)) { case null: { } case some(p): { x.clear(); r = *p; } }
    return r; }                                                    // 1
// A container over an array inside another container's element.
struct P { int cells[3]; };
int inner() { struct P st[4]; struct StaticVec<struct P> c = std::StaticVec::over(st[..]); struct P q; q.cells[0] = 1; c.push(q); int r = 0;
    match (c.get(0UL)) { case null: { } case some(p): { struct StaticVec<int> in = std::StaticVec::over(p.cells[..]); in.clear(); in.push(3); r = p.cells[0];
        match (in.get(0UL)) { case null: { } case some(z): { r += *z; } } } }
    return r; }                                                    // 3 + 3
struct Two { int s1[2]; int s2[2]; struct StaticVec<int> a; struct StaticVec<int> b; };
int fields() { struct Two t; t.a = std::StaticVec::over(t.s1[..]); t.b = std::StaticVec::over(t.s2[..]); t.a.push(1); int r = 0;
    match (t.a.get(0UL)) { case null: { } case some(p): { t.b.clear(); r = *p; } }
    return r; }                                                    // 1
int trees() { struct BTree<int> a; struct BTree<int> b; a.init(); b.init(); a.insert(1UL, 1); int r = 0;
    match (a.get(1UL)) { case null: { } case some(p): { b.clear(); r = *p; } }
    return r; }                                                    // 1
int main() { return storage() == 13 && parts() == 1 && inner() == 6 && fields() == 1 && trees() == 1 ? 0 : 1; }
