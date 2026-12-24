// clear() ends the elements: a reference to one, or a slice of the buffer,
// taken before it can't be used after it.
// SAFEC-ARGS: -I %root
#include <std/collections/vec.h>
#include <std/collections/map.h>
#include <std/collections/queue.h>
#include <std/collections/stack.h>
int as_slice() { struct Vec<[]int> v = std::Vec::new(); [][]int all;
    { int a[2] = {1,2}; v.push(a[0..2]); all = v.as_slice(); v.clear(); }
    int r = all[0][0];  // EXPECT-ERROR: use of 'all' (a slice of a &heap allocation) after its buffer may have been reallocated
    v.drop(); return r; }
int get() { struct Vec<int> v = std::Vec::new(); v.push(1); int r = 0;
    match (v.get(0UL)) { case null: { } case some(p): { v.clear();
        r = *p; } }  // EXPECT-ERROR: use of 'p' (a reference into a &heap allocation) after its buffer may have been reallocated
    v.drop(); return r; }
// The inner Vec was dropped by clear().
int nested() { struct Vec<struct Vec<int>> v = std::Vec::new(); struct Vec<int> i = std::Vec::new(); i.push(1); v.push(i);
    []struct Vec<int> all = v.as_slice(); v.clear();
    int r = *all[0].at(0UL);  // EXPECT-ERROR: use of 'all' (a slice of a &heap allocation) after its buffer may have been reallocated
    v.drop(); return r; }
int map() { struct HashMap<int, int> m = std::HashMap::new(); m.insert(1, 2); int r = 0;
    match (m.get(1)) { case null: { } case some(p): { m.clear();
        r = *p; } }  // EXPECT-ERROR: use of 'p' (a reference into a &heap allocation) after its buffer may have been reallocated
    m.drop(); return r; }
int strmap() { struct StrMap<int> m = std::StrMap::new(); m.insert("a", 2); int r = 0;
    match (m.get("a")) { case null: { } case some(p): { m.clear();
        r = *p; } }  // EXPECT-ERROR: use of 'p' (a reference into a &heap allocation) after its buffer may have been reallocated
    m.drop(); return r; }
int queue() { struct Queue<int> q = std::Queue::new(); q.enqueue(1); int r = 0;
    match (q.front()) { case null: { } case some(p): { q.clear();
        r = *p; } }  // EXPECT-ERROR: use of 'p' (a reference into a &heap allocation) after its buffer may have been reallocated
    q.drop(); return r; }
int stack1() { struct Stack<int> q = std::Stack::new(); q.push(1); int r = 0;
    match (q.peek()) { case null: { } case some(p): { q.clear();
        r = *p; } }  // EXPECT-ERROR: use of 'p' (a reference into a &heap allocation) after its buffer may have been reallocated
    q.drop(); return r; }
// Through a wrapper, and on one path only.
struct Wrap { struct Vec<int> v; void reset(int c); };
void Wrap::reset(int c) { if (c > 0) self.v.clear(); }
int wrap() { struct Wrap w; w.v = std::Vec::new(); w.v.push(1); []int s = w.v.as_slice(); w.reset(1);
    int r = s[0];  // EXPECT-ERROR: use of 's' (a slice of a &heap allocation) after its buffer may have been reallocated
    w.v.drop(); return r; }
int main() { return 0; }
