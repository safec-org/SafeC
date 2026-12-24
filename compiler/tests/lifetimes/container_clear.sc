// References and slices taken after clear(), or from another container, are
// fine; and a StaticVec whose elements own something zeroes them.
// SAFEC-ARGS: -I %root
// CHECK: define{{.*}} @main
#include <std/collections/vec.h>
#include <std/collections/static_vec.h>
int loop() { struct Vec<int> v = std::Vec::new(); int r = 0;
    for (int i = 0; i < 3; i++) { v.clear(); v.push(i); []int s = v.as_slice(); r += s[0] + *v.at(0UL); }
    v.drop(); return r; }
int other() { struct Vec<int> v = std::Vec::new(); struct Vec<int> u = std::Vec::new(); v.push(1); u.push(2);
    &int p = u.at(0UL); v.clear(); int r = *p; v.drop(); u.drop(); return r; }
int copied() { struct Vec<int> v = std::Vec::new(); v.push(5); int x = *v.at(0UL); v.clear(); v.drop(); return x; }
static struct Vec<int> g_st[2];
int zeroed() { struct StaticVec<struct Vec<int>> v = std::StaticVec::over(g_st[..]);
    struct Vec<int> i = std::Vec::new(); i.push(1); v.push(i); v.clear();
    return (int)g_st[0].length(); }
int main() { return loop() == 6 && other() == 2 && copied() == 5 && zeroed() == 0 ? 0 : 1; }
