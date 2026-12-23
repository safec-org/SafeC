// SAFEC-ARGS: -I %root
// A container's slice dangles once the container may have moved or freed its
// buffer. Vec's methods are compiled here (their effects are known); String's
// aren't, so its methods are judged by their signatures.
#include <std/collections/vec.h>
#include <std/collections/string.h>

int vec_push() {
    struct Vec<int> v = std::Vec::new();
    defer v.drop();
    v.push(1);
    []int s = v.as_slice();
    v.push(2);
    return s[0];                           // EXPECT-ERROR: use of 's' (a slice of a &heap allocation) after its buffer may have been reallocated
}

int vec_drop() {
    struct Vec<int> v = std::Vec::new();
    v.push(1);
    []int s = v.as_slice();
    v.drop();
    return s[0];                           // EXPECT-ERROR: use of a reference borrowed from 'v' after 'v' was dropped
}

int string_push() {
    struct String v = std::String::from("abc");
    defer v.drop();
    []const char b = v.as_bytes();
    v.push("def");
    return (int)b[0];                      // EXPECT-ERROR: use of 'b' (a slice of a &heap allocation) after its buffer may have been reallocated
}

int string_drop() {
    struct String v = std::String::from("abc");
    []const char b = v.as_bytes();
    v.drop();
    return (int)b[0];                      // EXPECT-ERROR: use of a reference borrowed from 'v' after 'v' was dropped
}

[]const char string_ret() {
    struct String v = std::String::from("abc");
    defer v.drop();
    return v.as_bytes();                   // EXPECT-ERROR: cannot return a slice of 'v'
}

int string_ok(&String v) {
    []const char b = v.as_bytes();
    int n = (int)b.len;
    v.push("x");
    b = v.as_bytes();
    return n + (int)b.len;
}

int main() { return 0; }
