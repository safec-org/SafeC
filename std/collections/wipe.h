// SafeC Standard Library — clearing containers over in-place storage
//
// For the clear() of a container whose elements live in an array rather than
// a buffer of its own (StaticVec, StaticMap, BTree). If T holds slices or
// references, or was just dropped, zeroes every element of s: the caller can
// still reach the array itself, and must not find a stale one there. Also
// tells the compiler's lifetime checks that they are gone, and that the
// references get() handed out ('&self.data[i]') dangle. Does nothing at run
// time for any other T.
#pragma once

namespace std {

generic<T> void wipe_elements_([]T s) {
    if const (holds_borrow_(T) || needs_drop(T)) {
        unsafe {
            unsigned char* p = (unsigned char*)s.ptr;
            unsigned long n = (unsigned long)s.len * (unsigned long)sizeof(T);
            for (unsigned long i = 0UL; i < n; i = i + 1UL) { p[i] = (unsigned char)0; }
        }
    }
}

} // namespace std
