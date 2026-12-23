// SafeC Standard Library — floating-point environment implementation
// safeguard: link unix -lm
#pragma once
#include <std/fenv.h>

// fenv.h C functions (all take/return fenv_t / fexcept_t which fit in int/long)
namespace std {

extern int feclearexcept(int excepts);
extern int fetestexcept(int excepts);
#if defined(_WIN32)
// Inline in the Windows SDK's <fenv.h>, so no library has it: raise each
// exception with an operation that causes it, as that one does.
static int feraiseexcept(int excepts) {
    volatile double zero = 0.0;
    volatile double one = 1.0;
    volatile double big = 1.0e+308;
    volatile double tiny = 1.0e-308;
    volatile double r = 0.0;
    if ((excepts & FE_INVALID()) != 0)   { r = zero / zero; }
    if ((excepts & FE_DIVBYZERO()) != 0) { r = one / zero; }
    if ((excepts & FE_OVERFLOW()) != 0)  { r = big * big; }
    if ((excepts & FE_UNDERFLOW()) != 0) { r = tiny * tiny; }
    if ((excepts & FE_INEXACT()) != 0)   { r = one / 3.0; }
    return 0;
}
#else
extern int feraiseexcept(int excepts);
#endif
extern int fegetround();
extern int fesetround(int round);
extern int fegetenv(unsigned char* envp);
extern int fesetenv(const unsigned char* envp);
extern int feholdexcept(unsigned char* envp);

int fenv_clear(int excepts)       { unsafe { return feclearexcept(excepts); } }
int fenv_test(int excepts)        { unsafe { return fetestexcept(excepts); } }
int fenv_raise(int excepts)       { unsafe { return feraiseexcept(excepts); } }
int fenv_get_round()              { unsafe { return fegetround(); } }
int fenv_set_round(int mode)      { unsafe { return fesetround(mode); } }
int fenv_save(&unsigned char env)          { unsafe { return fegetenv(env); } }
int fenv_restore(const &unsigned char env) { unsafe { return fesetenv(env); } }
int fenv_save_clear(&unsigned char env)    { unsafe { return feholdexcept(env); } }

} // namespace std
