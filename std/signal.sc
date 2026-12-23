// SafeC Standard Library — signal implementation
#pragma once
#include <std/signal.h>

namespace std {

// sighandler_t; SIG_DFL, SIG_IGN and SIG_ERR are the integers 0, 1 and -1
// as handlers.
typedef fn void(int) SigHandler_;
extern SigHandler_ signal(int sig, SigHandler_ handler);
extern int   raise(int sig);
#if defined(_WIN32)
extern unsigned int GetCurrentProcessId();
extern unsigned long long OpenProcess(unsigned int access, int inherit, unsigned int pid);
extern int   TerminateProcess(unsigned long long process, unsigned int code);
extern int   CloseHandle(unsigned long long handle);
extern void  Sleep(unsigned int ms);

// The signals the C runtime has; raise() of another one ends the program.
static int signal_known_(int sig) {
    return sig == 2 || sig == 4 || sig == 6 || sig == 8 || sig == 11 || sig == 15 ? 1 : 0;
}

static int kill(int pid, int sig) {
    unsafe {
        if ((unsigned int)pid == GetCurrentProcessId() && sig != SIG_KILL()) {
            if (sig == 0) return 0;
            return signal_known_(sig) != 0 ? raise(sig) : -1;
        }
        if (sig != 0 && sig != SIG_KILL() && sig != SIG_TERM()) return -1;
        // PROCESS_QUERY_LIMITED_INFORMATION, or PROCESS_TERMINATE
        unsigned long long h = OpenProcess(sig == 0 ? 0x1000U : 1U, 0, (unsigned int)pid);
        if (h == 0ULL) return -1;
        int ok = 1;
        if (sig != 0) { ok = TerminateProcess(h, (unsigned int)(128 + sig)); }
        CloseHandle(h);
        return ok != 0 ? 0 : -1;
    }
}

static void pause() { while (1) { unsafe { Sleep(0xFFFFFFFFU); } } }
#else
static int signal_known_(int sig) { return 1; }
extern int   kill(int pid, int sig);
extern int   pause();
#endif

// SIG_DFL = 0, SIG_IGN = 1 on POSIX
inline int signal_handle(int sig, fn void(int) handler) {
    unsafe {
        SigHandler_ prev = signal(sig, handler);
        return prev == (SigHandler_)~0UL ? -1 : 0;   // SIG_ERR
    }
}

inline void signal_default(int sig) {
    unsafe { signal(sig, (SigHandler_)0UL); }   // SIG_DFL
}

inline void signal_ignore(int sig) {
    unsafe { signal(sig, (SigHandler_)1UL); }   // SIG_IGN
}

int signal_raise(int sig)        { unsafe { return signal_known_(sig) != 0 ? raise(sig) : -1; } }
int signal_kill(int pid, int sig) { unsafe { return kill(pid, sig); } }
void signal_pause()               { unsafe { pause(); } }

} // namespace std
