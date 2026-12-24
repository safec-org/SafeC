#include "safec/Preprocessor.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/TargetParser/ARMTargetParser.h"
#include "safec/Diagnostic.h"
#include "safec/Lexer.h"
#include "safec/Parser.h"
#include "safec/Sema.h"
#include "safec/ConstEval.h"
#include "safec/CodeGen.h"
#include "safec/DocJson.h"
#include <cstdint>

#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Support/Program.h"

#include <fstream>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <atomic>
#include <mutex>

#ifndef SAFEC_VERSION
#define SAFEC_VERSION "unknown"
#endif

// ── CLI options ───────────────────────────────────────────────────────────────
// A list, not a single required value: safec accepts one input file (the
// original, still-default behavior, exercised by every existing script and
// build in this project) or several, in which case they're compiled in
// parallel — see compileOneFile/runParallel below. cl::list + cl::Positional
// is the same idiom llvm-link/llvm-dis use for "one or more trailing file
// arguments".
static llvm::cl::list<std::string>
    InputFiles(llvm::cl::Positional, llvm::cl::desc("<input.sc> [input2.sc ...]"),
               llvm::cl::OneOrMore);

static llvm::cl::opt<std::string>
    OutputFile("o", llvm::cl::desc("Output file (single input), output "
                                   "directory (multiple inputs, non---emit-bin), "
                                   "or combined binary path (multiple inputs "
                                   "with --emit-bin)"),
               llvm::cl::value_desc("filename"), llvm::cl::init("-"));

// Degree of parallelism when multiple input files are given. 0 (default)
// means "let std::thread::hardware_concurrency() decide" — matches make -j
// with no argument being "unlimited" less closely than ninja/cargo's "-j
// with no value means use all cores" default, which is the more common
// expectation for a compiler specifically (as opposed to a general build
// orchestrator that might be juggling other concurrent load too).
static llvm::cl::opt<unsigned>
    Jobs("j", llvm::cl::desc("Parallel compile jobs for multiple input files "
                             "(default: hardware concurrency)"),
         llvm::cl::value_desc("N"), llvm::cl::init(0));

static llvm::cl::opt<bool>
    EmitLLVM("emit-llvm", llvm::cl::desc("Emit LLVM IR instead of bitcode"));

static llvm::cl::opt<bool>
    DumpAST("dump-ast", llvm::cl::desc("Dump AST only, skip codegen"));

static llvm::cl::opt<bool>
    Lint("lint", llvm::cl::desc("Check the source, warn about unused variables and "
                                "unreachable statements, and stop before codegen"));

static llvm::cl::opt<bool>
    DumpPP("dump-pp", llvm::cl::desc("Dump preprocessed source and exit"));

// --emit-doc-json: parse every input (no Sema/codegen) and write their
// declarations, doc comments, signatures and locations as one JSON
// document to -o (see DocJson.h) -- what 'safeguard doc' feeds its doc
// generator. Inputs that fail to parse are reported and skipped.
static llvm::cl::opt<bool>
    EmitDocJson("emit-doc-json",
        llvm::cl::desc("Write the inputs' declarations and doc comments as JSON (parse only)"));
static llvm::cl::list<std::string>
    DocRoots("doc-root", llvm::cl::desc("With --emit-doc-json: document only files under <dir> "
                                        "(repeatable); paths in the output are relative to it"),
             llvm::cl::value_desc("dir"));
static llvm::cl::list<std::string>
    DocExterns("doc-extern", llvm::cl::desc("With --emit-doc-json: list declarations under <dir> as "
                                            "items of the external crate <name> (for links)"),
               llvm::cl::value_desc("name=dir"));
static llvm::cl::opt<bool>
    DocPrivate("doc-private", llvm::cl::desc("With --emit-doc-json: include 'static' functions and globals"));
// The collector --emit-doc-json fills (one input at a time, never in parallel).
static safec::DocCollector *gDocCollector = nullptr;

static llvm::cl::opt<bool>
    NoSema("no-sema", llvm::cl::desc("Skip semantic analysis (parse only)"));

static llvm::cl::opt<bool>
    NoConstEval("no-consteval", llvm::cl::desc("Skip const-eval pass"));

static llvm::cl::opt<bool>
    CompatPreprocessor("compat-preprocessor",
        llvm::cl::desc("Enable full C preprocessor (function-like macros, "
                       "token pasting, stringification)"));

static llvm::cl::opt<bool>
    NoImportCHeaders("no-import-c-headers",
        llvm::cl::desc("Disable automatic C header import via clang"));

static llvm::cl::opt<bool>
    Verbose("v", llvm::cl::desc("Verbose output"));

static llvm::cl::opt<bool>
    NoIncremental("no-incremental", llvm::cl::desc("Disable file-level bitcode cache"));

static llvm::cl::opt<std::string>
    CacheDir("cache-dir", llvm::cl::desc("Bitcode cache directory"),
             llvm::cl::init(".safec_cache"));

static llvm::cl::opt<bool>
    ClearCache("clear-cache", llvm::cl::desc("Delete all cached .bc (and .bc.diag) files and exit"));

static llvm::cl::opt<std::string>
    DebugInfoLevel("g",
        llvm::cl::desc("Debug info level: none (default), lines, full"),
        llvm::cl::init("none"));

static llvm::cl::opt<bool>
    Freestanding("freestanding",
        llvm::cl::desc("Freestanding mode (no hosted runtime, no C header import)"));

// Type-based alias info (C's strict aliasing) is on by default; this turns
// it off for code whose 'unsafe' blocks reinterpret memory as another type
// through casts instead of char* / memcpy.
static llvm::cl::opt<bool>
    NoStrictAliasing("no-strict-aliasing",
        llvm::cl::desc("Don't emit type-based alias info (allow type punning in unsafe code)"));

// Attached-value form (-O2, -Os, -Oz, bare -O = -O2, default O0) rather than
// a separate '-opt-level <n>' flag, matching clang/rustc's '-O' convention
// that release-mode invocations already expect.
static llvm::cl::opt<std::string>
    OptLevel("O", llvm::cl::desc("Optimization level: 0 (default), 1, 2, 3, s, z"),
             llvm::cl::value_desc("level"), llvm::cl::Prefix, llvm::cl::init("0"),
             llvm::cl::ValueOptional);

static llvm::cl::opt<std::string>
    TargetTriple("target",
        llvm::cl::desc("Cross-target LLVM triple (e.g. x86_64-unknown-linux-gnu, "
                       "aarch64-unknown-linux-gnu, riscv64-unknown-elf, "
                       "wasm32-unknown-unknown, spirv64-unknown-unknown). "
                       "Empty (default) uses the host triple, same as before "
                       "this flag existed."),
        llvm::cl::init(""));

static llvm::cl::opt<std::string>
    TargetCpu("target-cpu", llvm::cl::desc("Target CPU name (default: the triple's generic CPU)"),
              llvm::cl::init(""));
static llvm::cl::opt<std::string>
    TargetFeatures("target-features",
        llvm::cl::desc("Target feature string, LLVM -mattr syntax (e.g. +e,+c)"),
        llvm::cl::init(""));
// --target-abi: a shared libLLVM (e.g. the apt.llvm.org packages) already
// registers a '-target-abi' option of its own, and registering a second one
// aborts at startup ("Option 'target-abi' registered more than once"). So
// reuse LLVM's when the linked library has it, and only create ours when it
// doesn't (static LLVM builds). Resolved at the start of main().
struct TargetAbiOption {
    llvm::cl::opt<std::string> *opt = nullptr;
    void resolve() {
        auto &opts = llvm::cl::getRegisteredOptions();
        auto it = opts.find("target-abi");
        if (it != opts.end()) {
            opt = static_cast<llvm::cl::opt<std::string> *>(it->second);
        } else {
            opt = new llvm::cl::opt<std::string>(
                "target-abi", llvm::cl::desc("Target ABI name (e.g. ilp32e, lp64e)"),
                llvm::cl::init(""));
        }
    }
    const std::string &getValue() const { return opt->getValue(); }
    TargetAbiOption &operator=(const std::string &v) { *opt = v; return *this; }
    operator const std::string &() const { return opt->getValue(); }
};
static TargetAbiOption TargetAbi;

// ── Bare-metal target aliases ─────────────────────────────────────────────────
// '--target=<alias>' picks a no-OS triple plus the CPU/feature/ABI settings
// that pin down the exact ISA, and implies --freestanding. The clang flags
// are what a later 'clang -c' of the emitted IR (safec's own object/archive
// emission, safeguard, or a user's build) needs so it agrees with the
// target-features/target-abi recorded in the module — RISC-V in particular
// rejects an object whose -mabi differs from the module's 'target-abi' flag.
struct BareMetalTarget {
    const char *alias, *triple, *cpu, *features, *abi;
    std::vector<std::string> clangFlags;
};
static const std::vector<BareMetalTarget> &bareMetalTargets() {
    static const std::vector<BareMetalTarget> kTargets = {
        {"x86",     "i686-unknown-none-elf",    "i686",       "",   "",       {}},
        {"x86_64",  "x86_64-unknown-none-elf",  "x86-64",     "",   "",       {}},
        {"aarch32", "armv7a-none-eabi",         "generic",    "",   "",       {"-mfloat-abi=soft"}},
        {"aarch64", "aarch64-unknown-none-elf", "generic",    "",   "",       {}},
        {"thumb",   "thumbv6m-none-eabi",       "cortex-m0",  "",   "",       {"-mcpu=cortex-m0", "-mfloat-abi=soft"}},
        {"thumb2",  "thumbv7m-none-eabi",       "cortex-m3",  "",   "",       {"-mcpu=cortex-m3", "-mfloat-abi=soft"}},
        // Cortex-M series by architecture profile.
        {"arm-6m",  "thumbv6m-none-eabi",       "cortex-m0",  "",   "",       {"-mcpu=cortex-m0", "-mfloat-abi=soft"}},
        {"arm-7m",  "thumbv7m-none-eabi",       "cortex-m3",  "",   "",       {"-mcpu=cortex-m3", "-mfloat-abi=soft"}},
        {"arm-7em", "thumbv7em-none-eabi",      "cortex-m4",  "",   "",       {"-mcpu=cortex-m4", "-mfloat-abi=soft"}},
        {"arm-8m",  "thumbv8m.main-none-eabi",  "cortex-m33", "",   "",       {"-mcpu=cortex-m33", "-mfloat-abi=soft"}},
        // Armv8.1-M with Helium (MVE), e.g. Cortex-M55/M85; soft-float calls.
        {"arm-81m", "thumbv8.1m.main-none-eabi", "cortex-m55", "",  "",       {"-mcpu=cortex-m55", "-mfloat-abi=softfp"}},
        {"rv32i",   "riscv32-unknown-elf",      "generic-rv32", "",   "ilp32",  {"-march=rv32i", "-mabi=ilp32"}},
        {"rv32e",   "riscv32-unknown-elf",      "generic-rv32", "+e", "ilp32e", {"-march=rv32e", "-mabi=ilp32e"}},
        {"rv64i",   "riscv64-unknown-elf",      "generic-rv64", "",   "lp64",   {"-march=rv64i", "-mabi=lp64"}},
        {"rv64e",   "riscv64-unknown-elf",      "generic-rv64", "+e", "lp64e",  {"-march=rv64e", "-mabi=lp64e"}},
        // WebAssembly (no OS, no WASI): the host page/runtime supplies imports.
        {"wasm32",  "wasm32-unknown-unknown",   "generic",    "",   "",       {}},
        {"wasm64",  "wasm64-unknown-unknown",   "generic",    "",   "",       {}},
    };
    return kTargets;
}
static const BareMetalTarget *findBareMetalTarget(const std::string &name) {
    for (auto &t : bareMetalTargets())
        if (name == t.alias) return &t;
    return nullptr;
}
// Extra clang flags for the resolved target (empty for plain triples).
static std::vector<std::string> gTargetClangFlags;

static llvm::cl::list<std::string>
    Provides("provides", llvm::cl::CommaSeparated,
        llvm::cl::desc("Functions the program defines in another translation unit "
                       "(e.g. a bare-metal runtime's malloc,free): no freestanding warning"),
        llvm::cl::value_desc("name,..."));

// -I <dir> include paths
static llvm::cl::list<std::string>
    IncludePaths("I", llvm::cl::desc("Add include search directory"),
                 llvm::cl::value_desc("dir"), llvm::cl::Prefix);

// -D NAME[=VALUE] command-line defines
static llvm::cl::list<std::string>
    CmdlineDefs("D", llvm::cl::desc("Define preprocessor macro"),
                llvm::cl::value_desc("NAME[=VALUE]"), llvm::cl::Prefix);

// Note: --version is handled by a manual argv pre-scan in main(), not a
// cl::opt — LLVM's CommandLine library already registers its own built-in
// '-version' option as part of ParseCommandLineOptions() (initCommonOptions()
// in LLVM's CommandLine.cpp), so declaring a second one here aborts with
// "Option 'version' registered more than once!".

// ── Link-driver flags (only take effect with --emit-bin) ──────────────────────
// safec itself only ever produced LLVM IR/bitcode; it never invoked a linker.
// --emit-bin adds a genuine "compile straight to a native binary/library"
// mode by shelling out to the system clang for assembly + linking, the same
// way safeguard's Builder already does per-file — these flags configure that
// step. Without --emit-bin they're accepted but have no effect (a warning is
// printed) since there's no link step for them to feed into.
static llvm::cl::opt<bool>
    EmitBin("emit-bin",
        llvm::cl::desc("Assemble and link a native binary/library directly to "
                       "the output path (invokes the system clang) instead of "
                       "emitting LLVM IR/bitcode"));

static llvm::cl::list<std::string>
    LinkLibs("l", llvm::cl::desc("Link against library <name> (-lname, like clang/gcc)"),
             llvm::cl::value_desc("name"), llvm::cl::Prefix);

static llvm::cl::list<std::string>
    LinkLibDirs("L", llvm::cl::desc("Add library search directory for -l"),
                llvm::cl::value_desc("dir"), llvm::cl::Prefix);

static llvm::cl::opt<bool>
    Shared("shared",
        llvm::cl::desc("With --emit-bin, produce a shared/dynamic library "
                       "instead of an executable"));

static llvm::cl::opt<bool>
    StaticLib("static-lib",
        llvm::cl::desc("With --emit-bin, produce a static library (.a, via "
                       "'ar') instead of an executable"));

static llvm::cl::opt<std::string>
    LtoMode("lto",
        llvm::cl::desc("With --emit-bin, enable LTO: 'thin' (default when "
                       "bare --lto is given) or 'full'"),
        llvm::cl::value_desc("thin|full"), llvm::cl::ValueOptional, llvm::cl::init(""));

static llvm::cl::opt<bool>
    ReleaseProfile("release",
        llvm::cl::desc("Release profile: optimize for speed (-O2) unless -O "
                       "is given explicitly"));

// ── FNV-1a 64-bit hash ────────────────────────────────────────────────────────
static uint64_t fnv1a64(const std::string &s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

// A cache key of just the preprocessed source text is stale the moment the
// compiler itself is rebuilt: unchanged source silently gets a previous
// binary's cached bitcode forever, even across semantic/codegen fixes. Fold
// in an identifier for the running executable (its mtime + size) so a
// rebuilt compiler always misses old entries instead of silently reusing
// possibly-incorrect output.
static std::string compilerIdentity(const char *argv0) {
    std::string exe = llvm::sys::fs::getMainExecutable(argv0, (void *)&compilerIdentity);
    llvm::sys::fs::file_status st;
    if (exe.empty() || llvm::sys::fs::status(exe, st))
        return {}; // best-effort — an empty identity just means no extra protection
    auto mtime = st.getLastModificationTime().time_since_epoch().count();
    return exe + "|" + std::to_string(mtime) + "|" + std::to_string(st.getSize());
}

// CLI flags that change CodeGen output without changing it via ppSrc's text
// (TargetTriple/DebugInfoLevel are applied after preprocessing, at CodeGen
// construction) must be folded into the cache key too — otherwise compiling
// the same file for two different '--target' triples (exactly what
// multi-target support exists for) silently returns the first target's
// stale cached bitcode for the second, with no error at all. Freestanding
// is already reflected in ppSrc indirectly (it flips a preprocessor macro
// that #ifdef-branches code), but is included explicitly anyway rather than
// relying on that being true of every current and future freestanding-gated
// file.
static std::string cacheKeyFlags() {
    return "target=" + TargetTriple.getValue() +
           "|cpu=" + TargetCpu.getValue() + "|features=" + TargetFeatures.getValue() +
           "|abi=" + TargetAbi.getValue() +
           "|dbg=" + DebugInfoLevel.getValue() +
           "|freestanding=" + (Freestanding ? "1" : "0") +
           "|strict-aliasing=" + (NoStrictAliasing ? "0" : "1") +
           "|opt=" + OptLevel.getValue() +
           "|release=" + (ReleaseProfile ? "1" : "0");
}

// Bare '-O' (no attached digit) means "optimize, pick a sensible default" —
// matches gcc/clang treating a bare '-O' as '-O1'/'-O2'-ish rather than a
// parse error. Every other value maps 1:1 to LLVM's canned levels.
// -Os / -Oz: LLVM 22 dropped OptimizationLevel::Os/Oz — size optimization
// is the O2 pipeline steered by the optsize/minsize function attributes —
// so that is what safec does on every LLVM version. 0 = none, 's' or 'z'.
static char gSizeOpt = 0;

static llvm::OptimizationLevel resolveOptLevel() {
    std::string lvl = OptLevel.getValue();
    // --release means "optimize for speed" but must not override an -O the
    // user gave explicitly (getNumOccurrences() distinguishes "-O was never
    // passed" from "-O0 was passed on purpose").
    if (ReleaseProfile && OptLevel.getNumOccurrences() == 0) lvl = "2";
    if (lvl.empty() || lvl == "2") return llvm::OptimizationLevel::O2;
    if (lvl == "0") return llvm::OptimizationLevel::O0;
    if (lvl == "1") return llvm::OptimizationLevel::O1;
    if (lvl == "3") return llvm::OptimizationLevel::O3;
    if (lvl == "s" || lvl == "z") { gSizeOpt = lvl[0]; return llvm::OptimizationLevel::O2; }
    fprintf(stderr, "error: invalid -O level '%s' (expected 0,1,2,3,s,z)\n", lvl.c_str());
    exit(1);
}

static const char *optLevelName(llvm::OptimizationLevel level) {
    if (level == llvm::OptimizationLevel::O1) return "1";
    if (level == llvm::OptimizationLevel::O2) return gSizeOpt == 's' ? "s" : gSizeOpt == 'z' ? "z" : "2";
    if (level == llvm::OptimizationLevel::O3) return "3";
    return "0";
}

// Runs LLVM's standard per-module optimization pipeline in place. Reuses
// 'tm' (the CodeGen's TargetMachine, when cross-targeting was requested via
// --target) so target-aware analyses like TargetTransformInfo see the real
// target instead of defaulting to host-CPU cost assumptions.
static void optimizeModule(llvm::Module &mod, llvm::TargetMachine *tm,
                            llvm::OptimizationLevel level) {
    llvm::LoopAnalysisManager     lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager    cgam;
    llvm::ModuleAnalysisManager   mam;

    llvm::PassBuilder pb(tm);
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);

    if (gSizeOpt) {
        for (llvm::Function &f : mod) {
            if (f.isDeclaration() || f.hasFnAttribute(llvm::Attribute::OptimizeNone)) continue;
            f.addFnAttr(llvm::Attribute::OptimizeForSize);
            if (gSizeOpt == 'z') f.addFnAttr(llvm::Attribute::MinSize);
        }
    }

    llvm::ModulePassManager mpm =
        (level == llvm::OptimizationLevel::O0)
            ? pb.buildO0DefaultPipeline(level)
            : pb.buildPerModuleDefaultPipeline(level);
    mpm.run(mod, mam);
}

// ── Link driver: --emit-bin ────────────────────────────────────────────────────
// safec's own pipeline stops at LLVM IR/bitcode; producing a real binary or
// library means handing that IR to the system clang (for assembly + linking)
// or 'ar' (for a static archive), the same tools safeguard's Builder already
// shells out to per-file. SAFEC_CLANG/SAFEC_AR override the discovered path,
// mirroring safeguard's SAFEC_CLANG/SAFEC_CLANGXX env vars.
static std::string findTool(const char *envVar, const char *name) {
    if (const char *e = std::getenv(envVar); e && *e) return e;
    // clang reads safec's IR, so it must be at least as new as the LLVM safec
    // was built with: that LLVM's own clang first (Homebrew's llvm/bin, apt's
    // /usr/lib/llvm-<N>/bin), then 'clang-<N>' on PATH, before whatever
    // older 'clang' the system has.
    bool isClang = std::strcmp(name, "clang") == 0 || std::strcmp(name, "clang++") == 0;
#ifdef SAFEC_LLVM_BINDIR
    if (isClang) {
        llvm::SmallString<256> p(SAFEC_LLVM_BINDIR);
        llvm::sys::path::append(p, name);
#ifdef _WIN32
        p += ".exe";
#endif
        if (llvm::sys::fs::exists(p)) return std::string(p);
    }
#endif
    if (isClang) {
        std::string versioned = std::string(name) + "-" + std::to_string(LLVM_VERSION_MAJOR);
        if (auto found = llvm::sys::findProgramByName(versioned)) return *found;
    }
    static const char *kPrefixes[] = {
        "/opt/homebrew/opt/llvm/bin",  // Homebrew, Apple Silicon
        "/usr/local/opt/llvm/bin",     // Homebrew, Intel
    };
    for (auto *prefix : kPrefixes) {
        llvm::SmallString<256> p(prefix);
        llvm::sys::path::append(p, name);
        if (llvm::sys::fs::exists(p)) return std::string(p);
    }
    if (auto found = llvm::sys::findProgramByName(name)) return *found;
    return name; // let ExecuteAndWait report "not found" if this fails too
}

// Runs 'exe' with 'args' (args[0] is conventionally the program name, as
// argv[] expects), waiting for completion. Returns the child's exit code, or
// -1 if the process could not be started at all.
static int runTool(const std::string &exe, const std::vector<std::string> &args,
                    bool verbose) {
    std::vector<llvm::StringRef> refs;
    refs.reserve(args.size());
    for (auto &a : args) refs.push_back(a);
    if (verbose) {
        fprintf(stderr, "[safec]");
        for (auto &a : args) fprintf(stderr, " %s", a.c_str());
        fprintf(stderr, "\n");
    }
    std::string errMsg;
    int rc = llvm::sys::ExecuteAndWait(exe, refs, /*Env=*/std::nullopt, /*Redirects=*/{},
                                        /*SecondsToWait=*/0, /*MemoryLimit=*/0, &errMsg);
    if (!errMsg.empty())
        fprintf(stderr, "error: failed to run '%s': %s\n", exe.c_str(), errMsg.c_str());
    return rc;
}

// The IR names the host the way safec's own LLVM spells it, which isn't
// always the way this clang does (x86_64-unknown-linux-gnu, x86_64-pc-linux-gnu):
// the same target, so its warning about "overriding the module target triple"
// says nothing.
static const char *const kNoTripleWarning = "-Wno-override-module";

// Assembles+links (or archives) 'llPaths' (one .ll per compiled input —
// almost always a single entry, but multiple with --emit-bin over several
// input files: each compiles to its own temp .ll in parallel, then all of
// them link into ONE combined binary here, same as 'clang a.o b.o -o prog'
// linking several object files) into 'outputPath'. Returns true on success.
// Consults LinkLibs/LinkLibDirs/Shared/StaticLib/LtoMode/TargetTriple — see
// their cl::opt declarations above for what each means.
static bool linkBinary(const std::vector<std::string> &llPaths, const std::string &outputPath,
                        llvm::OptimizationLevel optLevel, bool verbose) {
    std::string optFlag = std::string("-O") + optLevelName(optLevel);

    std::string ltoFlag;
    if (LtoMode.getNumOccurrences() > 0) {
        std::string mode = LtoMode.getValue();
        if (mode.empty() || mode == "thin") ltoFlag = "-flto=thin";
        else if (mode == "full") ltoFlag = "-flto";
        else {
            fprintf(stderr, "error: invalid --lto mode '%s' (expected 'thin' or 'full')\n",
                    mode.c_str());
            return false;
        }
    }

    if (StaticLib) {
        // A static library is just an archive — 'ar' does the packaging, no
        // linker/-l/-L/LTO involved (those are link-time concepts; a .a is
        // just object files bundled together for a *later* link to consume).
        // Each .ll compiles to its own .o first, then all of them go into
        // one archive.
        std::string clang = findTool("SAFEC_CLANG", "clang");
        std::vector<std::string> objPaths;
        for (auto &llPath : llPaths) {
            llvm::SmallString<256> objPath(llPath);
            llvm::sys::path::replace_extension(objPath, "o");
            std::vector<std::string> compileArgs = { clang, "-c", llPath, "-o", std::string(objPath), kNoTripleWarning };
            if (!TargetTriple.getValue().empty())
                compileArgs.push_back("--target=" + TargetTriple.getValue());
            for (auto &f : gTargetClangFlags) compileArgs.push_back(f);
            compileArgs.push_back(optFlag);
            if (runTool(clang, compileArgs, verbose) != 0) return false;
            objPaths.push_back(std::string(objPath));
        }

        std::string ar = findTool("SAFEC_AR", "ar");
        std::vector<std::string> arArgs = { ar, "rcs", outputPath };
        for (auto &o : objPaths) arArgs.push_back(o);
        return runTool(ar, arArgs, verbose) == 0;
    }

    std::string clang = findTool("SAFEC_CLANG", "clang");
    std::vector<std::string> args = { clang };
    for (auto &llPath : llPaths) args.push_back(llPath);
    args.push_back("-o"); args.push_back(outputPath); args.push_back(optFlag);
    args.push_back(kNoTripleWarning);
    if (!TargetTriple.getValue().empty())
        args.push_back("--target=" + TargetTriple.getValue());
    for (auto &f : gTargetClangFlags) args.push_back(f);
    // WebAssembly: no libc/crt to link, the module is a library the host
    // instantiates (no _start), its exports are the functions marked
    // __attribute__((export_name)), and unresolved externs become imports
    // ("env" unless import_module says otherwise; see std/wasm/dom.h).
    if (llvm::Triple(TargetTriple.getValue()).isWasm()) {
        for (const char *f : {"-nostdlib", "-Wl,--no-entry", "-Wl,--allow-undefined"})
            args.push_back(f);
    }
    if (!ltoFlag.empty()) args.push_back(ltoFlag);
    if (Shared) args.push_back("-shared");
    for (auto &dir : LinkLibDirs) args.push_back("-L" + dir);
    for (auto &lib : LinkLibs)    args.push_back("-l" + lib);
    return runTool(clang, args, verbose) == 0;
}

// ── Read file ─────────────────────────────────────────────────────────────────
static std::string readFile(const std::string &path) {
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "error: cannot open file '%s'\n", path.c_str());
        exit(1);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// ── AST dump (simple text representation) ────────────────────────────────────
static void dumpDecl(safec::Decl &d, int indent = 0) {
    std::string pad(indent * 2, ' ');
    switch (d.kind) {
    case safec::DeclKind::Function: {
        auto &fn = static_cast<safec::FunctionDecl &>(d);
        fprintf(stdout, "%s%s%sFunction '%s' -> %s%s\n",
                pad.c_str(),
                fn.isConsteval ? "consteval " : (fn.isConst ? "const " : ""),
                fn.isExtern    ? "extern " : "",
                fn.name.c_str(),
                fn.returnType ? fn.returnType->str().c_str() : "?",
                fn.body ? " {...}" : " (decl)");
        break;
    }
    case safec::DeclKind::Struct: {
        auto &sd = static_cast<safec::StructDecl &>(d);
        fprintf(stdout, "%s%s '%s' {\n",
                pad.c_str(), sd.isUnion ? "Union" : "Struct", sd.name.c_str());
        for (auto &f : sd.fields)
            fprintf(stdout, "%s  %s: %s\n",
                    pad.c_str(), f.name.c_str(),
                    f.type ? f.type->str().c_str() : "?");
        fprintf(stdout, "%s}\n", pad.c_str());
        break;
    }
    case safec::DeclKind::Enum: {
        auto &ed = static_cast<safec::EnumDecl &>(d);
        fprintf(stdout, "%sEnum '%s'\n", pad.c_str(), ed.name.c_str());
        break;
    }
    case safec::DeclKind::Region: {
        auto &rd = static_cast<safec::RegionDecl &>(d);
        fprintf(stdout, "%sRegion '%s' { capacity: %lld }\n",
                pad.c_str(), rd.name.c_str(), (long long)rd.capacity);
        break;
    }
    case safec::DeclKind::GlobalVar: {
        auto &gv = static_cast<safec::GlobalVarDecl &>(d);
        fprintf(stdout, "%s%sGlobal '%s': %s\n",
                pad.c_str(), gv.isConst ? "const " : "",
                gv.name.c_str(),
                gv.type ? gv.type->str().c_str() : "?");
        break;
    }
    case safec::DeclKind::StaticAssert: {
        fprintf(stdout, "%sstatic_assert(...)\n", pad.c_str());
        break;
    }
    default:
        fprintf(stdout, "%s<decl kind=%d>\n", pad.c_str(), (int)d.kind);
    }
}

// ── Per-file compilation ─────────────────────────────────────────────────────
// Compiles exactly one .sc file end to end (preprocess through emit).
// Every piece of state that matters (LLVMContext, DiagEngine, the AST) is a
// local variable here — nothing this function touches is shared with any
// other call to it, which is what makes it safe to call concurrently from
// multiple threads, one per input file (see runParallel below). The one
// piece of *implicit* shared state that used to violate that — Sema.cpp's
// per-region synthesized-function vectors — is now thread_local for exactly
// this reason.
//
// 'outputPath' is used directly as this file's final output when EmitBin is
// off. When EmitBin is on, 'outputPath' is ignored and this function writes
// a temporary .ll file instead, returned via 'tempLLOut' — the actual
// clang link step is the caller's job, once every file in the batch has
// compiled, so N input files can link into ONE combined binary instead of
// each becoming its own (mirrors 'clang a.o b.o -o prog' linking several
// object files together).
static int compileOneFile(const std::string &inputPath, const std::string &outputPath,
                           const char *argv0, std::string &tempLLOut) {
    // ── 1. Read source ─────────────────────────────────────────────────────────
    std::string src   = readFile(inputPath);
    const char *fname = inputPath.c_str();

    safec::DiagEngine diag(fname);

    // ── 2. Preprocess ─────────────────────────────────────────────────────────
    if (Verbose) fprintf(stderr, "[safec] Preprocessing %s ...\n", fname);

    safec::PreprocOptions ppOpts;
    ppOpts.compatMode     = CompatPreprocessor;
    ppOpts.importCHeaders = !NoImportCHeaders;
    ppOpts.freestanding   = Freestanding;
    if (Freestanding) {
        ppOpts.importCHeaders = false;
        ppOpts.cmdlineDefs["__SAFEC_FREESTANDING__"] = "1";
    }
    // Standard platform-detection macros (same names a real C compiler
    // predefines), so std/ code can branch on '#ifdef __APPLE__' /
    // '#elif defined(__linux__)' / '#elif defined(_WIN32)' instead of
    // hardcoding one platform's libc internals (see std/mem.sc's
    // stderr-symbol split — __stderrp is macOS/BSD-only, glibc and UCRT
    // each need something else). Derived from --target's triple when a
    // cross-target was given, otherwise from the host platform this safec
    // binary itself was built for.
    {
        std::string triple = TargetTriple.getValue();
        if (triple.empty()) {
#if defined(__APPLE__)
            triple = "apple";
#elif defined(_WIN32)
            triple = "windows";
#elif defined(__linux__)
            triple = "linux";
#endif
        }
        if (triple.find("apple") != std::string::npos ||
            triple.find("darwin") != std::string::npos) {
            ppOpts.cmdlineDefs["__APPLE__"] = "1";
        } else if (triple.find("windows") != std::string::npos ||
                   triple.find("win32") != std::string::npos) {
            ppOpts.cmdlineDefs["_WIN32"] = "1";
        } else if (triple.find("linux") != std::string::npos) {
            ppOpts.cmdlineDefs["__linux__"] = "1";
        }
    }
    // Pointer width of the target, so headers can define the C ABI's
    // pointer-width types (size_t, uintptr_t, ...) correctly on 32-bit
    // targets — SafeC's own 'long' stays 64-bit everywhere.
    {
        std::string triple = TargetTriple.getValue().empty()
            ? llvm::sys::getDefaultTargetTriple() : TargetTriple.getValue();
        llvm::Triple t(triple);
        ppOpts.cmdlineDefs["__SIZEOF_POINTER__"] = t.isArch16Bit() ? "2" : t.isArch32Bit() ? "4" : "8";
        // Architecture macros, matching clang's, so std/ can pick per-ISA
        // inline asm (barriers, cycle counters, trap-vector setup, ...).
        if (t.getArch() == llvm::Triple::x86_64) {
            ppOpts.cmdlineDefs["__x86_64__"] = "1";
            ppOpts.cmdlineDefs["__amd64__"]  = "1";
        } else if (t.getArch() == llvm::Triple::x86) {
            ppOpts.cmdlineDefs["__i386__"] = "1";
        } else if (t.isAArch64()) {
            ppOpts.cmdlineDefs["__aarch64__"] = "1";
        } else if (t.isRISCV()) {
            ppOpts.cmdlineDefs["__riscv"]      = "1";
            ppOpts.cmdlineDefs["__riscv_xlen"] = t.isRISCV64() ? "64" : "32";
        } else if (t.isWasm()) {
            ppOpts.cmdlineDefs["__wasm__"] = "1";
            ppOpts.cmdlineDefs[t.isArch64Bit() ? "__wasm64__" : "__wasm32__"] = "1";
        }
        // 32-bit ARM architecture macros, matching clang's ARMTargetInfo,
        // so std/ can select Cortex-M / ARMv7-A code paths (e.g. the VTOR
        // write in std/interrupt/vector_table.sc).
        if (t.isARM() || t.isThumb()) {
            llvm::StringRef archName = t.getArchName();
            llvm::ARM::ArchKind kind = llvm::ARM::parseArch(archName);
            unsigned version = llvm::ARM::parseArchVersion(archName);
            ppOpts.cmdlineDefs["__arm__"] = "1";
            if (version) ppOpts.cmdlineDefs["__ARM_ARCH"] = std::to_string(version);
            // LLVM's CPU attr is "7E-M" / "8.1-A"; clang's macro spells it
            // "7EM" / "8_1A", with the v8-M profiles named explicitly.
            std::string attr;
            switch (kind) {
            case llvm::ARM::ArchKind::ARMV8MBaseline:   attr = "8M_BASE"; break;
            case llvm::ARM::ArchKind::ARMV8MMainline:   attr = "8M_MAIN"; break;
            case llvm::ARM::ArchKind::ARMV8_1MMainline: attr = "8_1M_MAIN"; break;
            default:
                for (char c : llvm::ARM::getCPUAttr(kind))
                    if (c != '-') attr += c == '.' ? '_' : c;
                break;
            }
            if (kind != llvm::ARM::ArchKind::INVALID && !attr.empty())
                ppOpts.cmdlineDefs["__ARM_ARCH_" + attr + "__"] = "1";
            switch (llvm::ARM::parseArchProfile(archName)) {
            case llvm::ARM::ProfileKind::A: ppOpts.cmdlineDefs["__ARM_ARCH_PROFILE"] = "'A'"; break;
            case llvm::ARM::ProfileKind::R: ppOpts.cmdlineDefs["__ARM_ARCH_PROFILE"] = "'R'"; break;
            case llvm::ARM::ProfileKind::M: ppOpts.cmdlineDefs["__ARM_ARCH_PROFILE"] = "'M'"; break;
            default: break;
            }
            if (t.isThumb()) {
                ppOpts.cmdlineDefs["__thumb__"] = "1";
                if (version >= 7 || kind == llvm::ARM::ArchKind::ARMV6T2)
                    ppOpts.cmdlineDefs["__thumb2__"] = "1";
            }
        }
    }
    // SIMD ISA macros, matching clang's (__SSE4_1__, __AVX2__, __AVX512F__,
    // __ARM_NEON, __ARM_FEATURE_SVE, __ARM_FEATURE_MVE, __ARM_FEATURE_DSP,
    // ...), from what the target CPU and --target-features guarantee, so std
    // can pick the widest kernels at compile time when the build allows it
    // and dispatch at run time otherwise (std/simd/cpu.h).
    {
        std::string triple = TargetTriple.getValue().empty()
            ? llvm::sys::getDefaultTargetTriple() : TargetTriple.getValue();
        std::string err;
        llvm::Triple t(triple);
        const llvm::Target *tgt = llvm::TargetRegistry::lookupTarget(t, err);
        if (tgt) {
            std::string cpu = TargetCpu.getValue();
            if (cpu.empty()) cpu = t.getArch() == llvm::Triple::x86_64 ? "x86-64" : "generic";
            // LLVM 22 takes the Triple; LLVM 21 its string form.
#if LLVM_VERSION_MAJOR >= 22
            std::unique_ptr<llvm::MCSubtargetInfo> sti(
                tgt->createMCSubtargetInfo(t, cpu, TargetFeatures.getValue()));
#else
            std::unique_ptr<llvm::MCSubtargetInfo> sti(
                tgt->createMCSubtargetInfo(triple, cpu, TargetFeatures.getValue()));
#endif
            auto has = [&](const char *f) { return sti && sti->checkFeatures(std::string("+") + f); };
            auto def = [&](const char *m, const char *v = "1") { ppOpts.cmdlineDefs[m] = v; };
            if (t.isX86()) {
                if (has("sse2"))    def("__SSE2__");
                if (has("sse3"))    def("__SSE3__");
                if (has("ssse3"))   def("__SSSE3__");
                if (has("sse4.1"))  def("__SSE4_1__");
                if (has("sse4.2"))  def("__SSE4_2__");
                if (has("avx"))     def("__AVX__");
                if (has("avx2"))    def("__AVX2__");
                if (has("fma"))     def("__FMA__");
                if (has("f16c"))    def("__F16C__");
                if (has("avx512f")) def("__AVX512F__");
                if (has("avx512bw")) def("__AVX512BW__");
                if (has("avx512dq")) def("__AVX512DQ__");
                if (has("avx512vl")) def("__AVX512VL__");
            } else if (t.isAArch64()) {
                if (has("neon")) { def("__ARM_NEON"); def("__ARM_NEON__"); }
                if (has("sve"))  def("__ARM_FEATURE_SVE");
                if (has("sve2")) def("__ARM_FEATURE_SVE2");
                if (has("fullfp16")) def("__ARM_FEATURE_FP16_VECTOR_ARITHMETIC");
            } else if (t.isARM() || t.isThumb()) {
                if (has("neon")) { def("__ARM_NEON"); def("__ARM_NEON__"); }
                if (has("dsp"))  def("__ARM_FEATURE_DSP");
                if (has("mve.fp")) def("__ARM_FEATURE_MVE", "3");      // Helium, integer + float
                else if (has("mve")) def("__ARM_FEATURE_MVE", "1");    // Helium, integer
            } else if (t.isWasm()) {
                if (has("simd128")) def("__wasm_simd128__");
            }
        }
    }
    // Lets headers offer C-style function-like macros only to translation
    // units that can parse them, instead of being unusable in safe mode.
    if (CompatPreprocessor) ppOpts.cmdlineDefs["__SAFEC_COMPAT_PREPROCESSOR__"] = "1";
    for (auto &d : IncludePaths) ppOpts.includePaths.push_back(d);
    for (auto &d : CmdlineDefs) {
        auto eq = d.find('=');
        if (eq == std::string::npos) {
            ppOpts.cmdlineDefs[d] = "1";
        } else {
            ppOpts.cmdlineDefs[d.substr(0, eq)] = d.substr(eq + 1);
        }
    }

    safec::Preprocessor preproc(src, fname, diag, ppOpts);
    std::string ppSrc = preproc.process();

    if (diag.hasErrors()) {
        fprintf(stderr, "Preprocessor failed with %d error(s)\n", diag.errorCount());
        return 1;
    }
    if (Verbose) fprintf(stderr, "[safec] Preprocessing done (%zu macros defined)\n",
                         preproc.macros().size());

    if (DumpPP) {
        fprintf(stdout, "%s", ppSrc.c_str());
        return 0;
    }

    // Diagnostics printed from here on (lexer, parser, sema, codegen) are
    // not reproduced by a cache hit, which skips those stages: the cache
    // keeps them in a '.diag' file beside the bitcode and prints them again.
    const size_t diagTranscriptMark = diag.transcript().size();

    // ── 2b. Incremental cache check ───────────────────────────────────────────
    // Skipped entirely for --dump-ast: that mode inspects the parse tree
    // itself, which the cache (populated from --emit-llvm/object-file runs)
    // has no representation of — honoring a cache hit here silently printed
    // disassembled bitcode from a previous invocation instead of an AST dump.
    // Also skipped for --emit-bin: the cache-hit path below only knows how
    // to replay a cached module as IR text or bitcode, not run it through
    // the link driver, so honoring a hit here would silently skip linking
    // and leave outputPath as raw bitcode instead of a real binary/library.
    if (!NoIncremental && !DumpAST && !Lint && !EmitBin && !EmitDocJson) {
        uint64_t hash = fnv1a64(ppSrc + "|" + compilerIdentity(argv0) + "|" + cacheKeyFlags());
        char hexBuf[17];
        snprintf(hexBuf, sizeof(hexBuf), "%016llx", (unsigned long long)hash);
        llvm::SmallString<256> cachePath(CacheDir.getValue());
        llvm::sys::path::append(cachePath,
            std::string(hexBuf) + "_" +
            llvm::sys::path::filename(inputPath).str() + ".bc");

        auto mbOrErr = llvm::MemoryBuffer::getFile(cachePath);
        // A cached module without its '.diag' (written by an older safec)
        // can't reproduce the warnings: treat it as a miss.
        auto diagOrErr = llvm::MemoryBuffer::getFile((cachePath + ".diag").str());
        if (mbOrErr && diagOrErr) {
            if (Verbose)
                fprintf(stderr, "[safec] Cache hit: %s\n", cachePath.c_str());
            llvm::LLVMContext ctx2;
            auto modOrErr = llvm::parseBitcodeFile(**mbOrErr, ctx2);
            if (modOrErr) {
                auto &cachedMod = *modOrErr;
                llvm::StringRef cachedDiags = (*diagOrErr)->getBuffer();
                if (!cachedDiags.empty())
                    fwrite(cachedDiags.data(), 1, cachedDiags.size(), stderr);
                if (outputPath == "-") {
                    cachedMod->print(llvm::outs(), nullptr);
                } else if (EmitLLVM) {
                    std::error_code EC2;
                    llvm::raw_fd_ostream out(outputPath, EC2,
                                            llvm::sys::fs::OF_Text);
                    cachedMod->print(out, nullptr);
                } else {
                    std::error_code EC2;
                    std::string outPath = (outputPath == "-") ? "out.bc" : outputPath;
                    llvm::raw_fd_ostream out(outPath, EC2,
                                            llvm::sys::fs::OF_None);
                    llvm::WriteBitcodeToFile(*cachedMod, out);
                }
                return 0;
            } else {
                llvm::consumeError(modOrErr.takeError());
                // Fall through to full compile
            }
        }
    }

    // ── 3. Lex ────────────────────────────────────────────────────────────────
    if (Verbose) fprintf(stderr, "[safec] Lexing ...\n");
    safec::Lexer lexer(ppSrc, fname, diag);
    auto tokens = lexer.lexAll();
    if (diag.hasErrors()) {
        fprintf(stderr, "Lexer failed with %d error(s)\n", diag.errorCount());
        return 1;
    }
    if (Verbose) fprintf(stderr, "[safec] Lexed %zu tokens\n", tokens.size());

    // ── 4. Parse ──────────────────────────────────────────────────────────────
    safec::Parser parser(std::move(tokens), diag);
    auto tu = parser.parseTranslationUnit();
    if (!tu) {
        fprintf(stderr, "Parse failed\n"); return 1;
    }
    tu->filename = fname;

    if (diag.hasErrors()) {
        fprintf(stderr, "Parser failed with %d error(s)\n", diag.errorCount());
        return 1;
    }
    if (Verbose) fprintf(stderr, "[safec] Parsed %zu top-level declarations\n",
                         tu->decls.size());

    // ── 5a. Doc JSON: declarations only ───────────────────────────────────────
    if (EmitDocJson) {
        gDocCollector->add(*tu, preproc.macros(), inputPath);
        return 0;
    }

    // ── 5. AST dump ───────────────────────────────────────────────────────────
    if (DumpAST) {
        fprintf(stdout, "=== AST: %s ===\n", fname);
        for (auto &d : tu->decls) dumpDecl(*d);
        return 0;
    }

    // ── 5b. Resolve deferred array-size expressions ──────────────────────────
    // Array sizes that weren't plain literals (named constants, consteval
    // function calls like 'square(3)') were left unresolved by the parser —
    // fold them now, before Sema, since Sema/CodeGen assume ArrayType::size
    // is already known.
    {
        safec::ConstEvalEngine arraySizeCE(*tu, diag);
        bool ok = arraySizeCE.resolveArraySizes();
        if (!ok || diag.hasErrors()) {
            fprintf(stderr, "Array-size resolution failed with %d error(s)\n",
                    diag.errorCount());
            return 1;
        }
    }

    // ── 6. Semantic analysis ──────────────────────────────────────────────────
    if (!NoSema) {
        if (Verbose) fprintf(stderr, "[safec] Running semantic analysis ...\n");
        safec::Sema sema(*tu, diag);
        if (Freestanding) sema.setFreestanding(true);
        for (auto &n : Provides) sema.addProvidedFunction(n);
        {
            llvm::Triple t(TargetTriple.getValue().empty()
                ? llvm::sys::getDefaultTargetTriple() : TargetTriple.getValue());
            sema.setPointerBits(t.isArch16Bit() ? 16u : t.isArch32Bit() ? 32u : 64u);
        }
        sema.setLint(Lint);
        bool ok = sema.run();
        if (ok && Lint) sema.reportUnusedLocals();
        if (!ok || diag.hasErrors()) {
            fprintf(stderr, "Semantic analysis failed with %d error(s)\n",
                    diag.errorCount());
            return 1;
        }
        if (Verbose) fprintf(stderr, "[safec] Semantic analysis passed\n");
    }

    // ── 7. Const-eval pass ────────────────────────────────────────────────────
    if (!NoConstEval && !NoSema) {
        if (Verbose) fprintf(stderr, "[safec] Running const-eval pass ...\n");
        safec::ConstEvalEngine ce(*tu, diag);
        bool ok = ce.run();
        if (!ok || diag.hasErrors()) {
            fprintf(stderr, "Const-eval pass failed with %d error(s)\n",
                    diag.errorCount());
            return 1;
        }
        if (Verbose) fprintf(stderr, "[safec] Const-eval pass passed\n");
    }

    if (Lint) return 0;

    // ── 8. Code generation ────────────────────────────────────────────────────
    // A fresh LLVMContext per call — LLVMContext is explicitly not safe to
    // share across threads, so this being a local variable (not, say, a
    // global reused across calls) is what makes concurrent compileOneFile
    // calls for different files safe with respect to LLVM's own state.
    llvm::LLVMContext ctx;
    safec::DebugLevel dbgLevel = safec::DebugLevel::None;
    if (DebugInfoLevel == "lines") dbgLevel = safec::DebugLevel::Lines;
    else if (DebugInfoLevel == "full") dbgLevel = safec::DebugLevel::Full;

    safec::CodeGen cg(ctx, inputPath, diag, dbgLevel, TargetTriple,
                      TargetCpu, TargetFeatures, TargetAbi);
    if (Freestanding) cg.setFreestanding(true);
    if (NoStrictAliasing) cg.setStrictAliasing(false);
    auto mod = cg.generate(*tu);

    if (diag.hasErrors()) {
        fprintf(stderr, "Code generation failed with %d error(s)\n",
                diag.errorCount());
        return 1;
    }

    // ── 8a. Optimize ──────────────────────────────────────────────────────────
    // Runs before the cache write below so cached bitcode already reflects
    // the requested -O level (cacheKeyFlags() folds 'opt=' into the cache
    // key, so a different -O next run is a cache miss rather than silently
    // reusing this level's output).
    llvm::OptimizationLevel optLevel = resolveOptLevel();
    if (optLevel != llvm::OptimizationLevel::O0) {
        if (Verbose) fprintf(stderr, "[safec] Running optimization pipeline (-O%s) ...\n",
                             optLevelName(optLevel));
        optimizeModule(*mod, cg.getTargetMachine(), optLevel);
    }

    // ── 8b. Write to incremental cache ───────────────────────────────────────
    // create_directories on a path multiple threads might hit concurrently
    // (they all share the same CacheDir) is safe: LLVM's implementation
    // treats "already exists" as success, not an error, matching POSIX
    // mkdir -p semantics.
    if (!NoIncremental) {
        llvm::sys::fs::create_directories(CacheDir.getValue());
        uint64_t hash = fnv1a64(ppSrc + "|" + compilerIdentity(argv0) + "|" + cacheKeyFlags());
        char hexBuf[17];
        snprintf(hexBuf, sizeof(hexBuf), "%016llx", (unsigned long long)hash);
        llvm::SmallString<256> cachePath(CacheDir.getValue());
        llvm::sys::path::append(cachePath,
            std::string(hexBuf) + "_" +
            llvm::sys::path::filename(inputPath).str() + ".bc");
        // The '.diag' goes first: a hit needs both files, so a write
        // interrupted between the two leaves a miss, never a hit that drops
        // the warnings.
        std::error_code EC;
        {
            llvm::raw_fd_ostream diagOut((cachePath + ".diag").str(), EC, llvm::sys::fs::OF_Text);
            if (!EC) diagOut << llvm::StringRef(diag.transcript()).substr(diagTranscriptMark);
        }
        if (!EC) {
            llvm::raw_fd_ostream cacheOut(cachePath, EC, llvm::sys::fs::OF_None);
            if (!EC) llvm::WriteBitcodeToFile(*mod, cacheOut);
        }
        if (Verbose) fprintf(stderr, "[safec] Cache written: %s\n", cachePath.c_str());
    }

    // ── 9. Output ─────────────────────────────────────────────────────────────
    if (EmitBin) {
        llvm::SmallString<256> tmpLL;
        std::error_code tmpEC = llvm::sys::fs::createTemporaryFile("safec", "ll", tmpLL);
        if (tmpEC) {
            fprintf(stderr, "error: cannot create temporary file: %s\n",
                    tmpEC.message().c_str());
            return 1;
        }
        {
            std::error_code EC;
            llvm::raw_fd_ostream out(tmpLL, EC, llvm::sys::fs::OF_Text);
            if (EC) {
                fprintf(stderr, "error: cannot write temporary IR file '%s': %s\n",
                        tmpLL.c_str(), EC.message().c_str());
                return 1;
            }
            mod->print(out, nullptr);
        }
        tempLLOut = std::string(tmpLL);
        if (Verbose) fprintf(stderr, "[safec] Compiled %s -> %s\n", fname, tempLLOut.c_str());
        return 0;
    }

    if (outputPath == "-") {
        mod->print(llvm::outs(), nullptr);
    } else if (EmitLLVM) {
        std::error_code EC;
        llvm::raw_fd_ostream out(outputPath, EC, llvm::sys::fs::OF_Text);
        if (EC) {
            fprintf(stderr, "error: cannot open output file '%s': %s\n",
                    outputPath.c_str(), EC.message().c_str());
            return 1;
        }
        mod->print(out, nullptr);
    } else {
        std::error_code EC;
        std::string outPath = (outputPath == "-") ? "out.bc" : outputPath;
        llvm::raw_fd_ostream out(outPath, EC, llvm::sys::fs::OF_None);
        if (EC) {
            fprintf(stderr, "error: cannot open output file '%s': %s\n",
                    outPath.c_str(), EC.message().c_str());
            return 1;
        }
        llvm::WriteBitcodeToFile(*mod, out);
        if (Verbose) fprintf(stderr, "[safec] Wrote bitcode to %s\n", outPath.c_str());
    }

    return 0;
}

// ── Main ──────────────────────────────────────────────────────────────────────
int main(int argc, char **argv) {
    TargetAbi.resolve();
    llvm::InitLLVM X(argc, argv);

    // --version is handled by scanning argv directly, before
    // ParseCommandLineOptions: InputFiles is cl::OneOrMore, so the normal
    // parse path exits with a "missing input file" error before ShowVersion
    // could ever be checked if no .sc file was also given (the common case:
    // 'safec --version' alone).
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--version") == 0) {
            fprintf(stdout, "safec %s\n", SAFEC_VERSION);
            return 0;
        }
    }
    // '--print-target-clang-flags [--target=<alias|triple>]': print, one per
    // line, the clang flags that compile/link this target's emitted IR
    // (also needs no input file, so it's scanned before option parsing).
    // '--list-targets' prints the bare-metal aliases.
    for (int i = 1; i < argc; ++i) {
        // '--print-clang': the clang safec hands its IR to (see findTool), so
        // safeguard compiles safec's output with the same one.
        if (std::strcmp(argv[i], "--print-clang") == 0) {
            fprintf(stdout, "%s\n", findTool("SAFEC_CLANG", "clang").c_str());
            return 0;
        }
        if (std::strcmp(argv[i], "--list-targets") == 0) {
            for (auto &t : bareMetalTargets())
                fprintf(stdout, "%-8s %s%s%s\n", t.alias, t.triple,
                        *t.abi ? "  abi=" : "", t.abi);
            return 0;
        }
        if (std::strcmp(argv[i], "--print-target-clang-flags") == 0) {
            std::string tgt;
            for (int j = 1; j < argc; ++j) {
                if (std::strncmp(argv[j], "--target=", 9) == 0) tgt = argv[j] + 9;
                else if (std::strcmp(argv[j], "--target") == 0 && j + 1 < argc) tgt = argv[j + 1];
            }
            if (tgt.empty()) return 0;
            const BareMetalTarget *bm = findBareMetalTarget(tgt);
            fprintf(stdout, "--target=%s\n", bm ? bm->triple : tgt.c_str());
            if (bm) for (auto &f : bm->clangFlags) fprintf(stdout, "%s\n", f.c_str());
            return 0;
        }
    }

    // All targets, not just native: --target lets a single safec binary
    // cross-generate for any ISA this LLVM was built with (this build has
    // X86, AArch64, RISCV, WebAssembly and SPIRV, among others — see
    // `llvm-config --targets-built`), which std::simd needs since its
    // whole point is genuinely different per-ISA vector codegen, not just
    // whatever the host happens to be. Called once, here, before any worker
    // thread exists — LLVM's target-registry init is meant to run once
    // up front like this, not per-thread.
    llvm::InitializeAllTargets();
    llvm::InitializeAllTargetMCs();
    llvm::InitializeAllAsmPrinters();
    llvm::InitializeAllAsmParsers();

    llvm::cl::ParseCommandLineOptions(argc, argv, "SafeC compiler\n");

    if (const BareMetalTarget *bm = findBareMetalTarget(TargetTriple.getValue())) {
        TargetTriple = std::string(bm->triple);
        if (TargetCpu.getValue().empty()) TargetCpu = std::string(bm->cpu);
        if (TargetFeatures.getValue().empty()) TargetFeatures = std::string(bm->features);
        if (TargetAbi.getValue().empty()) TargetAbi = std::string(bm->abi);
        gTargetClangFlags = bm->clangFlags;
        Freestanding = true;   // bare metal: no hosted runtime
    }
    // --target-cpu=native: the build machine's CPU and every feature it has
    // (like clang's -march=native), so std's SIMD kernels are chosen at
    // compile time for that machine.
    if (TargetCpu.getValue() == "native") {
        TargetCpu = std::string(llvm::sys::getHostCPUName());
        std::string feats = TargetFeatures.getValue();
        for (auto &kv : llvm::sys::getHostCPUFeatures())
            feats += (feats.empty() ? "" : ",") + std::string(kv.second ? "+" : "-") + kv.first().str();
        TargetFeatures = feats;
    }

    if (!EmitBin) {
        if (!LinkLibs.empty() || !LinkLibDirs.empty() || Shared || StaticLib ||
            LtoMode.getNumOccurrences() > 0) {
            fprintf(stderr, "warning: -l/-L/--shared/--static-lib/--lto have no "
                            "effect without --emit-bin\n");
        }
    } else if (OutputFile == "-") {
        fprintf(stderr, "error: --emit-bin requires an explicit -o <path> "
                        "(stdout is not a valid binary output)\n");
        return 1;
    }

    // ── --clear-cache early exit ───────────────────────────────────────────────
    if (ClearCache) {
        std::error_code EC;
        llvm::sys::fs::directory_iterator it(CacheDir, EC), end;
        for (; !EC && it != end; it.increment(EC)) {
            llvm::StringRef p = it->path();
            if (p.ends_with(".bc") || p.ends_with(".bc.diag"))
                llvm::sys::fs::remove(p);
        }
        if (Verbose) fprintf(stderr, "[safec] Cache cleared: %s\n", CacheDir.c_str());
        return 0;
    }

    // ── --emit-doc-json: every input in turn, one JSON document ──────────────
    if (EmitDocJson) {
        safec::DocOptions dopts;
        for (auto &r : DocRoots) dopts.roots.push_back(r);
        for (auto &e : DocExterns) {
            auto eq = e.find('=');
            if (eq == std::string::npos || eq == 0) {
                fprintf(stderr, "error: --doc-extern expects <name>=<dir>, got '%s'\n", e.c_str());
                return 1;
            }
            dopts.externs.push_back({e.substr(0, eq), e.substr(eq + 1)});
        }
        dopts.includePrivate = DocPrivate;
        safec::DocCollector collector(dopts);
        gDocCollector = &collector;
        int failed = 0;
        for (auto &in : InputFiles) {
            std::string unused;
            if (compileOneFile(in, "-", argv[0], unused) != 0) {
                fprintf(stderr, "warning: %s: not documented (it does not parse)\n", in.c_str());
                ++failed;
            }
        }
        gDocCollector = nullptr;
        if (failed == (int)InputFiles.size()) {
            fprintf(stderr, "error: no input parsed\n");
            return 1;
        }
        std::string json = collector.json();
        if (OutputFile == "-") {
            llvm::outs() << json;
        } else {
            std::error_code EC;
            llvm::raw_fd_ostream out(OutputFile.getValue(), EC, llvm::sys::fs::OF_Text);
            if (EC) {
                fprintf(stderr, "error: cannot open output file '%s': %s\n",
                        OutputFile.c_str(), EC.message().c_str());
                return 1;
            }
            out << json;
        }
        if (failed) fprintf(stderr, "warning: %d of %zu input(s) did not parse\n", failed, InputFiles.size());
        return 0;
    }

    // ── Single input file: identical to every prior safec release ────────────
    // No thread spun up, no per-file output-path derivation — outputPath is
    // used exactly as given, exactly like before InputFiles became a list.
    if (InputFiles.size() == 1) {
        std::string tempLL;
        int rc = compileOneFile(InputFiles[0], OutputFile.getValue(), argv[0], tempLL);
        if (rc != 0) return rc;
        if (EmitBin) {
            llvm::OptimizationLevel optLevel = resolveOptLevel();
            bool ok = linkBinary({tempLL}, OutputFile.getValue(), optLevel, Verbose);
            llvm::sys::fs::remove(tempLL);
            if (!ok) {
                fprintf(stderr, "error: linking failed for '%s'\n", OutputFile.c_str());
                return 1;
            }
            if (Verbose) fprintf(stderr, "[safec] Wrote %s: %s\n",
                                 StaticLib ? "static library" : Shared ? "shared library" : "binary",
                                 OutputFile.c_str());
        }
        return 0;
    }

    // ── Multiple input files: parallel compile, scheduled over a thread pool ──
    // A single -o path can't correspond to N per-file outputs unless
    // --emit-bin (where linking naturally reduces N inputs to one binary,
    // same as 'clang a.c b.c -o prog') — everything else writes each file's
    // output next to that file, so require -o to have been left untouched.
    if (!EmitBin && OutputFile.getNumOccurrences() > 0) {
        fprintf(stderr, "error: -o <path> is a single output path and can't be used with "
                        "multiple input files unless --emit-bin (which links them into one "
                        "combined binary); omit -o to write each file's output next to its "
                        "input\n");
        return 1;
    }

    std::vector<std::string> perFileOutputs(InputFiles.size());
    if (!EmitBin) {
        for (size_t i = 0; i < InputFiles.size(); ++i) {
            llvm::SmallString<256> out(llvm::sys::path::parent_path(InputFiles[i]));
            llvm::SmallString<64> base(llvm::sys::path::filename(InputFiles[i]));
            llvm::sys::path::replace_extension(base, EmitLLVM ? "ll" : "bc");
            llvm::sys::path::append(out, base);
            perFileOutputs[i] = std::string(out);
        }
    }

    unsigned jobs = Jobs;
    if (jobs == 0) jobs = std::max(1u, std::thread::hardware_concurrency());
    jobs = static_cast<unsigned>(std::min<size_t>(jobs, InputFiles.size()));
    if (Verbose) fprintf(stderr, "[safec] Compiling %zu files with %u parallel job(s)\n",
                         InputFiles.size(), jobs);

    // Each worker claims the next unclaimed index and runs compileOneFile
    // for it start to finish on its own thread; every output vector below
    // is pre-sized before any thread starts and each index is written by
    // exactly one thread, so no element is ever touched concurrently even
    // though the vectors themselves are shared.
    std::atomic<size_t> nextIndex{0};
    std::atomic<int>    failures{0};
    std::vector<int>         results(InputFiles.size(), 0);
    std::vector<std::string> tempLLs(InputFiles.size());

    auto worker = [&]() {
        for (;;) {
            size_t i = nextIndex.fetch_add(1);
            if (i >= InputFiles.size()) return;
            std::string tempLL;
            int rc = compileOneFile(InputFiles[i], EmitBin ? std::string() : perFileOutputs[i],
                                     argv[0], tempLL);
            results[i] = rc;
            if (rc != 0) failures.fetch_add(1);
            else if (EmitBin) tempLLs[i] = tempLL;
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(jobs);
    for (unsigned t = 0; t < jobs; ++t) pool.emplace_back(worker);
    for (auto &t : pool) t.join();

    if (failures.load() > 0) {
        for (auto &llp : tempLLs) if (!llp.empty()) llvm::sys::fs::remove(llp);
        fprintf(stderr, "error: %d of %zu file(s) failed to compile\n",
                failures.load(), InputFiles.size());
        return 1;
    }

    if (EmitBin) {
        llvm::OptimizationLevel optLevel = resolveOptLevel();
        bool ok = linkBinary(tempLLs, OutputFile.getValue(), optLevel, Verbose);
        for (auto &llp : tempLLs) llvm::sys::fs::remove(llp);
        if (!ok) {
            fprintf(stderr, "error: linking failed for '%s'\n", OutputFile.c_str());
            return 1;
        }
        if (Verbose) fprintf(stderr, "[safec] Wrote %s from %zu input(s): %s\n",
                             StaticLib ? "static library" : Shared ? "shared library" : "binary",
                             InputFiles.size(), OutputFile.c_str());
    }

    return 0;
}
