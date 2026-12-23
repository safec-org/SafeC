#pragma once
#include "safec/AST.h"
#include "safec/Diagnostic.h"
#include <cstdint>

// LLVM headers (C++ API)
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/DIBuilder.h"
#include "llvm/IR/InlineAsm.h"

#include <unordered_map>
#include <unordered_set>
#include <string>
#include <memory>

namespace llvm { class TargetMachine; }

namespace safec {

enum class DebugLevel { None, Lines, Full };

// ── Code generation environment ───────────────────────────────────────────────
// Per-function codegen state
struct FnEnv {
    llvm::Function              *fn        = nullptr;
    FunctionDecl                *fnDecl    = nullptr;
    llvm::BasicBlock            *entry     = nullptr;
    llvm::BasicBlock            *returnBB  = nullptr;
    llvm::AllocaInst            *returnSlot= nullptr; // for non-void returns
    std::unordered_map<std::string, llvm::AllocaInst *> locals;  // name → alloca

    // Labeled loop stack for break/continue
    struct LoopEntry {
        std::string       label;    // empty = unlabeled
        llvm::BasicBlock *breakBB;
        llvm::BasicBlock *continueBB;
        size_t breakJoins;      // scopedJoins' size at each target: a jump
        size_t continueJoins;   // there joins the threads above it
    };
    std::vector<LoopEntry> loopStack;

    void pushLoop(llvm::BasicBlock *brk, llvm::BasicBlock *cont,
                  const std::string &lbl = "") {
        loopStack.push_back({lbl, brk, cont, scopedJoins.size(), scopedJoins.size()});
    }
    // A switch is a target for 'break' only; 'continue' keeps the enclosing one.
    void pushSwitch(llvm::BasicBlock *brk) {
        auto *loop = loopStack.empty() ? nullptr : &loopStack.back();
        loopStack.push_back({"", brk, loop ? loop->continueBB : nullptr, scopedJoins.size(),
                             loop ? loop->continueJoins : 0});
    }
    void popLoop() { if (!loopStack.empty()) loopStack.pop_back(); }

    const LoopEntry *target(const std::string &lbl) const {
        for (auto it = loopStack.rbegin(); it != loopStack.rend(); ++it)
            if (lbl.empty() || it->label == lbl) return &*it;
        return nullptr;
    }

    // Defer tracking — LIFO list of deferred stmts
    std::vector<Stmt *> deferList;
    // The name → storage bindings in effect where each defer was written
    // (parallel to deferList): defers are emitted at function exit, after
    // genCompound has already restored the bindings of blocks they were
    // declared in, so each one is emitted with its own snapshot.
    std::vector<std::unordered_map<std::string, llvm::AllocaInst *>> deferLocals;
    // The spawn_scoped calls of the blocks being emitted, innermost last.
    // Each block joins its own when it ends (see endBlock). 'live' says at
    // run time whether the call has started a thread that nothing joined
    // yet: the call may be in a branch not taken, and join(h) may come first.
    struct ScopedJoin {
        size_t            defers;   // deferList.size() at the call, for emitDefers' order
        llvm::AllocaInst *handle;
        llvm::AllocaInst *live;
    };
    std::vector<ScopedJoin> scopedJoins;
    // The blocks being emitted, outermost first: which one (the statement or
    // switch case), and scopedJoins' size where it starts.
    struct Block { const void *key; size_t joins; };
    std::vector<Block> blocks;
    // Each label's enclosing blocks, and, once it was emitted, what was
    // pending where they start and at the label itself: what a goto there keeps.
    struct LabelInfo {
        std::vector<const void *> blocks;
        std::vector<size_t>       blockJoins;
        size_t                    joins = 0;
        bool                      emitted = false;
    };
    std::unordered_map<std::string, LabelInfo> labelInfo;
    bool                hasError = false; // set by TryExpr on null path

    // Goto/label support: forward-declared basic blocks for labels
    std::unordered_map<std::string, llvm::BasicBlock *> gotoLabels;
};

// ── LLVM Code Generator ───────────────────────────────────────────────────────
class CodeGen {
public:
    // 'targetTriple': empty (default) keeps the previous behavior of no
    // explicit triple/data-layout — clang infers its own host default at
    // link time, same as always. A non-empty triple (e.g.
    // "x86_64-unknown-linux-gnu", "riscv64-unknown-elf") sets
    // Module::setTargetTriple/setDataLayout *before* any codegen runs,
    // since sizeof/alignment/struct-layout decisions during generate()
    // read the data layout live (see e.g. genGlobalVar's getTypeAllocSize
    // calls) — setting it after generate() would be too late for those.
    // Needed for cross-target code (e.g. std::simd, which must lower to
    // genuinely different vector-register widths per ISA) to actually
    // target something other than the host.
    CodeGen(llvm::LLVMContext &ctx, const std::string &moduleName,
            DiagEngine &diag, DebugLevel dbgLevel = DebugLevel::None,
            const std::string &targetTriple = "",
            const std::string &targetCpu = "",
            const std::string &targetFeatures = "",
            const std::string &targetAbi = "");
    // Declared here, defined in CodeGen.cpp: std::unique_ptr<TargetMachine>'s
    // destructor needs TargetMachine's complete definition, which only
    // CodeGen.cpp includes — everywhere else (e.g. main.cpp) only sees the
    // forward declaration above, so an implicitly-generated ~CodeGen() there
    // would fail to compile.
    ~CodeGen();

    void setFreestanding(bool v) { freestanding_ = v; }
    void setStrictAliasing(bool v) { strictAliasing_ = v; }

    // Generate all top-level declarations; returns the Module
    std::unique_ptr<llvm::Module> generate(TranslationUnit &tu);

    // Non-null only when constructed with an explicit targetTriple (see
    // constructor comment). The optimization pipeline in main.cpp uses this
    // (when present) so target-aware analyses (TargetTransformInfo etc.)
    // make correct cost decisions for the requested cross-target triple
    // instead of silently falling back to host-CPU assumptions.
    llvm::TargetMachine *getTargetMachine() const { return targetMachine_.get(); }

private:
    // ── Type lowering ──────────────────────────────────────────────────────────
    // SafeC type → LLVM type
    llvm::Type *lowerType(const TypePtr &ty);
    llvm::Type *lowerPrimType(const PrimType &ty);
    llvm::StructType *lowerStructType(const StructType &ty);
    // References lower to ptr + attributes (no runtime metadata)
    llvm::PointerType *lowerRefType(const ReferenceType &ty);
    // Annotate a call/store with noalias, nonnull, dereferenceable per ref type
    void addRefAttrs(llvm::AttributeList &attrs, unsigned argIdx,
                     const ReferenceType &rt, const TypePtr &base,
                     llvm::LLVMContext &ctx);

    // ── Top-level declarations ─────────────────────────────────────────────────
    void genDecl(Decl &d);
    llvm::Function   *genFunctionProto(FunctionDecl &fn);
    void              genFunctionBody(FunctionDecl &fn, llvm::Function *llvmFn);
    llvm::GlobalVariable *genGlobalVar(GlobalVarDecl &gv);
    void              genStaticAssert(StaticAssertDecl &sa);

    // Fold a global-variable initializer expression into an LLVM constant.
    // Handles int/float literals, negation of a literal, references to other
    // globals (e.g. a static array's address), and struct/array aggregate
    // initializers (recursively). Returns nullptr if the expression isn't a
    // constant this evaluator understands, so the caller can fall back to
    // zero-initializing (with a diagnostic) rather than silently dropping
    // the initializer's actual value.
    llvm::Constant *evalConstInit(Expr &e, llvm::Type *expectedTy);

    // ── Statement codegen ──────────────────────────────────────────────────────
    void genStmt(Stmt &s, FnEnv &env);
    // pre-create BBs for goto labels; 'blocks': those around s (FnEnv::LabelInfo)
    void collectGotoLabels(Stmt &s, FnEnv &env, std::vector<const void *> &blocks);
    bool stmtHasGotoLabel(Stmt &s);              // a goto target inside s
    void genStmtList(std::vector<StmtPtr> &body, FnEnv &env);
    void genCompound(CompoundStmt &s, FnEnv &env);
    void genLoopBody(Stmt &body, FnEnv &env);
    void genIf(IfStmt &s, FnEnv &env);
    void genWhile(WhileStmt &s, FnEnv &env);
    void genFor(ForStmt &s, FnEnv &env);
    void genSwitch(SwitchStmt &s, FnEnv &env);
    void genReturn(ReturnStmt &s, FnEnv &env);
    void genVarDecl(VarDeclStmt &s, FnEnv &env);
    // Coerce a scalar int/float value to exactly match targetTy (same-kind
    // width mismatches only — int<->int via zext/trunc, float<->float via
    // fpext/fptrunc; no-op if already matching or not a scalar pair). Used
    // everywhere Sema permits a literal to narrow into a smaller declared
    // type (e.g. 'unsigned char x = 200;', 'float x = 1.0;') — Sema only
    // grants *permission*; without this, the store below would write the
    // literal's full original width (e.g. i32) into a narrower alloca
    // (e.g. i8), overrunning it by however many bytes short the true type
    // is — a real stack-corruption bug, not merely invalid-looking IR.
    // 'srcType' (optional) is the source value's SafeC-level type, used
    // only to pick sign- vs zero-extend when *widening* an integer — get
    // this wrong and widening a negative signed value (e.g. int -5 -> long
    // long) zero-extends instead of sign-extends, silently turning -5 into
    // 4294967291. Defaults to signed (matches plain 'int'/'long' — the
    // common case) when the source type isn't available/known.
    llvm::Value *coerceScalar(llvm::Value *val, llvm::Type *targetTy,
                               const TypePtr &srcType = nullptr);
    // Wraps 'val' into Optional's '{T, i1}' representation when 'targetTy'
    // is '?T' and 'val' isn't already shaped that way — Sema::
    // canImplicitlyConvert permits 'return someTValue;' / 'return null;'
    // from a '?T'-returning function (mirroring '&T' → '?&T' already being
    // implicit), a plain T value, or literal 'null', to flow anywhere a
    // '?T' is expected — but *permission* isn't the same as the actual
    // struct construction: without this, a plain T store into a '{T, i1}'
    // slot would leave the has_value bit uninitialized. No-op for every
    // non-Optional target, and a no-op when 'srcType' is already the same
    // Optional (e.g. forwarding an existing '?T' value unchanged).
    llvm::Value *coerceToOptional(llvm::Value *val, const TypePtr &srcType,
                                   const TypePtr &targetTy);
    // x.is_null() / x.is_none() / x.default(fallback) — see CallExpr::NullOp
    // in AST.h and the "safe pseudo-methods" section of Sema::checkCall.
    llvm::Value *genNullOp(CallExpr &e, FnEnv &env);
    void genUnsafe(UnsafeStmt &s, FnEnv &env);
    void genExprStmt(ExprStmt &s, FnEnv &env);
    void genMatch(MatchStmt &s, FnEnv &env);
    void genAsm(AsmStmt &s, FnEnv &env);
    // isErrorPath = false (a normal explicit 'return' or a function falling
    // off its own end): runs plain 'defer's only — 'errdefer's are for the
    // error path exclusively and must NOT fire here.
    // isErrorPath = true (a try-propagated failure unwinding the
    // function): runs *both* — general cleanup ('defer') still needs to
    // happen, plus whatever error-specific cleanup ('errdefer') was
    // registered.
    // Both also join every scoped thread still running.
    void emitDefers(FnEnv &env, bool isErrorPath = false);
    // Joins the scoped threads above the first 'keep', newest first. They
    // stay registered: the same ones are joined again on other paths.
    void emitScopedJoins(FnEnv &env, size_t keep);
    void emitScopedJoin(const FnEnv::ScopedJoin &j, FnEnv &env);
    void beginBlock(FnEnv &env, const void *key) { env.blocks.push_back({key, env.scopedJoins.size()}); }
    void endBlock(FnEnv &env);
    size_t joinsKeptByGoto(FnEnv &env, const std::string &label) const;

    // ── Expression codegen ────────────────────────────────────────────────────
    // Returns the LLVM value of the expression (always an rvalue / load result)
    llvm::Value *genExpr(Expr &e, FnEnv &env);
    // Returns the LLVM alloca/GEP representing the lvalue address (without load)
    llvm::Value *genLValue(Expr &e, FnEnv &env);

    // Array-to-pointer/reference decay: GEP to the address of element 0.
    // Used wherever an array-typed expression flows into a context expecting
    // a pointer or reference (call arguments, var-decl initializers,
    // assignment) — an array is an aggregate, not a pointer value, so a
    // plain genExpr()+store would try to copy the whole array (and mismatch
    // types under opaque pointers) instead of taking its address.
    llvm::Value *decayArrayToPtr(Expr &a, FnEnv &env);

    llvm::Value *genIntLit(IntLitExpr &e);
    llvm::Value *genFloatLit(FloatLitExpr &e);
    llvm::Value *genBoolLit(BoolLitExpr &e);
    llvm::Value *genStringLit(StringLitExpr &e);
    llvm::Value *genCharLit(CharLitExpr &e);
    llvm::Value *genIdent(IdentExpr &e, FnEnv &env, bool wantAddr = false);
    llvm::Value *genUnary(UnaryExpr &e, FnEnv &env);
    llvm::Value *genBinary(BinaryExpr &e, FnEnv &env);
    llvm::Value *genCall(CallExpr &e, FnEnv &env);
    llvm::Value *genSubscript(SubscriptExpr &e, FnEnv &env, bool wantAddr = false);
    void emitBoundsTrap();
    llvm::Value *genSlice(SliceExpr &e, FnEnv &env);
    llvm::Value *genMember(MemberExpr &e, FnEnv &env, bool wantAddr = false);
    // Resolves e.base's type (through pointer/reference) to a struct and
    // looks up e.field by name — used by genMember's read path and
    // genAssign's write path to detect bitfield members (FieldDecl::bitWidth
    // >= 0) without duplicating the base-type-unwrapping logic twice.
    // 'outPath' receives the GEP index chain (see StructType::findFieldPath) —
    // a single index for a direct field, more for one reached through an
    // anonymous struct/union member.
    const FieldDecl *findMemberFieldDecl(MemberExpr &e, std::vector<int> &outPath);
    // Is every load/store of lvalue 'e' volatile? True for a 'volatile'
    // variable, a 'volatile' struct field, anything reached through a
    // 'volatile T*' / 'volatile &T', and elements/fields of any of those.
    bool isVolatileLValue(Expr &e, FnEnv &env);
    // Type-based alias info. tbaaTag() is the access tag for a value of
    // SafeC type 'ty' (null when 'ty' gets none: 8-bit and aggregate types,
    // or with --no-strict-aliasing); tagAccess() attaches it to a source-
    // level load/store, skipping volatile accesses and union members.
    llvm::MDNode *tbaaTag(const TypePtr &ty);
    void tagAccess(llvm::Instruction *inst, const TypePtr &ty, Expr *lvalue = nullptr);
    bool throughUnion(Expr &e);
    llvm::Value *genCast(CastExpr &e, FnEnv &env);
    llvm::Value *genAssign(AssignExpr &e, FnEnv &env);
    llvm::Value *genTernary(TernaryExpr &e, FnEnv &env);
    llvm::Value *genMatchExpr(MatchExpr &e, FnEnv &env);
    llvm::Value *genFnEval(FnEvalExpr &e);
    llvm::Value *genAddrOf(UnaryExpr &e, FnEnv &env);
    llvm::Value *genDeref(UnaryExpr &e, FnEnv &env, bool wantAddr = false);

    // ── Arena state ───────────────────────────────────────────────────────────
    struct ArenaInfo { llvm::GlobalVariable *var; llvm::StructType *ty; int64_t cap; };
    std::unordered_map<std::string, ArenaInfo> arenaStateMap_;
    void genArenaStateGlobal(RegionDecl &rd);
    llvm::Value *genNew(NewExpr &e, FnEnv &env);

    // ── Tuple ──────────────────────────────────────────────────────────────────
    llvm::Value *genTupleLit(TupleLitExpr &e, FnEnv &env);

    // ── Spawn / thread backends ────────────────────────────────────────────────
    // spawn/join/spawn_scoped no longer hardcode pthread unconditionally —
    // selectThreadBackend() picks one based on the compile target (see
    // CodeGen.cpp for the full rationale):
    //   - Pthread: default hosted POSIX targets (macOS/Linux/BSD), and the
    //     no-'--target' host-default case — unchanged from before this
    //     dispatch existed.
    //   - Win32: an explicit Windows target triple — CreateThread /
    //     WaitForSingleObject, matching std/thread.sc's own wrapper.
    //   - Hook: freestanding/bare-metal, or any target with no recognized
    //     OS thread API (wasm32-*, a vendor's own unrecognized triple,
    //     etc.) — emits calls to a small documented contract
    //     (__safec_thread_create/__safec_thread_join) that ANY runtime can
    //     satisfy without compiler changes: std/sync/bare_spawn.sc
    //     implements it via the existing cooperative TaskScheduler for
    //     bare-metal ('SafeC thread' with no OS underneath), and the same
    //     two symbols are the extension point for a WASM JS/Worker shim or
    //     a vendor/third-party thread library.
    enum class ThreadBackend { Pthread, Win32, Hook };
    ThreadBackend selectThreadBackend() const;
    // 'started' (optional) gets an i1: whether there is a thread to join.
    llvm::Value *genThreadCreate(llvm::Value *fnVal, llvm::Value *argVal, FnEnv &env,
                                 llvm::Value **started = nullptr);
    void         genThreadJoin(llvm::Value *handleVal, FnEnv &env);
    llvm::Value *stepByOne(llvm::Value *v, llvm::Type *ty, const TypePtr &srcTy, int dir);
    llvm::Value *genSpawn(SpawnExpr &e, FnEnv &env);

    // Helpers
    // drop(x) glue: call T_drop on 'addr' (a T), or drop each owning
    // member of an aggregate (fields, elements, a present optional's value).
    bool needsDropGlue(const TypePtr &ty, int depth = 0);
    void emitDropGlue(llvm::Value *addr, const TypePtr &ty, FnEnv &env, int depth = 0);
    llvm::AllocaInst *createEntryAlloca(FnEnv &env, llvm::Type *ty,
                                         const std::string &name);
    llvm::Value *boolify(llvm::Value *v, const TypePtr &ty);  // produce i1
    llvm::Value *applyBinaryOp(BinaryOp op, llvm::Value *l, llvm::Value *r,
                                const TypePtr &ty);

    // Whether a terminated BB still needs a branch (fallthrough guard)
    bool isTerminated(llvm::BasicBlock *bb) const {
        return bb && !bb->empty() && bb->back().isTerminator();
    }

    // ── State ─────────────────────────────────────────────────────────────────
    llvm::LLVMContext                                &ctx_;
    std::unique_ptr<llvm::Module>                    mod_;
    llvm::IRBuilder<>                                builder_;
    DiagEngine                                      &diag_;
    // Only set when constructed with a non-empty targetTriple (cross-target
    // codegen — see the constructor comment). Owns the TargetMachine so its
    // DataLayout (already installed on mod_) stays valid for the module's
    // lifetime; unused otherwise.
    std::unique_ptr<llvm::TargetMachine>             targetMachine_;
    std::string                                      targetCpu_ = "generic";
    std::string                                      targetFeatures_;
    std::string                                      targetAbi_;

    // Struct LLVM type cache (name → StructType*)
    std::unordered_map<std::string, llvm::StructType *> structCache_;
    // Global symbol table (name → llvm::Value*)
    std::unordered_map<std::string, llvm::Value *>   globals_;
    // Storage (allocas / globals) of variables declared 'volatile'.
    std::unordered_set<const llvm::Value *>          volatileStorage_;
    // String literal cache
    std::unordered_map<std::string, llvm::GlobalVariable *> strLits_;

    // ── Freestanding mode ─────────────────────────────────────────────────────
    bool freestanding_ = false;

    // ── Strict aliasing (TBAA) ────────────────────────────────────────────────
    bool strictAliasing_ = true;
    llvm::MDNode *tbaaRoot_ = nullptr;
    std::unordered_map<std::string, llvm::MDNode *> tbaaTags_;

    // Whether the effective target (explicit --target triple, or this
    // safec binary's own host triple when none was given) is a Windows/COFF
    // target — computed once in the constructor. genGlobalVar() reads this
    // to pick a thread_local variable's TLS access model: LLVM's COFF
    // backend does not correctly lower LocalExecTLSModel (confirmed
    // empirically — a thread_local global compiles and links cleanly but
    // reads back wrong/garbage addresses at runtime, crashing outright for
    // large ones), so Windows targets need GeneralDynamicTLSModel instead.
    // ELF/Mach-O targets keep LocalExec, which is correct there and avoids
    // GeneralDynamic's extra indirection on every thread_local access.
    bool targetIsWindows_ = false;

    // ── Debug info ────────────────────────────────────────────────────────────
    DebugLevel                           debugLevel_ = DebugLevel::None;
    std::unique_ptr<llvm::DIBuilder>     dib_;
    llvm::DICompileUnit                 *diCU_   = nullptr;
    llvm::DIFile                        *diFile_ = nullptr;

    llvm::DIType *diTypeFor(const TypePtr &ty);
    llvm::DISubroutineType *diSubroutineType(FunctionDecl &fn);
};

} // namespace safec
