#pragma once
#include "safec/Diagnostic.h"
#include "safec/Type.h"
#include <memory>
#include <string>
#include <vector>
#include <optional>
#include <cstdint>

namespace safec {

// ── Forward declarations ──────────────────────────────────────────────────────
struct Stmt;  struct Expr;  struct Decl;
struct FunctionDecl; struct StructDecl; struct VarDecl;
struct CompoundStmt;
using StmtPtr = std::unique_ptr<Stmt>;
using ExprPtr = std::unique_ptr<Expr>;
using DeclPtr = std::unique_ptr<Decl>;

// ── Visitor interfaces (forward declared) ─────────────────────────────────────
struct ASTVisitor;

// =============================================================================
// EXPRESSIONS
// =============================================================================

enum class ExprKind {
    IntLit, FloatLit, BoolLit, StringLit, CharLit, NullLit,
    Ident,          // variable / function name
    Unary,          // -x, !x, ~x, &x, *x, ++x, x++, sizeof(x)
    Binary,         // x + y, x == y, ...
    Ternary,        // cond ? a : b
    Call,           // f(args)
    Subscript,      // a[i]
    Member,         // s.field
    Arrow,          // p->field
    Cast,           // (T)expr
    SizeofType,     // sizeof(T)
    Assign,         // x = y, x += y, ...
    Compound,       // initializer: {a, b, c}
    AddrOf,         // address-of: &x  (in safe context → &stack ref)
    Deref,          // dereference: *p
    New,            // new<R> T
    TupleLit,       // (a, b, c)
    Spawn,          // spawn(fn, arg)
    Try,            // try expr  — unwrap optional or early-return
    AlignofType,    // alignof(T)
    FieldCount,     // fieldcount(T)
    SizeofPack,     // sizeof...(T)
    Slice,          // arr[start..end] → slice construction
    TaggedUnionInit,// Foo.variant(value)
    GenericSelection, // _Generic(expr, T1: e1, T2: e2, default: e3)
    Match,          // match (expr) { case pat: val, ... } — value-producing
    FnEval,         // fn_eval(object, func) — resolves object's own method
                     // matching func's name/signature, vtable-free
};

enum class UnaryOp {
    Neg, Not, BitNot,
    PreInc, PreDec, PostInc, PostDec,
    SizeofExpr,
    // Postfix 'x!' — force-unwraps a nullable pointer/reference (dereferences
    // it) or an Optional (extracts the inner value), trusting the caller
    // that it's actually present. Only legal inside 'unsafe' (see
    // Sema::checkUnary) — the safe alternatives (match, is_null()/
    // is_none(), .default(value)) don't need it.
    ForceUnwrap,
};

enum class BinaryOp {
    Add, Sub, Mul, Div, Mod,
    BitAnd, BitOr, BitXor, Shl, Shr,
    LogAnd, LogOr,
    Eq, NEq, Lt, Gt, LEq, GEq,
    Comma,
    // Overflow-aware arithmetic
    WrapAdd, WrapSub, WrapMul,     // +| -| *| (wrapping, no UB)
    SatAdd, SatSub, SatMul,        // +% -% *% (saturating)
};

enum class AssignOp {
    Assign,
    AddAssign, SubAssign, MulAssign, DivAssign, ModAssign,
    AndAssign, OrAssign, XorAssign, ShlAssign, ShrAssign,
};

// ── Base expression ───────────────────────────────────────────────────────────
struct Expr {
    ExprKind       kind;
    SourceLocation loc;
    TypePtr        type;  // resolved by sema; null before type-check
    bool           isLValue = false;

    explicit Expr(ExprKind k, SourceLocation l) : kind(k), loc(l) {}
    virtual ~Expr() = default;
};

// ── Literal expressions ───────────────────────────────────────────────────────
struct IntLitExpr : Expr {
    int64_t value;
    bool    isLongLong = false;  // LL/ll suffix → force Int64
    bool    isUnsigned = false;  // U/u suffix → force unsigned type
    IntLitExpr(int64_t v, SourceLocation l)
        : Expr(ExprKind::IntLit, l), value(v) {}
};

struct FloatLitExpr : Expr {
    double value;
    bool isF32 = false;   // 'f'/'F' suffix: a float, not a double
    FloatLitExpr(double v, SourceLocation l, bool f32 = false)
        : Expr(ExprKind::FloatLit, l), value(v), isF32(f32) {}
};

struct BoolLitExpr : Expr {
    bool value;
    BoolLitExpr(bool v, SourceLocation l)
        : Expr(ExprKind::BoolLit, l), value(v) {}
};

struct StringLitExpr : Expr {
    std::string value;
    StringLitExpr(std::string v, SourceLocation l)
        : Expr(ExprKind::StringLit, l), value(std::move(v)) {}
};

struct CharLitExpr : Expr {
    char value;
    CharLitExpr(char v, SourceLocation l)
        : Expr(ExprKind::CharLit, l), value(v) {}
};

struct NullLitExpr : Expr {
    explicit NullLitExpr(SourceLocation l) : Expr(ExprKind::NullLit, l) {}
};

// ── Identifier reference ──────────────────────────────────────────────────────
struct IdentExpr : Expr {
    std::string name;
    VarDecl    *resolved = nullptr;   // filled by name resolution
    FunctionDecl *resolvedFn = nullptr;
    IdentExpr(std::string n, SourceLocation l)
        : Expr(ExprKind::Ident, l), name(std::move(n)) {}
};

// ── Unary expression ──────────────────────────────────────────────────────────
struct UnaryExpr : Expr {
    UnaryOp op;
    ExprPtr operand;
    UnaryExpr(UnaryOp o, ExprPtr e, SourceLocation l)
        : Expr(ExprKind::Unary, l), op(o), operand(std::move(e)) {}
};

// ── Binary expression ─────────────────────────────────────────────────────────
struct BinaryExpr : Expr {
    BinaryOp op;
    ExprPtr  left, right;
    FunctionDecl *resolvedOperator = nullptr;  // set by Sema for struct operator overloads
    // Outermost node of a parenthesized comma chain '(a, b, c)': a tuple
    // literal where a tuple type is expected, the C comma operator elsewhere.
    bool parenComma = false;
    BinaryExpr(BinaryOp o, ExprPtr l, ExprPtr r, SourceLocation loc)
        : Expr(ExprKind::Binary, loc), op(o),
          left(std::move(l)), right(std::move(r)) {}
};

// ── Ternary ───────────────────────────────────────────────────────────────────
struct TernaryExpr : Expr {
    ExprPtr cond, then, else_;
    TernaryExpr(ExprPtr c, ExprPtr t, ExprPtr e, SourceLocation l)
        : Expr(ExprKind::Ternary, l), cond(std::move(c)),
          then(std::move(t)), else_(std::move(e)) {}
};

// ── Function call ─────────────────────────────────────────────────────────────
struct CallExpr : Expr {
    ExprPtr              callee;
    std::vector<ExprPtr> args;
    // Method call support (OBJECT.md §4.3): x.m(args) → T_m(&x, args)
    // If non-null, this is a method call; CodeGen prepends &methodBase as first arg.
    ExprPtr              methodBase;  // the base expression (x in x.m(args))
    // Tagged union init: Shape.radius(5.0) — resolved by Sema
    int                  taggedUnionTag = -1;   // >=0 → this is a tagged union init
    std::string          taggedUnionName;       // union type name

    // Nullable-reference (?&T) / Optional (?T) safe pseudo-methods —
    // x.is_null(), x.is_none(), x.default(fallback). These have no real
    // FunctionDecl backing them (unlike a struct method): Sema::checkCall
    // resolves them directly and CodeGen switches on 'nullOp' instead of
    // emitting an actual call. 'nullOpBase' is the receiver (x); for
    // Default, 'args[0]' (already populated normally) is the fallback.
    enum class NullOp { None, IsNull, IsNone, Default };
    NullOp  nullOp = NullOp::None;
    ExprPtr nullOpBase;

    // Set by Sema::checkCall for the calls the heap/arena lifetime analysis
    // (MemoryFlow.cpp) treats as primitives rather than through a summary:
    // std::dealloc()/dealloc_raw_()/an allocator's 'dealloc' method (frees
    // args[0]) and the arena_reset/destroy/mark/free_to<R> builtins, whose
    // region is 'memRegion'. Recorded here because a generic callee's name
    // is rewritten to its monomorphized form by the time the analysis runs.
    enum class MemOp { None, Dealloc, ArenaReset, ArenaDestroy, ArenaMark, ArenaFreeTo };
    MemOp       memOp = MemOp::None;
    std::string memRegion;

    CallExpr(ExprPtr fn, std::vector<ExprPtr> a, SourceLocation l)
        : Expr(ExprKind::Call, l), callee(std::move(fn)),
          args(std::move(a)) {}
};

// ── Subscript ─────────────────────────────────────────────────────────────────
struct SubscriptExpr : Expr {
    ExprPtr base, index;
    bool    boundsCheckOmit = false; // true inside unsafe{} — skip runtime check
    SubscriptExpr(ExprPtr b, ExprPtr i, SourceLocation l)
        : Expr(ExprKind::Subscript, l), base(std::move(b)), index(std::move(i)) {}
};

// ── Member access ─────────────────────────────────────────────────────────────
struct MemberExpr : Expr {
    ExprPtr     base;
    std::string field;
    bool        isArrow;  // true → ptr->field, false → val.field
    MemberExpr(ExprPtr b, std::string f, bool arrow, SourceLocation l)
        : Expr(arrow ? ExprKind::Arrow : ExprKind::Member, l),
          base(std::move(b)), field(std::move(f)), isArrow(arrow) {}
};

// ── Cast ──────────────────────────────────────────────────────────────────────
struct CastExpr : Expr {
    TypePtr targetType;
    ExprPtr operand;
    CastExpr(TypePtr t, ExprPtr e, SourceLocation l)
        : Expr(ExprKind::Cast, l), targetType(std::move(t)),
          operand(std::move(e)) {}
};

// ── sizeof(type) ──────────────────────────────────────────────────────────────
struct SizeofTypeExpr : Expr {
    TypePtr ofType;
    SizeofTypeExpr(TypePtr t, SourceLocation l)
        : Expr(ExprKind::SizeofType, l), ofType(std::move(t)) {}
};

// ── Assignment ────────────────────────────────────────────────────────────────
struct AssignExpr : Expr {
    AssignOp op;
    ExprPtr  lhs, rhs;
    AssignExpr(AssignOp o, ExprPtr l, ExprPtr r, SourceLocation loc)
        : Expr(ExprKind::Assign, loc), op(o),
          lhs(std::move(l)), rhs(std::move(r)) {}
};

// ── Compound initializer {a, b, c} ────────────────────────────────────────────
// Also covers C99 designated initializers: '{.field = val, ...}' for structs
// and '{[i] = val, ...}' for arrays. 'designatedFields'/'designatedIndices'
// are parallel to 'inits' (same size, same order as written in source); an
// empty field name / -1 index means that element is positional. Resolved to
// concrete target slots (accounting for C's "designator sets the position
// for subsequent positional elements too") by Sema::checkCompoundInit into
// 'resolvedSlots' (parallel array, filled in for both designated and
// positional elements alike) so CodeGen never has to re-derive positions.
struct CompoundInitExpr : Expr {
    std::vector<ExprPtr>     inits;
    std::vector<std::string> designatedFields;  // "" = positional (no '.field =')
    std::vector<int64_t>     designatedIndices;  // -1 = positional (no '[i] =')
    std::vector<int64_t>     resolvedSlots;       // filled in by Sema
    CompoundInitExpr(std::vector<ExprPtr> v, SourceLocation l)
        : Expr(ExprKind::Compound, l), inits(std::move(v)) {}
};

// ── C11 _Generic(expr, T1: e1, T2: e2, default: e3) ───────────────────────────
// Type-generic selection: picks exactly one association's expression based
// on the controlling expression's type, entirely at compile time — no
// runtime branch, and (see Sema::checkGenericSelection) the non-selected
// associations aren't even required to be well-typed against each other,
// only individually valid, matching real C11 semantics.
struct GenericAssoc {
    TypePtr type; // nullptr means the 'default:' association
    ExprPtr expr;
};
struct GenericSelectionExpr : Expr {
    ExprPtr                   controlling;
    std::vector<GenericAssoc> associations;
    int                       selectedIndex = -1; // filled by Sema
    GenericSelectionExpr(ExprPtr c, std::vector<GenericAssoc> a, SourceLocation l)
        : Expr(ExprKind::GenericSelection, l),
          controlling(std::move(c)), associations(std::move(a)) {}
};

// ── fn_eval(object, func) — vtable-free polymorphism ──────────────────────────
// Resolves, at compile time, to a plain function-pointer value for whichever
// method 'object's struct type declares under the same name as 'func' (a
// direct reference to an already-declared plain function used purely as a
// name+signature key — never itself called). Inside a 'generic<T>' function,
// this resolves once per monomorphized instantiation of T, giving static,
// zero-overhead dispatch without a vtable: the source reads like it's
// picking a method dynamically, but every call site is a direct function
// reference by the time CodeGen sees it.
//
// 'object' is only ever used for its *type* (like sizeof's operand) — never
// evaluated or codegen'd — since the result is an unbound function pointer;
// the receiver must still be passed explicitly by the caller as the
// resolved function's first argument, exactly as any method already expects
// (see FunctionDecl::isMethod / the Sema-inserted 'self' at params[0]).
struct FnEvalExpr : Expr {
    ExprPtr object;
    ExprPtr func;
    // Filled by Sema: the concrete method found on object's struct type.
    FunctionDecl *matchedMethod = nullptr;
    FnEvalExpr(ExprPtr obj, ExprPtr f, SourceLocation l)
        : Expr(ExprKind::FnEval, l), object(std::move(obj)), func(std::move(f)) {}
};

// ── New (arena allocation) ────────────────────────────────────────────────────
struct NewExpr : Expr {
    std::string regionName;
    TypePtr     allocType;
    // 'new<R> Type[count]' — null for the plain single-object 'new<R>
    // Type' form. 'count' is a general runtime expression (not
    // necessarily a compile-time constant): e.g. a Tensor's flat data
    // buffer needs 'rows * cols' doubles, known only at the call site,
    // not at compile time — unlike a fixed-size stack/global array
    // declarator, which does require a constant.
    ExprPtr     arraySize;
    NewExpr(std::string r, TypePtr t, SourceLocation l)
        : Expr(ExprKind::New, l), regionName(std::move(r)), allocType(std::move(t)) {}
};

// ── Tuple literal ─────────────────────────────────────────────────────────────
struct TupleLitExpr : Expr {
    std::vector<ExprPtr> elements;
    TypePtr targetType;   // the tuple type it was written against, when known
    explicit TupleLitExpr(std::vector<ExprPtr> e, SourceLocation l)
        : Expr(ExprKind::TupleLit, l), elements(std::move(e)) {}
};



// ── Spawn expression ──────────────────────────────────────────────────────────
struct SpawnExpr : Expr {
    ExprPtr fnExpr;   // function reference (&static fn)
    ExprPtr argExpr;  // argument (pointer or integer 0)
    SpawnExpr(ExprPtr fn, ExprPtr arg, SourceLocation l)
        : Expr(ExprKind::Spawn, l), fnExpr(std::move(fn)), argExpr(std::move(arg)) {}
};

// ── Try expression ─────────────────────────────────────────────────────────
// try expr — unwrap optional value; early-return null optional on empty
struct TryExpr : Expr {
    ExprPtr inner;
    TryExpr(ExprPtr e, SourceLocation l)
        : Expr(ExprKind::Try, l), inner(std::move(e)) {}
};

// ── alignof(type) ─────────────────────────────────────────────────────────
struct AlignofTypeExpr : Expr {
    TypePtr ofType;
    AlignofTypeExpr(TypePtr t, SourceLocation l)
        : Expr(ExprKind::AlignofType, l), ofType(std::move(t)) {}
};

// ── fieldcount(type) ──────────────────────────────────────────────────────
struct FieldCountExpr : Expr {
    TypePtr ofType;
    // 'needs_drop(T)' (same shape): 1 when T is a must-drop type (see
    // Sema::isMustDrop), computed by Sema once T is concrete.
    bool    isNeedsDrop = false;
    // std-internal 'holds_borrow_(T)', also with isNeedsDrop set: 1 when T
    // holds a slice or reference whose lifetime is checked in containers.
    bool    isHoldsBorrow = false;
    int64_t needsDropValue = 0;
    FieldCountExpr(TypePtr t, SourceLocation l)
        : Expr(ExprKind::FieldCount, l), ofType(std::move(t)) {}
};

// ── sizeof...(Pack) ───────────────────────────────────────────────────────
struct SizeofPackExpr : Expr {
    std::string packName;
    int resolvedCount = 0;  // filled during monomorphization
    SizeofPackExpr(std::string name, SourceLocation l)
        : Expr(ExprKind::SizeofPack, l), packName(std::move(name)) {}
};

// ── Tagged union initializer: Foo.variant(value) ──────────────────────────
struct TaggedUnionInitExpr : Expr {
    std::string unionName;
    std::string variantName;
    int tag = 0;           // resolved by Sema
    ExprPtr payload;
    TaggedUnionInitExpr(std::string un, std::string vn, int t, ExprPtr p, SourceLocation l)
        : Expr(ExprKind::TaggedUnionInit, l), unionName(std::move(un)),
          variantName(std::move(vn)), tag(t), payload(std::move(p)) {}
};

// ── Slice expression: arr[start..end] ──────────────────────────────────────
struct SliceExpr : Expr {
    ExprPtr base;      // the array or pointer being sliced
    ExprPtr start;     // start index (nullable → 0)
    ExprPtr end;       // end index (nullable → array length)
    bool    boundsCheckOmit = false; // true inside unsafe{} — skip the range check
    SliceExpr(ExprPtr b, ExprPtr s, ExprPtr e, SourceLocation l)
        : Expr(ExprKind::Slice, l), base(std::move(b)),
          start(std::move(s)), end(std::move(e)) {}
};

// =============================================================================
// STATEMENTS
// =============================================================================

enum class StmtKind {
    Compound, Expr, If, While, DoWhile, For, Return,
    Break, Continue, Goto, Label,
    VarDecl,       // local variable declaration
    MultiVarDecl,  // C-style 'T a, b = 1, c;' — sibling VarDecls, same scope
    Unsafe,        // unsafe { ... }
    StaticAssert,  // static_assert(cond[, "msg"])
    IfConst,       // if const (cond) { ... } — compile-time branch selection
    Defer,         // defer stmt  / errdefer stmt
    Match,         // match (expr) { arm, ... }
    Switch,        // C-style switch (expr) { case V: ... default: ... }
    Asm,           // asm [volatile] ("template" [: outs [: ins [: clobbers]]]) ;
};

struct Stmt {
    StmtKind       kind;
    SourceLocation loc;
    explicit Stmt(StmtKind k, SourceLocation l) : kind(k), loc(l) {}
    virtual ~Stmt() = default;
};

struct CompoundStmt : Stmt {
    std::vector<StmtPtr> body;
    SourceLocation endLoc;   // the closing '}' (scope end, for ownership diagnostics)
    explicit CompoundStmt(SourceLocation l) : Stmt(StmtKind::Compound, l) {}
};

struct ExprStmt : Stmt {
    ExprPtr expr;
    ExprStmt(ExprPtr e, SourceLocation l)
        : Stmt(StmtKind::Expr, l), expr(std::move(e)) {}
};

struct IfStmt : Stmt {
    ExprPtr cond;
    StmtPtr then, else_;
    IfStmt(ExprPtr c, StmtPtr t, StmtPtr e, SourceLocation l)
        : Stmt(StmtKind::If, l), cond(std::move(c)),
          then(std::move(t)), else_(std::move(e)) {}
};

struct WhileStmt : Stmt {
    ExprPtr     cond;
    StmtPtr     body;
    bool        isDoWhile;
    std::string label;  // optional loop label for labeled break/continue
    WhileStmt(ExprPtr c, StmtPtr b, bool doWhile, SourceLocation l, std::string lbl = "")
        : Stmt(doWhile ? StmtKind::DoWhile : StmtKind::While, l),
          cond(std::move(c)), body(std::move(b)), isDoWhile(doWhile),
          label(std::move(lbl)) {}
};

struct ForStmt : Stmt {
    StmtPtr     init;   // can be VarDeclStmt or ExprStmt
    ExprPtr     cond;   // nullable
    ExprPtr     incr;   // nullable
    StmtPtr     body;
    std::string label;  // optional loop label for labeled break/continue
    ForStmt(StmtPtr i, ExprPtr c, ExprPtr inc, StmtPtr b, SourceLocation l, std::string lbl = "")
        : Stmt(StmtKind::For, l), init(std::move(i)), cond(std::move(c)),
          incr(std::move(inc)), body(std::move(b)), label(std::move(lbl)) {}
};

struct ReturnStmt : Stmt {
    ExprPtr value;  // nullable for void returns
    ReturnStmt(ExprPtr v, SourceLocation l)
        : Stmt(StmtKind::Return, l), value(std::move(v)) {}
};

struct BreakStmt : Stmt {
    std::string label;   // empty = unlabeled
    explicit BreakStmt(SourceLocation l, std::string lbl = "")
        : Stmt(StmtKind::Break, l), label(std::move(lbl)) {}
};
struct ContinueStmt : Stmt {
    std::string label;
    explicit ContinueStmt(SourceLocation l, std::string lbl = "")
        : Stmt(StmtKind::Continue, l), label(std::move(lbl)) {}
};

struct GotoStmt : Stmt {
    std::string label;
    int deferDepth = 0;   // how many of the function's defers stay pending at the label (Sema)
    GotoStmt(std::string lbl, SourceLocation l)
        : Stmt(StmtKind::Goto, l), label(std::move(lbl)) {}
};

struct LabelStmt : Stmt {
    std::string label;
    StmtPtr     body;
    LabelStmt(std::string lbl, StmtPtr b, SourceLocation l)
        : Stmt(StmtKind::Label, l), label(std::move(lbl)), body(std::move(b)) {}
};

// ── Local variable declaration ────────────────────────────────────────────────
struct VarDeclStmt : Stmt {
    std::string name;
    TypePtr     declType;   // null → infer (future)
    ExprPtr     init;       // nullable
    bool        isConst    = false;
    bool        isStatic   = false;
    bool        isVolatile    = false;
    bool        isAtomic      = false;
    bool        isThreadLocal = false;
    int         alignment  = 0;  // align(N): 0 = default

    VarDeclStmt(std::string n, TypePtr t, ExprPtr i, SourceLocation l)
        : Stmt(StmtKind::VarDecl, l), name(std::move(n)),
          declType(std::move(t)), init(std::move(i)) {}

    // Filled by sema for codegen
    TypePtr resolvedType;
    // The VarDecl Sema bound this declaration to (what IdentExpr::resolved
    // points at for its uses).
    VarDecl *decl = nullptr;
};

// C-style 'T a, b = 1, c;' desugars to N sibling VarDeclStmts that must
// land in whatever scope this statement itself sits in — unlike
// CompoundStmt, this deliberately does *not* push its own scope, so 'b'
// and 'c' stay visible for the rest of that scope exactly as if each had
// been written as its own 'T b = 1; T c;' statement. This also makes it
// safe to use as a ForStmt::init: checkFor()/genFor() already share one
// scope across init/cond/incr/body, so declarations here are visible to
// all of them, which wrapping in a CompoundStmt would break.
struct MultiVarDeclStmt : Stmt {
    std::vector<StmtPtr> decls;   // each a VarDeclStmt
    explicit MultiVarDeclStmt(std::vector<StmtPtr> d, SourceLocation l)
        : Stmt(StmtKind::MultiVarDecl, l), decls(std::move(d)) {}
};

// ── unsafe { ... } ───────────────────────────────────────────────────────────
struct UnsafeStmt : Stmt {
    StmtPtr body;
    explicit UnsafeStmt(StmtPtr b, SourceLocation l)
        : Stmt(StmtKind::Unsafe, l), body(std::move(b)) {}
};

// ── static_assert ─────────────────────────────────────────────────────────────
struct StaticAssertStmt : Stmt {
    ExprPtr     cond;
    std::string message;
    StaticAssertStmt(ExprPtr c, std::string m, SourceLocation l)
        : Stmt(StmtKind::StaticAssert, l), cond(std::move(c)),
          message(std::move(m)) {}
};

// ── if const (cond) { ... } — compile-time conditional ───────────────────────
// The 'cond' must be a compile-time constant expression.
// Const-eval fills 'constResult'; CodeGen emits only the selected branch.
struct IfConstStmt : Stmt {
    ExprPtr  cond;
    StmtPtr  then;
    StmtPtr  else_;   // nullable
    std::optional<bool> constResult;  // filled by ConstEvalEngine

    IfConstStmt(ExprPtr c, StmtPtr t, StmtPtr e, SourceLocation l)
        : Stmt(StmtKind::IfConst, l), cond(std::move(c)),
          then(std::move(t)), else_(std::move(e)) {}
};

// ── defer / errdefer ──────────────────────────────────────────────────────────
// Runs when control leaves the block it is written in: at the block's end and
// on every break, continue, goto, return and failing 'try' that leaves it.
struct DeferStmt : Stmt {
    StmtPtr body;
    bool    isErrDefer = false;  // errdefer: only runs on error path
    DeferStmt(StmtPtr b, SourceLocation l, bool errDefer = false)
        : Stmt(StmtKind::Defer, l), body(std::move(b)), isErrDefer(errDefer) {}
};

// ── match statement ───────────────────────────────────────────────────────────
enum class PatternKind { Wildcard, IntLit, EnumIdent, Range };

struct MatchPattern {
    PatternKind kind     = PatternKind::Wildcard;
    int64_t     intVal   = 0;   // IntLit value / Range start
    int64_t     intVal2  = 0;   // Range end (inclusive)
    std::string ident;          // EnumIdent name
    std::string bindName;       // optional variable binding
    int         resolvedTag = -1;  // filled by Sema for tagged union match
    TypePtr     payloadType;       // type of extracted payload
};

struct MatchArm {
    std::vector<MatchPattern> patterns;
    StmtPtr                   body;
};

struct MatchStmt : Stmt {
    ExprPtr               subject;
    std::vector<MatchArm> arms;
    bool exhaustive = false;   // set by Sema: some arm always runs
    MatchStmt(ExprPtr s, std::vector<MatchArm> a, SourceLocation l)
        : Stmt(StmtKind::Match, l), subject(std::move(s)), arms(std::move(a)) {}
};

// ── switch statement ────────────────────────────────────────────────────────
// Real C fallthrough dispatch — deliberately not desugared to 'match'
// (which never falls through and whose 'break' passes through to an
// *enclosing* loop, Rust-style — see genMatch's header comment). Case
// values are restricted to literal (optionally negated) int/char
// constants, same as MatchPattern::IntLit/Range above rather than
// general constant-expressions — this keeps codegen able to emit a real
// llvm::SwitchInst (a jump table / O(1) dispatch, not a chain of icmps)
// exactly the way C's own "case labels must be ICEs" rule enables the
// same in a C compiler, without this switch needing to fold arbitrary
// expressions at compile time the way a full C constant-expression
// evaluator would.
struct SwitchCase {
    std::vector<int64_t> values;     // one or more; ignored when isDefault
    bool                  isDefault = false;
    std::vector<StmtPtr>  body;      // flat statement list; falls through
                                       // into the next case unless it ends
                                       // in 'break'
    SourceLocation         loc;
};

struct SwitchStmt : Stmt {
    ExprPtr                 controlling;
    std::vector<SwitchCase> cases;
    bool exhaustive = false;   // set by Sema: 'default', or every enumerator
    SwitchStmt(ExprPtr c, std::vector<SwitchCase> cs, SourceLocation l)
        : Stmt(StmtKind::Switch, l), controlling(std::move(c)), cases(std::move(cs)) {}
};

// ── match expression ──────────────────────────────────────────────────────────
// Same pattern grammar as MatchStmt (see parseMatchPattern), but each arm
// yields a value instead of running a statement, so 'match' can appear
// anywhere an expression can (e.g. 'int y = match (x) { case 1: 10, ... };').
// Reuses MatchPattern/PatternKind rather than statement's MatchArm, whose
// 'body' is a StmtPtr — the value-producing and statement-running forms
// need different arm payload types, not a shared one repurposed by kind.
struct MatchExprArm {
    std::vector<MatchPattern> patterns;
    ExprPtr                   value;
};

struct MatchExpr : Expr {
    ExprPtr                   subject;
    std::vector<MatchExprArm> arms;
    // True once Sema has proven every possible subject value is covered
    // (a wildcard/default arm, or — for tagged unions — every variant
    // named by some arm). Sema rejects the expression form outright when
    // this can't be proven (unlike the statement form, which only warns),
    // since an unmatched arm would leave the merged PHI/result with no
    // value to produce. CodeGen relies on this being true by the time it
    // runs: the synthetic block after the last arm is emitted as
    // unreachable rather than a normal exit edge.
    bool                       provenExhaustive = false;

    MatchExpr(ExprPtr s, std::vector<MatchExprArm> a, SourceLocation l)
        : Expr(ExprKind::Match, l), subject(std::move(s)), arms(std::move(a)) {}
};

// ── Inline assembly ────────────────────────────────────────────────────────
struct AsmStmt : Stmt {
    std::string asmTemplate;
    std::vector<std::string> outputs;    // output constraint strings
    std::vector<std::string> inputs;     // input constraint strings
    std::vector<std::string> clobbers;   // clobber list
    std::vector<ExprPtr>     outputExprs;
    std::vector<ExprPtr>     inputExprs;
    bool isVolatile = false;

    AsmStmt(SourceLocation l) : Stmt(StmtKind::Asm, l) {}
};

// =============================================================================
// TOP-LEVEL DECLARATIONS
// =============================================================================

enum class DeclKind {
    Function, Struct, Enum, Region, GlobalVar, TypeAlias, StaticAssert, Newtype, Trait
};

struct Decl {
    DeclKind       kind;
    SourceLocation loc;
    std::string    name;
    // Enclosing 'namespace X { ... }' of any declaration kind ("a::b" when
    // nested), for tooling (--emit-doc-json); empty = none. Functions and
    // globals also carry it as their own 'namespaceName', which Sema uses.
    std::string    docNamespace;
    explicit Decl(DeclKind k, std::string n, SourceLocation l)
        : kind(k), loc(l), name(std::move(n)) {}
    virtual ~Decl() = default;
};

// ── Parameter ─────────────────────────────────────────────────────────────────
struct ParamDecl {
    std::string name;
    TypePtr     type;
    SourceLocation loc;
    bool isPack = false;   // this param uses pack type (T... args)
    bool isVolatile = false; // 'volatile int x' — every access is volatile
};

// ── Generic parameter: <T: Constraint1 + Constraint2 + ...> ──────────────────
struct GenericParam {
    std::string name;
    // Stacked constraints ('T: Numeric + Indexed'): the type argument must
    // satisfy every entry (AND semantics, same as Rust's 'T: A + B'). Empty
    // = unconstrained. Each entry names either a builtin trait
    // (Sema::builtinTraits_) or a user 'trait' declaration.
    std::vector<std::string> constraints;
    bool isPack = false;    // T... variadic type pack
};

// ── Function declaration ──────────────────────────────────────────────────────
struct FunctionDecl : Decl {
    TypePtr                  returnType;
    std::vector<ParamDecl>   params;
    std::vector<GenericParam> genericParams;
    std::unique_ptr<CompoundStmt> body;  // null → declaration only
    bool  isConst    = false;  // const fn
    bool  isConsteval = false;
    bool  isInline   = false;
    bool  isExtern   = false;
    bool  isStatic   = false;  // internal linkage — private to the defining TU
    bool  isVariadic = false;
    // Method support (OBJECT.md §4)
    bool        isMethod      = false;   // true → T::m(...)
    std::string methodOwner;             // struct name (e.g. "Foo" for Foo::m)
    bool        isConstMethod = false;   // const qualifier after params
    // A static method ('static T make(...);' in the struct body): no
    // 'self', called as 'T::make(...)'. Mangled T_make like any method.
    bool        isStaticMethod = false;
    // A 'consume' method (declared 'R m(...) consume;' in the struct body)
    // or drop(): calling it destroys the receiver.
    bool        isConsume     = false;
    bool        isMustUse     = false;   // [[must_use]] — warn if return discarded
    // True for an out-of-line method definition ('inline T Box::get()...')
    // whose methodOwner names a generic struct *template* — collectFunction
    // defers all normal processing (self-param synthesis, mangling,
    // registration) to Sema::instantiateGenericStruct instead, since there's
    // no concrete struct to build a 'self' param against yet. This flag
    // stops checkFunction() from body-checking the un-instantiated original
    // (which has no 'self' param at all) the same way the existing
    // '!genericParams.empty()' check already skips a template's own body —
    // only cloned, fully-substituted copies (see instantiateGenericStruct)
    // ever get body-checked. Never copied onto a clone (cloneFunctionDecl
    // starts from a fresh FunctionDecl, same as genericParams).
    bool        isDeferredGenericMethod = false;
    bool isMonomorphized = false;   // clone of a generic function/method: linkonce_odr (template linkage)
    // Bare-metal / effect system attributes
    bool        isNaked       = false;   // naked — no prologue/epilogue
    bool        isInterrupt   = false;   // interrupt — ISR calling convention
    bool        isNoReturn    = false;   // noreturn — function never returns
    bool        isAlwaysInline = false;  // __attribute__((always_inline))
    bool        isNoInline    = false;   // __attribute__((noinline))
    bool        isCold        = false;   // __attribute__((cold)): rarely run, keep out of hot paths
    std::string targetAttr;              // __attribute__((target("avx2,fma"))): ISA features added
                                         // for this function only (multiversioned kernels)
    bool        isWeak        = false;   // __attribute__((weak)): a weak definition, or a reference
                                         // that is null when nothing defines the symbol
    bool        isPure        = false;   // pure — no side effects
    std::string sectionName;             // section("name") — empty = default
    std::string callingConv;             // "stdcall", "cdecl", "fastcall", or "" (default)
    // WebAssembly export/import names (__attribute__((export_name("x"))),
    // import_module("m"), import_name("n")) — empty = none.
    std::string wasmExportName;
    std::string wasmImportModule;
    std::string wasmImportName;
    std::string namespaceName;           // enclosing 'namespace X { ... }', e.g. "std"; empty = none
    // Filled by Sema::checkFunction: the VarDecl of each parameter, in
    // 'params' order (self first for a method).
    std::vector<VarDecl *> paramVars;

    FunctionDecl(std::string n, SourceLocation l)
        : Decl(DeclKind::Function, std::move(n), l) {}

    TypePtr funcType() const;
};

// ── Method declaration (forward-declared inside struct body) ──────────────────
struct MethodDecl {
    std::string              name;
    TypePtr                  returnType;
    std::vector<ParamDecl>   params;
    bool                     isConst = false;   // const method qualifier
    bool                     isStatic = false;  // 'static' method: no self
    // 'int close() consume;' — the method takes ownership of (destroys)
    // *self, like drop(): the caller's value is dropped by the call. See
    // MemoryFlow.cpp's ownership checking.
    bool                     isConsume = false;
    // 'void drop() if (needs_drop(T));' — a generic struct that is a Drop
    // type only for the instances where the condition holds (a wrapper
    // that owns something only when its payload does). Shared so
    // MethodDecl stays copyable.
    std::shared_ptr<Expr>    dropCond;
    std::vector<GenericParam> genericParams;    // 'generic<T> void m(...);': the method's own
    SourceLocation           loc;
    SourceLocation           startLoc;  // the declaration's first token (tooling)
};

// ── Struct declaration ────────────────────────────────────────────────────────
struct StructDecl : Decl {
    std::vector<FieldDecl>  fields;
    std::vector<MethodDecl> methodDecls;   // forward declarations inside struct body
    bool isUnion      = false;
    bool isTaggedUnion = false;
    bool isPacked     = false;   // packed struct — no alignment padding
    // 'unsafe impl Send + Sync;' / 'impl !Send;' in the body: "Send",
    // "Sync", "!Send", "!Sync" (see Sema::threadSafety).
    std::vector<std::string> threadMarkers;
    std::vector<GenericParam> genericParams;
    std::shared_ptr<StructType> type;   // filled by sema

    StructDecl(std::string n, SourceLocation l)
        : Decl(DeclKind::Struct, std::move(n), l) {}
};

// ── Enum declaration ──────────────────────────────────────────────────────────
struct EnumDecl : Decl {
    std::vector<std::pair<std::string, std::optional<int64_t>>> enumerators;
    std::vector<SourceLocation> enumeratorLocs;   // parallel to 'enumerators' (tooling)
    std::shared_ptr<EnumType> type;   // filled by sema
    TypePtr underlyingType;            // e.g. uint8, int16; nullptr = default (i32)

    EnumDecl(std::string n, SourceLocation l)
        : Decl(DeclKind::Enum, std::move(n), l) {}
};

// ── Trait declaration: trait Name [: Super + ...] { RetType method(Params); ... }
// A user-definable generic constraint: 'generic<T: Name>' is satisfied by any
// type that has a method matching each required name (checked by name only,
// same fidelity as the builtin traits in Sema::builtinTraits_ — neither
// verifies full signature compatibility, just that a same-named method
// exists) and that satisfies every supertrait. 'methods' reuses MethodDecl's
// (name, returnType, params, isConst) shape purely for the declared
// signature's documentation/hover value; only '.name' is currently enforced.
// 'supertraits' composes traits: 'trait Module : Parameterized { ... }'
// requires Parameterized's methods too, and 'trait Both : A + B {}' is the
// conjunction of A and B. A supertrait is a user trait or a builtin one.
struct TraitDecl : Decl {
    std::vector<MethodDecl> methods;
    std::vector<std::string> supertraits;
    TraitDecl(std::string n, SourceLocation l)
        : Decl(DeclKind::Trait, std::move(n), l) {}
};

// ── Newtype declaration: newtype Name = BaseType; ────────────────────────────
struct NewtypeDecl : Decl {
    TypePtr baseType;  // the underlying type being wrapped

    NewtypeDecl(std::string n, TypePtr base, SourceLocation l)
        : Decl(DeclKind::Newtype, std::move(n), l), baseType(std::move(base)) {}
};

// ── Region declaration ────────────────────────────────────────────────────────
struct RegionDecl : Decl {
    int64_t capacity = 0;       // from "capacity: N"
    int     declScopeDepth = 0; // scope depth at declaration (for arena escape analysis)

    RegionDecl(std::string n, SourceLocation l)
        : Decl(DeclKind::Region, std::move(n), l) {}
};

// ── Global variable declaration ───────────────────────────────────────────────
struct GlobalVarDecl : Decl {
    TypePtr type;
    ExprPtr init;
    bool    isConst    = false;
    bool    isStatic   = false;
    bool    isExtern   = false;
    bool    isVolatile    = false;
    bool    isAtomic      = false;
    bool    isThreadLocal = false;
    std::string sectionName;
    int     alignment = 0;  // align(N): 0 = default
    std::string namespaceName;  // enclosing 'namespace X { ... }'; empty = none
    // constinit is accepted C++-style syntax, but SafeC file-scope variables
    // already require a compile-time-constant initializer unconditionally
    // (matching plain C's constraint on file-scope initializers — see
    // CodeGen::genGlobalVar) — so this doesn't change enforcement, it's an
    // explicit spelling of the only mode that exists.
    bool    isConstinit = false;

    GlobalVarDecl(std::string n, SourceLocation l)
        : Decl(DeclKind::GlobalVar, std::move(n), l) {}
};

// ── Type alias ────────────────────────────────────────────────────────────────
struct TypeAliasDecl : Decl {
    TypePtr aliasedType;
    TypeAliasDecl(std::string n, TypePtr t, SourceLocation l)
        : Decl(DeclKind::TypeAlias, std::move(n), l),
          aliasedType(std::move(t)) {}
};

// ── static_assert at top level ────────────────────────────────────────────────
struct StaticAssertDecl : Decl {
    ExprPtr     cond;
    std::string message;
    StaticAssertDecl(ExprPtr c, std::string m, SourceLocation l)
        : Decl(DeclKind::StaticAssert, "", l),
          cond(std::move(c)), message(std::move(m)) {}
};

// =============================================================================
// TRANSLATION UNIT
// =============================================================================

struct TranslationUnit {
    std::vector<DeclPtr> decls;
    const char          *filename = nullptr;
    // Owns array-size expressions deferred for post-parse const-eval
    // resolution (see ArrayType::sizeExpr and resolveArraySizes() in
    // main.cpp) — these Exprs have no natural AST parent since they're
    // parsed as part of a type, not a statement/decl body.
    std::vector<ExprPtr> arraySizeExprs;
};

// ── Variable reference (for sema symbol table) ────────────────────────────────
struct VarDecl {
    std::string name;
    TypePtr     type;
    bool        isParam   = false;
    bool        isConst   = false;
    bool        isStatic  = false;
    bool        isGlobal  = false;
    bool        isExtern  = false; // true only for a bodiless 'extern' declaration
    bool        isVolatile = false; // declared 'volatile' (global, local or param)
    bool        initialized = false;
    // For region safety: if this is a reference, which scope depth it came from
    int         scopeDepth  = 0;
    // Codegen slot
    void       *llvmAlloca  = nullptr;  // llvm::AllocaInst*
};

} // namespace safec
