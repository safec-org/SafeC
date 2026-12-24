#include "safec/Parser.h"
#include <cassert>
#include <cctype>
#include <cstdint>
#include <functional>
#include <sstream>

namespace safec {

// A keyword spelled like an identifier ('new', 'join', 'match', ...): usable
// as a method name where a name is expected and '(' follows, since no
// keyword can appear there ('T::new()', 'static T join(...);', 'x.spawn()').
static bool isWordKeyword(const Token &t) {
    if (t.is(TK::Ident) || t.is(TK::KW_operator) || t.text.empty()) return false;
    unsigned char c = (unsigned char)t.text[0];
    if (!(std::isalpha(c) || c == '_')) return false;
    for (unsigned char ch : t.text) if (!(std::isalnum(ch) || ch == '_')) return false;
    return true;
}


// ── Constructor ───────────────────────────────────────────────────────────────
Parser::Parser(std::vector<Token> tokens, DiagEngine &diag)
    : toks_(std::move(tokens)), diag_(diag) {
    // Ensure there's always an EOF
    if (toks_.empty() || !toks_.back().is(TK::Eof))
        toks_.push_back({TK::Eof, "", {}});
}

// ── Token stream helpers ──────────────────────────────────────────────────────
Token Parser::consume() {
    Token t = toks_[pos_];
    if (pos_ + 1 < toks_.size()) ++pos_;
    return t;
}

Token Parser::expect(TK kind, const char *msg) {
    if (cur().is(kind)) return consume();
    std::string err = msg ? msg :
        (std::string("expected ") + Token{kind, {}, {}}.kindName() +
         ", got " + cur().kindName());
    diag_.error(cur().loc, err);
    // Don't advance — return a synthetic token for error recovery
    return {kind, "", cur().loc};
}

bool Parser::match(TK k) {
    if (cur().is(k)) { consume(); return true; }
    return false;
}

bool Parser::checkIdent(const char *name) const {
    return (cur().is(TK::Ident) || cur().is(TK::KW_stack) ||
            cur().is(TK::KW_heap) || cur().is(TK::KW_arena) ||
            cur().is(TK::KW_capacity)) && cur().text == name;
}

// ── Error recovery ────────────────────────────────────────────────────────────
void Parser::syncToDecl() {
    while (!atEnd()) {
        switch (cur().kind) {
        case TK::KW_int: case TK::KW_void: case TK::KW_char:
        case TK::KW_float: case TK::KW_double: case TK::KW_bool:
        case TK::KW_long: case TK::KW_short: case TK::KW_unsigned:
        case TK::KW_signed: case TK::KW_struct: case TK::KW_enum:
        case TK::KW_region: case TK::KW_generic: case TK::KW_extern:
        case TK::KW_static: case TK::KW_inline: case TK::KW_const:
        case TK::KW_consteval: case TK::KW_typedef:
            return;
        default: consume();
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// TYPE PARSING
// ─────────────────────────────────────────────────────────────────────────────

// Returns true if current token could start a type
bool Parser::isTypeStart(const Token &t) const {
    switch (t.kind) {
    case TK::KW_int: case TK::KW_void: case TK::KW_char:
    case TK::KW_float: case TK::KW_double: case TK::KW_bool:
    case TK::KW_long: case TK::KW_short: case TK::KW_unsigned:
    case TK::KW_signed: case TK::KW_struct: case TK::KW_union: case TK::KW_enum:
    case TK::KW_const:
    case TK::KW_volatile: // e.g. cast '(volatile T*)expr'
    case TK::KW_tuple:    // tuple type
    case TK::KW_fn:       // fn ReturnType(Params) — function pointer type
    case TK::KW_typeof:   // typeof(expr) — type position
    case TK::KW_auto:     // auto x = expr — inferred from the initializer
    case TK::Amp:         // &stack T
    case TK::QuestionAmp: // ?&stack T
    case TK::Question:    // ?T (optional)
        return true;
    case TK::Ident:
        return true; // user-defined type name
    default: return false;
    }
}

// Could this token plausibly start a cast operand (a unary/postfix/primary
// expression)? Used to reject a speculative '(name)' cast parse when name is
// a bare identifier (always a valid type-start guess, since it might be a
// user type) but what follows makes it obvious this was actually a
// parenthesized lvalue/expression instead — e.g. '(x) = 5' or '(x).field'.
// This doesn't solve the general typedef-name ambiguity (that needs a live
// type-name table threaded through parsing); it only catches the common,
// unambiguous case where the following token can never begin an operand.
static bool canStartCastOperand(const Token &t) {
    switch (t.kind) {
    case TK::IntLit: case TK::FloatLit: case TK::StringLit: case TK::CharLit:
    case TK::KW_true: case TK::KW_false: case TK::KW_null:
    case TK::Ident: case TK::KW_stack: case TK::KW_heap:
    case TK::KW_arena: case TK::KW_capacity: case TK::KW_self:
    case TK::LParen: case TK::LBrace:
    case TK::Minus: case TK::Plus: case TK::Bang: case TK::Tilde:
    case TK::PlusPlus: case TK::MinusMinus:
    case TK::Amp: case TK::Star: case TK::KW_sizeof: case TK::KW_new:
        return true;
    default:
        return false;
    }
}

// Applies a 'volatile' written before an already-parsed type to that type's
// base: the innermost pointee of a pointer/reference chain ('volatile int
// **p' — the int is volatile). Returns true when the base is the declared
// object itself (no indirection), which the caller then marks volatile.
static bool qualifyBaseVolatile(const TypePtr &ty) {
    if (!ty) return true;
    if (ty->kind == TypeKind::Array)
        return qualifyBaseVolatile(static_cast<ArrayType &>(*ty).element);
    if (ty->kind == TypeKind::Pointer) {
        auto &pt = static_cast<PointerType &>(*ty);
        if (qualifyBaseVolatile(pt.base)) pt.pointeeVolatile = true;
        return false;
    }
    if (ty->kind == TypeKind::Reference) {
        auto &rt = static_cast<ReferenceType &>(*ty);
        if (qualifyBaseVolatile(rt.base)) rt.pointeeVolatile = true;
        return false;
    }
    return true;
}

// Applies 'fn' (setting a modifier like isVolatile/isAtomic/alignment) to
// every VarDeclStmt in 'vs' — a plain VarDeclStmt, or every declarator of
// a MultiVarDeclStmt ('volatile int a, b;' marks both 'a' and 'b').
template <typename F>
static void applyToVarDecls(Stmt *vs, F &&fn) {
    if (!vs) return;
    if (vs->kind == StmtKind::VarDecl) {
        fn(static_cast<VarDeclStmt &>(*vs));
    } else if (vs->kind == StmtKind::MultiVarDecl) {
        for (auto &d : static_cast<MultiVarDeclStmt &>(*vs).decls) fn(static_cast<VarDeclStmt &>(*d));
    }
}

bool Parser::isTypeStart() const {
    // '[]T' (a slice type) starts a declaration too: a function returning a
    // slice, a global or field of slice type.
    if (cur().is(TK::LBracket) && peek().is(TK::RBracket)) return true;
    return isTypeStart(cur());
}

bool Parser::looksLikeVarDeclStart() const {
    if (!isTypeStart() || cur().is(TK::Star)) return false;
    bool isKeywordType = (
        cur().is(TK::KW_int) || cur().is(TK::KW_void) ||
        cur().is(TK::KW_char) || cur().is(TK::KW_float) ||
        cur().is(TK::KW_double) || cur().is(TK::KW_bool) ||
        cur().is(TK::KW_long) || cur().is(TK::KW_short) ||
        cur().is(TK::KW_unsigned) || cur().is(TK::KW_signed) ||
        cur().is(TK::KW_struct) || cur().is(TK::KW_union) || cur().is(TK::KW_enum) ||
        cur().is(TK::KW_tuple) || cur().is(TK::KW_fn) ||
        cur().is(TK::KW_typeof) || cur().is(TK::KW_auto) ||
        cur().is(TK::Amp) || cur().is(TK::QuestionAmp) ||
        cur().is(TK::Question)   // ?T optional type
    );
    if (isKeywordType) return true;
    // vec<T, N> varName — same contextual pattern as parseBaseType's
    // vec<...> case (see there for why 'vec' isn't a keyword).
    if (cur().isIdent("vec") && peek().is(TK::Lt)) return true;
    // Ident followed by another ident → var decl (TypeName varName)
    if (cur().is(TK::Ident) && peek().is(TK::Ident)) return true;
    // Ident followed by * then ident → pointer var decl (TypeName* varName)
    // Disambiguate: TypeName * varName vs expr * expr
    // Heuristic: if token[2] is an ident (name), it's a declaration
    if (cur().is(TK::Ident) && peek().is(TK::Star) && peek(2).is(TK::Ident)) return true;
    // Ident followed by two or more '*' then ident → multi-level pointer var
    // decl (TypeName** varName). As an expression this would be 'a * *b'
    // (or 'a * **b', ...), which only means something inside a larger
    // expression, so require a declarator follower ('=', ';', ',', '[')
    // after the name to keep e.g. 'a * *b + c;' an expression statement.
    if (cur().is(TK::Ident) && peek().is(TK::Star) && peek(2).is(TK::Star)) {
        int i = 2;
        while (peek(i).is(TK::Star)) ++i;
        if (peek(i).is(TK::Ident)) {
            const Token &f = peek(i + 1);
            if (f.is(TK::Eq) || f.is(TK::Semicolon) || f.is(TK::Comma) || f.is(TK::LBracket))
                return true;
        }
    }
    return false;
}

// Parse a region qualifier: 'stack' | 'static' | 'heap' | 'arena' '<' Ident '>'
Region Parser::parseRegionQualifier(std::string &arenaName) {
    if (cur().is(TK::KW_stack)  || cur().isIdent("stack"))  { consume(); return Region::Stack; }
    if (cur().is(TK::KW_heap)   || cur().isIdent("heap"))   { consume(); return Region::Heap; }
    if (cur().is(TK::KW_static) || cur().is(TK::KW_static)) {
        if (cur().is(TK::KW_static)) { consume(); return Region::Static; }
    }
    if (checkIdent("static")) { consume(); return Region::Static; }
    if (cur().is(TK::KW_arena) || cur().isIdent("arena")) {
        consume();
        expect(TK::Lt, "expected '<' after 'arena'");
        arenaName = cur().text;
        if (!cur().is(TK::Ident) && !cur().is(TK::KW_stack)) {
            diag_.error(cur().loc, "expected arena region name");
        } else consume();
        expect(TK::Gt, "expected '>' after arena region name");
        return Region::Arena;
    }
    diag_.error(cur().loc, "expected region qualifier: stack, heap, static, or arena<R>");
    return Region::Unknown;
}

bool Parser::atRegionQualifier() const {
    if (cur().is(TK::KW_stack)  || cur().isIdent("stack"))  return true;
    if (cur().is(TK::KW_heap)   || cur().isIdent("heap"))   return true;
    if (cur().is(TK::KW_static))                            return true;
    if (checkIdent("static"))                               return true;
    if (cur().is(TK::KW_arena) || cur().isIdent("arena"))   return true;
    return false;
}

// Parse a reference type: [?]& region T
TypePtr Parser::parseReferenceType(bool nullable, bool leadingConst, bool leadingVolatile) {
    // We already consumed '&' or '?&' (and any 'const' preceding it)
    std::string arenaName;
    // '&T' / '?&T' with no region keyword at all — an outliving
    // reference (Region::Extern, see Type.h's doc comment on it).
    // Nullability is independent of this: both spellings can omit the
    // region.
    Region r = atRegionQualifier() ? parseRegionQualifier(arenaName)
                                    : Region::Extern;

    // Parse optional const — either written before the sigil ('const &stack T')
    // or after the region ('&stack const T'); both mean the same thing.
    bool isConst = leadingConst;
    if (cur().is(TK::KW_const)) { consume(); isConst = true; }

    // A reference to a reference ('&?&char saveptr' — an out-parameter
    // holding a nullable reference) nests the whole inner reference type.
    TypePtr base;
    bool baseVolatile = false;
    if (cur().is(TK::Amp) || cur().is(TK::QuestionAmp) || cur().is(TK::AmpAmp)) {
        base = parseType();
    } else {
        base = parseBaseType();
        baseVolatile = baseVolatile_;
    }
    // Pointer / array suffixes, e.g. '&stack char* saveptr' (reference to a pointer)
    base = parseTypeDeclarator(std::move(base), baseVolatile);
    // '&volatile T' / '&stack T* volatile': the referenced object is volatile.
    bool pointeeVolatile = leadingVolatile || typeVolatile_;
    typeVolatile_ = false; // the reference itself never is
    return makeReference(std::move(base), r, nullable, !isConst, std::move(arenaName),
                         pointeeVolatile);
}

// Parse a base type (no declarator suffixes yet). Leading/trailing
// qualifiers are taken here in any order; 'volatile' among them is reported
// through baseVolatile_ for the caller's parseTypeDeclarator to apply.
TypePtr Parser::parseBaseType() {
    if (forcedBase_) {   // 'struct S { ... } x;': the type was just parsed
        baseVolatile_ = baseTrailingConst_ = false;
        return std::move(forcedBase_);
    }
    bool vol = false, trailingConst = false;
    while (true) {
        if (cur().is(TK::KW_volatile)) { consume(); vol = true; continue; }
        if (cur().is(TK::KW_const) || cur().is(TK::KW_restrict)) { consume(); continue; }
        break;
    }
    TypePtr t = parseBaseTypeImpl();
    if (t && t->kind == TypeKind::Struct &&
        volatileTypedefs_.count(static_cast<StructType &>(*t).name))
        vol = true;
    // 'int volatile *p' / 'unsigned int const volatile x'
    while (cur().is(TK::KW_volatile) || cur().is(TK::KW_const)) {
        if (cur().is(TK::KW_volatile)) vol = true;
        else trailingConst = true;
        consume();
    }
    baseTrailingConst_ = trailingConst;
    baseVolatile_ = vol;
    return t;
}

TypePtr Parser::parseBaseTypeImpl() {
    bool hasSign    = false;
    bool isUnsigned = false;

    // A bare 'const' on a base type (as opposed to a declarator: '*const' or
    // '&const') is a no-op qualifier here — enforcement of immutability lives
    // on references (parseReferenceType) and local/global declarations
    // (parseVarDeclStmt), matching 'restrict' below which is likewise ignored.
    if (cur().is(TK::KW_const)) { consume(); }
    // 'restrict' and compiler-specific '__restrict' are ignored qualifiers in SafeC
    if (cur().is(TK::KW_restrict)) { consume(); }
    // ('volatile' is consumed and recorded by the parseBaseType wrapper.)
    // C11 '_Atomic' qualifier-prefix form ('_Atomic int', as opposed to the
    // '_Atomic(int)' generic-selection form filtered out at header-import
    // time) — not lexed as a keyword, so it reaches here as a plain
    // identifier. SafeC has no atomic type qualifier; code that casts through
    // it (e.g. std/atomic.sc calling into <stdatomic.h>) just needs it to
    // parse as a no-op, matching const/restrict above.
    if (cur().is(TK::Ident) && cur().text == "_Atomic") { consume(); }
    auto loc = cur().loc;
    // C lets the specifiers of an integer type come in any order, with 'int'
    // optional: 'unsigned', 'long int', 'short unsigned int', ...
    if (cur().is(TK::KW_unsigned) || cur().is(TK::KW_signed) || cur().is(TK::KW_short) ||
        cur().is(TK::KW_long) || cur().is(TK::KW_int) || cur().is(TK::KW_char)) {
        int longs = 0;
        bool isShort = false, isChar = false, isInt = false, more = true;
        while (more) {
            switch (cur().kind) {
            case TK::KW_unsigned: more = !hasSign; if (more) hasSign = isUnsigned = true; break;
            case TK::KW_signed:   more = !hasSign; if (more) hasSign = true; break;
            case TK::KW_short:    more = !isShort && !longs && !isChar; if (more) isShort = true; break;
            case TK::KW_long:     more = longs < 2 && !isShort && !isChar; if (more) ++longs; break;
            case TK::KW_int:      more = !isInt && !isChar; if (more) isInt = true; break;
            case TK::KW_char:     more = !isChar && !isInt && !isShort && !longs; if (more) isChar = true; break;
            default:              more = false; break;
            }
            if (more) consume();
        }
        if (longs == 1 && !hasSign && !isInt && cur().is(TK::KW_double)) {
            diag_.error(loc, "'long double' is not supported; use 'double'");
            consume();
            return makeFloat(64);
        }
        if (isChar)  return isUnsigned ? makeInt(8, false) : makeChar();
        return makeInt(isShort ? 16 : longs ? 64 : 32, !isUnsigned);
    }

    // vec<T, N> — fixed-width SIMD vector type (see std::simd). Contextual,
    // like 'align(N)' elsewhere: 'vec' isn't a reserved keyword (a plain
    // variable/field named 'vec' must keep working), so only treat it as
    // this type constructor when immediately followed by '<'.
    if (cur().isIdent("vec") && peek().is(TK::Lt)) {
        consume(); // 'vec'
        consume(); // '<'
        TypePtr elem = parseType();
        expect(TK::Comma, "expected ',' after vector element type");
        int64_t width = parseArraySizeConst();
        expect(TK::Gt, "expected '>' closing vec<T, N>");
        if (width <= 0) {
            diag_.error(loc, "vector width must be a positive constant");
            width = 1;
        }
        return makeVector(std::move(elem), static_cast<int>(width));
    }

    switch (cur().kind) {
    case TK::KW_void:   consume(); return makeVoid();
    case TK::KW_bool:   consume(); return makeBool();
    case TK::KW_float:  consume(); return makeFloat(32);
    case TK::KW_double: consume(); return makeFloat(64);
    case TK::KW_struct:
    case TK::KW_union: {
        bool isUnion = cur().is(TK::KW_union);
        consume();
        // Inline body (named or anonymous): 'struct { ... }' / 'union { ...
        // }' — most commonly an anonymous struct/union member (see
        // parseStructDecl's field loop, which flags these for flattened
        // member lookup), but 'struct Tag { ... } x;' in type position is
        // also valid C. Reuses parseStructDecl unmodified (so name/'{'/
        // fields/'}' parsing stays in exactly one place) and drains the
        // result into TranslationUnit::decls (see pendingAnonStructs_) so
        // Sema's normal collectStruct()/resolveType() picks it up — this
        // function just returns the placeholder type referencing its name.
        if (cur().is(TK::LBrace) || (cur().is(TK::Ident) && peek().is(TK::LBrace))) {
            auto sd = parseStructDecl(isUnion, /*consumeTrailingSemicolon=*/false);
            if (sd->name.empty())
                sd->name = "__anon_struct_" + std::to_string(anonStructCounter_++);
            std::string bodyName = sd->name;
            pendingAnonStructs_.push_back(std::move(sd));
            return std::make_shared<StructType>(bodyName, isUnion);
        }
        std::string name;
        if (cur().is(TK::Ident)) { name = cur().text; consume(); }
        else diag_.error(cur().loc, isUnion ? "expected union name" : "expected struct name");
        // Create a named struct/union type (to be resolved by sema)
        auto st = std::make_shared<StructType>(name, isUnion);
        // 'struct Box<int>' / 'struct Pair<int, double>' — a reference to a
        // generic struct template instantiated with concrete type
        // arguments (see StructType::typeArgs's doc comment). No ambiguity
        // with '<' as less-than here: this is a type-grammar position,
        // which never expects a comparison operator.
        if (cur().is(TK::Lt)) {
            consume();
            while (!atEnd() && !cur().is(TK::Gt) && !cur().is(TK::RShift)) {
                st->typeArgs.push_back(parseType());
                if (!match(TK::Comma)) break;
            }
            expectTypeArgClose();
        }
        return st;
    }
    case TK::KW_enum: {
        consume();
        // Inline body: 'typedef enum { A, B } T;', 'enum { N = 4 } x;'.
        if (cur().is(TK::LBrace) ||
            (cur().is(TK::Ident) && (peek().is(TK::LBrace) || peek().is(TK::Colon)))) {
            auto ed = parseEnumDecl(/*consumeTrailingSemicolon=*/false);
            std::string bodyName = ed->name;
            pendingAnonStructs_.push_back(std::move(ed));
            return std::make_shared<EnumType>(bodyName);
        }
        std::string name = cur().text;
        if (!cur().is(TK::Ident)) {
            diag_.error(cur().loc, "expected enum name");
        } else consume();
        return std::make_shared<EnumType>(name);
    }
    case TK::KW_tuple: {
        // tuple(T1, T2, ...) type syntax
        consume();
        expect(TK::LParen, "expected '(' after 'tuple'");
        std::vector<TypePtr> elems;
        while (!atEnd() && !cur().is(TK::RParen)) {
            elems.push_back(parseType());
            if (!match(TK::Comma)) break;
        }
        expect(TK::RParen, "expected ')' closing tuple type");
        return makeTuple(std::move(elems));
    }
    case TK::KW_fn: {
        // fn ReturnType(ParamType, ...) — safe function pointer type
        consume(); // eat 'fn'
        // A reference/optional return type ('fn ?&T(?&T)') starts with a
        // type prefix that parseBaseType doesn't take; parseType does.
        TypePtr ret;
        if (cur().is(TK::Amp) || cur().is(TK::QuestionAmp) || cur().is(TK::Question) ||
            (cur().is(TK::KW_const) && (peek().is(TK::Amp) || peek().is(TK::QuestionAmp)))) {
            ret = parseType();
        } else {
            ret = parseBaseType();
            ret = parseTypeDeclarator(std::move(ret), baseVolatile_);
        }
        expect(TK::LParen, "expected '(' after 'fn' return type");
        std::vector<TypePtr> params;
        bool variadic = false;
        if (!cur().is(TK::RParen)) {
            do {
                if (cur().is(TK::DotDotDot)) { consume(); variadic = true; break; }
                if (cur().is(TK::KW_void) && peek().is(TK::RParen)) { consume(); break; }
                params.push_back(parseType());
                // allow optional param name (ignored in type context)
                if (cur().is(TK::Ident)) consume();
            } while (match(TK::Comma));
        }
        expect(TK::RParen, "expected ')' closing fn parameter list");
        // 'fn T(Params)' names a function pointer/reference, not a bare
        // function type — wrap it in a &static reference so it matches how
        // Sema types a bare function name used as a value (also &static),
        // letting 'op = square;' and similar assignments type-check.
        return makeReference(makeFunction(std::move(ret), std::move(params), variadic),
                              Region::Static, /*nullable=*/false, /*mut=*/false);
    }
    case TK::KW_typeof: {
        // typeof(expr) — type position; Sema resolves to concrete type
        consume(); // eat 'typeof'
        expect(TK::LParen, "expected '(' after 'typeof'");
        auto e = parseExpr();
        Expr *rawExpr = e.release(); // ownership transferred to TypeofType
        expect(TK::RParen, "expected ')' after typeof expression");
        return std::make_shared<TypeofType>(static_cast<void *>(rawExpr));
    }
    case TK::Ident: {
        std::string name = cur().text;
        consume();
        // Named user type (struct/typedef)
        auto st = std::make_shared<StructType>(name, false);
        // 'Vec<int>' without the 'struct' keyword, for a declared struct
        // name (a type position, so '<' can't be less-than here).
        if (cur().is(TK::Lt) && typeNames_.count(name)) {
            consume();
            while (!atEnd() && !cur().is(TK::Gt) && !cur().is(TK::RShift)) {
                st->typeArgs.push_back(parseType());
                if (!match(TK::Comma)) break;
            }
            expectTypeArgClose();
        }
        return st;
    }
    default:
        if (hasSign) return makeInt(32, !isUnsigned); // 'unsigned' alone → unsigned int
        diag_.error(loc, std::string("expected type, got '") + cur().text + "'");
        return makeError();
    }
}

// Parse a complete type including reference, pointer, array declarators
TypePtr Parser::parseType() {
    declBase_ = nullptr;
    typeTrailingConst_ = false;
    TypePtr t = parseTypeImpl();
    // Everything but a plain 'T *...' shares its whole type ('&stack int a, b').
    if (!lastWasPointer_ || !declBase_) { declBase_ = t; declBaseVolatile_ = typeVolatile_; }
    lastWasPointer_ = false;
    return t;
}

TypePtr Parser::parseNextDeclaratorType() {
    // 'int *p, q, **r;': each declarator brings its own '*'s.
    TypePtr base = declBase_;
    bool vol = declBaseVolatile_;
    TypePtr t = parseTypeDeclarator(base, vol);
    declBase_ = base;
    declBaseVolatile_ = vol;
    return t;
}

TypePtr Parser::parseTypeImpl() {
    lastWasPointer_ = false;
    // 'const' written before the reference sigil, e.g. 'const &stack T'
    // (equivalent to '&stack const T').
    if (cur().is(TK::KW_const) && (peek().is(TK::Amp) || peek().is(TK::QuestionAmp))) {
        consume();
        bool nullable = cur().is(TK::QuestionAmp);
        consume();
        return parseReferenceType(nullable, /*leadingConst=*/true);
    }
    // 'volatile &T' / 'volatile ?&T' — a reference to volatile T.
    if (cur().is(TK::KW_volatile) && (peek().is(TK::Amp) || peek().is(TK::QuestionAmp))) {
        consume();
        bool nullable = cur().is(TK::QuestionAmp);
        consume();
        return parseReferenceType(nullable, /*leadingConst=*/false, /*leadingVolatile=*/true);
    }
    // ?& (nullable reference)
    if (cur().is(TK::QuestionAmp)) {
        consume();
        return parseReferenceType(true);
    }
    // & (non-null reference)
    if (cur().is(TK::Amp)) {
        consume();
        return parseReferenceType(false);
    }
    // && — the lexer reads two adjacent '&' as one token, so '&&T' (a
    // non-null reference to a non-null reference, e.g. an out-parameter that
    // always receives a reference) arrives here as AmpAmp rather than two
    // Amps. The outer reference is region-less, exactly as '& &T' would be.
    if (cur().is(TK::AmpAmp)) {
        consume();
        TypePtr inner = parseReferenceType(false);
        return makeReference(std::move(inner), Region::Extern, /*nullable=*/false,
                             /*mutable=*/true, "", /*pointeeVolatile=*/false);
    }
    // ?T (optional type) — '?' not followed by '&'
    if (cur().is(TK::Question)) {
        consume();
        // '?[]T': an optional slice.
        if (cur().is(TK::LBracket) && peek().is(TK::RBracket))
            return makeOptional(parseType());
        // '?fn R(Args)': a nullable function reference (an optional
        // callback) -- the '?&' form of the reference a 'fn' type is, so it
        // takes null, a function name or a 'fn' value, and is read with
        // match / is_null() like any '?&T'.
        if (cur().is(TK::KW_fn)) {
            TypePtr f = parseType();
            if (f && f->kind == TypeKind::Reference) {
                auto &rt = static_cast<ReferenceType &>(*f);
                return makeReference(rt.base, rt.region, /*nullable=*/true, rt.mut, rt.arenaName);
            }
            return makeOptional(std::move(f));
        }
        TypePtr inner = parseBaseType();
        inner = parseTypeDeclarator(std::move(inner), baseVolatile_);
        return makeOptional(std::move(inner));
    }
    // []T (slice type, parse-only)
    if (cur().is(TK::LBracket) && peek().is(TK::RBracket)) {
        consume(); consume(); // consume '[' ']'
        // '[]const T': a read-only view (no writes through it). '[]T'
        // converts to it implicitly, not the other way.
        bool constElem = false;
        if (cur().is(TK::KW_const) && !peek().is(TK::Amp) && !peek().is(TK::QuestionAmp)) {
            consume();
            constElem = true;
        }
        TypePtr elem = parseType();
        typeVolatile_ = false;
        return makeSlice(std::move(elem), constElem);
    }
    // Base type
    TypePtr base = parseBaseType();

    // Pointer / array suffixes
    TypePtr plain = base;
    bool plainVolatile = baseVolatile_, trailingConst = baseTrailingConst_;
    bool pointer = cur().is(TK::Star);
    TypePtr full = parseTypeDeclarator(std::move(base), baseVolatile_);
    declBase_ = plain;
    declBaseVolatile_ = plainVolatile;
    lastWasPointer_ = pointer;
    typeTrailingConst_ = trailingConst;
    return full;
}

// Parses a small constant integer expression: literals combined with the
// usual arithmetic operators and parentheses. This covers array sizes that
// come from preprocessor macros like '#define N (A * B)', which expand to
// a token sequence rather than a single literal.
int64_t Parser::parseArraySizeConst() {
    // Precedence-climbing over +/- (prec 1) and * / % (prec 2).
    std::function<int64_t(int)> parseLevel = [&](int minPrec) -> int64_t {
        int64_t lhs;
        if (cur().is(TK::Minus)) { consume(); lhs = -parseLevel(3); }
        else if (cur().is(TK::LParen)) {
            consume();
            lhs = parseLevel(1);
            expect(TK::RParen, "expected ')' in array size expression");
        } else if (cur().is(TK::IntLit)) {
            lhs = cur().intVal;
            consume();
        } else {
            diag_.error(cur().loc, "expected constant expression for array size");
            lhs = -1;
        }

        for (;;) {
            int prec = 0;
            if (cur().is(TK::Plus) || cur().is(TK::Minus)) prec = 1;
            else if (cur().is(TK::Star) || cur().is(TK::Slash) || cur().is(TK::Percent)) prec = 2;
            if (prec == 0 || prec < minPrec) break;

            TK op = cur().kind;
            consume();
            int64_t rhs = parseLevel(prec + 1);
            switch (op) {
            case TK::Plus:    lhs = lhs + rhs; break;
            case TK::Minus:   lhs = lhs - rhs; break;
            case TK::Star:    lhs = lhs * rhs; break;
            case TK::Slash:   lhs = rhs != 0 ? lhs / rhs : 0; break;
            case TK::Percent: lhs = rhs != 0 ? lhs % rhs : 0; break;
            default: break;
            }
        }
        return lhs;
    };
    return parseLevel(1);
}

int64_t Parser::parseArraySize(Expr **outSizeExpr) {
    *outSizeExpr = nullptr;

    // Scan ahead to the matching ']' (tracking nested brackets) to decide
    // whether this is pure literal arithmetic (the fast, common path) or
    // contains an identifier/call that needs deferred const-eval.
    bool literalOnly = true;
    {
        int depth = 0;
        for (size_t i = pos_; ; ++i) {
            const Token &t = toks_[i];
            if (t.is(TK::LBracket)) { depth++; continue; }
            if (t.is(TK::RBracket)) { if (depth == 0) break; depth--; continue; }
            if (t.is(TK::Eof)) { literalOnly = false; break; }
            if (!(t.is(TK::IntLit) || t.is(TK::Plus) || t.is(TK::Minus) ||
                  t.is(TK::Star) || t.is(TK::Slash) || t.is(TK::Percent) ||
                  t.is(TK::LParen) || t.is(TK::RParen))) {
                literalOnly = false;
            }
        }
    }
    if (literalOnly) return parseArraySizeConst();

    // General path: named constant or consteval function call, e.g.
    // 'int arr[square(3)]'. Resolved later by resolveArraySizes() once
    // function bodies are available for the const-eval interpreter.
    ExprPtr e = parseTernaryExpr();
    *outSizeExpr = e.get();
    pendingArraySizeExprs_.push_back(std::move(e));
    return -1;
}

TypePtr Parser::parseArrayDeclaratorSuffix(TypePtr base) {
    std::vector<std::pair<int64_t, Expr *>> dims;
    while (cur().is(TK::LBracket)) {
        consume();
        int64_t sz = -1;
        Expr *sizeExpr = nullptr;
        if (!cur().is(TK::RBracket)) {
            auto loc = cur().loc;
            bool had = diag_.hasErrors();
            sz = parseArraySize(&sizeExpr);
            if (!sizeExpr && sz < 0) {
                if (had == diag_.hasErrors()) diag_.error(loc, "array size must not be negative");
                sz = 1;
            }
        }
        expect(TK::RBracket, "expected ']'");
        dims.emplace_back(sz, sizeExpr);
    }
    // Build from the last-parsed dimension inward so the first bracket ends
    // up outermost (see header comment for why naive left-to-right wrapping
    // gets this backwards).
    for (auto it = dims.rbegin(); it != dims.rend(); ++it)
        base = makeArray(std::move(base), it->first, it->second);
    return base;
}

TypePtr Parser::parseTypeDeclarator(TypePtr base, bool baseVolatile) {
    // C-style pointer: T* or T* const / T* restrict / T* volatile. A
    // 'volatile' qualifies whatever sits to its left: the base type for the
    // first '*' ('volatile T*' — pointer to volatile), the previous pointer
    // for each later one ('T* volatile*'), or, after the last '*', the
    // declared object itself (reported through typeVolatile_).
    bool vol = baseVolatile;
    while (cur().is(TK::Star)) {
        consume();
        bool isConst = false, nextVol = false;
        while (true) {
            if (cur().is(TK::KW_const))    { consume(); isConst = true; continue; }
            if (cur().is(TK::KW_restrict)) { consume(); continue; } // ignored in SafeC
            if (cur().is(TK::KW_volatile)) { consume(); nextVol = true; continue; }
            break;
        }
        base = makePointer(std::move(base), isConst, vol);
        vol = nextVol;
    }
    // Array: T[N]
    base = parseArrayDeclaratorSuffix(std::move(base));
    typeVolatile_ = vol;
    return base;
}

// Parse <T: Constraint1 + Constraint2, U, ...>
// A trait name in a bound or supertrait list: 'Map' or 'std::Map'. Traits
// are looked up by their plain name, so the namespace is dropped.
std::string Parser::parseTraitName() {
    std::string name = cur().text;
    consume();
    while (cur().is(TK::ColonColon) && peek().is(TK::Ident)) {
        consume();
        name = cur().text;
        consume();
    }
    return name;
}

std::vector<GenericParam> Parser::parseGenericParams() {
    std::vector<GenericParam> params;
    expect(TK::Lt, "expected '<' after 'generic'");
    while (!atEnd() && !cur().is(TK::Gt)) {
        GenericParam p;
        p.name = cur().text;
        if (!cur().is(TK::Ident)) {
            diag_.error(cur().loc, "expected generic parameter name");
        } else consume();
        // T... — variadic type pack
        if (cur().is(TK::DotDotDot)) {
            consume();
            p.isPack = true;
        }
        if (cur().is(TK::Colon)) {
            consume();
            // Stacked constraints: 'T: Numeric + Indexed + Pointer'.
            do {
                if (!cur().is(TK::Ident)) {
                    diag_.error(cur().loc, "expected constraint name");
                    break;
                }
                p.constraints.push_back(parseTraitName());
            } while (match(TK::Plus));
        }
        params.push_back(std::move(p));
        if (!match(TK::Comma)) break;
    }
    expect(TK::Gt, "expected '>' closing generic parameter list");
    return params;
}

// ─────────────────────────────────────────────────────────────────────────────
// TOP-LEVEL DECLARATIONS
// ─────────────────────────────────────────────────────────────────────────────

bool Parser::tryParseCStyleFuncPtrDeclarator(TypePtr retType, std::string &outName,
                                              TypePtr &outType) {
    if (!cur().is(TK::LParen)) return false;
    size_t savedPos  = pos_;
    size_t diagMark  = diag_.checkpoint();

    consume(); // '('
    if (!cur().is(TK::Star)) { pos_ = savedPos; diag_.discardSince(diagMark); return false; }
    consume(); // '*'
    // The declarator name: accept any identifier-shaped token, not just
    // TK::Ident — SafeC keywords ('fn', 'stack', 'match', ...) are common,
    // unremarkable C parameter/variable names ('int (*fn)(int)' is the
    // single most natural name for a callback parameter), and unlike
    // expression contexts there's no other grammar production this could
    // be confused with: '(*' only ever starts this declarator pattern.
    bool nameIsIdentShaped = !cur().text.empty() &&
        (std::isalpha((unsigned char)cur().text[0]) || cur().text[0] == '_');
    if (!nameIsIdentShaped) { pos_ = savedPos; diag_.discardSince(diagMark); return false; }
    std::string name = cur().text;
    consume();
    // 'int (*table[4])(int)': an array of function pointers
    TypePtr slot = makeVoid();   // stands for the function pointer
    TypePtr dims = cur().is(TK::LBracket) ? parseArrayDeclaratorSuffix(slot) : slot;
    if (!cur().is(TK::RParen)) { pos_ = savedPos; diag_.discardSince(diagMark); return false; }
    consume(); // ')'
    if (!cur().is(TK::LParen)) { pos_ = savedPos; diag_.discardSince(diagMark); return false; }
    consume(); // '(' — start of the function's own parameter list

    std::vector<TypePtr> params;
    bool variadic = false;
    if (cur().is(TK::KW_void) && peek().is(TK::RParen)) {
        consume();
    } else if (!cur().is(TK::RParen)) {
        do {
            if (cur().is(TK::DotDotDot)) { consume(); variadic = true; break; }
            params.push_back(parseType());
            if (cur().is(TK::Ident)) consume(); // optional param name, ignored in type position
        } while (match(TK::Comma));
    }
    expect(TK::RParen, "expected ')' closing function-pointer parameter list");

    outName = std::move(name);
    outType = makeReference(makeFunction(std::move(retType), std::move(params), variadic),
                             Region::Static, /*nullable=*/false, /*mut=*/false);
    if (dims->kind == TypeKind::Array) {
        Type *inner = dims.get();
        while (static_cast<ArrayType *>(inner)->element->kind == TypeKind::Array)
            inner = static_cast<ArrayType *>(inner)->element.get();
        static_cast<ArrayType *>(inner)->element = outType;
        outType = dims;
    }
    return true;
}

void Parser::mergeWasmAttrs(GnuAttrs &into, const GnuAttrs &from) {
    if (from.hasExportName) { into.hasExportName = true; into.exportName = from.exportName; }
    if (!from.importModule.empty()) into.importModule = from.importModule;
    if (!from.importName.empty())   into.importName   = from.importName;
}

// Only fills fields the attributes name, so prefix and suffix attribute
// groups on the same declaration combine.
void Parser::applyWasmAttrs(FunctionDecl &fn, const GnuAttrs &a) {
    if (a.hasExportName)
        fn.wasmExportName = a.exportName.empty() ? fn.name : a.exportName;
    if (!a.importModule.empty()) fn.wasmImportModule = a.importModule;
    if (!a.importName.empty())   fn.wasmImportName   = a.importName;
}

bool Parser::parseGnuAttributes(GnuAttrs &out) {
    auto unquote = [](std::string s) {
        if (s.size() >= 2 && s.front() == '"' && s.back() == '"') s = s.substr(1, s.size() - 2);
        return s;
    };
    bool any = false;
    while (cur().isIdent("__attribute__") || cur().isIdent("__attribute")) {
        any = true;
        consume();
        expect(TK::LParen, "expected '(' after __attribute__");
        expect(TK::LParen, "expected '((' after __attribute__");

        while (!atEnd() && !cur().is(TK::RParen)) {
            // Attribute name: any identifier-shaped token, including ones
            // that collide with existing SafeC/C keywords (e.g. 'const',
            // 'packed', 'pure', 'noreturn' are all valid GCC attribute
            // names too, and still keyword tokens here, not TK::Ident).
            if (cur().text.empty() ||
                !(std::isalpha((unsigned char)cur().text[0]) || cur().text[0] == '_')) {
                break; // defensive: not attribute-name shaped, stop rather than loop forever
            }
            std::string attrName = cur().text;
            consume();
            // Normalize GCC's '__name__' spelling to plain 'name'
            if (attrName.size() > 4 && attrName.substr(0, 2) == "__" &&
                attrName.substr(attrName.size() - 2) == "__") {
                attrName = attrName.substr(2, attrName.size() - 4);
            }

            std::vector<std::string> args;
            if (cur().is(TK::LParen)) {
                consume();
                int depth = 1;
                std::string curArg;
                while (!atEnd() && depth > 0) {
                    if (cur().is(TK::LParen)) { depth++; curArg += "("; consume(); continue; }
                    if (cur().is(TK::RParen)) {
                        depth--;
                        consume();
                        if (depth == 0) break;
                        curArg += ")";
                        continue;
                    }
                    if (cur().is(TK::Comma) && depth == 1) {
                        args.push_back(curArg); curArg.clear(); consume(); continue;
                    }
                    if (cur().is(TK::StringLit)) curArg += "\"" + cur().text + "\"";
                    else if (cur().is(TK::IntLit)) curArg += std::to_string(cur().intVal);
                    else curArg += cur().text;
                    consume();
                }
                args.push_back(curArg);
            }

            // Map the common, semantically-meaningful attributes onto
            // SafeC's native equivalents; everything else (deprecated,
            // unused, used, visibility, format, nonnull, hot,
            // constructor, destructor, may_alias, vector_size, mode, ...)
            // is accepted syntactically and dropped — there's no SafeC
            // equivalent, and erroring on them would defeat the point of
            // tolerating this GCC/Clang extension at all.
            if (attrName == "always_inline" || attrName == "gnu_inline" ||
                attrName == "artificial") {
                out.hasInline = true;
                if (attrName == "always_inline") out.hasAlwaysInline = true;
            } else if (attrName == "noinline") {
                out.hasNoInline = true;
            } else if (attrName == "cold") {
                out.hasCold = true;
            } else if (attrName == "target") {
                std::string t = args.empty() ? "" : args[0];
                if (t.size() >= 2 && t.front() == '"' && t.back() == '"') t = t.substr(1, t.size() - 2);
                out.targetAttr = t;
            } else if (attrName == "noreturn") {
                out.hasNoReturn = true;
            } else if (attrName == "weak") {
                out.hasWeak = true;
            } else if (attrName == "const" || attrName == "pure") {
                out.hasPure = true;
            } else if (attrName == "packed") {
                out.hasPacked = true;
            } else if (attrName == "warn_unused_result" || attrName == "nodiscard") {
                out.hasMustUse = true;
            } else if (attrName == "aligned") {
                if (!args.empty() && !args[0].empty() &&
                    std::isdigit((unsigned char)args[0][0])) {
                    out.alignment = std::atoi(args[0].c_str());
                } else if (out.alignment == 0) {
                    out.alignment = 16; // bare '__attribute__((aligned))': GCC picks the
                                         // target's max useful alignment; 16 is a reasonable default
                }
            } else if (attrName == "section") {
                if (!args.empty()) out.sectionName = unquote(args[0]);
            } else if (attrName == "export_name") {
                out.hasExportName = true;
                if (!args.empty()) out.exportName = unquote(args[0]);
            } else if (attrName == "import_module") {
                if (!args.empty()) out.importModule = unquote(args[0]);
            } else if (attrName == "import_name") {
                if (!args.empty()) out.importName = unquote(args[0]);
            }

            if (cur().is(TK::Comma)) { consume(); continue; }
            break;
        }
        expect(TK::RParen, "expected ')' to close __attribute__ list");
        expect(TK::RParen, "expected '))' to close __attribute__");
    }
    return any;
}

std::unique_ptr<TranslationUnit> Parser::parseTranslationUnit() {
    auto tu = std::make_unique<TranslationUnit>();
    while (!atEnd()) {
        auto decl = parseTopLevelDecl();
        // Bodies written inside the declaration ('struct { union { ... }; }',
        // 'typedef struct { ... } T;') come before it, so its types resolve,
        // and after the declarations they name in turn.
        for (auto &sd : pendingAnonStructs_) tu->decls.push_back(std::move(sd));
        pendingAnonStructs_.clear();
        if (decl) tu->decls.push_back(std::move(decl));
        for (auto &d : extraDecls_) tu->decls.push_back(std::move(d));
        extraDecls_.clear();
        // Flush right here rather than once at EOF: collectDecls()/checkDecl()
        // process tu->decls in a single forward pass (Sema.cpp), so a
        // 'namespace std { typedef ...; }' block's contents must land at the
        // point in decl order where the block actually appeared, not after
        // every other top-level decl in the file — otherwise a plain
        // top-level function using a std-namespaced typedef that textually
        // precedes it would see the typedef still unregistered, since the
        // typedef's TypeAlias decl wouldn't be collected until later.
        if (!pendingNamespaceDecls_.empty()) {
            for (auto &nd : pendingNamespaceDecls_) tu->decls.push_back(std::move(nd));
            pendingNamespaceDecls_.clear();
        }
    }
    tu->arraySizeExprs = std::move(pendingArraySizeExprs_);
    return tu;
}

// namespace X { decl* } — see the pendingNamespaceDecls_ comment in Parser.h
// for why this doesn't return through the normal DeclPtr path. Nested
// namespaces ('namespace a { namespace b { ... } }') fall out naturally:
// the recursive parseTopLevelDecl() call for 'namespace b' pushes its own
// (already fully "a::b"-qualified) decls into pendingNamespaceDecls_ and
// returns nullptr, so the outer loop here just skips it.
void Parser::parseNamespaceDecl() {
    consume(); // 'namespace'
    if (!cur().is(TK::Ident)) {
        diag_.error(cur().loc, "expected namespace name after 'namespace'");
        syncToDecl();
        return;
    }
    std::string name = cur().text;
    consume();
    expect(TK::LBrace, "expected '{' after namespace name");

    namespaceStack_.push_back(name);
    std::string qualified = namespaceStack_[0];
    for (size_t i = 1; i < namespaceStack_.size(); ++i) qualified += "::" + namespaceStack_[i];

    while (!atEnd() && !cur().is(TK::RBrace)) {
        auto decl = parseTopLevelDecl();
        std::vector<DeclPtr> all;
        for (auto &sd : pendingAnonStructs_) all.push_back(std::move(sd));
        pendingAnonStructs_.clear();
        if (decl) all.push_back(std::move(decl));
        for (auto &d : extraDecls_) all.push_back(std::move(d));
        extraDecls_.clear();
        for (auto &d : all) {
            if (d->docNamespace.empty()) d->docNamespace = qualified;
            if (d->kind == DeclKind::Function) {
                static_cast<FunctionDecl &>(*d).namespaceName = qualified;
            } else if (d->kind == DeclKind::GlobalVar) {
                static_cast<GlobalVarDecl &>(*d).namespaceName = qualified;
            }
            pendingNamespaceDecls_.push_back(std::move(d));
        }
    }
    expect(TK::RBrace, "expected '}' to close namespace");
    match(TK::Semicolon); // tolerate an optional trailing ';'
    namespaceStack_.pop_back();
}

DeclPtr Parser::parseTopLevelDecl() {

    // GNU/Clang '__attribute__((...))' in prefix position (before the rest
    // of the declaration) — see GnuAttrs / parseGnuAttributes for why this
    // is tolerated rather than rejected. Merged into the existing qualifier
    // locals below once they're in scope; also re-checked inside the
    // qualifier loop so it can appear interspersed with const/static/etc.
    GnuAttrs gnuAttrs;
    parseGnuAttributes(gnuAttrs);

    // must_use keyword prefix (C-style: `must_use int fn(...)`)
    bool isMustUse = gnuAttrs.hasMustUse;
    if (cur().is(TK::KW_must_use)) { isMustUse = true; consume(); }

    // packed struct
    bool isPacked = gnuAttrs.hasPacked;
    if (cur().is(TK::KW_packed)) { consume(); isPacked = true; }

    // struct / union
    if (cur().is(TK::KW_struct) || cur().is(TK::KW_union)) {
        bool isUnion = cur().is(TK::KW_union);
        consume();
        // 'struct __attribute__((packed)) Foo { ... }' — tag-position attrs
        {
            GnuAttrs tagAttrs;
            if (parseGnuAttributes(tagAttrs)) isPacked = isPacked || tagAttrs.hasPacked;
        }
        // Is this a standalone struct decl or a function returning struct?
        if (peek().is(TK::LBrace) || (cur().is(TK::Ident) && peek().is(TK::LBrace))) {
            auto sd = parseStructDecl(isUnion, /*consumeTrailingSemicolon=*/false);
            if (isPacked && sd && sd->kind == DeclKind::Struct)
                static_cast<StructDecl&>(*sd).isPacked = true;
            // Trailing '} __attribute__((packed));' — suffix-position attrs
            GnuAttrs trailingAttrs;
            if (parseGnuAttributes(trailingAttrs) && trailingAttrs.hasPacked &&
                sd && sd->kind == DeclKind::Struct) {
                static_cast<StructDecl&>(*sd).isPacked = true;
            }
            // 'struct S { ... } x, *p;'
            if (sd && startsDeclarator()) {
                if (sd->name.empty()) sd->name = "__anon_struct_" + std::to_string(anonStructCounter_++);
                forcedBase_ = std::make_shared<StructType>(sd->name, isUnion);
                pendingAnonStructs_.push_back(std::move(sd));
                return parseFunctionOrGlobalVar(false, false, false, false, false, {});
            }
            match(TK::Semicolon);
            return sd;
        }
        // 'struct T;' — a forward declaration
        if (cur().is(TK::Ident) && peek().is(TK::Semicolon)) {
            auto loc = cur().loc;
            std::string name = cur().text;
            consume(); consume();
            typeNames_.insert(name);
            return std::make_unique<TypeAliasDecl>(name, std::make_shared<StructType>(name, isUnion), loc);
        }
        // Otherwise it's a function/var decl starting with struct T
        // Back up one and let the general path handle it
        --pos_;
    }

    // enum (with optional underlying type: enum Foo : uint8 { ... })
    if (cur().is(TK::KW_enum)) {
        consume();
        if (cur().is(TK::LBrace) ||
            (cur().is(TK::Ident) && (peek().is(TK::LBrace) || peek().is(TK::Colon)))) {
            auto ed = parseEnumDecl(/*consumeTrailingSemicolon=*/false);
            if (startsDeclarator()) {
                forcedBase_ = std::make_shared<EnumType>(ed->name);
                pendingAnonStructs_.push_back(std::move(ed));
                return parseFunctionOrGlobalVar(false, false, false, false, false, {});
            }
            match(TK::Semicolon);
            return ed;
        }
        --pos_;
    }

    // newtype Name = BaseType;
    if (cur().is(TK::KW_newtype)) {
        consume();
        auto loc = cur().loc;
        std::string name = cur().text;
        expect(TK::Ident, "expected newtype name");
        expect(TK::Eq, "expected '=' in newtype declaration");
        TypePtr base = parseType();
        expect(TK::Semicolon);
        typeNames_.insert(name);
        return std::make_unique<NewtypeDecl>(std::move(name), std::move(base), loc);
    }

    // trait Name { RetType method(Params); ... }
    if (cur().is(TK::KW_trait)) return parseTraitDecl();

    // namespace X { ... }
    if (cur().is(TK::KW_namespace)) { parseNamespaceDecl(); return nullptr; }

    // region
    if (cur().is(TK::KW_region)) { consume(); return parseRegionDecl(); }

    // typedef
    if (cur().is(TK::KW_typedef)) return parseTypedef();

    // static_assert at top level
    if (cur().is(TK::KW_static_assert)) return parseStaticAssertDecl();

    // generic<T: C> ...
    std::vector<GenericParam> genericParams;
    if (cur().is(TK::KW_generic)) {
        consume();
        genericParams = parseGenericParams();

        // generic<T> struct Name { ... } — a generic struct *template*
        // (see StructDecl::genericParams in AST.h; this is the first
        // parser path that ever actually populates it — every struct
        // parsed via the plain 'struct Name { ... }' branch above this
        // 'generic<...>' block, which runs *before* the 'generic' token
        // is even checked, never reaches here). Field/method types
        // referencing 'T' resolve to TypeKind::Generic (see parseBaseType's
        // bare-identifier case) the same way a generic function's
        // parameter types already do — Sema::instantiateGenericStruct
        // substitutes them per concrete instantiation, exactly like
        // cloneFunctionDecl already does for generic functions.
        // Disambiguate from 'generic<T> struct Vec someFn(...)' — a
        // generic *function* whose return type merely starts with a
        // plain (non-generic) 'struct Vec' reference. Same lookahead the
        // ordinary (non-generic-prefixed) struct/union branch above uses:
        // only a '{' (an actual body) right after the name means this
        // 'struct'/'union' token is introducing a declaration, not just a
        // type mention.
        if ((cur().is(TK::KW_struct) || cur().is(TK::KW_union)) &&
            (peek().is(TK::LBrace) || (peek().is(TK::Ident) && peek(2).is(TK::LBrace)))) {
            bool isUnion = cur().is(TK::KW_union);
            consume();
            auto sd = parseStructDecl(isUnion);
            if (sd && sd->kind == DeclKind::Struct)
                static_cast<StructDecl &>(*sd).genericParams = std::move(genericParams);
            return sd;
        }
    }

    // Qualifiers
    bool isConst    = false;
    bool isConsteval = false;
    bool isInline   = gnuAttrs.hasInline;
    bool isExtern   = false;
    bool isStatic   = false;
    // Bare-metal / effect system attributes
    bool isNaked     = false;
    bool isInterrupt = false;
    bool isNoReturn  = gnuAttrs.hasNoReturn;
    bool isPure      = gnuAttrs.hasPure;
    bool isWeak      = gnuAttrs.hasWeak;
    bool isAlwaysInline = gnuAttrs.hasAlwaysInline;
    bool isNoInline = gnuAttrs.hasNoInline;
    bool isCold = gnuAttrs.hasCold;
    std::string targetAttr = gnuAttrs.targetAttr;
    bool isVolatile    = false;
    bool isAtomic      = false;
    bool isThreadLocal = false;
    bool isConstinit   = false;
    std::string sectionName = gnuAttrs.sectionName;
    std::string callingConv;
    int alignment = gnuAttrs.alignment;

    while (true) {
        if (cur().isIdent("__attribute__") || cur().isIdent("__attribute")) {
            GnuAttrs more;
            parseGnuAttributes(more);
            isInline    = isInline    || more.hasInline;
            isNoReturn  = isNoReturn  || more.hasNoReturn;
            isPure      = isPure      || more.hasPure;
            isWeak      = isWeak      || more.hasWeak;
            isAlwaysInline = isAlwaysInline || more.hasAlwaysInline;
            isNoInline  = isNoInline  || more.hasNoInline;
            isCold      = isCold      || more.hasCold;
            if (!more.targetAttr.empty()) targetAttr = more.targetAttr;
            isMustUse   = isMustUse   || more.hasMustUse;
            isPacked    = isPacked    || more.hasPacked;
            if (more.alignment > 0) alignment = more.alignment;
            if (!more.sectionName.empty()) sectionName = more.sectionName;
            mergeWasmAttrs(gnuAttrs, more);
            continue;
        }
        if (cur().isIdent("align") && peek().is(TK::LParen)) {
            consume(); // consume 'align'
            expect(TK::LParen, "expected '(' after align");
            if (cur().is(TK::IntLit)) { alignment = (int)cur().intVal; consume(); }
            else diag_.error(cur().loc, "expected integer alignment value");
            expect(TK::RParen, "expected ')' after alignment value");
            continue;
        }
        if (!constStartsReference() && match(TK::KW_const)) { isConst = true; continue; }
        if (match(TK::KW_consteval)) { isConsteval = true; continue; }
        if (match(TK::KW_constinit)) { isConstinit  = true; continue; }
        if (match(TK::KW_inline))    { isInline    = true; continue; }
        if (match(TK::KW_extern))    { isExtern    = true; continue; }
        if (match(TK::KW_static))    { isStatic    = true; continue; }
        if (match(TK::KW_naked))     { isNaked     = true; continue; }
        if (match(TK::KW_interrupt)) { isInterrupt = true; continue; }
        if (match(TK::KW_noreturn))  { isNoReturn  = true; continue; }
        if (match(TK::KW_pure))      { isPure      = true; continue; }
        if (match(TK::KW_volatile))  { isVolatile  = true; continue; }
        if (match(TK::KW_atomic))    { isAtomic    = true; continue; }
        if (match(TK::KW_thread_local)) { isThreadLocal = true; continue; }
        if (match(TK::KW_stdcall))   { callingConv = "stdcall";  continue; }
        if (match(TK::KW_cdecl))     { callingConv = "cdecl";    continue; }
        if (match(TK::KW_fastcall))  { callingConv = "fastcall"; continue; }
        if (cur().is(TK::KW_section)) {
            consume(); // consume 'section'
            expect(TK::LParen, "expected '(' after section");
            if (cur().is(TK::StringLit)) {
                sectionName = cur().text;
                consume();
            } else {
                diag_.error(cur().loc, "expected string literal for section name");
            }
            expect(TK::RParen, "expected ')' after section name");
            continue;
        }
        break;
    }

    if (!isTypeStart()) {
        diag_.error(cur().loc, std::string("unexpected token '") + cur().text + "' at top level");
        consume();
        return nullptr;
    }

    auto decl = parseFunctionOrGlobalVar(isConst, isConsteval, isInline, isExtern, isStatic,
                                         std::move(genericParams));
    if (isMustUse && decl && decl->kind == DeclKind::Function)
        static_cast<FunctionDecl&>(*decl).isMustUse = true;
    // Propagate bare-metal attrs to FunctionDecl
    if (decl && decl->kind == DeclKind::Function) {
        auto &fn = static_cast<FunctionDecl&>(*decl);
        fn.isNaked     = isNaked;
        fn.isInterrupt = isInterrupt;
        // OR rather than overwrite: parseFunctionDecl may already have set
        // these from a suffix '__attribute__((...))' after the parameter
        // list (e.g. 'void f(void) __attribute__((noreturn));') — a plain
        // assignment here would silently clobber that back to false/empty.
        fn.isNoReturn  = fn.isNoReturn  || isNoReturn;
        fn.isPure      = fn.isPure      || isPure;
        fn.isWeak      = fn.isWeak      || isWeak;
        fn.isAlwaysInline = fn.isAlwaysInline || isAlwaysInline;
        fn.isNoInline  = fn.isNoInline  || isNoInline;
        fn.isCold      = fn.isCold      || isCold;
        if (fn.targetAttr.empty()) fn.targetAttr = targetAttr;
        fn.sectionName = fn.sectionName.empty() ? sectionName : fn.sectionName;
        fn.callingConv = callingConv;
        applyWasmAttrs(fn, gnuAttrs);
    }
    // Propagate volatile/atomic/thread_local/section to every GlobalVarDecl
    auto applyToGlobal = [&](Decl &d) {
        if (d.kind != DeclKind::GlobalVar) return;
        auto &gv = static_cast<GlobalVarDecl&>(d);
        // A leading 'volatile' modifier was consumed above, before the
        // type: it qualifies the base type, so 'volatile int *p' marks the
        // pointee (not the pointer variable) volatile, as in C.
        if (isVolatile && qualifyBaseVolatile(gv.type)) gv.isVolatile = true;
        gv.isAtomic      = isAtomic;
        gv.isThreadLocal = isThreadLocal;
        // OR/fallback rather than overwrite — a suffix '__attribute__((...))'
        // after the declarator may already have set these (see the
        // 'Global variable' branch above).
        gv.sectionName   = gv.sectionName.empty() ? sectionName : gv.sectionName;
        gv.alignment     = gv.alignment > 0 ? gv.alignment : alignment;
        gv.isConstinit   = isConstinit;
    };
    if (decl) applyToGlobal(*decl);
    for (auto &d : extraDecls_) applyToGlobal(*d);
    return decl;
}

// A leading 'const' qualifies the base type (see the KW_const case in
// parseStmt): the declared object is itself const only when no pointer
// declarator follows. 'const char* p' and 'const char* names[4]' are
// mutable pointers (and arrays of them) to const data, as in C.
static bool leadingConstMakesObjectConst(const TypePtr &t) {
    const Type *cur = t.get();
    while (cur && cur->kind == TypeKind::Array)
        cur = static_cast<const ArrayType *>(cur)->element.get();
    return !(cur && cur->kind == TypeKind::Pointer);
}

DeclPtr Parser::parseFunctionOrGlobalVar(bool isConst, bool isConsteval,
                                          bool isInline, bool isExtern, bool isStatic,
                                          std::vector<GenericParam> genericParams) {
    auto loc = cur().loc;
    TypePtr retType = parseType();
    if (!retType) return nullptr;
    bool objectVolatile = typeVolatile_;
    if (typeTrailingConst_) isConst = true;   // 'int const x'
    TypePtr declBase = declBase_;             // for 'T a, *b;'
    bool declBaseVolatile = declBaseVolatile_;

    // C-style function-pointer variable: 'RetType (*name)(Params);' (e.g.
    // 'void (*on_tick)(int);') — a variable of function-pointer-reference
    // type, not a function declaration, so it's handled entirely here
    // rather than falling into the method/'::'/param-list logic below.
    {
        std::string fpName;
        TypePtr fpType;
        if (tryParseCStyleFuncPtrDeclarator(retType, fpName, fpType)) {
            auto gv = std::make_unique<GlobalVarDecl>(std::move(fpName), loc);
            gv->type     = std::move(fpType);
            gv->isConst  = isConst && leadingConstMakesObjectConst(gv->type);
            gv->isStatic = isStatic;
            gv->isExtern = isExtern;
            GnuAttrs suffixAttrs;
            if (parseGnuAttributes(suffixAttrs)) {
                if (suffixAttrs.alignment > 0) gv->alignment = suffixAttrs.alignment;
                if (!suffixAttrs.sectionName.empty()) gv->sectionName = suffixAttrs.sectionName;
            }
            if (match(TK::Eq)) gv->init = parseAssignExpr();
            expect(TK::Semicolon);
            return gv;
        }
    }

    // Expect an identifier for name
    if (!cur().is(TK::Ident)) {
        diag_.error(cur().loc, "expected identifier after type");
        syncToDecl();
        return nullptr;
    }
    std::string name = cur().text;
    consume();

    // Method definition: StructName :: methodName '(' ...
    std::string methodOwner;
    if (cur().is(TK::ColonColon)) {
        consume(); // consume '::'
        methodOwner = name;  // struct name
        if (isWordKeyword(cur())) toks_[pos_].kind = TK::Ident;   // 'T::new', 'T::join': ordinary method names
        if (!cur().is(TK::Ident) && !cur().is(TK::KW_operator)) {
            diag_.error(cur().loc, "expected method name after '::'");
            syncToDecl();
            return nullptr;
        }
        if (cur().is(TK::KW_operator)) {
            // operator overload: Vec2::operator+(Vec2 other)
            consume(); // consume 'operator'
            name = "operator";
            // Collect operator symbol(s)
            if (!cur().is(TK::LParen)) {
                name += cur().text; consume();
                // Two-char operators: ==, !=, <=, >=
                if ((name == "operator=" || name == "operator!" ||
                     name == "operator<" || name == "operator>") &&
                    cur().is(TK::Eq)) {
                    name += cur().text; consume();
                }
            }
        } else {
            name = cur().text;
            consume();
        }
    }

    // Function: name '(' ...
    if (cur().is(TK::LParen)) {
        consume(); // consume '('
        auto fn = parseFunctionDecl(std::move(retType), std::move(name), loc,
                                    isConst, isConsteval, isInline, isExtern,
                                    isStatic, std::move(genericParams));
        if (!methodOwner.empty()) {
            fn->isMethod    = true;
            fn->methodOwner = std::move(methodOwner);
        }
        return fn;
    }

    // Global variable
    // C-style array dimension after name: T name[N]; — same declarator
    // position as local variables and struct fields.
    retType = parseArrayDeclaratorSuffix(std::move(retType));

    auto gv = std::make_unique<GlobalVarDecl>(std::move(name), loc);
    gv->type      = std::move(retType);
    gv->isVolatile = objectVolatile;
    gv->isConst   = isConst && leadingConstMakesObjectConst(gv->type);
    gv->isStatic  = isStatic;
    gv->isExtern  = isExtern;
    // GNU/Clang suffix attributes: 'int x __attribute__((aligned(16)));'
    {
        GnuAttrs suffixAttrs;
        if (parseGnuAttributes(suffixAttrs)) {
            if (suffixAttrs.alignment > 0) gv->alignment = suffixAttrs.alignment;
            if (!suffixAttrs.sectionName.empty()) gv->sectionName = suffixAttrs.sectionName;
        }
    }
    if (match(TK::Eq)) {
        gv->init = parseAssignExpr();
    }
    // 'int a = 1, *p, c[3];'
    while (match(TK::Comma)) {
        declBase_ = declBase;
        declBaseVolatile_ = declBaseVolatile;
        auto l = cur().loc;
        TypePtr t = parseNextDeclaratorType();
        bool vol = typeVolatile_;
        std::string n;
        if (!tryParseCStyleFuncPtrDeclarator(t, n, t)) {
            n = cur().text;
            if (!cur().is(TK::Ident)) {
                diag_.error(cur().loc, "expected variable name");
                break;
            }
            l = cur().loc;
            consume();
            t = parseArrayDeclaratorSuffix(std::move(t));
        }
        auto next = std::make_unique<GlobalVarDecl>(std::move(n), l);
        next->type       = std::move(t);
        next->isVolatile = vol;
        next->isConst    = isConst && leadingConstMakesObjectConst(next->type);
        next->isStatic   = isStatic;
        next->isExtern   = isExtern;
        if (match(TK::Eq)) next->init = parseAssignExpr();
        extraDecls_.push_back(std::move(next));
    }
    expect(TK::Semicolon);
    return gv;
}

std::unique_ptr<FunctionDecl> Parser::parseFunctionDecl(
    TypePtr retType, std::string name, SourceLocation loc,
    bool isConst, bool isConsteval, bool isInline, bool isExtern,
    bool isStatic, std::vector<GenericParam> genericParams)
{
    auto fn = std::make_unique<FunctionDecl>(std::move(name), loc);
    fn->returnType   = std::move(retType);
    fn->isConst      = isConst;
    fn->isConsteval  = isConsteval;
    fn->isInline     = isInline;
    fn->isExtern     = isExtern;
    fn->isStatic     = isStatic;
    fn->genericParams = std::move(genericParams);

    // Parse parameter list (we're past the '(')
    // C-style 'f(void)' means zero parameters, not one void-typed parameter
    // (there's no such thing as a value of type void) — without this check
    // the loop below would parse 'void' as a legitimate param type, and
    // every call site would then mismatch on argument count.
    if (cur().is(TK::KW_void) && peek().is(TK::RParen)) consume();
    while (!atEnd() && !cur().is(TK::RParen)) {
        if (cur().is(TK::DotDotDot)) { consume(); fn->isVariadic = true; break; }
        ParamDecl p;
        match(TK::KW_register);
        p.loc  = cur().loc;
        p.type = parseType();
        p.isVolatile = typeVolatile_;
        // C-style function-pointer parameter: 'void f(int (*cb)(int))'
        if (tryParseCStyleFuncPtrDeclarator(p.type, p.name, p.type)) {
            fn->params.push_back(std::move(p));
            if (!match(TK::Comma)) break;
            continue;
        }
        // T... args — variadic pack parameter
        if (cur().is(TK::DotDotDot)) {
            consume();
            p.isPack = true;
        }
        // Optional parameter name
        if (cur().is(TK::Ident)) {
            p.name = cur().text;
            consume();
        }
        // C-style array parameter suffix: 'T name[N]' (e.g. 'const char*
        // comp_ptrs[16]'). Array parameters decay to pointers at the call
        // boundary just like C, but the declared element/size still needs
        // parsing here or the '[' desyncs the rest of the parameter list.
        p.type = parseArrayDeclaratorSuffix(std::move(p.type));
        fn->params.push_back(std::move(p));
        if (!match(TK::Comma)) break;
    }
    expect(TK::RParen, "expected ')' closing parameter list");

    // GNU/Clang suffix attributes: 'void f(void) __attribute__((noreturn));'
    // They may also follow a const method's 'const' ('T::m() const
    // __attribute__((...)) { ... }'), so the qualifier is taken first.
    if (cur().is(TK::KW_const) && peek(1).is(TK::Ident) &&
        (peek(1).text == "__attribute__" || peek(1).text == "__attribute")) {
        consume();
        fn->isConstMethod = true;
    }
    // 'consume' may be repeated on an out-of-line method definition.
    if (cur().isIdent("consume") && (peek().is(TK::LBrace) || peek().is(TK::Semicolon))) {
        consume();
        fn->isConsume = true;
    }
    {
        GnuAttrs suffixAttrs;
        if (parseGnuAttributes(suffixAttrs)) {
            if (suffixAttrs.hasNoReturn) fn->isNoReturn = true;
            if (suffixAttrs.hasPure)     fn->isPure     = true;
            if (suffixAttrs.hasWeak)     fn->isWeak     = true;
            if (suffixAttrs.hasAlwaysInline) fn->isAlwaysInline = true;
            if (suffixAttrs.hasNoInline) fn->isNoInline = true;
            if (suffixAttrs.hasCold)     fn->isCold = true;
            if (!suffixAttrs.targetAttr.empty()) fn->targetAttr = suffixAttrs.targetAttr;
            if (suffixAttrs.hasMustUse)  fn->isMustUse  = true;
            if (!suffixAttrs.sectionName.empty()) fn->sectionName = suffixAttrs.sectionName;
            applyWasmAttrs(*fn, suffixAttrs);
        }
    }

    // Optional 'const' qualifier after params (for const methods: T::m() const { ... })
    if (cur().is(TK::KW_const)) {
        consume();
        fn->isConstMethod = true;
    }

    // Body or declaration
    if (cur().is(TK::LBrace)) {
        fn->body = parseCompoundStmt();
    } else {
        expect(TK::Semicolon, "expected ';' or '{' after function declaration");
    }
    return fn;
}

std::unique_ptr<StructDecl> Parser::parseStructDecl(bool isUnion, bool consumeTrailingSemicolon) {
    auto loc = cur().loc;
    std::string name;
    if (cur().is(TK::Ident)) { name = cur().text; consume(); typeNames_.insert(name); }

    auto sd = std::make_unique<StructDecl>(std::move(name), loc);
    sd->isUnion = isUnion;

    expect(TK::LBrace, "expected '{' in struct definition");
    int fieldIdx = 0;
    while (!atEnd() && !cur().is(TK::RBrace)) {
        // Peek ahead: if we have "type name (" it's a method declaration,
        // otherwise it's a field declaration.
        // Heuristic: after parsing type + name, check for '('
        auto savedPos = pos_;
        // Thread-safety markers: 'unsafe impl Send + Sync;' promises the
        // type is safe to move to / share between threads although its
        // fields don't show it (a lock wrapping a raw handle);
        // 'impl !Send;' / 'impl !Sync;' withdraw what the fields would
        // give (a window that must stay on its UI thread). See
        // Sema::threadSafety.
        if ((cur().is(TK::KW_unsafe) && peek().isIdent("impl")) || cur().isIdent("impl")) {
            bool isUnsafe = cur().is(TK::KW_unsafe);
            SourceLocation mloc = cur().loc;
            if (isUnsafe) consume();
            consume(); // 'impl'
            do {
                bool neg = match(TK::Bang);
                if (!cur().is(TK::Ident)) { diag_.error(cur().loc, "expected 'Send' or 'Sync' after 'impl'"); break; }
                std::string t = cur().text;
                consume();
                if (t != "Send" && t != "Sync")
                    diag_.error(mloc, "only the marker traits 'Send' and 'Sync' can be implemented explicitly, not '" + t + "'");
                else if (!neg && !isUnsafe)
                    diag_.error(mloc, "'impl " + t + "' is a promise the compiler can't check: write 'unsafe impl " + t + "'");
                sd->threadMarkers.push_back((neg ? "!" : "") + t);
            } while (match(TK::Plus));
            expect(TK::Semicolon, "expected ';' after 'impl' marker");
            continue;
        }
        // 'generic<T> [static] R m(...);' — a method with its own type
        // parameters; 'static T make(...);' — a static method (no self)
        std::vector<GenericParam> memberGenerics;
        if (cur().is(TK::KW_generic)) { consume(); memberGenerics = parseGenericParams(); }
        bool staticMember = false;
        if (cur().is(TK::KW_static)) { consume(); staticMember = true; }

        // Try to parse as method declaration
        TypePtr maybeType = parseType();
        if (isWordKeyword(cur()) && peek().is(TK::LParen)) toks_[pos_].kind = TK::Ident;   // 'new', 'join', ... as method names
        bool fieldVolatile = typeVolatile_;
        TypePtr declBase = declBase_;
        bool declBaseVolatile = declBaseVolatile_;
        bool isMethodDecl = false;
        std::string memberName;

        // C-style function-pointer field: 'RetType (*name)(Params);'
        // (e.g. a vtable/callback-table entry: 'void (*on_tick)(int);').
        {
            TypePtr fpType = maybeType;
            std::string fpName;
            if (tryParseCStyleFuncPtrDeclarator(fpType, fpName, fpType)) {
                FieldDecl fd;
                fd.loc   = toks_[savedPos].loc;
                fd.index = fieldIdx++;
                fd.type  = std::move(fpType);
                fd.name  = std::move(fpName);
                expect(TK::Semicolon, "expected ';' after struct field");
                sd->fields.push_back(std::move(fd));
                if (pos_ == savedPos) consume();
                continue;
            }
        }

        if (cur().is(TK::Ident)) {
            memberName = cur().text;
            // Peek ahead to see if '(' follows (method) or not (field)
            if (peek().is(TK::LParen)) {
                isMethodDecl = true;
            }
        } else if (cur().is(TK::KW_operator)) {
            // operator overload declaration: operator+, operator-, etc.
            isMethodDecl = true;
            consume(); // consume 'operator'
            // Collect the operator symbol (could be +, -, *, /, ==, !=, <, >, <=, >=)
            memberName = "operator";
            if (!cur().is(TK::LParen)) {
                memberName += cur().text;
                consume(); // consume operator symbol
                // Handle two-char operators like ==, !=, <=, >=
                if ((memberName == "operator=" && cur().is(TK::Eq)) ||
                    (memberName == "operator!" && cur().is(TK::Eq)) ||
                    (memberName == "operator<" && cur().is(TK::Eq)) ||
                    (memberName == "operator>" && cur().is(TK::Eq))) {
                    memberName += cur().text; consume();
                }
            }
            // Now fall through to isMethodDecl block — skip the "consume method name" step
            // We already consumed the full operator name
            {
                MethodDecl md;
                md.loc        = cur().loc;
                md.startLoc   = toks_[savedPos].loc;
                md.name       = memberName;
                md.returnType = std::move(maybeType);
                expect(TK::LParen, "expected '(' after operator name");
                if (cur().is(TK::KW_void) && peek().is(TK::RParen)) consume();
                while (!atEnd() && !cur().is(TK::RParen)) {
                    if (cur().is(TK::DotDotDot)) { consume(); break; }
                    ParamDecl p;
                    p.loc  = cur().loc;
                    p.type = parseType();
                    p.isVolatile = typeVolatile_;
                    if (cur().is(TK::Ident)) { p.name = cur().text; consume(); }
                    p.type = parseArrayDeclaratorSuffix(std::move(p.type));
                    md.params.push_back(std::move(p));
                    if (!match(TK::Comma)) break;
                }
                expect(TK::RParen, "expected ')' closing operator parameter list");
                if (cur().is(TK::KW_const)) { consume(); md.isConst = true; }
                expect(TK::Semicolon, "expected ';' after operator declaration");
                sd->methodDecls.push_back(std::move(md));
            }
            continue; // skip the isMethodDecl block below
        }

        if (isMethodDecl) {
            // Method declaration inside struct: T method(params) [const];
            consume(); // consume method name
            consume(); // consume '('
            MethodDecl md;
            md.loc        = cur().loc;
            md.startLoc   = toks_[savedPos].loc;
            md.name       = memberName;
            md.returnType = std::move(maybeType);
            if (cur().is(TK::KW_void) && peek().is(TK::RParen)) consume();
            while (!atEnd() && !cur().is(TK::RParen)) {
                if (cur().is(TK::DotDotDot)) { consume(); break; }
                ParamDecl p;
                p.loc  = cur().loc;
                p.type = parseType();
                p.isVolatile = typeVolatile_;
                if (cur().is(TK::Ident)) { p.name = cur().text; consume(); }
                p.type = parseArrayDeclaratorSuffix(std::move(p.type));
                md.params.push_back(std::move(p));
                if (!match(TK::Comma)) break;
            }
            expect(TK::RParen, "expected ')' closing method parameter list");
            if (cur().is(TK::KW_const)) { consume(); md.isConst = true; }
            // 'consume': the method destroys *self (see MethodDecl::isConsume).
            if (cur().isIdent("consume")) { consume(); md.isConsume = true; }
            if (cur().is(TK::KW_if)) {
                consume();
                expect(TK::LParen, "expected '(' after 'if' in a method declaration");
                md.dropCond = std::shared_ptr<Expr>(parseExpr().release());
                expect(TK::RParen, "expected ')' closing the method's 'if' condition");
                if (md.name != "drop")
                    diag_.error(md.loc, "only drop() can have an 'if (...)' condition (when the type is a Drop type)");
            }
            md.isStatic = staticMember;
            md.genericParams = std::move(memberGenerics);
            if (md.isStatic && md.isConst)
                diag_.error(md.loc, "a static method has no 'self' and can't be 'const'");
            expect(TK::Semicolon, "expected ';' after method declaration");
            sd->methodDecls.push_back(std::move(md));
        } else {
            if (staticMember)
                diag_.error(cur().loc, "'static' applies to methods only, not struct fields");
            if (!memberGenerics.empty())
                diag_.error(cur().loc, "'generic<...>' applies to methods only, not struct fields");
            // Field declaration
            FieldDecl fd;
            fd.loc   = toks_[savedPos].loc;
            fd.index = fieldIdx++;
            fd.type  = std::move(maybeType);
            fd.name  = memberName;
            fd.isVolatile = fieldVolatile;
            // Anonymous struct/union member: 'struct S { union { int a; }; };'
            // — no name follows the (struct/union-typed) field at all, just
            // the terminating ';'. Its own members ('s.a') become reachable
            // on the enclosing struct via StructType::findFieldPath.
            if (memberName.empty() && cur().is(TK::Semicolon) &&
                fd.type && fd.type->kind == TypeKind::Struct) {
                fd.isAnonymous = true;
                fd.name = static_cast<StructType &>(*fd.type).name; // internal only
            } else if (!cur().is(TK::Ident)) {
                diag_.error(cur().loc, "expected field name");
            } else consume();
            // Bitfield: 'unsigned x : 4;' — mutually exclusive with an array
            // declarator in C grammar, so only checked when no '[' follows.
            if (!fd.isAnonymous && cur().is(TK::Colon)) {
                consume();
                fd.bitWidth = static_cast<int>(parseArraySizeConst());
                if (fd.bitWidth < 0) {
                    diag_.error(cur().loc, "bitfield width must be a non-negative constant");
                    fd.bitWidth = 0;
                }
            } else {
                // Optional array size(s)
                fd.type = parseArrayDeclaratorSuffix(std::move(fd.type));
            }
            sd->fields.push_back(std::move(fd));
            // 'int x, *y, z[2];'
            while (match(TK::Comma)) {
                declBase_ = declBase;
                declBaseVolatile_ = declBaseVolatile;
                FieldDecl nf;
                nf.loc   = cur().loc;
                nf.index = fieldIdx++;
                nf.type  = parseNextDeclaratorType();
                nf.isVolatile = typeVolatile_;
                if (!tryParseCStyleFuncPtrDeclarator(nf.type, nf.name, nf.type)) {
                    nf.name = cur().text;
                    if (!cur().is(TK::Ident)) {
                        diag_.error(cur().loc, "expected field name");
                        break;
                    }
                    consume();
                    if (match(TK::Colon)) {
                        nf.bitWidth = static_cast<int>(parseArraySizeConst());
                        if (nf.bitWidth < 0) {
                            diag_.error(cur().loc, "bitfield width must be a non-negative constant");
                            nf.bitWidth = 0;
                        }
                    } else {
                        nf.type = parseArrayDeclaratorSuffix(std::move(nf.type));
                    }
                }
                sd->fields.push_back(std::move(nf));
            }
            expect(TK::Semicolon, "expected ';' after struct field");
        }

        // Guarantee forward progress: if a malformed member produced only
        // errors without consuming any token, force one token forward so
        // parsing always terminates instead of looping on the same token.
        if (pos_ == savedPos) consume();
    }
    expect(TK::RBrace, "expected '}' closing struct");
    if (consumeTrailingSemicolon) match(TK::Semicolon);
    return sd;
}

// trait Name [: Super + ...] { RetType method(Params) [const]; ... }
// Deliberately simpler than parseStructDecl's method-parsing branch (no
// fields, no operator overloads, no C-style function-pointer members) —
// a trait body is only ever a list of required method signatures.
std::unique_ptr<TraitDecl> Parser::parseTraitDecl() {
    auto loc = cur().loc;
    consume(); // 'trait'
    std::string name;
    if (cur().is(TK::Ident)) { name = cur().text; consume(); }
    else diag_.error(cur().loc, "expected trait name after 'trait'");

    auto td = std::make_unique<TraitDecl>(std::move(name), loc);
    // ': A + B' — supertraits, every one of which the trait requires too.
    if (match(TK::Colon)) {
        do {
            if (cur().is(TK::Ident)) { td->supertraits.push_back(parseTraitName()); }
            else { diag_.error(cur().loc, "expected supertrait name after ':' or '+'"); break; }
        } while (match(TK::Plus));
    }
    expect(TK::LBrace, "expected '{' in trait definition");
    while (!atEnd() && !cur().is(TK::RBrace)) {
        auto savedPos = pos_;
        MethodDecl md;
        md.loc        = cur().loc;
        md.startLoc   = md.loc;
        md.returnType = parseType();
        if (!cur().is(TK::Ident)) {
            diag_.error(cur().loc, "expected method name in trait body");
        } else {
            md.name = cur().text;
            consume();
            expect(TK::LParen, "expected '(' after method name in trait body");
            if (cur().is(TK::KW_void) && peek().is(TK::RParen)) consume();
            while (!atEnd() && !cur().is(TK::RParen)) {
                if (cur().is(TK::DotDotDot)) { consume(); break; }
                ParamDecl p;
                p.loc  = cur().loc;
                p.type = parseType();
                p.isVolatile = typeVolatile_;
                if (cur().is(TK::Ident)) { p.name = cur().text; consume(); }
                p.type = parseArrayDeclaratorSuffix(std::move(p.type));
                md.params.push_back(std::move(p));
                if (!match(TK::Comma)) break;
            }
            expect(TK::RParen, "expected ')' closing method parameter list");
            if (cur().is(TK::KW_const)) { consume(); md.isConst = true; }
            expect(TK::Semicolon, "expected ';' after trait method declaration");
            td->methods.push_back(std::move(md));
        }
        // Guarantee forward progress on malformed input (see parseStructDecl).
        if (pos_ == savedPos) consume();
    }
    expect(TK::RBrace, "expected '}' closing trait");
    match(TK::Semicolon); // optional trailing ';'
    return td;
}

// The value of an integer constant expression made of literals, enumerators
// declared so far, 'sizeof' a basic type and the usual operators.
std::optional<int64_t> Parser::foldIntConstant(const Expr &e) const {
    auto wrap = [](uint64_t v) { return std::optional<int64_t>((int64_t)v); };
    switch (e.kind) {
    case ExprKind::IntLit:  return static_cast<const IntLitExpr &>(e).value;
    case ExprKind::CharLit: return static_cast<const CharLitExpr &>(e).value;
    case ExprKind::BoolLit: return static_cast<const BoolLitExpr &>(e).value ? 1 : 0;
    case ExprKind::Ident: {
        auto it = enumConsts_.find(static_cast<const IdentExpr &>(e).name);
        if (it == enumConsts_.end()) return std::nullopt;
        return it->second;
    }
    case ExprKind::Unary: {
        auto &u = static_cast<const UnaryExpr &>(e);
        auto v = foldIntConstant(*u.operand);
        if (!v) return std::nullopt;
        switch (u.op) {
        case UnaryOp::Neg:    return wrap(0 - (uint64_t)*v);
        case UnaryOp::BitNot: return ~*v;
        case UnaryOp::Not:    return *v ? 0 : 1;
        default:              return std::nullopt;
        }
    }
    case ExprKind::Ternary: {
        auto &t = static_cast<const TernaryExpr &>(e);
        auto c = foldIntConstant(*t.cond);
        if (!c) return std::nullopt;
        return foldIntConstant(*c ? *t.then : *t.else_);
    }
    case ExprKind::SizeofType: {
        auto &so = static_cast<const SizeofTypeExpr &>(e);
        if (!so.ofType) return std::nullopt;
        if (so.ofType->kind == TypeKind::Pointer) return 8;
        if (so.ofType->isInteger() || so.ofType->isFloat() || so.ofType->kind == TypeKind::Bool)
            return std::max<int64_t>(1, static_cast<const PrimType &>(*so.ofType).bitWidth() / 8);
        return std::nullopt;
    }
    case ExprKind::Cast: {
        auto &c = static_cast<const CastExpr &>(e);
        if (!c.targetType || !c.targetType->isInteger()) return std::nullopt;
        auto v = foldIntConstant(*c.operand);
        if (!v || c.targetType->kind > TypeKind::UInt64) return std::nullopt;
        auto &pt = static_cast<const PrimType &>(*c.targetType);
        int w = pt.bitWidth();
        if (w >= 64) return v;
        uint64_t m = (uint64_t)*v & ((1ull << w) - 1);
        if (pt.isSigned() && (m >> (w - 1))) m |= ~((1ull << w) - 1);
        return (int64_t)m;
    }
    case ExprKind::Binary: {
        auto &b = static_cast<const BinaryExpr &>(e);
        auto lv = foldIntConstant(*b.left), rv = foldIntConstant(*b.right);
        if (!lv || !rv) return std::nullopt;
        int64_t l = *lv, r = *rv;
        uint64_t ul = (uint64_t)l, ur = (uint64_t)r;
        switch (b.op) {
        case BinaryOp::Add:    return wrap(ul + ur);
        case BinaryOp::Sub:    return wrap(ul - ur);
        case BinaryOp::Mul:    return wrap(ul * ur);
        case BinaryOp::Div:    if (!r || (l == INT64_MIN && r == -1)) return std::nullopt; return l / r;
        case BinaryOp::Mod:    if (!r || (l == INT64_MIN && r == -1)) return std::nullopt; return l % r;
        case BinaryOp::BitAnd: return l & r;
        case BinaryOp::BitOr:  return l | r;
        case BinaryOp::BitXor: return l ^ r;
        case BinaryOp::Shl:    if (r < 0 || r > 63) return std::nullopt; return wrap(ul << r);
        case BinaryOp::Shr:    if (r < 0 || r > 63) return std::nullopt; return l >> r;
        case BinaryOp::Eq:     return l == r;
        case BinaryOp::NEq:    return l != r;
        case BinaryOp::Lt:     return l < r;
        case BinaryOp::Gt:     return l > r;
        case BinaryOp::LEq:    return l <= r;
        case BinaryOp::GEq:    return l >= r;
        case BinaryOp::LogAnd: return l && r;
        case BinaryOp::LogOr:  return l || r;
        default:               return std::nullopt;
        }
    }
    default: return std::nullopt;
    }
}

int64_t Parser::parseIntConstant(const std::string &what) {
    auto loc = cur().loc;
    ExprPtr e = parseTernaryExpr();
    if (auto v = e ? foldIntConstant(*e) : std::nullopt) return *v;
    diag_.error(loc, what + " needs an integer constant expression");
    return 0;
}

// After '}' of a struct/enum body: does a declarator follow ('} x;', '} *p, y[2]')?
bool Parser::startsDeclarator() const {
    if (cur().is(TK::Star)) return true;
    return cur().is(TK::Ident) &&
           (peek().is(TK::Semicolon) || peek().is(TK::Comma) || peek().is(TK::Eq) || peek().is(TK::LBracket));
}

std::unique_ptr<EnumDecl> Parser::parseEnumDecl(bool consumeTrailingSemicolon) {
    auto loc = cur().loc;
    std::string name;
    if (cur().is(TK::Ident)) { name = cur().text; consume(); typeNames_.insert(name); }
    else name = "__anon_enum_" + std::to_string(anonStructCounter_++);

    auto ed = std::make_unique<EnumDecl>(std::move(name), loc);
    // Parse optional underlying type: enum Foo : uint8 { ... }
    if (match(TK::Colon)) {
        ed->underlyingType = parseType();
    }
    expect(TK::LBrace, "expected '{' in enum definition");
    int64_t nextVal = 0;
    while (!atEnd() && !cur().is(TK::RBrace)) {
        std::string eName = cur().text;
        if (!cur().is(TK::Ident)) {
            diag_.error(cur().loc, "expected enumerator name");
            consume(); continue;
        }
        auto eLoc = cur().loc;
        consume();
        std::optional<int64_t> val;
        if (match(TK::Eq)) nextVal = parseIntConstant("enumerator '" + eName + "'");
        val = nextVal;
        nextVal = (int64_t)((uint64_t)nextVal + 1);
        enumConsts_[eName] = *val;
        ed->enumerators.push_back({std::move(eName), val});
        ed->enumeratorLocs.push_back(eLoc);
        if (!match(TK::Comma)) break;
    }
    expect(TK::RBrace, "expected '}' closing enum");
    if (consumeTrailingSemicolon) match(TK::Semicolon);
    return ed;
}

std::unique_ptr<RegionDecl> Parser::parseRegionDecl() {
    auto loc = cur().loc;
    std::string name = cur().text;
    if (!cur().is(TK::Ident)) {
        diag_.error(cur().loc, "expected region name");
    } else consume();

    auto rd = std::make_unique<RegionDecl>(std::move(name), loc);
    expect(TK::LBrace, "expected '{' in region declaration");
    while (!atEnd() && !cur().is(TK::RBrace)) {
        // capacity: N
        if (cur().is(TK::KW_capacity) || cur().isIdent("capacity")) {
            consume();
            expect(TK::Colon, "expected ':' after 'capacity'");
            if (cur().is(TK::IntLit)) {
                rd->capacity = cur().intVal; consume();
            } else {
                diag_.error(cur().loc, "expected integer capacity");
            }
        } else {
            diag_.warn(cur().loc, "unknown region field, skipping");
            consume();
        }
        match(TK::Comma);
    }
    expect(TK::RBrace, "expected '}' closing region");
    match(TK::Semicolon);
    return rd;
}

DeclPtr Parser::parseTypedef() {
    auto loc = cur().loc;
    consume(); // eat 'typedef'
    TypePtr t = parseType();
    TypePtr declBase = declBase_;
    bool declBaseVolatile = declBaseVolatile_;
    DeclPtr first;
    // 'typedef struct { ... } T, *PT;' declares one alias per declarator.
    for (bool more = true; more; more = match(TK::Comma)) {
        if (first) {
            declBase_ = declBase;
            declBaseVolatile_ = declBaseVolatile;
            t = parseNextDeclaratorType();
        }
        bool aliasVolatile = typeVolatile_;
        // 'typedef RetType (*Name)(Params);' — C-style function-pointer typedef
        // (e.g. 'typedef void (*Callback)(int);'), the classic form real C code
        // uses instead of SafeC's native 'typedef fn RetType(Params) Name;'.
        std::string name;
        if (!tryParseCStyleFuncPtrDeclarator(t, name, t)) {
            name = cur().text;
            if (!cur().is(TK::Ident)) {
                diag_.error(cur().loc, "expected typedef name");
            } else consume();
            // 'typedef struct { ... } T;': the struct has no other name, so
            // messages call it T.
            if (!first && !cur().is(TK::LBracket) && !pendingAnonStructs_.empty()) {
                auto &body = *pendingAnonStructs_.back();
                std::string *tn = t->kind == TypeKind::Struct ? &static_cast<StructType &>(*t).name
                                : t->kind == TypeKind::Enum   ? &static_cast<EnumType &>(*t).name : nullptr;
                if (tn && *tn == body.name && body.name.rfind("__anon_", 0) == 0)
                    body.name = *tn = name;
            }
            t = parseArrayDeclaratorSuffix(std::move(t));
        }
        typeNames_.insert(name);
        // 'typedef volatile unsigned int reg_t;' — the qualifier lives on the
        // declared object, not on any type node, so the alias name itself is
        // remembered and re-applied wherever it's used as a base type.
        if (aliasVolatile) volatileTypedefs_.insert(name);
        else volatileTypedefs_.erase(name);
        auto d = std::make_unique<TypeAliasDecl>(std::move(name), std::move(t), loc);
        if (first) extraDecls_.push_back(std::move(d));
        else first = std::move(d);
    }
    expect(TK::Semicolon);
    return first;
}

DeclPtr Parser::parseStaticAssertDecl() {
    auto loc = cur().loc;
    consume(); // eat 'static_assert'
    expect(TK::LParen, "expected '(' after static_assert");
    auto cond = parseAssignExpr(); // use parseAssignExpr to avoid consuming the ',' message separator
    std::string msg;
    if (match(TK::Comma)) {
        if (cur().is(TK::StringLit)) { msg = cur().text; consume(); }
    }
    expect(TK::RParen, "expected ')' closing static_assert");
    expect(TK::Semicolon);
    return std::make_unique<StaticAssertDecl>(std::move(cond), std::move(msg), loc);
}

// ─────────────────────────────────────────────────────────────────────────────
// STATEMENTS
// ─────────────────────────────────────────────────────────────────────────────

StmtPtr Parser::parseStmt() {
    auto loc = cur().loc;

    // Label: ident ':'  statement
    // Special case: if the labeled stmt is for/while, embed the label in the loop
    if (cur().is(TK::Ident) && peek().is(TK::Colon)) {
        std::string lbl = cur().text; consume(); consume();
        if (cur().is(TK::KW_for)) {
            auto fs = parseForStmt();
            static_cast<ForStmt&>(*fs).label = lbl;
            return fs;
        }
        if (cur().is(TK::KW_while)) {
            auto ws = parseWhileStmt();
            static_cast<WhileStmt&>(*ws).label = lbl;
            return ws;
        }
        return std::make_unique<LabelStmt>(std::move(lbl), parseStmt(), loc);
    }

    switch (cur().kind) {
    case TK::LBrace:           return parseCompoundStmt();
    case TK::KW_if:            return parseIfStmt();
    case TK::KW_while:         return parseWhileStmt();
    case TK::KW_do:            return parseDoWhileStmt();
    case TK::KW_for:           return parseForStmt();
    case TK::KW_return:        return parseReturnStmt();
    case TK::KW_defer:         return parseDeferStmt(false);
    case TK::KW_errdefer:      return parseDeferStmt(true);
    case TK::KW_match:         return parseMatchStmt();
    case TK::KW_switch:        return parseSwitchStmt();
    case TK::KW_break: {
        consume();
        std::string lbl;
        if (cur().is(TK::Ident)) { lbl = cur().text; consume(); }
        expect(TK::Semicolon);
        return std::make_unique<BreakStmt>(loc, std::move(lbl));
    }
    case TK::KW_continue: {
        consume();
        std::string lbl;
        if (cur().is(TK::Ident)) { lbl = cur().text; consume(); }
        expect(TK::Semicolon);
        return std::make_unique<ContinueStmt>(loc, std::move(lbl));
    }
    case TK::KW_goto: {
        consume();
        std::string lbl = cur().text;
        if (!cur().is(TK::Ident)) diag_.error(cur().loc, "expected label name");
        else consume();
        expect(TK::Semicolon);
        return std::make_unique<GotoStmt>(std::move(lbl), loc);
    }
    case TK::KW_unsafe:        return parseUnsafeStmt();
    case TK::KW_static_assert: return parseStaticAssertStmt();
    case TK::KW_typedef: {
        // The alias is visible from here to the end of the file.
        if (auto d = parseTypedef()) pendingAnonStructs_.push_back(std::move(d));
        for (auto &d : extraDecls_) pendingAnonStructs_.push_back(std::move(d));
        extraDecls_.clear();
        return std::make_unique<ExprStmt>(nullptr, loc);
    }
    case TK::KW_register:   // a hint C compilers ignore too
        consume();
        return parseStmt();
    case TK::KW_asm:           return parseAsmStmt();
    case TK::KW_const: {
        // 'const &R T x' is a reference to const T: parseType takes the
        // 'const' with the reference (see constStartsReference).
        if (constStartsReference()) return parseVarDeclStmt(false, false);
        consume();
        // 'const T x' binds to the BASE type: for a plain type that makes
        // the variable itself const/immutable ('const int x' — x can't be
        // reassigned), but for a pointer type it makes only the POINTEE
        // const ('const char* p' is a *mutable pointer* to const data,
        // exactly like C — 'p = other;' is legal and extremely common,
        // e.g. reassigning a string-literal pointer). Making the pointer
        // itself const additionally requires a trailing 'T* const p'.
        // Peek at the parsed type (then backtrack) to tell these apart —
        // a single leading 'const' can't be resolved without seeing
        // whether a '*' declarator follows.
        size_t savedPos = pos_;
        size_t diagMark = diag_.checkpoint();
        size_t bodies = pendingAnonStructs_.size();
        TypePtr peeked = parseType();
        pendingAnonStructs_.resize(bodies);
        pos_ = savedPos;
        diag_.discardSince(diagMark);
        // A list ('const char *p, c;') settles it per declarator, in
        // parseVarDeclStmt.
        bool variableIsConst = !(peeked && peeked->kind == TypeKind::Pointer) || declBase_ != peeked;
        return parseVarDeclStmt(variableIsConst, match(TK::KW_static));
    }
    case TK::KW_volatile:
        // Left for parseType: 'volatile int x' makes x volatile, while
        // 'volatile int *p' only makes the pointee volatile (see
        // parseTypeDeclarator / typeVolatile_).
        return parseVarDeclStmt(false, false);
    case TK::KW_atomic: {
        consume();
        auto vs = parseVarDeclStmt(false, false);
        applyToVarDecls(vs.get(), [](VarDeclStmt &d) { d.isAtomic = true; });
        return vs;
    }
    case TK::KW_thread_local: {
        consume();
        // thread_local at local scope must combine with static
        bool isStaticTL = match(TK::KW_static);
        bool isConst = false;
        if (!constStartsReference() && match(TK::KW_const)) isConst = true;
        auto vs = parseVarDeclStmt(isConst, isStaticTL);
        applyToVarDecls(vs.get(), [](VarDeclStmt &d) { d.isThreadLocal = true; });
        return vs;
    }
    case TK::KW_static: {
        consume();
        bool isConst = false;
        if (!constStartsReference() && match(TK::KW_const)) isConst = true;
        return parseVarDeclStmt(isConst, true);
    }
    default:
        // align(N) Type name = init; — contextual keyword
        if (cur().isIdent("align") && peek().is(TK::LParen)) {
            consume();
            expect(TK::LParen, "expected '(' after align");
            int alignment = 0;
            if (cur().is(TK::IntLit)) { alignment = (int)cur().intVal; consume(); }
            else diag_.error(cur().loc, "expected integer alignment value");
            expect(TK::RParen, "expected ')' after alignment value");
            auto vs = parseVarDeclStmt(false, false);
            applyToVarDecls(vs.get(), [alignment](VarDeclStmt &d) { d.alignment = alignment; });
            return vs;
        }
        // []T varName — slice type variable declaration
        if (cur().is(TK::LBracket) && peek().is(TK::RBracket)) {
            return parseVarDeclStmt(false, false);
        }
        // Disambiguation: type-start → variable declaration
        if (looksLikeVarDeclStart()) {
            return parseVarDeclStmt(false, false);
        }
        return parseExprStmt();
    }
}

std::unique_ptr<CompoundStmt> Parser::parseCompoundStmt() {
    auto loc = cur().loc;
    expect(TK::LBrace, "expected '{'");
    auto cs = std::make_unique<CompoundStmt>(loc);
    while (!atEnd() && !cur().is(TK::RBrace)) {
        auto s = parseStmt();
        if (s) cs->body.push_back(std::move(s));
        // Drain a malloc_defer() desugaring's synthesized second statement
        // (see pendingExtraStmt_) — must land right after the statement
        // that produced it, in the same scope, for the defer to see the
        // variable it refers to.
        if (pendingExtraStmt_) cs->body.push_back(std::move(pendingExtraStmt_));
    }
    cs->endLoc = cur().loc;
    expect(TK::RBrace, "expected '}'");
    return cs;
}

// The statement after 'if (...)', 'else', a loop's head or 'defer'. A
// declaration there would be visible, and unset, after it; a defer would run
// right away, that statement being all of its block.
StmtPtr Parser::parseBody(const char *of) {
    auto body = parseStmt();
    if (body && (body->kind == StmtKind::VarDecl || body->kind == StmtKind::MultiVarDecl))
        diag_.error(body->loc, std::string("a declaration can't be the whole body of ") + of + "; put it in '{ }'");
    if (body && body->kind == StmtKind::Defer)
        diag_.error(body->loc, std::string("a 'defer' can't be the whole body of ") + of +
                               ": it would run right away. Put the condition inside it instead: 'defer { if (...) ... }'");
    return body;
}

StmtPtr Parser::parseIfStmt() {
    auto loc = cur().loc;
    consume(); // 'if'

    // 'if const (cond) { ... }' — compile-time conditional (CONST_EVAL.md §14)
    if (cur().isIdent("const") || cur().is(TK::KW_const)) {
        consume(); // 'const'
        expect(TK::LParen, "expected '(' after 'if const'");
        auto cond = parseExpr();
        expect(TK::RParen, "expected ')' after if const condition");
        auto then = parseStmt();
        StmtPtr else_;
        if (match(TK::KW_else)) else_ = parseStmt();
        for (auto *b : {then.get(), else_.get()})
            if (b && b->kind == StmtKind::Defer)
                diag_.error(b->loc, "a 'defer' can't be the whole body of 'if const': it would run right away. "
                                    "Put the condition inside it instead: 'defer { if const (...) ... }'");
        return std::make_unique<IfConstStmt>(std::move(cond), std::move(then),
                                             std::move(else_), loc);
    }

    expect(TK::LParen, "expected '(' after 'if'");
    auto cond = parseExpr();
    expect(TK::RParen, "expected ')' after if condition");
    auto then = parseBody("'if'");
    StmtPtr else_;
    if (match(TK::KW_else)) else_ = parseBody("'else'");
    return std::make_unique<IfStmt>(std::move(cond), std::move(then),
                                    std::move(else_), loc);
}

StmtPtr Parser::parseWhileStmt() {
    auto loc = cur().loc;
    consume(); // 'while'
    expect(TK::LParen);
    auto cond = parseExpr();
    expect(TK::RParen);
    auto body = parseBody("a loop");
    return std::make_unique<WhileStmt>(std::move(cond), std::move(body), false, loc);
}

StmtPtr Parser::parseDoWhileStmt() {
    auto loc = cur().loc;
    consume(); // 'do'
    auto body = parseBody("a loop");
    expect(TK::KW_while, "expected 'while' after do-body");
    expect(TK::LParen);
    auto cond = parseExpr();
    expect(TK::RParen);
    expect(TK::Semicolon);
    return std::make_unique<WhileStmt>(std::move(cond), std::move(body), true, loc);
}

StmtPtr Parser::parseForStmt() {
    auto loc = cur().loc;
    consume(); // 'for'
    expect(TK::LParen);

    // init
    StmtPtr init;
    if (!cur().is(TK::Semicolon)) {
        if (cur().is(TK::KW_const) || cur().is(TK::KW_volatile) || cur().is(TK::KW_register)) init = parseStmt();
        else if (looksLikeVarDeclStart()) init = parseVarDeclStmt(false, false);
        else init = parseExprStmt();
    } else {
        expect(TK::Semicolon);
    }

    // condition
    ExprPtr cond;
    if (!cur().is(TK::Semicolon)) cond = parseExpr();
    expect(TK::Semicolon);

    // increment
    ExprPtr incr;
    if (!cur().is(TK::RParen)) incr = parseExpr();
    expect(TK::RParen);

    auto body = parseBody("a loop");
    return std::make_unique<ForStmt>(std::move(init), std::move(cond),
                                     std::move(incr), std::move(body), loc);
}

StmtPtr Parser::parseReturnStmt() {
    auto loc = cur().loc;
    consume(); // 'return'
    ExprPtr val;
    if (!cur().is(TK::Semicolon)) val = parseExpr();
    expect(TK::Semicolon);
    return std::make_unique<ReturnStmt>(std::move(val), loc);
}

StmtPtr Parser::parseUnsafeStmt() {
    auto loc = cur().loc;
    consume(); // 'unsafe'
    auto body = parseCompoundStmt();
    return std::make_unique<UnsafeStmt>(std::move(body), loc);
}

StmtPtr Parser::parseStaticAssertStmt() {
    auto loc = cur().loc;
    consume(); // 'static_assert'
    expect(TK::LParen);
    auto cond = parseAssignExpr(); // avoid consuming ',' message separator
    std::string msg;
    if (match(TK::Comma)) {
        if (cur().is(TK::StringLit)) { msg = cur().text; consume(); }
    }
    expect(TK::RParen);
    expect(TK::Semicolon);
    return std::make_unique<StaticAssertStmt>(std::move(cond), std::move(msg), loc);
}

// 'T x = malloc_defer(n);' desugars to two statements: 'T x = std::alloc(n);'
// followed by 'defer { std::dealloc(x); }' (std/mem.h's generic allocator,
// which takes T from the declared type) — malloc_defer isn't a real
// callable (no FunctionDecl backs it anywhere), it's pure parser sugar
// recognized only in this one position (a var-decl initializer), so that a
// heap allocation and its guaranteed cleanup are written as a single
// visible statement instead of two easily-desynced ones. 'auto x =
// malloc_defer(n);' (no type to take T from) and 'void* x = ...' use the
// type-erased forms behind them, alloc_raw_/dealloc_raw_, instead: auto
// then infers alloc_raw_'s byte pointer (unsigned char*).
static void desugarMallocDefer(ExprPtr &initExpr, const std::string &varName,
                                SourceLocation loc, StmtPtr &pendingExtraStmt,
                                const TypePtr &declType = nullptr) {
    if (!initExpr || initExpr->kind != ExprKind::Call) return;
    auto &call = static_cast<CallExpr &>(*initExpr);
    if (!call.callee || call.callee->kind != ExprKind::Ident) return;
    auto &calleeIdent = static_cast<IdentExpr &>(*call.callee);
    if (calleeIdent.name != "malloc_defer" || call.args.size() != 1) return;

    bool voidPtr = declType && declType->isPointer() &&
                   static_cast<const PointerType &>(*declType).base &&
                   static_cast<const PointerType &>(*declType).base->isVoid();
    bool typed = declType && !voidPtr;
    auto allocCallee = std::make_unique<IdentExpr>(typed ? "std::alloc" : "alloc_raw_", loc);
    std::vector<ExprPtr> allocArgs;
    allocArgs.push_back(std::move(call.args[0]));
    initExpr = std::make_unique<CallExpr>(std::move(allocCallee), std::move(allocArgs), loc);

    auto deallocCallee = std::make_unique<IdentExpr>(typed ? "std::dealloc" : "dealloc_raw_", loc);
    std::vector<ExprPtr> deallocArgs;
    deallocArgs.push_back(std::make_unique<IdentExpr>(varName, loc));
    auto deallocCall = std::make_unique<CallExpr>(std::move(deallocCallee),
                                                   std::move(deallocArgs), loc);
    auto deallocStmt = std::make_unique<ExprStmt>(std::move(deallocCall), loc);
    pendingExtraStmt = std::make_unique<DeferStmt>(std::move(deallocStmt), loc, false);
}

StmtPtr Parser::parseVarDeclStmt(bool isConst, bool isStatic) {
    auto loc = cur().loc;

    // 'auto x = expr;' — declType stays null, which Sema::checkVarDecl
    // already resolves from the initializer's checked type (see the
    // VarDeclStmt::declType doc comment: "null → infer (future)"). No
    // C-style function-pointer/array declarator makes sense without a
    // known type, so those forms just aren't supported for 'auto'.
    if (cur().is(TK::KW_auto)) {
        consume();
        std::string autoName = cur().text;
        if (!cur().is(TK::Ident)) {
            diag_.error(cur().loc, "expected variable name");
        } else consume();

        ExprPtr autoInit;
        if (!match(TK::Eq)) {
            diag_.error(cur().loc, "'auto' variable must have an initializer");
        } else {
            autoInit = parseAssignExpr();
        }
        expect(TK::Semicolon, "expected ';' after variable declaration");

        desugarMallocDefer(autoInit, autoName, loc, pendingExtraStmt_);
        auto autoVs = std::make_unique<VarDeclStmt>(std::move(autoName), nullptr,
                                                      std::move(autoInit), loc);
        autoVs->isConst  = isConst;
        autoVs->isStatic = isStatic;
        return autoVs;
    }

    TypePtr ty = parseType();
    bool objectVolatile = typeVolatile_;
    if (typeTrailingConst_) isConst = true;   // 'int const x'
    TypePtr declBase = declBase_;
    bool declBaseVolatile = declBaseVolatile_;
    // 'struct S { ... };' / 'enum { ... };' inside a function: no variable
    if (!pendingAnonStructs_.empty() && match(TK::Semicolon))
        return std::make_unique<ExprStmt>(nullptr, loc);
    // C-style function-pointer local: 'RetType (*name)(Params);'
    std::string name;
    if (!tryParseCStyleFuncPtrDeclarator(ty, name, ty)) {
        name = cur().text;
        if (!cur().is(TK::Ident)) {
            diag_.error(cur().loc, "expected variable name");
        } else consume();
    }

    // C-style array dimension after name: int arr[N]
    ty = parseArrayDeclaratorSuffix(std::move(ty));

    ExprPtr init;
    if (match(TK::Eq)) init = parseAssignExpr();

    auto mkDecl = [&](std::string n, TypePtr t, ExprPtr i, SourceLocation l) {
        desugarMallocDefer(i, n, l, pendingExtraStmt_, t);
        auto vs = std::make_unique<VarDeclStmt>(std::move(n), std::move(t), std::move(i), l);
        vs->isConst  = isConst && leadingConstMakesObjectConst(vs->declType);
        vs->isStatic = isStatic;
        vs->isVolatile = objectVolatile;
        return vs;
    };

    if (!cur().is(TK::Comma)) {
        expect(TK::Semicolon, "expected ';' after variable declaration");
        return mkDecl(std::move(name), std::move(ty), std::move(init), loc);
    }

    // C-style 'T a, *b = 0, c[3];': the base type is shared, each declarator
    // has its own '*'s and array sizes ('int* a, b;' makes b an int).
    std::vector<StmtPtr> decls;
    decls.push_back(mkDecl(std::move(name), std::move(ty), std::move(init), loc));
    while (match(TK::Comma)) {
        auto declLoc = cur().loc;
        declBase_ = declBase;
        declBaseVolatile_ = declBaseVolatile;
        TypePtr t = parseNextDeclaratorType();
        objectVolatile = typeVolatile_;
        std::string n;
        if (!tryParseCStyleFuncPtrDeclarator(t, n, t)) {
            declLoc = cur().loc;
            n = cur().text;
            if (!cur().is(TK::Ident)) {
                diag_.error(cur().loc, "expected variable name");
            } else consume();
            t = parseArrayDeclaratorSuffix(std::move(t));
        }
        ExprPtr i;
        if (match(TK::Eq)) i = parseAssignExpr();
        decls.push_back(mkDecl(std::move(n), std::move(t), std::move(i), declLoc));
    }
    expect(TK::Semicolon, "expected ';' after variable declaration");
    return std::make_unique<MultiVarDeclStmt>(std::move(decls), loc);
}

// ── Inline assembly statement ──────────────────────────────────────────────
// asm [volatile] ( "template" [: outputs [: inputs [: clobbers]]] ) ;
// Note: ::: (empty outputs+inputs+clobbers) lexes as ColonColon + Colon
StmtPtr Parser::parseAsmStmt() {
    auto loc = cur().loc;
    consume(); // consume 'asm'
    auto stmt = std::make_unique<AsmStmt>(loc);
    if (match(TK::KW_volatile)) stmt->isVolatile = true;
    expect(TK::LParen, "expected '(' after asm");
    // Template string (adjacent string literals concatenate, same as any
    // other string-literal position — asm templates are routinely split
    // across lines, one instruction per literal, e.g. "a\n\t" "b\n\t").
    if (cur().is(TK::StringLit)) {
        stmt->asmTemplate = cur().text;
        consume();
        while (cur().is(TK::StringLit)) { stmt->asmTemplate += cur().text; consume(); }
    } else {
        diag_.error(cur().loc, "expected string literal for asm template");
    }

    // Helper: consume one colon separator (handles :: → two colons)
    // Returns how many colons were consumed (0, 1, or 2)
    int pendingColons = 0;
    auto consumeColon = [&]() -> bool {
        if (pendingColons > 0) { --pendingColons; return true; }
        if (match(TK::ColonColon)) { pendingColons = 1; return true; }
        return match(TK::Colon);
    };

    // Optional sections: outputs : inputs : clobbers
    if (consumeColon()) {
        // outputs: "constraint"(expr), ...
        while (!pendingColons && cur().is(TK::StringLit)) {
            std::string constraint = cur().text; consume();
            expect(TK::LParen);
            stmt->outputs.push_back(std::move(constraint));
            stmt->outputExprs.push_back(parseAssignExpr());
            expect(TK::RParen);
            if (!match(TK::Comma)) break;
        }
        if (consumeColon()) {
            // inputs: "constraint"(expr), ...
            while (!pendingColons && cur().is(TK::StringLit)) {
                std::string constraint = cur().text; consume();
                expect(TK::LParen);
                stmt->inputs.push_back(std::move(constraint));
                stmt->inputExprs.push_back(parseAssignExpr());
                expect(TK::RParen);
                if (!match(TK::Comma)) break;
            }
            if (consumeColon()) {
                // clobbers: "reg", "reg", ...
                while (cur().is(TK::StringLit)) {
                    stmt->clobbers.push_back(cur().text);
                    consume();
                    if (!match(TK::Comma)) break;
                }
            }
        }
    }
    expect(TK::RParen, "expected ')' after asm");
    expect(TK::Semicolon, "expected ';' after asm statement");
    return stmt;
}

StmtPtr Parser::parseExprStmt() {
    auto loc = cur().loc;
    if (cur().is(TK::Semicolon)) { consume(); return std::make_unique<ExprStmt>(nullptr, loc); }
    auto e = parseExpr();
    expect(TK::Semicolon, "expected ';' after expression");
    return std::make_unique<ExprStmt>(std::move(e), loc);
}

StmtPtr Parser::parseDeferStmt(bool isErrDefer) {
    auto loc = cur().loc;
    consume(); // eat 'defer' or 'errdefer'
    auto body = parseBody(isErrDefer ? "'errdefer'" : "'defer'");
    return std::make_unique<DeferStmt>(std::move(body), loc, isErrDefer);
}

// Parse a single match pattern (used inside `case pat, pat: body`)
// Handles: integer literal, char literal, N..M range, enum ident
MatchPattern Parser::parseMatchPattern() {
    MatchPattern p;
    // .variant(bind) — tagged union pattern
    if (cur().is(TK::Dot) && peek().is(TK::Ident)) {
        consume(); // eat '.'
        p.kind  = PatternKind::EnumIdent;
        p.ident = cur().text;
        consume();
        if (match(TK::LParen)) {
            if (cur().is(TK::Ident)) { p.bindName = cur().text; consume(); }
            expect(TK::RParen);
        }
        return p;
    }
    // Integer literal or N..M range
    if (cur().is(TK::IntLit)) {
        p.kind   = PatternKind::IntLit;
        p.intVal = cur().intVal;
        consume();
        // Range: N..M or N...M — DotDot/DotDotDot token, or two consecutive dots
        if (cur().is(TK::DotDot) || cur().is(TK::DotDotDot) ||
            (cur().is(TK::Dot) && peek().is(TK::Dot))) {
            if (cur().is(TK::Dot)) { consume(); consume(); } else { consume(); }
            if (cur().is(TK::IntLit)) {
                p.kind    = PatternKind::Range;
                p.intVal2 = cur().intVal;
                consume();
            } else {
                diag_.error(cur().loc, "expected integer after '..' in range pattern");
            }
        }
        return p;
    }
    // Char literal pattern: 'a', or a char range: 'a'..'z' / 'a'...'z'
    if (cur().is(TK::CharLit)) {
        p.kind   = PatternKind::IntLit;
        p.intVal = (unsigned char)cur().text[0];
        consume();
        if (cur().is(TK::DotDot) || cur().is(TK::DotDotDot) ||
            (cur().is(TK::Dot) && peek().is(TK::Dot))) {
            if (cur().is(TK::Dot)) { consume(); consume(); } else { consume(); }
            if (cur().is(TK::CharLit)) {
                p.kind    = PatternKind::Range;
                p.intVal2 = (unsigned char)cur().text[0];
                consume();
            } else {
                diag_.error(cur().loc, "expected char after '..' in range pattern");
            }
        }
        return p;
    }
    // Enum ident — also accepts the keyword 'null' so 'case null:' works
    // for a nullable-pointer/reference match subject (see
    // classifyNullMatchSubject/resolveMatchArmPatterns in Sema.cpp); a
    // pattern position is never ambiguous with 'null' the literal.
    if (cur().is(TK::Ident) || cur().is(TK::KW_null)) {
        p.kind  = PatternKind::EnumIdent;
        p.ident = cur().text;
        consume();
        if (match(TK::LParen)) {
            if (cur().is(TK::Ident)) { p.bindName = cur().text; consume(); }
            expect(TK::RParen);
        }
        return p;
    }
    diag_.error(cur().loc, "expected match pattern (integer, char, range, or identifier)");
    consume();
    return p;
}

// C-style match statement:
//   match (expr) {
//       case pat, pat:  stmt
//       case N..M:      stmt
//       default:        stmt
//   }
StmtPtr Parser::parseMatchStmt() {
    auto loc = cur().loc;
    consume(); // eat 'match'
    expect(TK::LParen, "expected '(' after 'match'");
    auto subject = parseExpr();
    expect(TK::RParen, "expected ')' after match subject");
    expect(TK::LBrace, "expected '{' opening match body");

    std::vector<MatchArm> arms;
    while (!atEnd() && !cur().is(TK::RBrace)) {
        MatchArm arm;
        if (cur().is(TK::KW_default)) {
            // default: body  — wildcard arm
            consume();
            expect(TK::Colon, "expected ':' after 'default'");
            MatchPattern p;
            p.kind = PatternKind::Wildcard;
            arm.patterns.push_back(std::move(p));
        } else {
            // case pattern, pattern, ...: body
            expect(TK::KW_case, "expected 'case' or 'default' in match arm");
            do {
                arm.patterns.push_back(parseMatchPattern());
            } while (match(TK::Comma));
            expect(TK::Colon, "expected ':' after match pattern(s)");
        }
        arm.body = parseStmt();
        if (arm.body && arm.body->kind == StmtKind::Defer)
            diag_.error(arm.body->loc, "a 'defer' can't be the whole body of a match arm: it would run right away");
        arms.push_back(std::move(arm));
    }
    expect(TK::RBrace, "expected '}' closing match");
    return std::make_unique<MatchStmt>(std::move(subject), std::move(arms), loc);
}

// A switch case label's value: a literal (optionally negated) integer or
// char constant — see SwitchCase's header comment in AST.h for why this
// is deliberately narrower than a general constant-expression.
int64_t Parser::parseSwitchCaseValue() {
    return parseIntConstant("a case label");
}

// C-style switch statement:
//   switch (expr) {
//   case V1:
//   case V2:
//       stmt...          // falls through to the next case without 'break'
//   default:
//       stmt...
//   }
StmtPtr Parser::parseSwitchStmt() {
    auto loc = cur().loc;
    consume(); // eat 'switch'
    expect(TK::LParen, "expected '(' after 'switch'");
    auto controlling = parseExpr();
    expect(TK::RParen, "expected ')' after switch subject");
    expect(TK::LBrace, "expected '{' opening switch body");

    std::vector<SwitchCase> cases;
    bool sawDefault = false;
    while (!atEnd() && !cur().is(TK::RBrace)) {
        SwitchCase sc;
        sc.loc = cur().loc;
        // One or more stacked 'case V:'/'default:' labels sharing one body
        // (real C's "case 1: case 2: stmt;" style — a label with no
        // statements before the next label falls straight through).
        bool sawLabel = false;
        while (cur().is(TK::KW_case) || cur().is(TK::KW_default)) {
            if (cur().is(TK::KW_default)) {
                consume();
                expect(TK::Colon, "expected ':' after 'default'");
                if (sawDefault)
                    diag_.error(sc.loc, "multiple 'default' labels in one switch");
                sc.isDefault = true;
                sawDefault = true;
            } else {
                consume(); // 'case'
                sc.values.push_back(parseSwitchCaseValue());
                expect(TK::Colon, "expected ':' after case value");
            }
            sawLabel = true;
            // Only keep stacking labels while no statement has appeared yet.
            if (!(cur().is(TK::KW_case) || cur().is(TK::KW_default))) break;
        }
        if (!sawLabel) {
            diag_.error(cur().loc, "expected 'case' or 'default' in switch body");
            break;
        }
        while (!atEnd() && !cur().is(TK::RBrace) &&
               !cur().is(TK::KW_case) && !cur().is(TK::KW_default)) {
            sc.body.push_back(parseStmt());
            // malloc_defer()'s defer, as in parseCompoundStmt
            if (pendingExtraStmt_) sc.body.push_back(std::move(pendingExtraStmt_));
        }
        cases.push_back(std::move(sc));
    }
    expect(TK::RBrace, "expected '}' closing switch");
    return std::make_unique<SwitchStmt>(std::move(controlling), std::move(cases), loc);
}

// match-as-expression:
//   match (expr) {
//       case pat, pat: val_expr,
//       case N..M:     val_expr,
//       default:       val_expr,
//   }
// Arms are comma-separated (each yields a value, so there's no statement
// sequence to delimit them the way MatchStmt's bare 'stmt' per arm does) —
// trailing comma after the last arm is optional.
ExprPtr Parser::parseMatchExpr() {
    auto loc = cur().loc;
    consume(); // eat 'match'
    expect(TK::LParen, "expected '(' after 'match'");
    auto subject = parseExpr();
    expect(TK::RParen, "expected ')' after match subject");
    expect(TK::LBrace, "expected '{' opening match body");

    std::vector<MatchExprArm> arms;
    while (!atEnd() && !cur().is(TK::RBrace)) {
        MatchExprArm arm;
        if (cur().is(TK::KW_default)) {
            consume();
            expect(TK::Colon, "expected ':' after 'default'");
            MatchPattern p;
            p.kind = PatternKind::Wildcard;
            arm.patterns.push_back(std::move(p));
        } else {
            expect(TK::KW_case, "expected 'case' or 'default' in match arm");
            do {
                arm.patterns.push_back(parseMatchPattern());
            } while (match(TK::Comma));
            expect(TK::Colon, "expected ':' after match pattern(s)");
        }
        arm.value = parseAssignExpr();
        arms.push_back(std::move(arm));
        if (!match(TK::Comma)) break;
    }
    expect(TK::RBrace, "expected '}' closing match");
    return std::make_unique<MatchExpr>(std::move(subject), std::move(arms), loc);
}

// fn_eval(object, func) — see FnEvalExpr in AST.h
ExprPtr Parser::parseFnEvalExpr() {
    auto loc = cur().loc;
    consume(); // 'fn_eval'
    expect(TK::LParen, "expected '(' after 'fn_eval'");
    auto object = parseAssignExpr();
    expect(TK::Comma, "expected ',' after fn_eval's object argument");
    auto func = parseAssignExpr();
    expect(TK::RParen, "expected ')' closing 'fn_eval'");
    return std::make_unique<FnEvalExpr>(std::move(object), std::move(func), loc);
}

// ─────────────────────────────────────────────────────────────────────────────
// EXPRESSIONS  (standard C precedence, recursive descent)
// ─────────────────────────────────────────────────────────────────────────────

ExprPtr Parser::parseExpr() {
    auto lhs = parseAssignExpr();
    while (cur().is(TK::Comma)) {
        auto loc = cur().loc;
        consume();
        auto rhs = parseAssignExpr();
        lhs = std::make_unique<BinaryExpr>(BinaryOp::Comma,
                                            std::move(lhs), std::move(rhs), loc);
    }
    return lhs;
}

AssignOp Parser::tokenToAssignOp(TK k) const {
    switch (k) {
    case TK::Eq:       return AssignOp::Assign;
    case TK::PlusEq:   return AssignOp::AddAssign;
    case TK::MinusEq:  return AssignOp::SubAssign;
    case TK::StarEq:   return AssignOp::MulAssign;
    case TK::SlashEq:  return AssignOp::DivAssign;
    case TK::PercentEq:return AssignOp::ModAssign;
    case TK::AmpEq:    return AssignOp::AndAssign;
    case TK::PipeEq:   return AssignOp::OrAssign;
    case TK::CaretEq:  return AssignOp::XorAssign;
    case TK::LShiftEq: return AssignOp::ShlAssign;
    case TK::RShiftEq: return AssignOp::ShrAssign;
    default:           return AssignOp::Assign;
    }
}

ExprPtr Parser::parseAssignExpr() {
    auto lhs = parseTernaryExpr();
    // Check for assignment operators
    switch (cur().kind) {
    case TK::Eq: case TK::PlusEq: case TK::MinusEq: case TK::StarEq:
    case TK::SlashEq: case TK::PercentEq: case TK::AmpEq:
    case TK::PipeEq: case TK::CaretEq: case TK::LShiftEq: case TK::RShiftEq: {
        auto loc = cur().loc;
        AssignOp op = tokenToAssignOp(cur().kind);
        consume();
        auto rhs = parseAssignExpr(); // right-associative
        return std::make_unique<AssignExpr>(op, std::move(lhs), std::move(rhs), loc);
    }
    default: return lhs;
    }
}

ExprPtr Parser::parseTernaryExpr() {
    auto cond = parseLogOrExpr();
    if (!cur().is(TK::Question)) return cond;
    auto loc = cur().loc;
    consume();
    auto then = parseExpr();
    expect(TK::Colon, "expected ':' in ternary expression");
    auto else_ = parseTernaryExpr();
    return std::make_unique<TernaryExpr>(std::move(cond), std::move(then),
                                          std::move(else_), loc);
}

ExprPtr Parser::parseLogOrExpr() {
    auto lhs = parseLogAndExpr();
    while (cur().is(TK::PipePipe)) {
        auto loc = cur().loc; consume();
        auto rhs = parseLogAndExpr();
        lhs = std::make_unique<BinaryExpr>(BinaryOp::LogOr, std::move(lhs), std::move(rhs), loc);
    }
    return lhs;
}

ExprPtr Parser::parseLogAndExpr() {
    auto lhs = parseBitOrExpr();
    while (cur().is(TK::AmpAmp)) {
        auto loc = cur().loc; consume();
        auto rhs = parseBitOrExpr();
        lhs = std::make_unique<BinaryExpr>(BinaryOp::LogAnd, std::move(lhs), std::move(rhs), loc);
    }
    return lhs;
}

ExprPtr Parser::parseBitOrExpr() {
    auto lhs = parseBitXorExpr();
    while (cur().is(TK::Pipe)) {
        auto loc = cur().loc; consume();
        auto rhs = parseBitXorExpr();
        lhs = std::make_unique<BinaryExpr>(BinaryOp::BitOr, std::move(lhs), std::move(rhs), loc);
    }
    return lhs;
}

ExprPtr Parser::parseBitXorExpr() {
    auto lhs = parseBitAndExpr();
    while (cur().is(TK::Caret)) {
        auto loc = cur().loc; consume();
        auto rhs = parseBitAndExpr();
        lhs = std::make_unique<BinaryExpr>(BinaryOp::BitXor, std::move(lhs), std::move(rhs), loc);
    }
    return lhs;
}

ExprPtr Parser::parseBitAndExpr() {
    auto lhs = parseEqExpr();
    while (cur().is(TK::Amp)) {
        auto loc = cur().loc; consume();
        auto rhs = parseEqExpr();
        lhs = std::make_unique<BinaryExpr>(BinaryOp::BitAnd, std::move(lhs), std::move(rhs), loc);
    }
    return lhs;
}

ExprPtr Parser::parseEqExpr() {
    auto lhs = parseRelExpr();
    while (cur().is(TK::EqEq) || cur().is(TK::BangEq)) {
        auto loc = cur().loc;
        BinaryOp op = cur().is(TK::EqEq) ? BinaryOp::Eq : BinaryOp::NEq;
        consume();
        auto rhs = parseRelExpr();
        lhs = std::make_unique<BinaryExpr>(op, std::move(lhs), std::move(rhs), loc);
    }
    return lhs;
}

ExprPtr Parser::parseRelExpr() {
    auto lhs = parseShiftExpr();
    for (;;) {
        BinaryOp op;
        switch (cur().kind) {
        case TK::Lt:  op = BinaryOp::Lt;  break;
        case TK::Gt:  op = BinaryOp::Gt;  break;
        case TK::LtEq:op = BinaryOp::LEq; break;
        case TK::GtEq:op = BinaryOp::GEq; break;
        default: return lhs;
        }
        auto loc = cur().loc; consume();
        auto rhs = parseShiftExpr();
        lhs = std::make_unique<BinaryExpr>(op, std::move(lhs), std::move(rhs), loc);
    }
}

ExprPtr Parser::parseShiftExpr() {
    auto lhs = parseAddExpr();
    while (cur().is(TK::LShift) || cur().is(TK::RShift)) {
        auto loc = cur().loc;
        BinaryOp op = cur().is(TK::LShift) ? BinaryOp::Shl : BinaryOp::Shr;
        consume();
        auto rhs = parseAddExpr();
        lhs = std::make_unique<BinaryExpr>(op, std::move(lhs), std::move(rhs), loc);
    }
    return lhs;
}

ExprPtr Parser::parseAddExpr() {
    auto lhs = parseMulExpr();
    while (cur().is(TK::Plus) || cur().is(TK::Minus) ||
           cur().is(TK::PlusPipe) || cur().is(TK::MinusPipe) ||
           cur().is(TK::PlusPercent) || cur().is(TK::MinusPercent)) {
        auto loc = cur().loc;
        BinaryOp op;
        if      (cur().is(TK::Plus))         op = BinaryOp::Add;
        else if (cur().is(TK::Minus))        op = BinaryOp::Sub;
        else if (cur().is(TK::PlusPipe))     op = BinaryOp::WrapAdd;
        else if (cur().is(TK::MinusPipe))    op = BinaryOp::WrapSub;
        else if (cur().is(TK::PlusPercent))  op = BinaryOp::SatAdd;
        else                                  op = BinaryOp::SatSub;
        consume();
        auto rhs = parseMulExpr();
        lhs = std::make_unique<BinaryExpr>(op, std::move(lhs), std::move(rhs), loc);
    }
    return lhs;
}

ExprPtr Parser::parseMulExpr() {
    auto lhs = parseUnaryExpr();
    while (cur().is(TK::Star) || cur().is(TK::Slash) || cur().is(TK::Percent) ||
           cur().is(TK::StarPipe) || cur().is(TK::StarPercent)) {
        auto loc = cur().loc;
        BinaryOp op;
        if      (cur().is(TK::Star))        op = BinaryOp::Mul;
        else if (cur().is(TK::Slash))       op = BinaryOp::Div;
        else if (cur().is(TK::Percent))     op = BinaryOp::Mod;
        else if (cur().is(TK::StarPipe))    op = BinaryOp::WrapMul;
        else                                 op = BinaryOp::SatMul;
        consume();
        auto rhs = parseUnaryExpr();
        lhs = std::make_unique<BinaryExpr>(op, std::move(lhs), std::move(rhs), loc);
    }
    return lhs;
}

ExprPtr Parser::parseUnaryExpr() {
    auto loc = cur().loc;
    switch (cur().kind) {
    case TK::Minus: {
        consume();
        auto e = parseCastExpr();
        return std::make_unique<UnaryExpr>(UnaryOp::Neg, std::move(e), loc);
    }
    case TK::Bang: {
        consume();
        auto e = parseCastExpr();
        return std::make_unique<UnaryExpr>(UnaryOp::Not, std::move(e), loc);
    }
    case TK::Tilde: {
        consume();
        auto e = parseCastExpr();
        return std::make_unique<UnaryExpr>(UnaryOp::BitNot, std::move(e), loc);
    }
    case TK::PlusPlus: {
        consume();
        auto e = parseUnaryExpr();
        return std::make_unique<UnaryExpr>(UnaryOp::PreInc, std::move(e), loc);
    }
    case TK::MinusMinus: {
        consume();
        auto e = parseUnaryExpr();
        return std::make_unique<UnaryExpr>(UnaryOp::PreDec, std::move(e), loc);
    }
    case TK::Amp: {
        // In safe context, & of lvalue → &stack reference
        consume();
        auto e = parseCastExpr();
        // Represent as a unary AddrOf; sema will type it as &stack T
        auto ae = std::make_unique<UnaryExpr>(UnaryOp::Neg, std::move(e), loc);
        ae->kind = ExprKind::AddrOf;  // override
        return ae;
    }
    case TK::Star: {
        // Dereference — only valid in unsafe or for heap refs
        consume();
        auto e = parseCastExpr();
        auto de = std::make_unique<UnaryExpr>(UnaryOp::Neg, std::move(e), loc);
        de->kind = ExprKind::Deref;  // override
        return de;
    }
    case TK::KW_sizeof: {
        consume();
        // sizeof...(T) — variadic pack count
        if (cur().is(TK::DotDotDot)) {
            consume(); // eat '...'
            expect(TK::LParen, "expected '(' after 'sizeof...'");
            std::string packName = cur().text;
            consume();
            expect(TK::RParen, "expected ')' after sizeof... pack name");
            return std::make_unique<SizeofPackExpr>(packName, loc);
        }
        // 'sizeof(ident.field)' / 'sizeof(ident->f)' / 'sizeof(ident[i])'
        // are expressions even though a bare identifier could start a type.
        bool exprOperand = peek().is(TK::Ident) && pos_ + 2 < toks_.size() &&
            (toks_[pos_ + 2].is(TK::Dot) || toks_[pos_ + 2].is(TK::Arrow) ||
             toks_[pos_ + 2].is(TK::LBracket));
        if (cur().is(TK::LParen) && isTypeStart(peek()) && !exprOperand) {
            consume(); // '('
            auto t = parseType();
            expect(TK::RParen, "expected ')' after sizeof type");
            return std::make_unique<SizeofTypeExpr>(std::move(t), loc);
        }
        auto e = parseUnaryExpr();
        return std::make_unique<UnaryExpr>(UnaryOp::SizeofExpr, std::move(e), loc);
    }
    case TK::KW_alignof: {
        consume();
        expect(TK::LParen, "expected '(' after 'alignof'");
        auto t = parseType();
        expect(TK::RParen, "expected ')' after alignof type");
        return std::make_unique<AlignofTypeExpr>(std::move(t), loc);
    }
    case TK::KW_fieldcount: {
        consume();
        expect(TK::LParen, "expected '(' after 'fieldcount'");
        auto t = parseType();
        expect(TK::RParen, "expected ')' after fieldcount type");
        return std::make_unique<FieldCountExpr>(std::move(t), loc);
    }
    case TK::KW_c11_generic: {
        // _Generic(controlling-expr, T1: e1, T2: e2, ..., default: eN)
        consume();
        expect(TK::LParen, "expected '(' after '_Generic'");
        auto controlling = parseAssignExpr();
        expect(TK::Comma, "expected ',' after _Generic controlling expression");
        std::vector<GenericAssoc> assocs;
        do {
            GenericAssoc ga;
            if (cur().is(TK::KW_default)) {
                consume();
            } else {
                ga.type = parseType();
            }
            expect(TK::Colon, "expected ':' in _Generic association");
            ga.expr = parseAssignExpr();
            assocs.push_back(std::move(ga));
        } while (match(TK::Comma) && !cur().is(TK::RParen));
        expect(TK::RParen, "expected ')' closing '_Generic'");
        return std::make_unique<GenericSelectionExpr>(std::move(controlling),
                                                        std::move(assocs), loc);
    }
    case TK::KW_try: {
        // try expr — unwrap optional, propagate null on empty
        consume();
        auto inner = parseUnaryExpr();
        return std::make_unique<TryExpr>(std::move(inner), loc);
    }
    case TK::KW_match:
        // Only reached in expression position — parseStmt() intercepts
        // 'match' at the start of a statement and routes it to
        // parseMatchStmt() before parseExpr() is ever called, so the two
        // forms never compete for the same 'match' token.
        return parseMatchExpr();
    default:
        return parseCastExpr();
    }
}

ExprPtr Parser::parseCastExpr() {
    // Try to parse (type) expr cast
    // Heuristic: '(' followed by a type keyword → cast
    if (cur().is(TK::LParen) && isTypeStart(peek())) {
        size_t saved = pos_;
        // '(name)' followed by a token that is also a binary operator
        // ('(x) + 1', '(x) * y', '(x) & m', '(x) - 1') is a cast only if
        // 'name' is a type this translation unit has declared; otherwise
        // it's a parenthesized operand. (Same rule C uses for typedef
        // names, restricted to the operators that are ambiguous.)
        if (peek().is(TK::Ident) && pos_ + 3 < toks_.size() &&
            toks_[pos_ + 2].is(TK::RParen) && !typeNames_.count(peek().text)) {
            const Token &after = toks_[pos_ + 3];
            if (after.is(TK::Plus) || after.is(TK::Minus) ||
                after.is(TK::Star) || after.is(TK::Amp))
                return parsePostfixExpr();
        }
        size_t diagMark = diag_.checkpoint();
        bool wasSilent = diag_.isSilent();
        diag_.setSilent(true); // speculative — don't surface errors unless we commit
        consume(); // '('
        // Try to parse type
        size_t bodies = pendingAnonStructs_.size();
        TypePtr t = parseType();
        // Committing needs both a matching ')' AND a token after it that
        // could plausibly start the cast's operand — otherwise a bare
        // identifier type-guess like '(x)' in '(x) = 5' or '(x).field' would
        // "succeed" as a cast up through the ')' and only fail later trying
        // to parse '=' or '.' as an operand, instead of being recognized as
        // not a cast at all.
        bool ok = cur().is(TK::RParen) && canStartCastOperand(peek());
        diag_.setSilent(wasSilent);
        if (ok) {
            consume(); // ')'
            auto e = parseUnaryExpr();
            return std::make_unique<CastExpr>(std::move(t), std::move(e), toks_[saved].loc);
        }
        // Not a cast — restore both the token position and any diagnostics
        // emitted while speculatively parsing a type that didn't pan out.
        pos_ = saved;
        pendingAnonStructs_.resize(bodies);
        diag_.discardSince(diagMark);
    }
    // A prefix operator applied to another prefix operator's operand
    // ('**pp', '-*p', '!!x', '- -x'): the unary cases above parse their
    // operand through here, so hand nested prefix operators back to
    // parseUnaryExpr instead of letting parsePrimaryExpr reject them.
    switch (cur().kind) {
    case TK::Minus: case TK::Bang: case TK::Tilde:
    case TK::PlusPlus: case TK::MinusMinus:
    case TK::Amp: case TK::Star:
    case TK::KW_sizeof: case TK::KW_alignof:
        return parseUnaryExpr();
    default:
        return parsePostfixExpr();
    }
}

ExprPtr Parser::parsePostfixExpr() {
    auto e = parsePrimaryExpr();
    for (;;) {
        auto loc = cur().loc;
        if (cur().is(TK::LBracket)) {
            consume();
            // Check for slice expr: arr[start..end], arr[..end], arr[start..], arr[..]
            if (cur().is(TK::DotDot)) {
                // arr[..end] or arr[..]
                consume();
                ExprPtr endE;
                if (!cur().is(TK::RBracket))
                    endE = parseExpr();
                expect(TK::RBracket, "expected ']'");
                e = std::make_unique<SliceExpr>(std::move(e), nullptr, std::move(endE), loc);
            } else {
                auto idx = parseExpr();
                if (cur().is(TK::DotDot)) {
                    // arr[start..end] or arr[start..]
                    consume();
                    ExprPtr endE;
                    if (!cur().is(TK::RBracket))
                        endE = parseExpr();
                    expect(TK::RBracket, "expected ']'");
                    e = std::make_unique<SliceExpr>(std::move(e), std::move(idx), std::move(endE), loc);
                } else {
                    expect(TK::RBracket, "expected ']'");
                    e = std::make_unique<SubscriptExpr>(std::move(e), std::move(idx), loc);
                }
            }
        } else if (cur().is(TK::LParen)) {
            consume();
            std::vector<ExprPtr> args;
            while (!atEnd() && !cur().is(TK::RParen)) {
                args.push_back(parseAssignExpr());
                if (!match(TK::Comma)) break;
            }
            expect(TK::RParen, "expected ')' closing call");
            e = std::make_unique<CallExpr>(std::move(e), std::move(args), loc);
        } else if (cur().is(TK::Dot)) {
            consume();
            std::string field;
            // 'default' is a keyword (switch/match's default label) but is
            // also the name of the nullable-pointer/reference/Optional
            // '.default(value)' pseudo-method (see Sema::checkCall) — a
            // dotted position is never ambiguous with the label use, so it
            // gets a targeted carve-out rather than accepting every
            // keyword as a field name here.
            if (cur().is(TK::Ident) || cur().is(TK::KW_default) ||
                (isWordKeyword(cur()) && peek().is(TK::LParen))) {   // x.join(...)
                field = cur().text; consume();
            } else if (cur().is(TK::IntLit)) {
                // Tuple field access: t.0, t.1, ...
                field = std::to_string(cur().intVal); consume();
            } else {
                diag_.error(cur().loc, "expected field name");
                field = ""; consume();
            }
            e = std::make_unique<MemberExpr>(std::move(e), std::move(field), false, loc);
        } else if (cur().is(TK::Arrow)) {
            consume();
            std::string field = cur().text;
            if (!cur().is(TK::Ident) && !cur().is(TK::KW_default) &&
                !(isWordKeyword(cur()) && peek().is(TK::LParen)))
                diag_.error(cur().loc, "expected field name");
            else consume();
            e = std::make_unique<MemberExpr>(std::move(e), std::move(field), true, loc);
        } else if (cur().is(TK::PlusPlus)) {
            consume();
            e = std::make_unique<UnaryExpr>(UnaryOp::PostInc, std::move(e), loc);
        } else if (cur().is(TK::MinusMinus)) {
            consume();
            e = std::make_unique<UnaryExpr>(UnaryOp::PostDec, std::move(e), loc);
        } else if (cur().is(TK::Bang)) {
            // Postfix force-unwrap 'x!' (see UnaryOp::ForceUnwrap) — '!='
            // is its own distinct token (BangEq) from the lexer, so a bare
            // TK::Bang here is never part of a following '!=' comparison.
            consume();
            e = std::make_unique<UnaryExpr>(UnaryOp::ForceUnwrap, std::move(e), loc);
        } else {
            break;
        }
    }
    return e;
}

ExprPtr Parser::parsePrimaryExpr() {
    auto loc = cur().loc;
    // 'needs_drop(T)': a compile-time constant, 1 if T owns something that
    // must be dropped (for 'if const' in generic code).
    bool holdsBorrow = cur().isIdent("holds_borrow_");
    if ((holdsBorrow || cur().isIdent("needs_drop")) && peek().is(TK::LParen)) {
        consume();
        consume();
        auto t = parseType();
        expect(TK::RParen, "expected ')' after needs_drop type");
        auto fc = std::make_unique<FieldCountExpr>(std::move(t), loc);
        fc->isNeedsDrop = true;
        fc->isHoldsBorrow = holdsBorrow;
        return fc;
    }
    switch (cur().kind) {
    case TK::KW_fn_eval:
        // Parsed here (not parseUnaryExpr, unlike 'match'/'_Generic') so
        // the result flows through parsePostfixExpr's call-chaining loop —
        // 'fn_eval(obj, shape)(&obj, args...)' calling the result
        // immediately is the expected usage, not an edge case.
        return parseFnEvalExpr();
    case TK::IntLit: {
        int64_t v   = cur().intVal;
        bool isLL   = cur().isLongLong;
        bool isUns  = cur().isUnsigned;
        consume();
        auto expr = std::make_unique<IntLitExpr>(v, loc);
        expr->isLongLong = isLL;
        expr->isUnsigned = isUns;
        return expr;
    }
    case TK::FloatLit: {
        double v = cur().floatVal;
        bool f32 = cur().isFloat32;
        consume();
        return std::make_unique<FloatLitExpr>(v, loc, f32);
    }
    case TK::StringLit: {
        // Adjacent string-literal concatenation (C translation phase 6):
        // "a" "b" is one literal "ab" — used pervasively for wrapping long
        // format strings/messages across lines and by macro-generated
        // strings (e.g. token-pasting a prefix onto a literal).
        std::string s = cur().text; consume();
        while (cur().is(TK::StringLit)) { s += cur().text; consume(); }
        return std::make_unique<StringLitExpr>(std::move(s), loc);
    }
    case TK::CharLit: {
        char c = cur().text.empty() ? 0 : cur().text[0]; consume();
        return std::make_unique<CharLitExpr>(c, loc);
    }
    case TK::KW_true:  consume(); return std::make_unique<BoolLitExpr>(true, loc);
    case TK::KW_false: consume(); return std::make_unique<BoolLitExpr>(false, loc);
    case TK::KW_null:  consume(); return std::make_unique<NullLitExpr>(loc);
    case TK::Ident: {
        std::string name = cur().text; consume();
        // Namespace-qualified reference: std::foo, a::b::c, ... — joined
        // into one IdentExpr whose 'name' is the qualified string; Sema
        // resolves it against the namespace registry (see checkIdent).
        while (cur().is(TK::ColonColon) && (peek().is(TK::Ident) || isWordKeyword(peek()))) {
            consume(); // '::'
            name += "::";
            name += cur().text;
            consume();
        }
        return std::make_unique<IdentExpr>(std::move(name), loc);
    }
    case TK::KW_stack: case TK::KW_heap:
    case TK::KW_arena: case TK::KW_capacity:
    case TK::KW_self: {  // self is a valid expression in method bodies
        std::string name = cur().text; consume();
        return std::make_unique<IdentExpr>(std::move(name), loc);
    }
    case TK::LParen: {
        consume();
        // '(e1, e2, ..., eN)' is the C comma operator, not a tuple
        // literal (the 'tuple(T1, T2, ...)' *type* syntax above is
        // unrelated — parseType's handling, not this value position):
        // evaluate every operand left to right for its side effects, in a
        // left-associative BinaryOp::Comma chain whose value and type are
        // simply the last operand's — see applyBinaryOp's Comma case in
        // CodeGen.cpp for why that chain must bypass the usual arithmetic
        // width-unification logic.
        auto e = parseAssignExpr();
        while (cur().is(TK::Comma)) {
            auto commaLoc = cur().loc;
            consume();
            auto rhs = parseAssignExpr();
            e = std::make_unique<BinaryExpr>(BinaryOp::Comma, std::move(e), std::move(rhs), commaLoc);
        }
        expect(TK::RParen, "expected ')' closing parenthesized expression");
        if (e->kind == ExprKind::Binary && static_cast<BinaryExpr &>(*e).op == BinaryOp::Comma)
            static_cast<BinaryExpr &>(*e).parenComma = true;   // maybe a tuple literal (Sema decides)
        return e;
    }
    case TK::LBrace: {
        // Compound initializer: { a, b, c }, with C99 designators:
        // '{.field = val, ...}' (struct) and '{[i] = val, ...}' (array).
        // GNU's older 'field: val' colon form is also accepted since it's
        // common in ported C code (e.g. some Linux kernel-style headers).
        consume();
        std::vector<ExprPtr> inits;
        std::vector<std::string> designatedFields;
        std::vector<int64_t> designatedIndices;
        while (!atEnd() && !cur().is(TK::RBrace)) {
            std::string fieldDesig;
            int64_t indexDesig = -1;
            if (cur().is(TK::Dot) && peek().is(TK::Ident)) {
                consume(); // '.'
                fieldDesig = cur().text;
                consume();
                if (cur().is(TK::Colon)) consume(); // tolerate GNU 'field: val'
                else expect(TK::Eq, "expected '=' after '.field' designator");
            } else if (cur().is(TK::LBracket)) {
                consume(); // '['
                indexDesig = parseArraySizeConst();
                expect(TK::RBracket, "expected ']' closing array designator");
                if (cur().is(TK::Colon)) consume();
                else expect(TK::Eq, "expected '=' after array designator");
            }
            designatedFields.push_back(fieldDesig);
            designatedIndices.push_back(indexDesig);
            inits.push_back(parseAssignExpr());
            if (!match(TK::Comma)) break;
        }
        expect(TK::RBrace, "expected '}' closing initializer");
        auto ci = std::make_unique<CompoundInitExpr>(std::move(inits), loc);
        ci->designatedFields  = std::move(designatedFields);
        ci->designatedIndices = std::move(designatedIndices);
        return ci;
    }
    case TK::KW_new: {
        // new<RegionName> Type
        consume();
        std::string regionName;
        if (match(TK::Lt)) {
            if (cur().is(TK::Ident)) { regionName = cur().text; consume(); }
            expect(TK::Gt, "expected '>' closing region parameter");
        }
        TypePtr allocType = parseBaseType();
        auto ne = std::make_unique<NewExpr>(std::move(regionName), std::move(allocType), loc);
        // 'new<R> Type[count]' — array form, 'count' a general (runtime)
        // expression, not restricted to a compile-time constant the way a
        // fixed declarator array size is.
        if (match(TK::LBracket)) {
            ne->arraySize = parseExpr();
            expect(TK::RBracket, "expected ']' closing 'new' array size");
        }
        return ne;
    }
    case TK::KW_arena_reset: {
        // arena_reset<RegionName>()
        consume();
        std::string regionName;
        if (match(TK::Lt)) {
            if (cur().is(TK::Ident)) { regionName = cur().text; consume(); }
            expect(TK::Gt, "expected '>' closing region parameter");
        }
        expect(TK::LParen, "expected '(' for arena_reset");
        expect(TK::RParen, "expected ')' for arena_reset");
        // Represent as a CallExpr with a special callee name
        auto callee = std::make_unique<IdentExpr>("__arena_reset_" + regionName, loc);
        return std::make_unique<CallExpr>(std::move(callee), std::vector<ExprPtr>{}, loc);
    }
    case TK::KW_arena_destroy: {
        // arena_destroy<RegionName>() — frees the region's backing buffer
        // (arena_reset<R>() above only rewinds the bump pointer for reuse;
        // this actually releases the memory, for a region that's done
        // being used for the rest of the program).
        consume();
        std::string regionName;
        if (match(TK::Lt)) {
            if (cur().is(TK::Ident)) { regionName = cur().text; consume(); }
            expect(TK::Gt, "expected '>' closing region parameter");
        }
        expect(TK::LParen, "expected '(' for arena_destroy");
        expect(TK::RParen, "expected ')' for arena_destroy");
        auto callee = std::make_unique<IdentExpr>("__arena_destroy_" + regionName, loc);
        return std::make_unique<CallExpr>(std::move(callee), std::vector<ExprPtr>{}, loc);
    }
    case TK::KW_arena_mark: {
        // arena_mark<RegionName>() — returns the region's current byte
        // offset as an 'unsigned long' checkpoint, for a later
        // arena_free_to<RegionName>(mark) to rewind to.
        consume();
        std::string regionName;
        if (match(TK::Lt)) {
            if (cur().is(TK::Ident)) { regionName = cur().text; consume(); }
            expect(TK::Gt, "expected '>' closing region parameter");
        }
        expect(TK::LParen, "expected '(' for arena_mark");
        expect(TK::RParen, "expected ')' for arena_mark");
        auto callee = std::make_unique<IdentExpr>("__arena_mark_" + regionName, loc);
        return std::make_unique<CallExpr>(std::move(callee), std::vector<ExprPtr>{}, loc);
    }
    case TK::KW_arena_free_to: {
        // arena_free_to<RegionName>(mark) — rewinds the region's bump
        // offset back to a checkpoint from arena_mark<RegionName>(),
        // freeing everything allocated after it while keeping everything
        // allocated before it (unlike arena_reset<R>(), which always
        // rewinds all the way to zero).
        consume();
        std::string regionName;
        if (match(TK::Lt)) {
            if (cur().is(TK::Ident)) { regionName = cur().text; consume(); }
            expect(TK::Gt, "expected '>' closing region parameter");
        }
        expect(TK::LParen, "expected '(' for arena_free_to");
        std::vector<ExprPtr> args;
        args.push_back(parseAssignExpr()); // avoid consuming ',' as the comma operator
        expect(TK::RParen, "expected ')' for arena_free_to");
        auto callee = std::make_unique<IdentExpr>("__arena_free_to_" + regionName, loc);
        return std::make_unique<CallExpr>(std::move(callee), std::move(args), loc);
    }
    case TK::KW_spawn: {
        // spawn(fn_expr, arg_expr)
        consume();
        expect(TK::LParen, "expected '(' after 'spawn'");
        auto fnExpr = parseAssignExpr();
        expect(TK::Comma, "expected ',' separating spawn arguments");
        auto argExpr = parseAssignExpr();
        expect(TK::RParen, "expected ')' closing spawn");
        return std::make_unique<SpawnExpr>(std::move(fnExpr), std::move(argExpr), loc);
    }
    case TK::KW_join: {
        // join(handle_expr)
        consume();
        expect(TK::LParen, "expected '(' after 'join'");
        auto handle = parseExpr();
        expect(TK::RParen, "expected ')' closing join");
        auto callee = std::make_unique<IdentExpr>("__safec_join", loc);
        std::vector<ExprPtr> args;
        args.push_back(std::move(handle));
        return std::make_unique<CallExpr>(std::move(callee), std::move(args), loc);
    }
    default:
        diag_.error(loc, std::string("unexpected token '") + cur().text + "' in expression");
        consume();
        return std::make_unique<IntLitExpr>(0, loc); // error recovery sentinel
    }
}

} // namespace safec

// Closes a type-argument list. 'A<B<int>>' lexes its two closers as one
// '>>' token: consume half of it, leaving a '>' for the outer list.
void safec::Parser::expectTypeArgClose() {
    if (cur().is(TK::RShift)) {
        toks_[pos_].kind = TK::Gt;
        toks_[pos_].text = ">";
        return;
    }
    expect(TK::Gt, "expected '>' closing generic struct type arguments");
}
