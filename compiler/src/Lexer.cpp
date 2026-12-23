#include <unordered_set>
#include "safec/Lexer.h"
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>

namespace safec {

// ── Keyword table ─────────────────────────────────────────────────────────────
TK Lexer::keywordKind(const std::string &w) {
    static const std::unordered_map<std::string, TK> kw = {
        // C keywords
        {"auto",          TK::KW_auto},
        {"break",         TK::KW_break},
        {"case",          TK::KW_case},
        {"char",          TK::KW_char},
        {"const",         TK::KW_const},
        {"continue",      TK::KW_continue},
        {"default",       TK::KW_default},
        {"do",            TK::KW_do},
        {"double",        TK::KW_double},
        {"else",          TK::KW_else},
        {"enum",          TK::KW_enum},
        {"extern",        TK::KW_extern},
        {"float",         TK::KW_float},
        {"for",           TK::KW_for},
        {"goto",          TK::KW_goto},
        {"if",            TK::KW_if},
        {"inline",        TK::KW_inline},
        {"int",           TK::KW_int},
        {"long",          TK::KW_long},
        {"register",      TK::KW_register},
        {"restrict",      TK::KW_restrict},
        {"return",        TK::KW_return},
        {"short",         TK::KW_short},
        {"signed",        TK::KW_signed},
        {"sizeof",        TK::KW_sizeof},
        {"static",        TK::KW_static},
        {"struct",        TK::KW_struct},
        {"switch",        TK::KW_switch},
        {"typedef",       TK::KW_typedef},
        {"union",         TK::KW_union},
        {"unsigned",      TK::KW_unsigned},
        {"void",          TK::KW_void},
        {"volatile",      TK::KW_volatile},
        {"while",         TK::KW_while},
        {"bool",          TK::KW_bool},
        {"true",          TK::KW_true},
        {"false",         TK::KW_false},
        {"null",          TK::KW_null},
        // SafeC keywords
        {"region",        TK::KW_region},
        {"unsafe",        TK::KW_unsafe},
        {"consteval",     TK::KW_consteval},
        {"generic",       TK::KW_generic},
        {"static_assert", TK::KW_static_assert},
        // Contextual (we tokenize them as keywords but allow ident use in parser)
        {"stack",         TK::KW_stack},
        {"heap",          TK::KW_heap},
        {"arena",         TK::KW_arena},
        {"capacity",      TK::KW_capacity},
        // Method / object model keywords
        {"self",          TK::KW_self},
        {"operator",      TK::KW_operator},
        {"new",           TK::KW_new},
        {"arena_reset",   TK::KW_arena_reset},
        {"arena_destroy", TK::KW_arena_destroy},
        {"arena_mark",    TK::KW_arena_mark},
        {"arena_free_to", TK::KW_arena_free_to},
        {"tuple",         TK::KW_tuple},
        {"spawn",         TK::KW_spawn},
        {"join",          TK::KW_join},
        // New SafeC features
        {"defer",         TK::KW_defer},
        {"errdefer",      TK::KW_errdefer},
        {"match",         TK::KW_match},
        {"packed",        TK::KW_packed},
        {"try",           TK::KW_try},
        {"must_use",      TK::KW_must_use},
        {"fn",            TK::KW_fn},
        {"alignof",       TK::KW_alignof},
        {"typeof",        TK::KW_typeof},
        {"fieldcount",    TK::KW_fieldcount},
        // Bare-metal / effect system
        {"naked",         TK::KW_naked},
        {"interrupt",     TK::KW_interrupt},
        {"section",       TK::KW_section},
        {"noreturn",      TK::KW_noreturn},
        {"asm",           TK::KW_asm},
        {"pure",          TK::KW_pure},
        {"atomic",        TK::KW_atomic},
        {"newtype",       TK::KW_newtype},
        {"trait",         TK::KW_trait},
        {"fn_eval",       TK::KW_fn_eval},
        // Thread-local storage
        {"thread_local",  TK::KW_thread_local},
        {"_Thread_local", TK::KW_thread_local},  // C11 spelling
        {"__thread",      TK::KW_thread_local},  // GCC spelling
        // Calling conventions
        {"__stdcall",     TK::KW_stdcall},
        {"__cdecl",       TK::KW_cdecl},
        {"__fastcall",    TK::KW_fastcall},
        // Namespaces
        {"namespace",     TK::KW_namespace},
        // Compile-time-init enforcement (constexpr trio: const fn == constexpr,
        // consteval fn == consteval, constinit == this)
        {"constinit",     TK::KW_constinit},
        // C11 type-generic selection
        {"_Generic",      TK::KW_c11_generic},
        // "align" recognized contextually by parser (not a keyword)
    };
    auto it = kw.find(w);
    return (it != kw.end()) ? it->second : TK::Ident;
}

// ── Constructor ───────────────────────────────────────────────────────────────
Lexer::Lexer(std::string source, const char *filename, DiagEngine &diag)
    : src_(std::move(source)), filename_(filename), diag_(diag) {}

// ── Character helpers ─────────────────────────────────────────────────────────
char Lexer::peek(int offset) const {
    size_t idx = pos_ + offset;
    return (idx < src_.size()) ? src_[idx] : '\0';
}

char Lexer::advance() {
    char c = src_[pos_++];
    if (c == '\n') { ++line_; col_ = 1; }
    else           { ++col_; }
    return c;
}

bool Lexer::skipLineComment() {
    if (peek() == '/' && peek(1) == '/') {
        while (!atEnd() && peek() != '\n') advance();
        return true;
    }
    return false;
}

bool Lexer::skipBlockComment() {
    if (peek() == '/' && peek(1) == '*') {
        advance(); advance();
        while (!atEnd()) {
            if (peek() == '*' && peek(1) == '/') {
                advance(); advance();
                return true;
            }
            advance();
        }
        diag_.error(curLoc(), "unterminated block comment");
        return true;
    }
    return false;
}

void Lexer::skipWhitespaceAndComments() {
    while (!atEnd()) {
        char c = peek();
        if (std::isspace(c)) { advance(); continue; }
        if (skipLineComment())  continue;
        if (skipBlockComment()) continue;
        if (c == '#' && col_ == 1 && peek(1) == ' ' && std::isdigit((unsigned char)peek(2))) {
            skipLineMarker();
            continue;
        }
        break;
    }
}

// GNU-style line marker '# <line> "<file>"' emitted by the preprocessor
// around #include'd text, so token locations name the real file and line
// instead of a position in the concatenated translation unit.
void Lexer::skipLineMarker() {
    // Interned for the process lifetime: SourceLocation keeps a raw
    // 'const char*' that diagnostics read long after this Lexer is gone.
    advance(); advance(); // "# "
    unsigned n = 0;
    while (!atEnd() && std::isdigit((unsigned char)peek())) n = n * 10 + (unsigned)(advance() - '0');
    while (!atEnd() && peek() == ' ') advance();
    if (peek() == '"') {
        advance();
        std::string f;
        while (!atEnd() && peek() != '"' && peek() != '\n') f += advance();
        if (peek() == '"') advance();
        filename_ = internFileName(f);
    }
    while (!atEnd() && peek() != '\n') advance();
    if (!atEnd()) advance();
    line_ = n ? n : 1;
    col_ = 1;
}

// ── Number ────────────────────────────────────────────────────────────────────
Token Lexer::lexNumber() {
    startLoc_ = curLoc();
    std::string s;
    bool isFloat = false;
    bool isHex   = false;

    bool isBinary = false;
    bool isOctal  = false;
    if (peek() == '0' && (peek(1) == 'x' || peek(1) == 'X')) {
        s += advance(); s += advance(); // "0x"
        isHex = true;
        while (!atEnd() && std::isxdigit(peek())) s += advance();
        // C99 hex float: 0x1.8p3 (the exponent is required)
        size_t k = 0;
        if (peek() == '.') { ++k; while (std::isxdigit(peek(k))) ++k; }
        if (peek(k) == 'p' || peek(k) == 'P') {
            size_t d = k + 1;
            if (peek(d) == '+' || peek(d) == '-') ++d;
            if (std::isdigit(peek(d))) {
                isFloat = true;
                while (k-- > 0) s += advance();
                s += advance();                                   // 'p'
                if (peek() == '+' || peek() == '-') s += advance();
                while (!atEnd() && std::isdigit(peek())) s += advance();
            }
        }
    } else if (peek() == '0' && (peek(1) == 'b' || peek(1) == 'B')) {
        s += advance(); s += advance(); // "0b"
        isBinary = true;
        while (!atEnd() && (peek() == '0' || peek() == '1')) s += advance();
    } else if (peek() == '0' && (peek(1) == 'o' || peek(1) == 'O')) {
        s += advance(); s += advance(); // "0o"
        isOctal = true;
        while (!atEnd() && peek() >= '0' && peek() <= '7') s += advance();
    } else {
        // 't.1.0' is two tuple accesses, not 't' and '1.0'
        bool tupleIndex = pos_ >= 2 && src_[pos_ - 1] == '.' && afterOperand(2);
        while (!atEnd() && std::isdigit(peek())) s += advance();
        if (!tupleIndex && !atEnd() && peek() == '.' && peek(1) != '.') {
            isFloat = true;
            s += advance();
            while (!atEnd() && std::isdigit(peek())) s += advance();
        }
        if (!atEnd() && (peek() == 'e' || peek() == 'E')) {
            isFloat = true;
            s += advance();
            if (!atEnd() && (peek() == '+' || peek() == '-')) s += advance();
            while (!atEnd() && std::isdigit(peek())) s += advance();
        }
    }

    // Save the numeric-only part for parsing before consuming the suffix.
    // For 0b/0o literals this drops the prefix so std::strtoull can parse
    // with an explicit base (it doesn't understand "0b"/"0o" itself).
    std::string digits = (isBinary || isOctal) ? s.substr(2) : s;

    // Optional suffix: u/U (unsigned), l/L (long), ll/LL (long long), f/F (float).
    bool isUnsigned = false;
    bool isLongLong = false;
    bool isF32 = false;
    while (!atEnd() && (peek() == 'u' || peek() == 'U' ||
                        peek() == 'l' || peek() == 'L' ||
                        peek() == 'f' || peek() == 'F')) {
        char sf = peek();
        s += advance();
        if (sf == 'f' || sf == 'F') { isFloat = true; isF32 = true; }
        if (sf == 'u' || sf == 'U') isUnsigned = true;
        if (sf == 'l' || sf == 'L') {
            // Check for LL/ll suffix
            if (!atEnd() && (peek() == 'l' || peek() == 'L')) {
                s += advance(); // consume second l/L
                isLongLong = true;
            } else {
                isLongLong = true; // L alone also forces long
            }
        }
    }

    if ((isHex && digits.size() == 2) || ((isBinary || isOctal) && digits.empty()))
        diag_.error(startLoc_, "'" + s + "' has no digits");

    Token tok;
    tok.loc        = startLoc_;
    tok.text       = s;
    tok.isLongLong = isLongLong;
    tok.isUnsigned = isUnsigned;
    if (isFloat) {
        tok.kind      = TK::FloatLit;
        tok.floatVal  = std::strtod(digits.c_str(), nullptr);
        tok.isFloat32 = isF32;
    } else {
        tok.kind = TK::IntLit;
        // For unsigned literals (or numbers that exceed LLONG_MAX),
        // parse as unsigned long long and reinterpret the bit pattern.
        bool tooBig = false;
        int base = isHex ? 16 : (isBinary ? 2 : (isOctal ? 8 : 10));
        if (isUnsigned) {
            // Parse as unsigned; reinterpret bits as int64_t.
            errno = 0;
            unsigned long long uval = std::strtoull(digits.c_str(), nullptr, base);
            tooBig = errno == ERANGE;
            tok.intVal = static_cast<int64_t>(uval);
        } else {
            // Try signed; if it overflows LLONG range, reinterpret as unsigned.
            errno = 0;
            long long sval = std::strtoll(digits.c_str(), nullptr, base);
            if (errno == ERANGE) {
                // Number exceeds signed range — parse unsigned and reinterpret.
                errno = 0;
                unsigned long long uval = std::strtoull(digits.c_str(), nullptr, base);
                tooBig = errno == ERANGE;
                tok.intVal = static_cast<int64_t>(uval);
            } else {
                tok.intVal = sval;
            }
        }
        if (tooBig)
            diag_.error(startLoc_, "integer literal '" + s + "' is too large for any integer type");
        // C reads a leading 0 as octal; SafeC reads decimal (octal is 0o17).
        else if (base == 10 && digits.size() > 1 && digits[0] == '0' &&
                 std::strtoll(digits.c_str(), nullptr, 8) != tok.intVal)
            diag_.warn(startLoc_, "'" + s + "' is decimal " + std::to_string(tok.intVal) +
                       " here, not octal as in C; write '0o" + digits.substr(digits.find_first_not_of('0')) +
                       "' for octal or drop the leading 0");
    }
    return tok;
}

// '\0', '\12', '\033': up to three octal digits, the first already read.
char Lexer::octalEscape(char first) {
    int v = first - '0';
    for (int i = 0; i < 2 && !atEnd() && peek() >= '0' && peek() <= '7'; ++i) v = v * 8 + (advance() - '0');
    if (v > 255) diag_.error(curLoc(), "octal escape sequence out of range");
    return static_cast<char>(v);
}

// ── String ────────────────────────────────────────────────────────────────────
Token Lexer::lexString() {
    startLoc_ = curLoc();
    advance(); // consume opening "
    std::string s;
    while (!atEnd() && peek() != '"') {
        char c = advance();
        if (c == '\\') {
            if (atEnd()) break;
            char esc = advance();
            switch (esc) {
            case 'n':  s += '\n'; break;
            case 't':  s += '\t'; break;
            case 'r':  s += '\r'; break;
            case '\\': s += '\\'; break;
            case '"':  s += '"';  break;
            case '\'': s += '\''; break;
            case '?':  s += '?';  break;
            case 'a':  s += '\a'; break;
            case 'b':  s += '\b'; break;
            case 'f':  s += '\f'; break;
            case 'v':  s += '\v'; break;
            case 'e':  s += '\x1b'; break; // GNU extension, as in clang/gcc
            case '0': case '1': case '2': case '3':
            case '4': case '5': case '6': case '7': s += octalEscape(esc); break;
            case 'x': {
                std::string hex;
                while (hex.size() < 2 && !atEnd() && std::isxdigit(peek())) hex += advance();
                if (hex.empty()) {
                    diag_.error(curLoc(), "\\x used with no following hex digits");
                } else {
                    s += static_cast<char>(std::strtoul(hex.c_str(), nullptr, 16));
                }
                break;
            }
            default:   s += '\\'; s += esc;
            }
        } else {
            s += c;
        }
    }
    if (atEnd()) diag_.error(startLoc_, "unterminated string literal");
    else advance(); // consume closing "
    return {TK::StringLit, s, startLoc_};
}

// ── Char ──────────────────────────────────────────────────────────────────────
Token Lexer::lexChar() {
    startLoc_ = curLoc();
    advance(); // consume '
    std::string s;
    char c = advance();
    if (c == '\\') {
        char esc = advance();
        switch (esc) {
        case 'n': c = '\n'; break; case 't': c = '\t'; break;
        case 'r': c = '\r'; break; case '\\': c = '\\'; break;
        case '\'': c = '\''; break; 
        case '0': case '1': case '2': case '3':
        case '4': case '5': case '6': case '7': c = octalEscape(esc); break;
        case 'a': c = '\a'; break; case 'b': c = '\b'; break;
        case 'f': c = '\f'; break; case 'v': c = '\v'; break;
        case 'e': c = '\x1b'; break; case '"': c = '"'; break;
        case '?': c = '?'; break;
        case 'x': {
            std::string hex;
            while (hex.size() < 2 && !atEnd() && std::isxdigit(peek())) hex += advance();
            if (hex.empty()) {
                diag_.error(curLoc(), "\\x used with no following hex digits");
            } else {
                c = static_cast<char>(std::strtoul(hex.c_str(), nullptr, 16));
            }
            break;
        }
        default: c = esc;
        }
    }
    s += c;
    if (peek() != '\'') diag_.error(startLoc_, "expected closing ' in char literal");
    else advance();
    Token tok{TK::CharLit, s, startLoc_};
    tok.intVal = static_cast<unsigned char>(s[0]);
    return tok;
}

// ── Identifier or keyword ─────────────────────────────────────────────────────
Token Lexer::lexIdOrKeyword() {
    startLoc_ = curLoc();
    std::string s;
    while (!atEnd() && (std::isalnum(peek()) || peek() == '_')) s += advance();
    TK k = keywordKind(s);
    return {k, s, startLoc_};
}

// ── Punctuation & operators ───────────────────────────────────────────────────
Token Lexer::lexPunct() {
    startLoc_ = curLoc();
    char c = advance();
    auto mk = [&](TK k, std::string s) { return Token{k, std::move(s), startLoc_}; };
    auto next1 = [&]() { return peek(); };
    auto eat   = [&](char e) -> bool {
        if (peek() == e) { advance(); return true; }
        return false;
    };

    switch (c) {
    case '+':
        if (eat('+')) return mk(TK::PlusPlus, "++");
        if (eat('=')) return mk(TK::PlusEq,   "+=");
        if (eat('|')) return mk(TK::PlusPipe,    "+|");
        if (eat('%')) return mk(TK::PlusPercent, "+%");
        return mk(TK::Plus, "+");
    case '-':
        if (eat('-')) return mk(TK::MinusMinus, "--");
        if (eat('>')) return mk(TK::Arrow,      "->");
        if (eat('=')) return mk(TK::MinusEq,    "-=");
        if (eat('|')) return mk(TK::MinusPipe,    "-|");
        if (eat('%')) return mk(TK::MinusPercent, "-%");
        return mk(TK::Minus, "-");
    case '*':
        if (eat('=')) return mk(TK::StarEq, "*=");
        if (eat('|')) return mk(TK::StarPipe,    "*|");
        if (eat('%')) return mk(TK::StarPercent, "*%");
        return mk(TK::Star, "*");
    case '/':
        if (eat('=')) return mk(TK::SlashEq, "/=");
        return mk(TK::Slash, "/");
    case '%':
        if (eat('=')) return mk(TK::PercentEq, "%=");
        return mk(TK::Percent, "%");
    case '&':
        if (eat('&')) return mk(TK::AmpAmp, "&&");
        if (eat('=')) return mk(TK::AmpEq,  "&=");
        return mk(TK::Amp, "&");
    case '|':
        if (eat('|')) return mk(TK::PipePipe, "||");
        if (eat('=')) return mk(TK::PipeEq,   "|=");
        return mk(TK::Pipe, "|");
    case '^':
        if (eat('=')) return mk(TK::CaretEq, "^=");
        return mk(TK::Caret, "^");
    case '~': return mk(TK::Tilde, "~");
    case '!':
        if (eat('=')) return mk(TK::BangEq, "!=");
        return mk(TK::Bang, "!");
    case '=':
        if (eat('=')) return mk(TK::EqEq, "==");
        if (eat('>')) return mk(TK::FatArrow, "=>");
        return mk(TK::Eq, "=");
    case '<':
        if (eat('<')) {
            if (eat('=')) return mk(TK::LShiftEq, "<<=");
            return mk(TK::LShift, "<<");
        }
        if (eat('=')) return mk(TK::LtEq, "<=");
        return mk(TK::Lt, "<");
    case '>':
        if (eat('>')) {
            if (eat('=')) return mk(TK::RShiftEq, ">>=");
            return mk(TK::RShift, ">>");
        }
        if (eat('=')) return mk(TK::GtEq, ">=");
        return mk(TK::Gt, ">");
    case '?':
        if (next1() == '&') { advance(); return mk(TK::QuestionAmp, "?&"); }
        return mk(TK::Question, "?");
    case ':':
        if (peek() == ':') { advance(); return mk(TK::ColonColon, "::"); }
        return mk(TK::Colon, ":");
    case '.':
        if (peek() == '.' && peek(1) == '.') { advance(); advance(); return mk(TK::DotDotDot, "..."); }
        if (peek() == '.') { advance(); return mk(TK::DotDot, ".."); }
        return mk(TK::Dot, ".");
    case '(': return mk(TK::LParen, "(");
    case ')': return mk(TK::RParen, ")");
    case '{': return mk(TK::LBrace, "{");
    case '}': return mk(TK::RBrace, "}");
    case '[': return mk(TK::LBracket, "[");
    case ']': return mk(TK::RBracket, "]");
    case ';': return mk(TK::Semicolon, ";");
    case ',': return mk(TK::Comma, ",");
    case '#': return mk(TK::Hash, "#");
    default: {
        diag_.error(startLoc_, std::string("unexpected character '") + c + "'");
        return mk(TK::Invalid, std::string(1, c));
    }
    }
}

// ── next() ────────────────────────────────────────────────────────────────────
// Is the previous character the end of an operand ('t.0', 'f().1')? Then a
// '.' followed by a digit is a tuple access, not the start of '.5'.
bool Lexer::afterOperand(size_t back) const {
    if (pos_ < back) return false;
    unsigned char p = (unsigned char)src_[pos_ - back];
    return std::isalnum(p) || p == '_' || p == ')' || p == ']';
}

Token Lexer::next() {
    skipWhitespaceAndComments();
    if (atEnd()) return {TK::Eof, "", {line_, col_, filename_}};

    char c = peek();
    if (std::isdigit(c) || (c == '.' && std::isdigit(peek(1)) && !afterOperand())) return lexNumber();
    if (c == '"')         return lexString();
    if (c == '\'')        return lexChar();
    if (std::isalpha(c) || c == '_') return lexIdOrKeyword();
    return lexPunct();
}

// ── lexAll() ──────────────────────────────────────────────────────────────────
std::vector<Token> Lexer::lexAll() {
    std::vector<Token> toks;
    while (true) {
        Token t = next();
        toks.push_back(t);
        if (t.is(TK::Eof)) break;
    }
    return toks;
}

// ── Token::kindName() ─────────────────────────────────────────────────────────
const char *Token::kindName() const {
    switch (kind) {
    case TK::IntLit:       return "integer literal";
    case TK::FloatLit:     return "float literal";
    case TK::StringLit:    return "string literal";
    case TK::CharLit:      return "char literal";
    case TK::Ident:        return "identifier";
    case TK::KW_int:       return "'int'";
    case TK::KW_void:      return "'void'";
    case TK::KW_return:    return "'return'";
    case TK::KW_if:        return "'if'";
    case TK::KW_else:      return "'else'";
    case TK::KW_while:     return "'while'";
    case TK::KW_for:       return "'for'";
    case TK::KW_struct:    return "'struct'";
    case TK::KW_enum:      return "'enum'";
    case TK::KW_region:    return "'region'";
    case TK::KW_unsafe:    return "'unsafe'";
    case TK::KW_generic:   return "'generic'";
    case TK::LParen:       return "'('";
    case TK::RParen:       return "')'";
    case TK::LBrace:       return "'{'";
    case TK::RBrace:       return "'}'";
    case TK::Semicolon:    return "';'";
    case TK::Comma:        return "','";
    case TK::Eq:           return "'='";
    case TK::FatArrow:     return "'=>'";
    case TK::KW_must_use:  return "'must_use'";
    case TK::KW_fn:        return "'fn'";
    case TK::KW_namespace: return "'namespace'";
    case TK::Eof:          return "end of file";
    default:               return "<token>";
    }
}

} // namespace safec
