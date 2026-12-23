#include "Analyzer.h"
#include "Builder.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <algorithm>
#include <cstdlib>
#include <regex>

namespace fs = std::filesystem;

namespace safeguard {

Analyzer::Analyzer(std::string projectRoot, Manifest manifest, bool verbose)
    : root_(std::move(projectRoot))
    , manifest_(std::move(manifest))
    , verbose_(verbose)
{}

// ── discovery (mirrors Builder) ───────────────────────────────────────────────

std::vector<std::string> Analyzer::collectSources(const std::string& srcDir) const {
    std::vector<std::string> srcs;
    if (!fs::exists(srcDir)) return srcs;
    for (auto& e : fs::recursive_directory_iterator(srcDir))
        if (e.is_regular_file() && e.path().extension() == ".sc")
            srcs.push_back(e.path().string());
    std::sort(srcs.begin(), srcs.end());
    return srcs;
}

// ── Lint pass: count unsafe{} blocks and warn if > 3 per file ─────────────────

std::vector<AnalyzerDiag> Analyzer::lintUnsafeBlocks(const std::string& src) const {
    std::vector<AnalyzerDiag> diags;
    std::istringstream ss(src);
    std::string line;
    int count  = 0;
    // Just count occurrences of "unsafe {" across the whole file.
    while (std::getline(ss, line)) {
        if (line.find("unsafe") != std::string::npos &&
            line.find('{')      != std::string::npos) {
            ++count;
        }
    }
    // Warn if a non-implementation file has > 5 unsafe blocks.
    if (count > 5) {
        AnalyzerDiag d;
        d.line    = 0;
        d.level   = "warning";
        d.code    = "SA001";
        d.message = "file contains " + std::to_string(count) +
                    " unsafe{} blocks — consider refactoring";
        diags.push_back(d);
    }
    return diags;
}

// ── Lint pass: warn on malloc/free without unsafe{} ──────────────────────────

std::vector<AnalyzerDiag> Analyzer::lintNullChecks(const std::string& src) const {
    std::vector<AnalyzerDiag> diags;
    std::istringstream ss(src);
    std::string line;
    int lineno = 0;
    while (std::getline(ss, line)) {
        ++lineno;
        // Heuristic: alloc() result assigned without null check on same line.
        if (line.find("alloc(") != std::string::npos &&
            line.find("if")     == std::string::npos &&
            line.find("//")     == std::string::npos) {
            AnalyzerDiag d;
            d.line    = lineno;
            d.level   = "note";
            d.code    = "SA002";
            d.message = "result of alloc() should be null-checked";
            diags.push_back(d);
        }
    }
    return diags;
}

// ── Lint pass: empty unsafe{} block ───────────────────────────────────────────

std::vector<AnalyzerDiag> Analyzer::lintEmptyUnsafe(const std::string& src) const {
    std::vector<AnalyzerDiag> diags;
    // Scan the whole file (not line-by-line) so a block split across lines
    // ('unsafe {\n}\n') is still caught.
    size_t pos = 0;
    int lineno = 1;
    std::vector<size_t> lineStarts = {0};
    for (size_t i = 0; i < src.size(); ++i)
        if (src[i] == '\n') lineStarts.push_back(i + 1);
    auto lineOf = [&](size_t offset) {
        auto it = std::upper_bound(lineStarts.begin(), lineStarts.end(), offset);
        return (int)std::distance(lineStarts.begin(), it);
    };
    while ((pos = src.find("unsafe", pos)) != std::string::npos) {
        size_t after = pos + 6;
        size_t brace = src.find_first_not_of(" \t\r\n", after);
        if (brace != std::string::npos && src[brace] == '{') {
            size_t close = src.find_first_not_of(" \t\r\n", brace + 1);
            if (close != std::string::npos && src[close] == '}') {
                AnalyzerDiag d;
                d.line    = lineOf(pos);
                d.level   = "warning";
                d.code    = "SA004";
                d.message = "empty unsafe{} block — has no effect, safe to remove";
                diags.push_back(d);
            }
        }
        pos = after;
    }
    (void)lineno;
    return diags;
}

// ── Lint pass: TODO/FIXME/XXX markers ─────────────────────────────────────────

std::vector<AnalyzerDiag> Analyzer::lintTodoMarkers(const std::string& src) const {
    std::vector<AnalyzerDiag> diags;
    std::istringstream ss(src);
    std::string line;
    int lineno = 0;
    static const char* kMarkers[] = {"TODO", "FIXME", "XXX"};
    while (std::getline(ss, line)) {
        ++lineno;
        for (auto* marker : kMarkers) {
            size_t p = line.find(marker);
            if (p == std::string::npos) continue;
            // Only inside a comment — a plain match avoids false positives
            // on identifiers like 'TodoList' by requiring a preceding '//'
            // or the marker being inside a '/* ... */' span is out of
            // scope for a line-based scan, so this covers the common
            // '// TODO: ...' case, which is the overwhelming majority.
            size_t commentPos = line.find("//");
            if (commentPos != std::string::npos && commentPos < p) {
                AnalyzerDiag d;
                d.line    = lineno;
                d.level   = "note";
                d.code    = "SA005";
                d.message = std::string("unresolved ") + marker + " marker";
                diags.push_back(d);
                break;
            }
        }
    }
    return diags;
}

// ── Lint pass: suspicious '=' in an if-condition ─────────────────────────────

std::vector<AnalyzerDiag> Analyzer::lintSuspiciousAssign(const std::string& src) const {
    std::vector<AnalyzerDiag> diags;
    std::istringstream ss(src);
    std::string line;
    int lineno = 0;
    while (std::getline(ss, line)) {
        ++lineno;
        size_t ifPos = 0;
        while ((ifPos = line.find("if", ifPos)) != std::string::npos) {
            bool wordStart = (ifPos == 0 || (!isalnum((unsigned char)line[ifPos - 1]) &&
                                              line[ifPos - 1] != '_'));
            size_t afterIf = ifPos + 2;
            bool wordEnd = afterIf < line.size() &&
                           !isalnum((unsigned char)line[afterIf]) && line[afterIf] != '_';
            if (!wordStart || !wordEnd) { ifPos += 2; continue; }

            size_t k = afterIf;
            while (k < line.size() && isspace((unsigned char)line[k])) ++k;
            if (k >= line.size() || line[k] != '(') { ifPos = afterIf; continue; }

            int depth = 1;
            size_t j = k + 1;
            while (j < line.size() && depth > 0) {
                if (line[j] == '(') ++depth;
                else if (line[j] == ')') --depth;
                ++j;
            }
            if (depth == 0) {
                std::string cond = line.substr(k + 1, (j - 1) - (k + 1));
                for (size_t c = 0; c < cond.size(); ++c) {
                    if (cond[c] != '=') continue;
                    bool prevEq   = c > 0 && cond[c - 1] == '=';
                    bool nextEq   = c + 1 < cond.size() && cond[c + 1] == '=';
                    bool prevBang = c > 0 && cond[c - 1] == '!';
                    bool prevLt   = c > 0 && cond[c - 1] == '<';
                    bool prevGt   = c > 0 && cond[c - 1] == '>';
                    bool prevCompound = c > 0 && std::string("+-*/%&|^").find(cond[c - 1]) != std::string::npos;
                    if (!prevEq && !nextEq && !prevBang && !prevLt && !prevGt && !prevCompound) {
                        AnalyzerDiag d;
                        d.line    = lineno;
                        d.level   = "warning";
                        d.code    = "SA006";
                        d.message = "assignment ('=') in if-condition — did you mean '=='?";
                        diags.push_back(d);
                        break;
                    }
                }
            }
            ifPos = afterIf;
        }
    }
    return diags;
}

// ── Lint pass: duplicate #include ─────────────────────────────────────────────

std::vector<AnalyzerDiag> Analyzer::lintDuplicateInclude(const std::string& src) const {
    std::vector<AnalyzerDiag> diags;
    std::istringstream ss(src);
    std::string line;
    int lineno = 0;
    std::vector<std::pair<std::string, int>> seen;
    while (std::getline(ss, line)) {
        ++lineno;
        size_t h = line.find_first_not_of(" \t");
        if (h == std::string::npos || line[h] != '#') continue;
        if (line.compare(h, 8, "#include") != 0) continue;
        std::string target = line.substr(h);
        for (auto& [prevTarget, prevLine] : seen) {
            if (prevTarget == target) {
                AnalyzerDiag d;
                d.line    = lineno;
                d.level   = "warning";
                d.code    = "SA007";
                d.message = "duplicate include, first seen at line " +
                            std::to_string(prevLine);
                diags.push_back(d);
                break;
            }
        }
        seen.push_back({target, lineno});
    }
    return diags;
}

// ── Lint pass: what the compiler sees ─────────────────────────────────────────

std::vector<AnalyzerDiag> Analyzer::lintCompiler(const std::string& srcPath) const {
    std::vector<AnalyzerDiag> diags;
    int rc = 0;
    std::istringstream ss(Builder(root_, manifest_, {}).lintOutput(srcPath, rc));
    std::string line;
    static const std::regex kWarn("^(.*):([0-9]+):[0-9]+: warning: (.*)$");
    while (rc == 0 && std::getline(ss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::smatch m;
        // Warnings in this file only, not in a header it includes.
        if (!std::regex_match(line, m, kWarn)) continue;
        std::error_code ec;
        if (!fs::equivalent(m[1].str(), srcPath, ec)) continue;
        AnalyzerDiag d;
        d.message = m[3].str();
        if (d.message.rfind("unused variable", 0) == 0) d.code = "SA003";
        else if (d.message == "this statement is never reached") d.code = "SA008";
        else continue;   // 'safeguard check' shows the compiler's own warnings
        d.line  = std::atoi(m[2].str().c_str());
        d.level = "warning";
        diags.push_back(d);
    }
    if (rc != 0) {
        AnalyzerDiag d;
        d.level   = "warning";
        d.code    = "SA009";
        d.message = "does not compile (see 'safeguard check'); unused variables and "
                    "unreachable code were not checked";
        diags.push_back(d);
    }
    return diags;
}

// ── Per-file analysis ─────────────────────────────────────────────────────────

AnalysisResult Analyzer::analyzeFile(const std::string& srcPath) const {
    AnalysisResult result;
    result.file = srcPath;

    // Read source text.
    std::ifstream f(srcPath);
    if (!f) {
        AnalyzerDiag d;
        d.line    = 0;
        d.level   = "error";
        d.code    = "SA000";
        d.message = "cannot open source file";
        result.diags.push_back(d);
        return result;
    }
    std::string src((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());

    // Lint passes.
    auto unsafe_diags    = lintUnsafeBlocks(src);
    auto null_diags      = lintNullChecks(src);
    auto compiler_diags    = lintCompiler(srcPath);
    auto empty_unsafe     = lintEmptyUnsafe(src);
    auto todo_diags       = lintTodoMarkers(src);
    auto assign_diags     = lintSuspiciousAssign(src);
    auto dup_include_diags = lintDuplicateInclude(src);

    for (auto& d : unsafe_diags)     { d.file = srcPath; result.diags.push_back(d); }
    for (auto& d : null_diags)       { d.file = srcPath; result.diags.push_back(d); }
    for (auto& d : compiler_diags)     { d.file = srcPath; result.diags.push_back(d); }
    for (auto& d : empty_unsafe)     { d.file = srcPath; result.diags.push_back(d); }
    for (auto& d : todo_diags)       { d.file = srcPath; result.diags.push_back(d); }
    for (auto& d : assign_diags)     { d.file = srcPath; result.diags.push_back(d); }
    for (auto& d : dup_include_diags){ d.file = srcPath; result.diags.push_back(d); }

    return result;
}

// ── Full project analysis ─────────────────────────────────────────────────────

bool Analyzer::analyze() {
    fs::path srcDir = fs::path(root_) / "src";
    auto srcs = collectSources(srcDir.string());

    std::vector<AnalysisResult> results;
    for (auto& src : srcs) {
        if (verbose_) std::cout << "safeguard: analyzing " << src << "\n";
        results.push_back(analyzeFile(src));
    }

    printResults(results);
    return errorCount(results) == 0;
}

// ── Reporting ─────────────────────────────────────────────────────────────────

void Analyzer::printResults(const std::vector<AnalysisResult>& results) {
    for (auto& r : results) {
        for (auto& d : r.diags) {
            std::string loc = r.file;
            if (d.line > 0) loc += ":" + std::to_string(d.line);
            std::cout << loc << ": " << d.level << " [" << d.code << "] "
                      << d.message << "\n";
        }
    }
    int errors = errorCount(results);
    int total  = 0;
    for (auto& r : results) total += static_cast<int>(r.diags.size());
    std::cout << "safeguard: analysis complete — "
              << total << " diagnostic(s), " << errors << " error(s)\n";
}

int Analyzer::errorCount(const std::vector<AnalysisResult>& results) {
    int n = 0;
    for (auto& r : results)
        for (auto& d : r.diags)
            if (d.level == "error") ++n;
    return n;
}

} // namespace safeguard
