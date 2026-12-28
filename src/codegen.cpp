// C code for evaluating binary search trees (port of codegen.jl and compress.jl)
#include "internal.hpp"
#include <cctype>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

namespace pdaqp {
namespace {
using std::string;

string number(double x) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.17g", x);
    for (char *c = buf; *c; c++) if (*c == ',') *c = '.'; // (some locales)
    return buf;
}
string number(long long x) { return std::to_string(x); }

void create_directories(const string &dir) { // (if this fails, the files cannot be opened)
    for (size_t i = 1; i <= dir.size(); i++) {
        if (i < dir.size() && dir[i] != '/' && dir[i] != '\\') continue;
#ifdef _WIN32
        _mkdir(dir.substr(0, i).c_str());
#else
        mkdir(dir.substr(0, i).c_str(), 0777);
#endif
    }
}

template <class T> void write_array(std::ostream &f, const std::vector<T> &x, const string &name, const string &type) {
    if (x.empty()) return; // (arrays without elements are not valid C, and are never used in the code)
    f << type << " " << name << "[" << x.size() << "] = {\n";
    for (const T &v : x) f << "(" << type << ")" << number(v) << ",\n";
    f << "};\n";
}
string replace_all(string s, const string &from, const string &to) {
    for (size_t i = 0; (i = s.find(from, i)) != string::npos; i += to.size()) s.replace(i, from.size(), to);
    return s;
}

// The data that is stored in the generated code. The tree is given by sequence, or by hp_list and children if this is
// empty. The first laws.size()/2 halfplanes are given by the difference between two laws
struct TreeData {
    std::vector<long long> laws, hp_list, children, sequence;
    Vec halfplanes, feedbacks;
};

// Store the tree as a sequence of integers, where a node is given by [4*halfplane+s, children...], with
//   s = 0: the child above the halfplane is directly after the node, s = 1: the child below the halfplane is
//   s = 2: both children are given (first above, then below)
// A child is the position of a node, or (number of integers in the sequence) + feedback for leaves.
std::vector<long long> tree_sequence(const std::vector<long long> &hp_list, const std::vector<int> &children) {
    // Greedily choose which child to store after each node (a node can only be stored after one of its parents)
    const int N = int(hp_list.size());
    std::vector<int> succ(N, 2), order;
    std::vector<char> has_pred(N, 0);
    for (int i = 0; i < N; i++)
        for (int s = 0; s < 2; s++) {
            const int c = children[2 * size_t(i) + s];
            if (c < N && !has_pred[c]) { succ[i] = s; has_pred[c] = 1; break; }
        }
    std::vector<long long> pos(N), seq;
    long long len = 0;
    for (int start = 0; start < N; start++) { // (the root has no parent => it starts the first chain)
        if (has_pred[start]) continue;
        for (int i = start;; i = children[2 * size_t(i) + succ[i]]) {
            order.push_back(i);
            pos[i] = len;
            len += succ[i] == 2 ? 3 : 2;
            if (succ[i] == 2) break;
        }
    }
    for (int i : order) {
        seq.push_back(4 * hp_list[i] + succ[i]);
        for (int s = 0; s < 2; s++) {
            const int c = children[2 * size_t(i) + s];
            if (succ[i] != s) seq.push_back(c >= N ? len + c - N : pos[c]);
        }
    }
    return seq;
}

TreeData tree_data(const pdaqp_tree &t, int compress, const string &float_type, double int_max) {
    TreeData data;
    data.halfplanes = t.halfplanes.v;
    data.feedbacks = t.feedbacks.v;
    data.hp_list.assign(t.hp_list.begin(), t.hp_list.end());
    data.children.assign(t.children.begin(), t.children.end());
    if (compress == 0 || t.hp_list.empty()) return data;

    // Only use laws if rounding errors, approximately, move the halfplane by less than 1e-4 for th in [-1,1]
    // (unknown types might have low precision => always store the halfplanes)
    const double max_amp = float_type == "float" ? 1e3 : float_type == "double" ? 1e6 : 0.0;
    const int n_laws = t.feedbacks.c, nth = t.nth, nh = t.halfplanes.c;
    const bool fits = double(n_laws) + double(t.clipping.v.size()) <= int_max;
    TreeData c;
    c.feedbacks = data.feedbacks;
    std::vector<int> limits, hp_ids(nh);
    std::vector<char> used(nh);
    int n_used = 0;
    for (int h = 0; h < nh; h++) {
        used[h] = fits && t.hp_laws[2 * h] >= 0 && t.hp_amps[h] <= max_amp;
        n_used += used[h];
        for (int s = 0; s < 2 && used[h]; s++) if (t.hp_laws[2 * h + s] >= n_laws) limits.push_back(t.hp_laws[2 * h + s]);
    }
    std::sort(limits.begin(), limits.end());
    limits.erase(std::unique(limits.begin(), limits.end()), limits.end());
    for (int id : limits) { // Limits are stored as additional laws
        c.feedbacks.insert(c.feedbacks.end(), nth, 0.0);
        c.feedbacks.push_back(t.clipping.v[id - n_laws]);
    }
    int k_law = 0, k_hp = n_used;
    for (int h = 0; h < nh; h++) {
        hp_ids[h] = used[h] ? k_law++ : k_hp++;
        if (!used[h]) { c.halfplanes.insert(c.halfplanes.end(), t.halfplanes.col(h), t.halfplanes.col(h) + nth + 1); continue; }
        for (int s = 0; s < 2; s++) {
            const int id = t.hp_laws[2 * h + s];
            c.laws.push_back(id < n_laws ? id : n_laws + (std::lower_bound(limits.begin(), limits.end(), id) - limits.begin()));
        }
    }
    for (int h : t.hp_list) c.hp_list.push_back(hp_ids[h]);
    c.children = data.children;
    c.sequence = tree_sequence(c.hp_list, t.children);
    if (double(*std::max_element(c.sequence.begin(), c.sequence.end())) > int_max) c.sequence.clear(); // needs larger integers

    // The code for evaluating compressed trees is ~250 bytes larger
    auto bytes = [&](const TreeData &d) {
        return (float_type == "double" ? 8.0 : 4.0) * double(d.halfplanes.size() + d.feedbacks.size()) +
            (int_max > 65535 ? 4.0 : 2.0) * double(d.laws.size() + (d.sequence.empty() ? 3 * d.hp_list.size() : d.sequence.size()));
    };
    return compress > 0 || bytes(c) + 250 < bytes(data) ? c : data;
}

// Data for a tree with lattice expressions. The laws are ordered by output, and laws and halfplanes are referred to with
// indices that are local to the output (=> one byte is usually enough)
struct LatticeData {
    Vec feedbacks, halfplanes;
    std::vector<long long> sequence;         // The tree, see tree_sequence. A leaf is given by a code if there is one output,
                                             // and otherwise by its row in leaves, which contains a code for each output
    std::vector<long long> leaves;
    std::vector<long long> hp_laws, hp_end;  // Pairs of laws for the first halfplanes. The ones for output k end at hp_end[k]
    std::vector<long long> n_laws, offset;   // Number of laws for each output, and the position of the first one
    // The code of an output is a law if it is less than n_laws[k], and otherwise the expression that starts at
    // table[code-n_laws[k]], which contains (number of laws)-1 + 16*is_minmax + 32*(number of terms), the number of terms if it
    // is more than 7 (it is then zero in the first byte), the laws, and, if there are several terms, a bit mask for each term
    // with the laws that it contains (one byte if there are at most 8 laws, otherwise two).
    std::vector<long long> table;
    bool is_wide = false;                    // Two bytes for each law
    long long root = 0;                      // The code if the root is a leaf, and there is one output
    int max_laws = 0;
};
LatticeData lattice_data(const pdaqp_tree &t, int compress, const string &float_type) {
    LatticeData data;
    const int nz = t.n_out, nth = t.nth, N = int(t.hp_list.size()), n_feedbacks = t.feedbacks.c, nh = t.halfplanes.c;
    const double max_amp = compress == 0 ? -1.0 : float_type == "float" ? 1e3 : float_type == "double" ? 1e6 : -1.0; // (see tree_data)
    // Laws that are used (including limits, which are used as laws for halfplanes)
    std::vector<std::pair<int, int>> used; // (output, law)
    for (const Leaf &leaf : t.leaves)
        for (int k = 0; k < nz; k++) {
            const std::vector<int> ids = leaf[k].laws();
            for (int f : ids) used.push_back({k, f * nz + k});
            data.max_laws = std::max(data.max_laws, int(ids.size()));
        }
    std::vector<std::pair<int, int>> by_laws; // (output, halfplane)
    std::vector<int> explicit_hps, hp_ids(nh);
    for (int h = 0; h < nh; h++) {
        const int *l = &t.hp_laws[2 * size_t(h)];
        if (l[0] < 0 || !(t.hp_amps[h] <= max_amp) || l[0] % nz != l[1] % nz) { explicit_hps.push_back(h); continue; }
        by_laws.push_back({l[0] % nz, h});
        for (int s = 0; s < 2; s++) used.push_back({l[s] % nz, l[s]});
    }
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    data.n_laws.assign(nz, 0);
    std::map<int, int> loc;
    for (const auto &x : used) {
        loc[x.second] = int(data.n_laws[x.first]++);
        if (x.second < n_feedbacks) data.feedbacks.insert(data.feedbacks.end(), t.feedbacks.col(x.second), t.feedbacks.col(x.second) + nth + 1);
        else {
            data.feedbacks.insert(data.feedbacks.end(), nth, 0.0);
            data.feedbacks.push_back(t.clipping.v[x.second - n_feedbacks]);
        }
    }
    long long sum = 0;
    for (long long n : data.n_laws) { data.offset.push_back(sum); sum += n; data.is_wide |= n > 256; }

    // Halfplanes ordered by output, and the ones that are stored explicitly last
    std::sort(by_laws.begin(), by_laws.end());
    for (size_t i = 0; i < by_laws.size(); i++) {
        hp_ids[by_laws[i].second] = int(i);
        for (int s = 0; s < 2; s++) data.hp_laws.push_back(loc[t.hp_laws[2 * size_t(by_laws[i].second) + s]]);
    }
    for (int k = 0; k < nz; k++) data.hp_end.push_back(std::count_if(by_laws.begin(), by_laws.end(), [&](const auto &x) { return x.first <= k; }));
    for (int h : explicit_hps) {
        hp_ids[h] = int(by_laws.size() + data.halfplanes.size() / (nth + 1));
        data.halfplanes.insert(data.halfplanes.end(), t.halfplanes.col(h), t.halfplanes.col(h) + nth + 1);
    }

    std::map<std::pair<int, Lattice>, long long> starts;
    auto code = [&](const Lattice &l, int k) {
        std::vector<int> ids; // (in the order that they should be evaluated)
        for (const auto &term : l.terms) for (int f : term) if (std::find(ids.begin(), ids.end(), f) == ids.end()) ids.push_back(f);
        if (ids.size() == 1) return (long long)loc[ids[0] * nz + k];
        const auto it = starts.emplace(std::make_pair(k, l), (long long)data.table.size());
        if (it.second) {
            const int n_terms = int(l.terms.size());
            data.table.push_back((long long)(ids.size()) - 1 + 16 * l.is_minmax + 32 * (n_terms <= 7 ? n_terms : 0));
            if (n_terms > 7) data.table.push_back(n_terms);
            for (int f : ids) {
                const int x = loc[f * nz + k];
                data.table.push_back(x & 255);
                if (data.is_wide) data.table.push_back(x >> 8);
            }
            for (const auto &term : l.terms) {
                if (n_terms == 1) break;
                int mask = 0;
                for (int f : term) mask |= 1 << (std::find(ids.begin(), ids.end(), f) - ids.begin());
                data.table.push_back(mask & 255);
                if (ids.size() > 8) data.table.push_back(mask >> 8);
            }
        }
        return data.n_laws[k] + it.first->second;
    };
    for (const Leaf &leaf : t.leaves) for (int k = 0; k < nz; k++) data.leaves.push_back(code(leaf[k], k));
    std::vector<int> children = t.children;
    if (nz == 1) {
        for (int &c : children) if (c >= N) c = N + int(data.leaves[c - N]);
        if (N == 0) data.root = data.leaves[0];
        data.leaves.clear();
    }
    std::vector<long long> hp_list;
    for (int h : t.hp_list) hp_list.push_back(hp_ids[h]);
    if (N > 0) data.sequence = tree_sequence(hp_list, children);
    return data;
}

// If the laws and halfplanes only depend on r < nth linear combinations of the parameters, these are used as new parameters
//   reduced[k] = parameter[kept[k]] + sum_i coef[i]*parameter[ids[2i+1]], for the elements i with ids[2i] = k
struct Reduction {
    int r = 0;
    std::vector<long long> kept, ids;
    Vec coef;
};
// xs contains arrays with laws and halfplanes ((nth+1) elements each), where the ones in hps are halfplanes. The change of each
// coefficient is at most tol, relative to the largest one for the same parameter
bool find_reduction(const std::vector<const Vec *> &xs, const Vec &hps, int nth, double tol, Reduction &out) {
    // Rows are parameters, which are scaled to have elements with the same size. (halfplanes are first scaled to be similar)
    Vec s(nth, 0.0);
    size_t n = 0;
    for (const Vec *x : xs) {
        n += x->size() / (nth + 1);
        for (size_t j = 0; j < x->size(); j += nth + 1) for (int l = 0; l < nth; l++) s[l] = std::max(s[l], std::fabs((*x)[j + l]));
    }
    Mat X(int(n + hps.size() / (nth + 1)), nth); // (one column for each parameter)
    int row = 0;
    for (const Vec *x : xs)
        for (size_t j = 0; j < x->size(); j += nth + 1, row++) for (int l = 0; l < nth; l++) X(row, l) = s[l] > 0 ? (*x)[j + l] / s[l] : 0;
    for (size_t j = 0; j < hps.size(); j += nth + 1, row++) {
        double scale = 0;
        for (int l = 0; l < nth; l++) {
            if (s[l] == 0 && hps[j + l] != 0) return false; // (only in the halfplanes)
            if (s[l] > 0) scale = std::max(scale, std::fabs(hps[j + l]) / s[l]);
        }
        for (int l = 0; l < nth && scale > 0; l++) X(row, l) = s[l] > 0 ? hps[j + l] / s[l] / scale : 0;
    }
    auto max_abs = [&](const double *x) { double m = 0; for (int i = 0; i < X.r; i++) m = std::max(m, std::fabs(x[i])); return m; };
    // Pivoted Gram-Schmidt: X(:,l) = sum_k Q(:,k) C(k,l) + R(:,l)
    Mat R = X, C(nth, nth);
    std::vector<int> piv;
    while (int(piv.size()) < nth) {
        int best = -1;
        double max = tol, size = 0;
        for (int l = 0; l < nth; l++) {
            if (max_abs(R.col(l)) <= max && best < 0) continue;
            const double v = norm2(R.col(l), X.r);
            if (max_abs(R.col(l)) > tol && v > size) { best = l; size = v; }
        }
        if (best < 0) break;
        const int k = int(piv.size());
        piv.push_back(best);
        Vec q(R.col(best), R.col(best) + X.r);
        for (double &x : q) x /= size;
        for (int l = 0; l < nth; l++) {
            const double c = dot(q.data(), R.col(l), X.r);
            C(k, l) = c;
            for (int i = 0; i < X.r; i++) R(i, l) -= c * q[i];
        }
        std::fill(R.col(best), R.col(best) + X.r, 0.0);
    }
    const int r = int(piv.size());
    if (r == nth || r == 0) return false;
    std::vector<int> kept = piv;
    std::sort(kept.begin(), kept.end());
    out = {};
    out.r = r;
    out.kept.assign(kept.begin(), kept.end());
    Vec w(r);
    for (int l = 0; l < nth; l++) { // X(:,l) = X(:,piv) w
        if (std::find(piv.begin(), piv.end(), l) != piv.end()) continue;
        for (int i = r - 1; i >= 0; i--) { // (C(:,piv) is upper triangular)
            w[i] = C(i, l);
            for (int j = i + 1; j < r; j++) w[i] -= C(i, piv[j]) * w[j];
            w[i] /= C(i, piv[i]);
        }
        for (double &x : w) if (std::fabs(x) <= 0.1 * tol) x = 0;
        for (int i = 0; i < X.r; i++) {
            double err = X(i, l);
            for (int j = 0; j < r; j++) err -= X(i, piv[j]) * w[j];
            if (!(std::fabs(err) <= 10 * tol)) return false;
        }
        for (int j = 0; j < r; j++) {
            if (w[j] == 0) continue;
            out.ids.push_back(std::lower_bound(kept.begin(), kept.end(), piv[j]) - kept.begin());
            out.ids.push_back(l);
            out.coef.push_back(w[j] * s[l] / s[piv[j]]);
        }
    }
    return true;
}
void apply_reduction(const Reduction &red, int nth, Vec &x) {
    Vec y;
    for (size_t j = 0; j < x.size(); j += nth + 1) {
        for (long long l : red.kept) y.push_back(x[j + l]);
        y.push_back(x[j + nth]);
    }
    x = std::move(y);
}

// Code for finding the leaf that contains the parameter ($F: name, $N: number of parameters)
string search_code(const TreeData &d) {
    if (d.hp_list.empty()) return "";
    const string n_laws = std::to_string(d.laws.size() / 2);
    const string stored = "{\n"
        "            // Halfplane is stored\n"
        "            disp = (hp-" + n_laws + ")*($N+1);\n"
        "            for(i=0, val=0; i<$N; i++)\n"
        "                val += parameter[i] * $F_halfplanes[disp++];\n"
        "            below = val <= $F_halfplanes[disp];\n"
        "        }";
    const string from_laws = "{\n"
        "            // Halfplane given by the difference between two control laws\n"
        "            const c_float_store* law1 = &$F_feedbacks[$F_hp_laws[2*hp]*($N+1)];\n"
        "            const c_float_store* law2 = &$F_feedbacks[$F_hp_laws[2*hp+1]*($N+1)];\n"
        "            for(i=0, val=0; i<$N; i++)\n"
        "                val += parameter[i] * (law1[i]-law2[i]);\n"
        "            below = val <= law2[$N]-law1[$N];\n"
        "        }";
    const string halfplane = "        " + (d.laws.empty() ? stored : d.halfplanes.empty() ? from_laws :
        "if(hp < " + n_laws + ")" + from_laws + "\n        else" + stored) + "\n";
    if (d.sequence.empty())
        return "    while(id < " + std::to_string(d.hp_list.size()) + "){\n        hp = $F_hp_list[id];\n" + halfplane +
            "        id = $F_children[2*id+below];\n    }\n";
    return "    while(id < " + std::to_string(d.sequence.size()) + "){\n"
        "        hp = $F_tree[id] >> 2;\n"
        "        j = $F_tree[id++] & 3; // Child that is stored directly after the node (2 if none)\n" + halfplane +
        "        if(j == 2) id = $F_tree[id+below];\n"
        "        else id = (j == below) ? id+1 : (int)$F_tree[id];\n    }\n";
}

// Helper functions, and the body of the evaluation, for a tree with lattice expressions. ($K: number of outputs)
string lattice_helpers(const LatticeData &d) {
    string s = "static c_float $F_law(const c_float_store* law, const c_float* parameter){\n"
        "    int i;\n    c_float val = law[$N];\n"
        "    for(i=0; i<$N; i++)\n        val += law[i] * parameter[i];\n    return val;\n}\n";
    if (d.table.empty()) return s;
    const string law_id = d.is_wide ? "(lattice[2*j] | (lattice[2*j+1] << 8))" : "lattice[j]";
    const string masks = d.max_laws <= 8 ? "masks[t]" : "(n_laws <= 8) ? masks[t] : (masks[2*t] | ((unsigned int)masks[2*t+1] << 8))";
    return s +
        "// Evaluate max_t min_{j in t} law_j (or min_t max_{j in t} law_j), where a law is only evaluated if it is needed\n"
        "static c_float $F_lattice(const unsigned char* lattice, const c_float_store* laws, const c_float* parameter, c_float min, c_float max){\n"
        "    const int n_laws = (lattice[0] & 15)+1;\n"
        "    const c_float sign = (lattice[0] & 16) ? -1 : 1;\n"
        "    int n_terms = *lattice++ >> 5;\n"
        "    const unsigned char* masks;\n"
        "    c_float vals[" + std::to_string(d.max_laws) + "], val, term;\n"
        "    unsigned int mask, todo, evaluated = 0;\n"
        "    int j,t;\n"
        "    if(n_terms == 0) n_terms = *lattice++;\n"
        "    if(sign < 0){\n        val = min; min = -max; max = -val;\n    }\n"
        "    masks = lattice + " + (d.is_wide ? "2*" : "") + "n_laws;\n"
        "    for(t=0, val=min; t < n_terms && val < max; t++){\n"
        "        mask = (n_terms == 1) ? (1u << n_laws)-1 : " + masks + ";\n"
        "        term = max;\n"
        "        for(j=0, todo = mask & evaluated; todo; j++, todo >>= 1)\n"
        "            if((todo & 1) && vals[j] < term) term = vals[j];\n"
        "        for(j=0, todo = mask & ~evaluated; todo && term > val; j++, todo >>= 1){\n"
        "            if(!(todo & 1)) continue;\n"
        "            vals[j] = sign*$F_law(laws+" + law_id + "*($N+1),parameter);\n"
        "            evaluated |= 1u << j;\n"
        "            if(vals[j] < term) term = vals[j];\n"
        "        }\n"
        "        if(term > val) val = term;\n"
        "    }\n    return sign*val;\n}\n";
}
string lattice_body(const LatticeData &d, bool has_clipping) {
    const bool several = d.n_laws.size() > 1;
    const string len = std::to_string(d.sequence.size()), n_pairs = std::to_string(d.hp_laws.size() / 2);
    const string laws = several ? "&$F_feedbacks[$F_law_offset[i]*($N+1)]" : "$F_feedbacks";
    const string stored = "{\n"
        "            // Halfplane is stored\n"
        "            const c_float_store* halfplane = &$F_halfplanes[(hp-" + n_pairs + ")*($N+1)];\n"
        "            for(i=0, val=0; i<$N; i++)\n"
        "                val += parameter[i] * halfplane[i];\n"
        "            below = val <= halfplane[$N];\n"
        "        }";
    const string from_laws = string("{\n") +
        "            // Halfplane given by the difference between two control laws" + (several ? " (for the same output)\n"
        "            for(i=0; hp >= (int)$F_hp_end[i]; i++);\n" : "\n") +
        "            const c_float_store* laws = " + laws + ";\n"
        "            const c_float_store* law1 = &laws[$F_hp_laws[2*hp]*($N+1)];\n"
        "            const c_float_store* law2 = &laws[$F_hp_laws[2*hp+1]*($N+1)];\n"
        "            for(i=0, val=0; i<$N; i++)\n"
        "                val += parameter[i] * (law1[i]-law2[i]);\n"
        "            below = val <= law2[$N]-law1[$N];\n"
        "        }";
    string s = "    id = " + std::to_string(d.root) + ";\n";
    if (!d.sequence.empty())
        s += "    while(id < " + len + "){\n"
            "        hp = $F_tree[id] >> 2;\n"
            "        j = $F_tree[id++] & 3; // Child that is stored directly after the node (2 if none)\n        " +
            (d.hp_laws.empty() ? stored : d.halfplanes.empty() ? from_laws : "if(hp < " + n_pairs + ")" + from_laws + "\n        else" + stored) +
            "\n        if(j == 2) id = $F_tree[id+below];\n"
            "        else id = (j == below) ? id+1 : (int)$F_tree[id];\n    }\n"
            "    id -= " + len + ";\n";
    const string lo = has_clipping ? "$F_out_min[i]" : "(c_float)-1e30", hi = has_clipping ? "$F_out_max[i]" : "(c_float)1e30";
    const string single = "$F_law(laws+code*($N+1),parameter)", n_laws = several ? "(int)$F_n_laws[i]" : std::to_string(d.n_laws[0]);
    s += string("    // Leaf node reached -> evaluate the law, or the lattice expression, for each output\n") +
        "    for(i=0; i < $K; i++){\n"
        "        const c_float_store* laws = " + laws + ";\n"
        "        const int code = " + (several ? "$F_leaves[id*$K+i]" : "id") + ";\n"
        "        val = " + (d.table.empty() ? single : "code < " + n_laws + " ? " + single + "\n"
        "            : $F_lattice(&$F_lattices[code-" + n_laws + "],laws,parameter," + lo + "," + hi + ")") + ";\n"
        "        solution[i] = " + (has_clipping ? "$F_clip(val," + lo + "," + hi + ")" : "val") + ";\n    }\n";
    return s;
}
} // namespace

pdaqp_status codegen(const pdaqp_tree &t, const string &dir, const string &fname, const pdaqp_codegen_options &o) {
    const int nth = t.nth, nz = t.n_out, n_nodes = int(t.hp_list.size()), nf = t.n_feedbacks();
    if (fname.empty() || std::isdigit((unsigned char)fname[0]) ||
        !std::all_of(fname.begin(), fname.end(), [](unsigned char c) { return std::isalnum(c) || c == '_'; }))
        return PDAQP_INVALID_INPUT; // (used as a prefix in the code)
    const string float_type = o.float_type ? o.float_type : "float", store_type = o.c_float_store ? o.c_float_store : float_type;
    const bool use_lattice = !t.leaves.empty();
    if (use_lattice && (o.store_transpose || o.store_offset)) return PDAQP_INVALID_INPUT;
    LatticeData lat;
    if (use_lattice) lat = lattice_data(t, o.compress, store_type);
    // Smallest integer type that fits, if not specified
    double max_index = std::max({n_nodes + nf - 1, t.halfplanes.c - 1, 0});
    if (use_lattice) {
        max_index = 0;
        for (const auto *x : {&lat.sequence, &lat.leaves, &lat.offset, &lat.n_laws}) for (long long i : *x) max_index = std::max(max_index, double(i));
    }
    const string int_type = o.int_type ? o.int_type : max_index <= 65535 ? "unsigned short" : "unsigned int";
    double int_max = INFINITY; // (unknown type)
    const std::pair<const char *, double> types[] = {{"unsigned char", 255}, {"unsigned short", 65535}, {"short", 32767},
        {"unsigned int", 4294967295.0}, {"int", 2147483647}};
    for (const auto &type : types) if (int_type == type.first) int_max = type.second;
    if (max_index > int_max) return PDAQP_INVALID_INPUT;
    TreeData data;
    if (use_lattice) { data.feedbacks = lat.feedbacks; data.halfplanes = lat.halfplanes; }
    else data = tree_data(t, o.compress, store_type, int_max);
    Vec duals = t.duals.v;

    // Use fewer parameters if the laws and halfplanes only depend on a few linear combinations of these
    Reduction red;
    if (o.reduce_parameters != 0 && !o.store_transpose && !o.store_offset &&
        find_reduction({&data.feedbacks, &duals}, data.halfplanes, nth, store_type == "float" ? 1e-7 : 1e-10, red)) {
        const double real = store_type == "double" ? 8 : 4, n_coef = double(red.coef.size()), n_removed = nth - red.r;
        // (the code for computing the reduced parameters is ~150 bytes)
        const double bytes = n_removed * double(data.feedbacks.size() + data.halfplanes.size() + duals.size()) / (nth + 1) * real - n_coef * (real + 2) - 150;
        if (o.reduce_parameters > 0 || (bytes > 0 && n_removed * t.worst_case_rows > n_coef))
            for (Vec *x : {&data.feedbacks, &data.halfplanes, &duals}) apply_reduction(red, nth, *x);
        else red = {};
    }
    const bool is_reduced = red.r > 0;
    const bool has_dual = t.n_dual > 0, has_clipping = !t.clipping.v.empty(), mirrored = t.mirror_id >= 0;
    const bool has_fixed = !t.params.free_ids.empty(); // (parameter then also contains parameters that are fixed)
    const int n_params = t.params.n;
    string FNAME = fname;
    for (char &c : FNAME) c = char(std::toupper((unsigned char)c));
    // ($P: number of parameters that are not fixed, $N: number of parameters that the tree is stored for)
    const string n_free = FNAME + (has_fixed ? "_N_FREE" : "_N_PARAMETER");
    auto fill = [&](string s) {
        s = replace_all(replace_all(s, "$P", n_free), "$N", is_reduced ? FNAME + "_N_REDUCED" : n_free);
        return replace_all(replace_all(s, "$K", FNAME + "_N_SOLUTION"), "$F", fname);
    };

    create_directories(dir);
    const string path = dir.empty() ? "" : dir + "/";

    std::ofstream h(path + fname + ".h");
    const string args = has_dual ? "c_float* solution, c_float* dual" : "c_float* solution";
    h << "#ifndef " << FNAME << "_H\n#define " << FNAME << "_H\n\n"
      << "typedef " << float_type << " c_float;\ntypedef " << store_type << " c_float_store;\ntypedef " << int_type << " c_int;\n"
      << "#define " << FNAME << "_N_PARAMETER " << n_params << "\n#define " << FNAME << "_N_SOLUTION " << nz << "\n"
      << "#define " << FNAME << "_N_NODES " << n_nodes << "\n\n";
    if (has_fixed) h << "// Parameters that are not fixed. The values of the fixed parameters are not used\n#define " << FNAME << "_N_FREE " << nth << "\n\n";
    if (is_reduced) h << "// Number of linear combinations of the parameters that the tree is stored for\n#define " << FNAME << "_N_REDUCED " << red.r << "\n\n";
    if (has_dual) h << "#define " << FNAME << "_N_CONSTRAINTS " << t.n_dual << "\n\n";
    h << "void " << fname << "_evaluate(c_float* parameter, " << args << ");\n"
      << "extern c_float_store " << fname << "_feedbacks[" << data.feedbacks.size() << "];\n";
    if (o.store_transpose) h << "extern c_float_store " << fname << "_feedbacks_T[" << t.feedbacks.v.size() << "];\n";
    if (o.store_offset) h << "extern volatile int " << fname << "_feedback_offset;\n";
    if (has_clipping) h << "c_float " << fname << "_clip(c_float v, c_float min, c_float max);\n";
    h << "#endif // ifndef " << FNAME << "_H\n";

    std::ofstream f(path + fname + ".c");
    f << "#include \"" << fname << ".h\"\n";
    write_array(f, data.halfplanes, fname + "_halfplanes", "c_float_store");
    write_array(f, data.feedbacks, fname + "_feedbacks", "c_float_store");
    if (o.store_offset) f << "volatile int " << fname << "_feedback_offset;\n";
    if (o.store_transpose) {
        Vec transposed;
        for (int k = 0; k < nf; k++) for (int l = 0; l <= nth; l++) for (int j = 0; j < nz; j++) transposed.push_back(t.feedbacks(l, k * nz + j));
        write_array(f, transposed, fname + "_feedbacks_T", "c_float_store");
    }
    write_array(f, duals, fname + "_duals", "c_float");
    if (has_clipping) {
        write_array(f, Vec(t.clipping.col(0), t.clipping.col(0) + nz), fname + "_out_min", "c_float");
        write_array(f, Vec(t.clipping.col(1), t.clipping.col(1) + nz), fname + "_out_max", "c_float");
    }
    if (use_lattice) {
        write_array(f, lat.hp_laws, fname + "_hp_laws", lat.is_wide ? "unsigned short" : "unsigned char");
        write_array(f, lat.sequence, fname + "_tree", "c_int");
        write_array(f, lat.table, fname + "_lattices", "unsigned char");
        if (nz > 1) {
            write_array(f, lat.leaves, fname + "_leaves", "c_int");
            write_array(f, lat.offset, fname + "_law_offset", "c_int");
            if (!lat.table.empty()) write_array(f, lat.n_laws, fname + "_n_laws", "c_int");
            if (!lat.hp_laws.empty()) write_array(f, lat.hp_end, fname + "_hp_end", "c_int");
        }
    }
    write_array(f, data.laws, fname + "_hp_laws", "c_int");
    if (data.sequence.empty()) {
        write_array(f, data.hp_list, fname + "_hp_list", "c_int");
        write_array(f, data.children, fname + "_children", "c_int");
    } else write_array(f, data.sequence, fname + "_tree", "c_int");

    if (has_fixed) write_array(f, std::vector<long long>(t.params.free_ids.begin(), t.params.free_ids.end()), fname + "_free_ids", "int");
    if (is_reduced) {
        write_array(f, red.kept, fname + "_kept_ids", nth <= 256 ? "unsigned char" : "int");
        write_array(f, red.coef, fname + "_reduction", "c_float_store");
        write_array(f, red.ids, fname + "_reduction_ids", nth <= 256 ? "unsigned char" : "int");
    }
    // Mirroring of the parameter and the solution, if the tree only contains half of the parameters
    auto is_zero = [](const Vec &v) { return std::all_of(v.begin(), v.end(), [](double x) { return x == 0; }); };
    const bool centered = is_zero(t.center) && is_zero(t.out_center);
    if (mirrored && !centered) {
        auto twice = [](Vec v) { for (double &x : v) x *= 2; return v; };
        write_array(f, twice(t.center), fname + "_mirror_parameter", "c_float");
        write_array(f, twice(t.out_center), fname + "_mirror_solution", "c_float");
    }
    const string S = FNAME + "_N_SOLUTION", M = FNAME + "_N_CONSTRAINTS", k = std::to_string(t.mirror_id);
    std::ostringstream c;
    if (use_lattice) c << lattice_helpers(lat);
    c << "void $F_evaluate(c_float* parameter, " << args << "){\n"
      << (use_lattice ? n_nodes > 0 ? "    int i,j;\n" : "    int i;\n" : "    int i,j,disp;\n")
      << "    int id;\n" << (n_nodes > 0 ? "    int hp,below;\n" : "") << "    c_float val;\n";
    if (has_fixed)
        c << "    // Remove the fixed parameters\n    c_float free_parameter[$P];\n"
          << "    for(i=0; i < $P; i++)\n        free_parameter[i] = parameter[$F_free_ids[i]];\n    parameter = free_parameter;\n";
    if (mirrored)
        c << "    // The tree only contains half of the parameters -> mirror the others\n"
          << "    c_float mirrored[" << nth << "];\n    const int is_mirrored = "
          << (centered ? "parameter[" + k + "] < 0" : "2*parameter[" + k + "] < $F_mirror_parameter[" + k + "]") << ";\n"
          << "    if(is_mirrored){\n        for(i=0; i < $P; i++)\n            mirrored[i] = "
          << (centered ? "" : "$F_mirror_parameter[i]") << "-parameter[i];\n        parameter = mirrored;\n    }\n";
    if (is_reduced) {
        c << "    // The tree only depends on a few linear combinations of the parameters\n    c_float reduced[$N];\n"
          << "    for(i=0; i < $N; i++)\n        reduced[i] = parameter[$F_kept_ids[i]];\n";
        if (!red.coef.empty())
            c << "    for(i=0; i < " << red.coef.size() << "; i++)\n"
              << "        reduced[$F_reduction_ids[2*i]] += $F_reduction[i] * parameter[$F_reduction_ids[2*i+1]];\n";
        c << "    parameter = reduced;\n";
    }
    if (use_lattice) c << lattice_body(lat, has_clipping);
    else c << "    id = 0;\n" << search_code(data)
      << "    // Leaf node reached -> evaluate affine function\n"
      << "    id -= " << (data.sequence.empty() ? size_t(n_nodes) : data.sequence.size()) << ";\n"
      << "    disp = id*($N+1)*" << S << ";\n"
      << "    for(i=0; i < " << S << "; i++){\n"
      << "        for(j=0, val=0; j < $N; j++)\n            val += parameter[j] * $F_feedbacks[disp++];\n"
      << "        val += $F_feedbacks[disp++];\n"
      << "        solution[i] = " << (has_clipping ? "$F_clip(val,$F_out_min[i],$F_out_max[i])" : "val") << ";\n    }\n";
    if (mirrored)
        c << "    if(is_mirrored){\n        for(i=0; i < " << S << "; i++)\n            solution[i] = "
          << (centered ? "" : "$F_mirror_solution[i]") << "-solution[i];\n    }\n";
    if (o.store_offset) c << "    $F_feedback_offset = id*($N+1)*" << S << ";\n";
    if (has_dual)
        c << "    disp = id*($N+1)*" << M << ";\n    for(i=0; i < " << M << "; i++){\n"
          << "        for(j=0, val=0; j < $N; j++)\n            val += parameter[j] * $F_duals[disp++];\n"
          << "        val += $F_duals[disp++];\n        dual[i] = val;\n    }\n";
    c << "}\n";
    if (has_clipping)
        c << "c_float $F_clip(c_float v, c_float min, c_float max) {\n    const c_float vmin = v < min ? min : v;\n"
          << "    return vmin > max ? max : vmin;\n}\n";
    f << fill(c.str());

    // Simple example
    std::ofstream e(path + "example.c");
    e << "#include \"" << fname << ".h\"\n#include <stdio.h>\n\nint main(void){\n"
      << "    c_float solution[" << nz << "];\n    c_float parameter[" << n_params << "];\n";
    if (has_dual) e << "    c_float dual[" << t.n_dual << "];\n";
    e << "\n    int i;\n    // Initialize parameter\n    for(i=0; i< " << n_params << "; i++)\n        parameter[i] = 0;\n\n"
      << "    // Get the solution at the parameter\n    " << fname << "_evaluate(parameter,solution" << (has_dual ? ",dual" : "") << ");\n\n"
      << "    printf(\"For the parameter\\n\");\n    for(i=0; i< " << n_params << "; i++)\n        printf(\"%f\\n\",(double)parameter[i]);\n"
      << "    printf(\"the solution is\\n\");\n    for(i=0; i< " << nz << "; i++)\n        printf(\"%f\\n\",(double)solution[i]);\n    return 0;\n}\n";
    h.close(); f.close(); e.close();
    return h && f && e ? PDAQP_SOLVED : PDAQP_ERROR;
}
} // namespace pdaqp
