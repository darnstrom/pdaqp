// C code for evaluating binary search trees (port of codegen.jl and compress.jl)
#include "internal.hpp"
#include <cctype>
#include <cstdio>
#include <fstream>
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
} // namespace

pdaqp_status codegen(const pdaqp_tree &t, const string &dir, const string &fname, const pdaqp_codegen_options &o) {
    const int nth = t.nth, nz = t.n_out, n_nodes = int(t.hp_list.size()), nf = t.n_feedbacks();
    if (fname.empty() || std::isdigit((unsigned char)fname[0]) ||
        !std::all_of(fname.begin(), fname.end(), [](unsigned char c) { return std::isalnum(c) || c == '_'; }))
        return PDAQP_INVALID_INPUT; // (used as a prefix in the code)
    const string float_type = o.float_type ? o.float_type : "float", store_type = o.c_float_store ? o.c_float_store : float_type;
    // Smallest integer type that fits, if not specified
    const double max_index = std::max({n_nodes + nf - 1, t.halfplanes.c - 1, 0});
    const string int_type = o.int_type ? o.int_type : max_index <= 65535 ? "unsigned short" : "unsigned int";
    double int_max = INFINITY; // (unknown type)
    const std::pair<const char *, double> types[] = {{"unsigned char", 255}, {"unsigned short", 65535}, {"short", 32767},
        {"unsigned int", 4294967295.0}, {"int", 2147483647}};
    for (const auto &type : types) if (int_type == type.first) int_max = type.second;
    if (max_index > int_max) return PDAQP_INVALID_INPUT;
    const TreeData data = tree_data(t, o.compress, store_type, int_max);
    const bool has_dual = t.n_dual > 0, has_clipping = !t.clipping.v.empty(), mirrored = t.mirror_id >= 0;
    const bool has_fixed = !t.params.free_ids.empty(); // (parameter then also contains parameters that are fixed)
    const int n_params = t.params.n;
    string FNAME = fname;
    for (char &c : FNAME) c = char(std::toupper((unsigned char)c));
    auto fill = [&](string s) { return replace_all(replace_all(s, "$N", FNAME + (has_fixed ? "_N_FREE" : "_N_PARAMETER")), "$F", fname); };

    create_directories(dir);
    const string path = dir.empty() ? "" : dir + "/";

    std::ofstream h(path + fname + ".h");
    const string args = has_dual ? "c_float* solution, c_float* dual" : "c_float* solution";
    h << "#ifndef " << FNAME << "_H\n#define " << FNAME << "_H\n\n"
      << "typedef " << float_type << " c_float;\ntypedef " << store_type << " c_float_store;\ntypedef " << int_type << " c_int;\n"
      << "#define " << FNAME << "_N_PARAMETER " << n_params << "\n#define " << FNAME << "_N_SOLUTION " << nz << "\n"
      << "#define " << FNAME << "_N_NODES " << n_nodes << "\n\n";
    if (has_fixed) h << "// Parameters that are not fixed. The values of the fixed parameters are not used\n#define " << FNAME << "_N_FREE " << nth << "\n\n";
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
    write_array(f, t.duals.v, fname + "_duals", "c_float");
    if (has_clipping) {
        write_array(f, Vec(t.clipping.col(0), t.clipping.col(0) + nz), fname + "_out_min", "c_float");
        write_array(f, Vec(t.clipping.col(1), t.clipping.col(1) + nz), fname + "_out_max", "c_float");
    }
    write_array(f, data.laws, fname + "_hp_laws", "c_int");
    if (data.sequence.empty()) {
        write_array(f, data.hp_list, fname + "_hp_list", "c_int");
        write_array(f, data.children, fname + "_children", "c_int");
    } else write_array(f, data.sequence, fname + "_tree", "c_int");

    if (has_fixed) write_array(f, std::vector<long long>(t.params.free_ids.begin(), t.params.free_ids.end()), fname + "_free_ids", "int");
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
    c << "void $F_evaluate(c_float* parameter, " << args << "){\n"
      << "    int i,j,disp;\n    int id;\n" << (n_nodes > 0 ? "    int hp,below;\n" : "") << "    c_float val;\n";
    if (has_fixed)
        c << "    // Remove the fixed parameters\n    c_float free_parameter[$N];\n"
          << "    for(i=0; i < $N; i++)\n        free_parameter[i] = parameter[$F_free_ids[i]];\n    parameter = free_parameter;\n";
    if (mirrored)
        c << "    // The tree only contains half of the parameters -> mirror the others\n"
          << "    c_float mirrored[" << nth << "];\n    const int is_mirrored = "
          << (centered ? "parameter[" + k + "] < 0" : "2*parameter[" + k + "] < $F_mirror_parameter[" + k + "]") << ";\n"
          << "    if(is_mirrored){\n        for(i=0; i < $N; i++)\n            mirrored[i] = "
          << (centered ? "" : "$F_mirror_parameter[i]") << "-parameter[i];\n        parameter = mirrored;\n    }\n";
    c << "    id = 0;\n" << search_code(data)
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
