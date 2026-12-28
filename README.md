**pdaqp** is a Python package for solving multi-parametric quadratic programs of the form

$$
\begin{align}
\min_{z} &  ~\frac{1}{2}z^{T}Hz+(f+F \theta)^{T}z \\
\text{s.t.} & ~A z \leq b + B \theta \\
& ~\theta \in \Theta
\end{align}
$$

where $H \succ 0$ and $\Theta \triangleq \lbrace l \leq \theta \leq u : A_{\theta} \theta \leq b_{\theta}\rbrace$.

The solver is written in C++ (with a C interface), and has interfaces to
* **Python** ([`interfaces/python`](interfaces/python))
* **MATLAB/Octave** ([`interfaces/matlab`](interfaces/matlab))
* **Julia**, through [ParametricDAQP.jl](https://github.com/darnstrom/ParametricDAQP.jl/)

Except for computing the critical regions, **pdaqp** can form binary search trees for point location, certify these, and generate C code. The subproblems are solved with [DAQP](https://github.com/darnstrom/daqp). Problems where $H$ is singular (including LPs), affine variational inequalities, double-sided constraints, and soft constraints are also supported.

More information about the underlying algorithm and numerical experiments can be found in the paper ["A High-Performant Multi-Parametric Quadratic Programming Solver"](https://arxiv.org/abs/2404.05511).

**pdaqp** is also the used in [CVXPYgen](https://github.com/cvxgrp/cvxpygen#explicitly-solving-problems) to compute explicit solutions. For more information, see the following [manuscript](https://stanford.edu/~boyd/papers/cvxpygen_mpqp.html).
 

## Installation
### Python
```bash
pip install pdaqp
```
Use `pip install pdaqp[plot]` to also install what is needed for plotting. To install from a checkout of this repository, run `pip install .` (requires a C++17 compiler).

### MATLAB/Octave
In MATLAB, run
```matlab
websave('install_pdaqp.m','https://raw.githubusercontent.com/darnstrom/pdaqp/main/interfaces/matlab/install_pdaqp.m');
install_pdaqp
```
which downloads the interface to the folder `pdaqp-matlab`, and adds it to the path.

To instead build the interface (which is required for Octave), run the following in the folder `interfaces/matlab`. This requires CMake and a C++17 compiler.
```matlab
make_pdaqp
runtest_pdaqp
```

### C/C++
```bash
cmake -S . -B build -DPDAQP_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build
```
DAQP is downloaded, unless a checkout of it is given with `-DDAQP_SOURCE_DIR=path/to/daqp`. The interface is documented in [`include/pdaqp.h`](include/pdaqp.h), and [`test/example.c`](test/example.c) contains an example.

## Citation
If you use the package in your work, consider citing the following paper

```
@inproceedings{arnstrom2024pdaqp,
  author={Arnström, Daniel and Axehill, Daniel},
  booktitle={2024 IEEE 63rd Conference on Decision and Control (CDC)}, 
  title={A High-Performant Multi-Parametric Quadratic Programming Solver}, 
  year={2024},
  volume={},
  number={},
  pages={303-308},
}
```

## Example
The following Python code solves the mpQP in Section 7.1 in Bemporad et al. 2002 (see [`interfaces/matlab/examples/basic.m`](interfaces/matlab/examples/basic.m) for the same example in MATLAB)
```python
import numpy

H =  numpy.array([[1.5064, 0.4838], [0.4838, 1.5258]])
f = numpy.zeros((2,1))
F = numpy.array([[9.6652, 5.2115], [7.0732, -7.0879]])
A = numpy.array([[1.0, 0], [-1, 0], [0, 1], [0, -1]])
b = 2*numpy.ones((4,1));
B = numpy.zeros((4,2));

thmin = -1.5*numpy.ones(2)
thmax = 1.5*numpy.ones(2)

from pdaqp import MPQP
mpQP = MPQP(H,f,F,A,b,B,thmin,thmax)
mpQP.solve()
```
To construct a binary search tree for point location, and to generate corresponding C-code, run 
```python
mpQP.codegen(dir="codegen", fname="pointlocation")
```
which will create the following directory:
```bash
├── codegen
│   ├── pointlocation.c
│   └── pointlocation.h
```
The generated code often requires significantly less memory with the option `lattice`:
```python
mpQP.codegen(dir="codegen", fname="pointlocation", lattice=True)
```
A leaf in the tree can then contain several control laws, which are combined with min and max. This also applies to
`mpQP.build_tree`, where the attribute `worst_case_rows` of the tree is the largest number of half planes and control laws that
are evaluated for any parameter. The option `max_rows` limits this number (if possible), to give a shorter worst-case time or
less memory. The outputs can differ slightly from the exact solution: typically by around 1e-5, but by more (for example, 1e-3)
for ill-conditioned problems. The largest difference for a tree is given by `certify`.

If the tree only depends on a few linear combinations of the parameters, the generated code first computes these if this reduces
the memory and the worst-case time (see the option `reduce_parameters`). The tree, and its solution, are not affected by this.

The critical regions and the optimal solution can be plotted with the commands
```python
mpQP.plot_regions()
mpQP.plot_solution()
```
which create the following plots
<p align="center">
  <img src="https://github.com/darnstrom/pdaqp/blob/main/docs/imgs/example_regions.png?raw=true" width="600" alt="critical_regions" align="center"/>
</p>
<p align="center">
  <img src="https://github.com/darnstrom/pdaqp/blob/main/docs/imgs/example_solution.png?raw=true" width="600" alt="solution_component" align="center"/>
</p>

## Changes in version 1.0
Version 1.0 is a rewrite in C++, which means that Julia no longer is needed. The following has changed in the Python interface:
* `plot_regions` and `plot_solution` use plotly, since the backend `tikz` required Julia. Both return the figure.
* `MPQP.solution` and `BinarySearchTree` do not contain Julia objects (`jl_bst` has been removed).
* `solution_info.status` is a string.
* Subtrees are shared in binary search trees, so a node can have several parents. The argument `bfs` has been removed.
* If `thmin[i] == thmax[i]`, trees and generated code still take all parameters as input (but ignore the values of the fixed ones). The critical regions are given in `theta[free_ids]`.
* The layout of the arrays in the generated code has changed. To find the feedback that was used last (for example, to compute derivatives), use the option `store_offset` in `codegen`.
* Solver settings that do not exist give an error.
* `bounds_table` counts from 0. (It previously counted from 1, so old tables have to be decreased by 1.)
