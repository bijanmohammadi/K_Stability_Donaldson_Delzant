# Donaldson–Delzant Octagon Stability Search

1. Numerical framework for investigating Donaldson stability of Delzant octagons in toric geometry with a posteriori symbolic rational verification.

2. Exact Rational Monte Carlo Minimization of the Donaldson Functional (same algorithm than in python code)


---

## Overview

This project searches for destabilizing piecewise-linear test configurations on families of Delzant octagons and evaluates Donaldson's functional.

This is joint work with Th. Delcroix.

\[
L_A(u)
=
\int_{\partial P} u\,d\sigma
-
\int_P A\,u\,d\mu.
\]

The code combines:

- Delzant polygon generation
- Computation of extremal affine functions
- Monte-Carlo parameter optimization
- Piecewise-linear test functions
- Donaldson functional evaluation

The primary objective is to identify parameter values for which

\[
L_A < 0,
\]

providing evidence of instability of the corresponding toric variety.

---

## Features

### Geometry

- 15 families of Delzant octagons
- Explicit vertex construction
- Convexity verification
- Primitive Delzant edge directions
- Exact edge intersection detection

### Numerical Computation

- Polygon moments
- Delzant boundary moments
- Extremal affine function computation
- High-precision quadrature
- Donaldson functional evaluation

### Optimization

- Monte-Carlo search near admissible boundaries
- Constraint-preserving sampling
- Greedy descent strategy
- Automatic identification of candidate unstable examples

---

## Mathematical Background

Let

\[
P
\]

be a Delzant polygon and let

\[
A(x,y)=\alpha_0+\alpha_1x+\alpha_2y
\]

denote the extremal affine function.

For a convex piecewise-linear function

\[
u(x,y)=\max(0,L(x,y)),
\]

Donaldson's functional is

\[
L_A(u)
=
\int_{\partial P}
u\,d\sigma
-
\int_P
A(x,y)\,u(x,y)\,d\mu.
\]

A negative value of \(L_A\) suggests the existence of a destabilizing test configuration.

---

## Installation

### Requirements

```bash
pip install numpy scipy sympy pandas matplotlib
```

Required libraries:

- NumPy
- SciPy
- SymPy
- Pandas
- Matplotlib

---

## Project Structure

```text
octogone_donaldson_delzant_fct.py
output/
```

Generated files:

```text
Delzant_solution_case_X.json
Delzant_solution_case_X_kY_best.json
```

---

## Polygon Families

The program implements 15 classes of Delzant octagons.

```python
build_vertices_1()
build_vertices_2()
...
build_vertices_15()
```

Each case corresponds to a distinct toric geometry.

Supported cases:

```text
1
2
3
...
15
```

---

## Running the Code

The main entry point is

```python
if __name__ == "__main__":
```

Example:

```python
case = 15

kmin = 20
kmax = 21

analytical = False
```

Run:

```bash
python octogone_donaldson_delzant_fct.py
```

---

## Execution Modes

### Numerical Search

```python
analytical = False
```

Performs:

1. Parameter sampling
2. Polygon construction
3. Affine function computation
4. Random PL test generation
5. Donaldson functional evaluation
6. Search for minimum \(L_A\)

---

### Analytical Verification

```python
analytical = True
```

Loads a previously saved solution and performs:

- Geometry reconstruction
- Numerical recomputation

---

## Parameters

Each polygon depends on

```text
l1
l2
l3
l4
l5
l6
k
```

with

```text
l6 = 1
```

fixed.

Optimization variables are:

```text
(l1,l2,l3,l4,l5)
```

---

## Convexity Checking

Before evaluating any candidate, the polygon is tested using

```python
is_convex_polygon()
```

Invalid geometries are rejected immediately.

---

## Delzant Boundary Measure

Primitive edge directions are provided by

```python
get_primitive_dirs(case,k)
```

Each edge receives the Delzant weight

```text
σ
```

used in:

- boundary moments
- affine normalization
- Donaldson functional

---

## Extremal Affine Function

The affine function

\[
A(x,y)
=
\alpha_0+\alpha_1x+\alpha_2y
\]

is determined by solving

\[
M\alpha=b
\]

where

```text
M = polygon moment matrix
b = Delzant boundary moments
```

using

```python
solve_alpha_from_polygon_moments()
```

---

## Piecewise Linear Test Functions

Random points

```text
p1
p2
```

are selected on two polygon edges.

These define

\[
L(x,y)=ax+by+c
\]

and

\[
u(x,y)
=
\max(0,L(x,y)).
\]

Only non-degenerate cuts are accepted.

---

## Donaldson Functional

Function:

```python
compute_LA()
```

evaluates

\[
L_A
=
\int_{\partial P}u\,d\sigma
-
\int_P Au\,d\mu.
\]

Numerical integration uses:

```python
quad()
dblquad()
```

with strict tolerances.

---

## Constraints

### Cases 1–9

Single admissibility condition

```text
S(l) < 0
```

implemented by

```python
compute_S_1()
...
compute_S_9()
```

---

### Cases 10–15

Two admissibility conditions

```text
C1 < 0
C2 < 0
```

implemented by

```python
compute_S_10()
...
compute_S_15()
```

Only admissible configurations are retained.

---

## Monte-Carlo Search

Parameters evolve according to

```python
x_new = x_old * exp(noise)
```

with Gaussian perturbations.

Acceptance criterion:

```python
new_LA < best_LA
```

The algorithm therefore performs a greedy descent toward lower values of \(L_A\).

---

## Output Files

### Full Search History

```text
Delzant_solution_case_X.json
```

Contains every accepted configuration.

---

### Best Solution

```text
Delzant_solution_case_X_kY_best.json
```

Contains:

- parameter values
- affine coefficients
- geometry
- instability information
- constraints

---

## Optional Visualization

Display a single polygon:

```python
plot_poly_and_stop = True
```

Display all test families:

```python
plot_allpoly_and_stop = True
```

Generated figure:

```text
output/test_families.png
```

---

## Interpretation

### Positive Value

```text
L_A > 0
```

No destabilizing test function found.

### Near Zero

```text
L_A ≈ 0
```

Borderline stability.

### Negative Value

```text
L_A < 0
```

Candidate destabilizing configuration.

### Large Relative Error

May indicate:

- geometric reconstruction issues
- numerical integration issues

---

## Important Remarks

The search stage is numerical and performed in floating-point arithmetic.

Therefore:

- Numerical instability does not automatically imply exact instability.
- Exact arithmetic reconstruction may differ from the floating-point object found during optimization.

Consequently, a negative floating-point value should be interpreted as a strong candidate for instability rather than an immediate proof.

A posteriori symbolic verification code is provided in SageMath testing the best configuration for given case saved in .json file (ex: Delzant_solution_case_1_k20_best.json)

A SageMath script is also provided for the minimization over the rational field without any floating point arithmetic using the same algorithm than in the python script.

---

## License

GNU General Public License v3.0

Copyright (C) 2026 Bijan Mohammadi

---

## Citation

If this software contributes to published work, please cite the associated article, preprint, or software repository.
````
