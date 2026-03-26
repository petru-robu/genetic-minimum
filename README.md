# Genetic Algorithm Minimizer

This project implements a GA to find the global minimum of a polynomial function within a specified range. It transforms a continuous optimization problem into a discrete search using binary encoding.

## Steps

### 1. Discretization: 
Bridge the gap between real numbers and genetic strings. Each real value is mapped to a unique binary chromosome, using the given precision.

### 2. Selection
We use selection based on fitness.

### 3. Crossover
Selected parents exchange genetic material to create offspring: Single-Point Crossover, where a random split point is chosen and the binary tails of two parents are swapped.

### 4. Mutation
To maintain genetic diversity and prevent premature convergence, individual bits are flipped with a low probability.

## Results

Function $f(x) = 2x$

Input:
```json
{
    "population_size": 10,
    "range": {"left": 0, "right": 5},
    "polynomial": [0, 2, 0], 
    "precision": 2,
    "crossover_prob": 0.6,
    "mutation_prob": 0.05,
    "steps": 50
}
```

![1.svg](./plots/1.svg)

Function $f(x) = -x^2 + 100x - 2500$

Input:
```json
{
    "population_size": 6,
    "range": {"left": -500, "right": 500},
    "polynomial": [-2500, 100, -1],
    "precision": 3,
    "crossover_prob": 0.4,
    "mutation_prob": 0.02,
    "steps": 150
}
```

![2.svg](./plots/2.svg)

Function $f(x) = -10x^2 + 40x - 1000$

Input:
```json
{
    "population_size": 15,
    "range": {"left": -10, "right": 10},
    "polynomial": [-1000, 40, -10],
    "precision": 2,
    "crossover_prob": 0.7,
    "mutation_prob": 0.1,
    "steps": 60
}
```

![3.svg](./plots/3.svg)

## Instructions

Create env:
```bash
python3 -m venv env
source ./env/bin/activate
pip install -r requirements.txt
```

