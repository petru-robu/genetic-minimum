import math
import random
import matplotlib.pyplot as plt
import numpy as np


class GeneticMaximizer:
    def __init__(self, data):

        # Initialize problem from dict
        self.n = data["population_size"]
        self.left = data["range"]["left"]
        self.right = data["range"]["right"]
        self.polynomial = data["polynomial"]
        self.precision = data["precision"]
        self.mutation_prob = data["mutation_prob"]
        self.crossover_prob = data["crossover_prob"]
        self.steps = data["steps"]

        # population
        self.population = []

        # encoding specifics
        num_values = (self.right - self.left) * (10**self.precision) + 1
        self.no_bits = math.ceil(math.log2(num_values))
        self.step = (self.right - self.left) / (num_values - 1)

        # output / logs
        self.output_file = open("logs.txt", "w")

        # history
        self.max_history = []
        self.mean_history = []

    # ------ Helpers ------
    def log(self, message):
        print(message, file=self.output_file)
        print(file=self.output_file)
        print(file=self.output_file)

    # ------ Codification -------
    def to_binary(self, x):
        """Encodes a real number x into a binary string."""
        idx = min(int((x - self.left) / self.step), 2**self.no_bits - 1)
        return bin(idx)[2:].zfill(self.no_bits)

    def from_binary(self, bit_string):
        """Decodes a binary string back into a real number."""
        idx = int(bit_string, 2)
        return self.left + idx * self.step

    # ------- Populating --------
    def populate(self):
        """Generate random starting population (binary encoded)."""
        self.population = [
            self.to_binary(random.uniform(self.left, self.right)) for _ in range(self.n)
        ]

    # ------ Fitness ------
    def fitness(self, x):
        """Calculates the fitness of a solution x based on the polynomial."""
        return sum(coef * (x**i) for i, coef in enumerate(self.polynomial))

    def selection_helpers(self):
        """Selection helpers"""

        # Compute population fitness
        self.population_fitness = [
            self.fitness(self.from_binary(ind)) for ind in self.population
        ]

        # Compute total fitness
        self.total_fitness = sum(self.population_fitness)

        # Population selection probabilities
        if self.total_fitness == 0:
            n = len(self.population)
            self.population_selection_prob = [1 / n] * n
        else:
            self.population_selection_prob = [
                f / self.total_fitness for f in self.population_fitness
            ]

        # Cumulative probabilities
        self.cum_sel_prob = []
        cumulative = 0
        for p in self.population_selection_prob:
            cumulative += p
            self.cum_sel_prob.append(cumulative)

    def max_fitness(self):
        return max(self.population_fitness)

    def mean_fitness(self):
        return sum(self.population_fitness) / len(self.population)

    # ----- Selection ------
    def select_cromozome(self, verbose=False):
        """Select one cromozome"""

        u = random.random()
        cum_prob = self.cum_sel_prob

        left = 0
        right = len(cum_prob) - 1

        while left <= right:
            mid = (left + right) // 2

            if u <= cum_prob[mid]:
                if mid == 0 or u > cum_prob[mid - 1]:
                    return mid
                right = mid - 1
            else:
                left = mid + 1

        if verbose:
            msg = (
                f"Randomly generated: u = {u}\n"
                + f"Binary search found interval: [{mid - 1}, {mid}]\n"
                + f"Returned cromozome {mid}: {self.population[mid]}\n"
            )
            self.log(msg)

        return len(cum_prob) - 1  # fallback

    def selection(self, threshold_prob, verbose=False):
        """Select cromozomes to form next population"""
        self.selection_helpers()

        cromoze_cnt = int(len(self.population) * threshold_prob)

        if verbose:
            msg = f"Selecting {cromoze_cnt} cromozomes...\n"
            self.log(msg)

        selected_population = [
            self.population[self.select_cromozome(verbose)] for _ in range(cromoze_cnt)
        ]

        return selected_population

    # ------ Mutation ------
    def mutate(self, solution, verbose=False):
        """Mutates a solution by flipping bits with a given probability."""
        mutated_solution = "".join(
            (
                bit
                if random.random() > self.mutation_prob
                else ("1" if bit == "0" else "0")
            )
            for bit in solution
        )

        if verbose:
            self.log(f"Mutated {solution} into {mutated_solution}\n")

        return mutated_solution

    # ------ Crossover ------
    def fixed_point_cross(self, parent1, parent2, idx, verbose=False):
        """Fixed point crossover"""
        if verbose:
            self.log(f"Crossing {parent1} with {parent2} at idx {idx}\n")

        return parent1[:idx] + parent2[idx:], parent2[:idx] + parent1[idx:]

    def crossover(self, verbose=False):
        """Crossover and mutate the selected population"""
        selected_population = self.selection(self.crossover_prob, verbose)

        offspring = []
        for i in range(0, len(selected_population) - 1, 2):
            parent1 = selected_population[i]
            parent2 = selected_population[i + 1]

            # crossover
            idx = random.randint(1, len(parent1) - 1)
            child1, child2 = self.fixed_point_cross(parent1, parent2, idx, verbose)

            offspring.extend([child1, child2])

        if len(selected_population) % 2 == 1:
            offspring.append(selected_population[-1])

        # mutate
        mutated = [self.mutate(c, verbose) for c in offspring]

        if verbose:
            self.log(
                f"Resulting population after crossover is: {offspring}\n"
                + f"Resulting population after mutating is: {mutated}\n"
            )

        return mutated

    def simulate(self):
        """Simulates the genetic algorithm over self.steps generations."""
        self.populate()
        self.selection_helpers()

        # log initial population
        self.log(
            f"Initial population is: \nX = {[c for c in self.population]} \nB = {[round(self.from_binary(c), self.precision) for c in self.population]}"
            + f"\nf(X) = {[round(c, 5) for c in self.population_fitness]}"
            + f"\np = {[round(c, 5) for c in self.population_selection_prob]}"
            + f"\ncum_p = {[round(c, 5) for c in self.cum_sel_prob]}"
        )

        offspring = self.crossover(verbose=True)

        sorted_population = [
            x
            for _, x in sorted(
                zip(self.population_fitness, self.population),
                key=lambda pair: pair[0],
                reverse=True,
            )
        ]

        # complete next generation with best surviors of previous (elitism)
        survivors_needed = self.n - len(offspring)
        next_generation = sorted_population[:survivors_needed] + offspring

        self.log(f"Prepended the best surviors: {next_generation}\n")

        for step in range(1, self.steps + 1):
            self.selection_helpers()

            best_fitness = self.max_fitness()
            mean_fitness = self.mean_fitness()

            best_idx = self.population_fitness.index(best_fitness)
            best_x = self.from_binary(self.population[best_idx])

            self.log(
                f"--- Generation {step} ---\n"
                f"Best X: {round(best_x, self.precision)}\n"
                f"Max Fitness: {best_fitness}\n"
                f"Mean Fitness: {mean_fitness}"
            )

            offspring = self.crossover()

            # sort population by fitness
            sorted_population = [
                x
                for _, x in sorted(
                    zip(self.population_fitness, self.population),
                    key=lambda pair: pair[0],
                    reverse=True,
                )
            ]

            # complete next generation with best surviors of previous (elitism)
            survivors_needed = self.n - len(offspring)
            next_generation = sorted_population[:survivors_needed] + offspring

            self.population = next_generation

            # add to history
            self.max_history.append(best_fitness)
            self.mean_history.append(
                sum(self.population_fitness) / len(self.population)
            )

        # final eval
        self.selection_helpers()
        best_fitness = self.max_fitness()
        best_idx = self.population_fitness.index(best_fitness)
        best_x = self.from_binary(self.population[best_idx])

        self.log(
            f"---- Simulation Complete ------\n"
            f"Final Best X: {round(best_x, self.precision)}\n"
            f"Final Max Fitness: {best_fitness}"
        )

    def plot_results(self, output_path="./plots/default.pdf"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Fitness over time
        ax1.plot(self.max_history, label="Best Fitness", color="green", linewidth=2)
        ax1.plot(
            self.mean_history, label="Average Fitness", color="blue", linestyle="--"
        )
        ax1.set_title("Algorithm Convergence")
        ax1.set_xlabel("Generation")
        ax1.set_ylabel("Fitness")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot polynomial
        x_range = np.linspace(self.left, self.right, 500)
        y_range = [self.fitness(x) for x in x_range]
        ax2.plot(x_range, y_range, label="Polynomial f(x)", color="black", alpha=0.5)

        # Plot population
        current_x = [self.from_binary(ind) for ind in self.population]
        current_y = [self.fitness(x) for x in current_x]
        ax2.scatter(
            current_x, current_y, color="red", s=30, label="Final Population", zorder=3
        )

        # Best found solution
        best_x = current_x[np.argmax(current_y)]
        ax2.scatter(
            best_x,
            max(current_y),
            color="gold",
            s=100,
            edgecolors="black",
            label="Best Found",
        )

        ax2.set_title("Final Population Distribution")
        ax2.set_xlabel("x")
        ax2.set_ylabel("f(x)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path)

        plt.show()
