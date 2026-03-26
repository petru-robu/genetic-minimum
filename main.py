from genetic import GeneticMaximizer
import json

def main():
    
    with open("examples.json", "r") as file:
        examples = json.load(file)
        data = examples[4]

    gm = GeneticMaximizer(data)
    gm.simulate()
    gm.plot_results("./plots/5.svg")

if __name__ == '__main__':
    main()