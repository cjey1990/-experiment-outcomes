# CPU5006: AI-assisted code (OpenAI ChatGPT, 2026).
# Two fixed rule-based classifiers. No machine learning or training.
from pathlib import Path
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
LABELS = ['unacc', 'acc', 'good', 'vgood']
COST = {'vhigh': 0, 'high': 1, 'med': 2, 'low': 3}
BOOT = {'small': 0, 'med': 1, 'big': 2}
DOORS = {'2': 0, '3': 1, '4': 2, '5more': 2}


def hierarchical(car):
    # Mandatory rules come first.
    if car.safety == 'low' or car.persons == '2':
        return 'unacc'
    price = COST[car.buying] + COST[car.maint]
    comfort = DOORS[car.doors] + BOOT[car.lug_boot]
    if car.persons == 'more':
        comfort += 1
    if price <= 1 or comfort == 0:
        return 'unacc'
    elif car.safety == 'high' and price >= 4 and comfort >= 3:
        return 'vgood'
    elif price >= 4 and comfort >= 2:
        return 'good'
    elif price >= 2 and comfort >= 1:
        return 'acc'
    else:
        return 'unacc'


def weighted(car):
    # Add points for each desirable feature.
    capacity = {'2': 0, '4': 3, 'more': 4}
    safety = {'low': 0, 'med': 5, 'high': 10}
    score = 2 * COST[car.buying]
    score += 2 * COST[car.maint]
    score += DOORS[car.doors]
    score += 2 * BOOT[car.lug_boot]
    score += capacity[car.persons]
    score += safety[car.safety]
    if score < 18:
        return 'unacc'
    elif score < 24:
        return 'acc'
    elif score < 28:
        return 'good'
    else:
        return 'vgood'


def main():
    columns = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety', 'actual']
    cars = pd.read_csv(ROOT / 'car.data', names=columns)
    assert len(cars) == 1728 and not cars.isna().any().any()
    assert not cars.duplicated(columns[:-1]).any()
    cars['hierarchical'] = cars.apply(hierarchical, axis=1)
    cars['weighted'] = cars.apply(weighted, axis=1)
    results = ROOT / 'results'
    results.mkdir(exist_ok=True)
    summary = []
    for model in ['hierarchical', 'weighted']:
        actual = cars['actual']
        predicted = cars[model]
        report = classification_report(actual, predicted, labels=LABELS, output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(results / f'{model}_metrics.csv')
        matrix = confusion_matrix(actual, predicted, labels=LABELS)
        pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(results / f'{model}_confusion.csv')
        violations = ((cars.safety == 'low') | (cars.persons == '2')) & (predicted != 'unacc')
        summary.append({'model': model, 'accuracy': accuracy_score(actual, predicted),
                        'macro_precision': report['macro avg']['precision'],
                        'macro_recall': report['macro avg']['recall'],
                        'macro_f1': report['macro avg']['f1-score'],
                        'veto_violations': int(violations.sum())})
        # Draw the confusion matrix for the paper.
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(matrix, cmap='Blues')
        ax.set_xticks(range(4), LABELS)
        ax.set_yticks(range(4), LABELS)
        ax.set(xlabel='Predicted class', ylabel='Actual class', title=model.title())
        for row in range(4):
            for col in range(4):
                ax.text(col, row, matrix[row, col], ha='center', va='center',
                        color='white' if matrix[row, col] > matrix.max()/2 else 'black')
        fig.tight_layout()
        fig.savefig(results / f'{model}_confusion.png', dpi=180)
        plt.close(fig)
    cars.to_csv(results / 'predictions.csv', index=False)
    pd.DataFrame(summary).to_csv(results / 'summary.csv', index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == '__main__':
    main()
