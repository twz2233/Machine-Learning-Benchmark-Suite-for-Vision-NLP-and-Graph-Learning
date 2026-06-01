from local_code.base_class.evaluate import evaluate
from sklearn.metrics import accuracy_score, classification_report

class Evaluate_Accuracy(evaluate):
    def evaluate(self):
        y_true = self.data['y_true'].cpu().numpy()
        y_pred = self.data['y_pred'].cpu().numpy()
        
        acc = accuracy_score(y_true, y_pred) #get accuracy
        print(f"Dataset: {self.dataset_name} | Accuracy: {acc:.4f}")
        print(classification_report(y_true, y_pred))
        return acc